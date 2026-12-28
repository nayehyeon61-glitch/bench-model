"""Free-running ensemble rollout and its area-weighted training loss."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .data import C, DT, LEVELS, clock
from .noise import Stream
from .scores import crps


def lead_weights(cfg, steps):
    t = cfg['training']
    raw = [t['lead_weights'].get(str(12*k), t['other_lead_weight']) for k in range(1, steps+1)]
    total = sum(raw)
    if not all(math.isfinite(w) and w > 0 for w in raw) or not math.isfinite(total):
        raise ValueError('Lead weights must be positive and finite')
    return [w / total for w in raw]


def channel_weights(cfg):
    """Loss weight of each of the 83 channels, summing to one.

    `graphcast` is the weighting that GenCast takes from Lam et al. (2023):
    pressure levels in proportion to their pressure, 2 m temperature at one
    and the other surface fields at one tenth. `uniform` weights all alike.
    """
    kind = cfg['loss_channels']
    if kind == 'uniform':
        w = torch.ones(C, dtype=torch.float64)
    elif kind == 'graphcast':
        level = torch.tensor(LEVELS, dtype=torch.float64)
        w = torch.cat((torch.tensor([1., .1, .1, .1, .1], dtype=torch.float64), (level / level.mean()).repeat(6)))
    else:
        raise ValueError("loss_channels must be 'graphcast' or 'uniform'")
    return (w / w.sum()).float()


def pool(x, area, factor):
    """Area-weighted mean over factor x factor blocks, and the area of each block."""
    kind = dict(kernel_size=factor, ceil_mode=True, count_include_pad=False)
    weight = area.expand(1, 1, *x.shape[-2:])
    lead = x.shape[:-2]
    mean = F.avg_pool2d((x * weight).flatten(0, -3)[None], **kind)[0] / F.avg_pool2d(weight, **kind)[0]
    return mean.unflatten(0, lead), F.avg_pool2d(weight, divisor_override=1, **kind)


def ensemble_score(members, truth, area, weights, fair, factor=1):
    """Weighted CRPS of members [M,B,C,H,W] against truth [B,C,H,W], one value per batch entry."""
    if factor > 1:
        members, block = pool(members, area, factor)
        truth, _ = pool(truth, area, factor)
        area = block
    point = crps(members, truth, fair)
    return ((point * area).sum((-2, -1)) * weights).sum(-1)


def _target(archive, ids, device, masking):
    # Integer-array indexing makes a writable copy of just this valid time.
    x = archive.state[ids]
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite target in archive')
    ps = None
    if masking and archive.surface is not None:
        p = archive.surface[ids]
        if not np.isfinite(p).all() or p.min() < 10000 or p.max() > 120000:
            raise ValueError('Expected surface pressure in Pa')
        ps = torch.from_numpy(p).unsqueeze(1).to(device)
    return torch.from_numpy(x).to(device), ps


def rollout(net, archive, ids, steps, cfg, physics=None, members=None, generator=None, focus=None, finer=None):
    """One batch. In training mode accumulate gradients, never step the optimizer.

    Exactly two analyses initialize every member. Each member then follows its
    own noise and its own previous output, as it does at inference. Future
    data only enter the score. Detaching both histories every N steps truncates
    gradients but keeps the predicted states unchanged. N=0 backpropagates
    through the entire rollout. The same generator state reproduces the noise.

    With one member in training the network runs without noise and learns the
    conditional median. A curriculum can start like that at half the cost of
    two members (`members` of a stage) and learn the spread afterwards.

    A network with a concept layer is also scored on the concepts that it
    states, in units of the spread of each concept. With training.concept_teacher
    above zero, training replaces that share of the concepts by their true
    values before the later stages are told, as an intervention at inference
    does (Espinosa Zarlenga et al., 2022). The network's own statement is scored.

    focus [H,W] multiplies the area of the cells in the scores, for a network
    that the controller wants to be best in a part of the globe.

    finer is an archive of the same analyses on cells of half the size. A
    network whose Generator reads the fine part inside the cells is told
    from it what the issue time holds there. Later steps have no analysis:
    the members draw.
    """
    training = net.training
    if training and (physics is None or not torch.is_grad_enabled()):
        raise ValueError('Training requires Physics and gradients enabled')
    t, loss = cfg['training'], cfg['loss']
    m = t['members'] if members is None else members
    fair = t['fairness'] if m > 1 else 0.
    if m < 1:
        raise ValueError('Expected at least one member')
    # A single member in training is a deterministic forecast: it gets no noise, and its CRPS
    # is the mean absolute error.
    silent = training and m == 1
    device, area = net.area.device, net.area
    counted = area if focus is None else area * focus
    ids = np.atleast_1d(ids)
    if not 1 <= steps <= 30 or (ids+steps >= len(archive.time)).any():
        raise ValueError('Missing rollout targets or invalid horizon')
    pair, _, _ = archive.batch(ids, 0)
    # Members of one issue time are adjacent: [B*M,83,H,W].
    old, now = pair.to(device).repeat_interleave(m, 0).unbind(1)
    times = archive.time[ids, None] + np.arange(-1, steps+1)*DT
    phases = clock(times.ravel()).reshape(len(ids), steps+2, 8).to(device).repeat_interleave(m, 0)
    stream = Stream(net, len(ids)*m, steps, generator)
    # Forecasts of the dynamical core from the analyses may be stored. All members start alike.
    ahead = net.stored_outlook(archive, ids)
    inside = None
    if ahead is not None:
        ahead = ahead.repeat_interleave(m, 0)
        # The stored forecasts started from the analysis of the fine part, so that is what the first step knows.
        inside = net.stored_inside(archive, finer, ids)
        if inside is not None:
            inside = inside.repeat_interleave(m, 0)
    # Scores are in units of the spread of damped persistence, not of net.prior, so that
    # runs with different first guesses optimize and report the same quantity.
    channel = channel_weights(cfg).to(device) / net.innovation.flatten()
    weights = lead_weights(cfg, steps)
    window = t['detach_every'] or steps
    teach = t['concept_teacher'] if training and net.named else 0.
    scores = []
    subtotal = 0.
    totals = {}
    for k, weight in enumerate(weights, 1):
        calendar = phases[:, k-1:k+2]
        y, ps = _target(archive, ids+k, device, training)
        encoded = net.encode(y, calendar[::m, 2])
        told = ()
        if teach:
            truth = net.regional(encoded)
            # The members of one issue time are told the same true values.
            known = torch.rand(truth.shape, generator=generator, device=device) < teach
            told = (truth.repeat_interleave(m, 0), known.repeat_interleave(m, 0))
        noise = None if silent else stream.next()
        sample, balance, stated = net(old, now, calendar, k, noise, *told, ahead=ahead if k == 1 else None,
                                      inside=inside if k == 1 else None)
        pred = net.decode(sample, calendar[:, 2])
        grouped = sample.unflatten(0, (len(ids), m)).transpose(0, 1)
        score = ensemble_score(grouped, encoded, counted, channel, fair).mean()
        scores.append(score.detach())
        terms = {'crps': score}
        if stated is not None:
            own = stated.unflatten(0, (len(ids), m)).transpose(0, 1)
            terms['concept'] = (crps(own, net.regional(encoded), fair) / net.concept_scale).mean()
        if training:
            coarse = [ensemble_score(grouped, encoded, counted, channel, fair, f).mean() for f in t['pool_factors']]
            terms.update(pooled=torch.stack(coarse).mean() if coarse else score.new_zeros(()), balance=balance)
            terms.update(physics(pred.unflatten(0, (len(ids), m)), y, area, ps, fair))
            subtotal = subtotal + weight*sum(
                v if name == 'crps' else loss[name]*v for name, v in terms.items())
        for name, v in terms.items():
            totals[name] = totals.get(name, 0.) + weight*v.detach()
        old, now = now, pred
        if training and (k % window == 0 or k == steps):
            if not torch.isfinite(subtotal):
                raise FloatingPointError(f'Nonfinite training loss at {k*12}h')
            subtotal.backward()
            old, now = old.detach(), now.detach()
            subtotal = 0.
    return totals, torch.stack(scores)


@torch.no_grad()
def validate(net, archive, cases, steps, cfg, finer=None):
    """Fixed, held-out starts and fixed noise. Selection never uses test data."""
    net.eval()
    t = cfg['training']
    device = net.area.device
    curves = []
    for j, i in enumerate(cases):
        rng = torch.Generator(device=device).manual_seed(t['seed'] + j)
        curves.append(rollout(net, archive, [i], steps, cfg, members=t['validation_members'], generator=rng,
                              finer=finer)[1])
    per_lead = torch.stack(curves).mean(0)
    if not per_lead.isfinite().all():
        raise FloatingPointError('Nonfinite validation CRPS')
    score = per_lead @ per_lead.new_tensor(lead_weights(cfg, steps))
    return float(score), per_lead.cpu().tolist()
