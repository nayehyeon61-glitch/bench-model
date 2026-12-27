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


class Rollout:
    """One batch of free-running ensemble forecasts, scored step by step.

    Exactly two analyses initialize every member. Each member then follows its
    own noise and its own previous output, as it does at inference. Future
    data only enter the score. The same generator state reproduces the noise.

    With one member in training the network runs without noise and learns the
    conditional median. A curriculum can start like that at half the cost of
    two members (`members` of a stage) and learn the spread afterwards.

    A network with a concept layer is also scored on the concepts that it
    states, in units of the spread of each concept. With training.concept_teacher
    above zero, training replaces that share of the concepts by their true
    values before the later stages are told, as an intervention at inference
    does (Espinosa Zarlenga et al., 2022). The network's own statement is scored.

    `gain` multiplies the lead weights, which sum to one over all `steps`.
    """

    def __init__(self, net, archive, ids, steps, cfg, physics=None, members=None, generator=None, gain=1.):
        if net.training and (physics is None or not torch.is_grad_enabled()):
            raise ValueError('Training requires Physics and gradients enabled')
        t = cfg['training']
        m = t['members'] if members is None else members
        if m < 1:
            raise ValueError('Expected at least one member')
        ids = np.atleast_1d(ids)
        if not 1 <= steps <= 30 or (ids+steps >= len(archive.time)).any():
            raise ValueError('Missing rollout targets or invalid horizon')
        device = net.area.device
        self.net, self.archive, self.cfg, self.physics = net, archive, cfg, physics
        self.ids, self.steps, self.members, self.generator = ids, steps, m, generator
        self.training = net.training
        self.fair = t['fairness'] if m > 1 else 0.
        # A single member in training is a deterministic forecast: it gets no noise, and its CRPS
        # is the mean absolute error.
        self.silent = self.training and m == 1
        pair, _, _ = archive.batch(ids, 0)
        # Members of one issue time are adjacent: [B*M,83,H,W].
        self.old, self.now = pair.to(device).repeat_interleave(m, 0).unbind(1)
        times = archive.time[ids, None] + np.arange(-1, steps+1)*DT
        self.phases = clock(times.ravel()).reshape(len(ids), steps+2, 8).to(device).repeat_interleave(m, 0)
        self.stream = Stream(net, len(ids)*m, steps, generator)
        # Scores are in units of the spread of damped persistence, not of net.prior, so that
        # runs with different first guesses optimize and report the same quantity.
        self.channel = channel_weights(cfg).to(device) / net.innovation.flatten()
        self.weights = [gain*w for w in lead_weights(cfg, steps)]
        self.done = 0

    def advance(self, count):
        """Run and score the next `count` steps. Returns their weighted loss terms and each score.

        In training mode this accumulates gradients and never steps the
        optimizer. Detaching both histories every training.detach_every steps,
        and always at the end, truncates gradients but keeps the predicted
        states unchanged. Zero backpropagates through all `count` steps.
        """
        net, archive, ids, m, fair = self.net, self.archive, self.ids, self.members, self.fair
        t, loss = self.cfg['training'], self.cfg['loss']
        device, area = net.area.device, net.area
        last = self.done+count
        if count < 1 or last > self.steps:
            raise ValueError('The rollout was created for fewer steps')
        window = t['detach_every'] or count
        teach = t['concept_teacher'] if self.training and net.named else 0.
        old, now = self.old, self.now
        scores = []
        subtotal = 0.
        totals = {}
        for k in range(self.done+1, last+1):
            weight = self.weights[k-1]
            calendar = self.phases[:, k-1:k+2]
            y, ps = _target(archive, ids+k, device, self.training)
            encoded = net.encode(y, calendar[::m, 2])
            told = ()
            if teach:
                truth = net.regional(encoded)
                # The members of one issue time are told the same true values.
                known = torch.rand(truth.shape, generator=self.generator, device=device) < teach
                told = (truth.repeat_interleave(m, 0), known.repeat_interleave(m, 0))
            noise = None if self.silent else self.stream.next()
            sample, balance, stated = net(old, now, calendar, k, noise, *told)
            pred = net.decode(sample, calendar[:, 2])
            grouped = sample.unflatten(0, (len(ids), m)).transpose(0, 1)
            score = ensemble_score(grouped, encoded, area, self.channel, fair).mean()
            scores.append(score.detach())
            terms = {'crps': score}
            if stated is not None:
                own = stated.unflatten(0, (len(ids), m)).transpose(0, 1)
                terms['concept'] = (crps(own, net.regional(encoded), fair) / net.concept_scale).mean()
            if self.training:
                coarse = [ensemble_score(grouped, encoded, area, self.channel, fair, f).mean()
                          for f in t['pool_factors']]
                terms.update(pooled=torch.stack(coarse).mean() if coarse else score.new_zeros(()), balance=balance)
                terms.update(self.physics(pred.unflatten(0, (len(ids), m)), y, area, ps, fair))
                subtotal = subtotal + weight*sum(
                    v if name == 'crps' else loss[name]*v for name, v in terms.items())
            for name, v in terms.items():
                totals[name] = totals.get(name, 0.) + weight*v.detach()
            old, now = now, pred
            if self.training and ((k-self.done) % window == 0 or k == last):
                if not torch.isfinite(subtotal):
                    raise FloatingPointError(f'Nonfinite training loss at {k*12}h')
                subtotal.backward()
                old, now = old.detach(), now.detach()
                subtotal = 0.
        self.old, self.now, self.done = old, now, last
        return totals, torch.stack(scores)


def rollout(net, archive, ids, steps, cfg, physics=None, members=None, generator=None):
    """A whole Rollout at once: its weighted loss terms and the score of every step."""
    return Rollout(net, archive, ids, steps, cfg, physics, members, generator).advance(steps)


class Relay:
    """Long rollouts that the optimizer interrupts after every window of training.detach_every steps.

    A rollout of 30 steps costs as much as 30 single steps, yet `rollout`
    returns one gradient for all of it. Here as many rollouts as a horizon has
    windows are under way at the same time. `run` takes the next one in turn,
    continues it by one window and leaves the gradient of that window alone. After
    the optimizer step the rollout waits with the states that it has reached. It
    therefore costs little more to learn from day 15 than from day 1. Cutting the
    rollout there is the relay fine-tuning of Searth Transformer (2026). Taking
    turns lets successive updates see other cases at other lead times, as the
    replay buffer of Aurora (Bodnar et al., 2024) does.

    `cases` yields the starts. A finished rollout makes way for a new one. In
    the first round number r stops after r+1 windows. That spreads the lead
    times evenly from the second round on, and it moves the training out to
    the full horizon gradually.
    """

    def __init__(self, net, archive, cases, steps, cfg, physics, members=None):
        window = cfg['training']['detach_every']
        if not 0 < window < steps:
            raise ValueError('A relay needs detach_every between zero and its number of steps')
        self.make = lambda seed: Rollout(
            net, archive, np.fromiter(cases, np.int64, cfg['training']['batch']), steps, cfg, physics, members,
            torch.Generator(device=net.area.device).manual_seed(seed), gain=steps/window)
        self.window = window
        count = math.ceil(steps/window)
        self.runners = [None]*count
        self.ends = [min(steps, (r+1)*window) for r in range(count)]
        self.steps, self.turn = steps, 0

    def run(self, seed):
        """Accumulate the gradient of the next window. Returns its weighted loss terms."""
        r = self.turn
        if self.runners[r] is None:
            self.runners[r] = self.make(seed)
        runner = self.runners[r]
        terms, _ = runner.advance(min(self.window, self.ends[r]-runner.done))
        if runner.done == self.ends[r]:
            self.runners[r], self.ends[r] = None, self.steps
        self.turn = (r+1) % len(self.runners)
        return terms


@torch.no_grad()
def validate(net, archive, cases, steps, cfg):
    """Fixed, held-out starts and fixed noise. Selection never uses test data."""
    net.eval()
    t = cfg['training']
    device = net.area.device
    curves = []
    for j, i in enumerate(cases):
        rng = torch.Generator(device=device).manual_seed(t['seed'] + j)
        curves.append(rollout(net, archive, [i], steps, cfg, members=t['validation_members'], generator=rng)[1])
    per_lead = torch.stack(curves).mean(0)
    if not per_lead.isfinite().all():
        raise FloatingPointError('Nonfinite validation CRPS')
    score = per_lead @ per_lead.new_tensor(lead_weights(cfg, steps))
    return float(score), per_lead.cpu().tolist()
