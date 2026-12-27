"""Free-running conditional-center rollout and its area-weighted training loss."""
import math

import numpy as np
import torch

from .data import DT, clock


def gaussian_crps(mu, sd, y):
    """Elementwise proper score in transformed, normalized coordinates."""
    z = (mu-y) / sd
    return sd * (z*torch.erf(z/math.sqrt(2)) + math.sqrt(2/math.pi) *
                 torch.exp(-.5*z.square()) - 1/math.sqrt(math.pi))


def lead_weights(cfg, steps):
    t = cfg['training']
    raw = [t['lead_weights'].get(str(12*k), t['other_lead_weight']) for k in range(1, steps+1)]
    total = sum(raw)
    if not all(math.isfinite(w) and w > 0 for w in raw) or not math.isfinite(total):
        raise ValueError('Lead weights must be positive and finite')
    return [w / total for w in raw]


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


def _mean(x, area):
    return (x*area).sum((-2, -1)).mean()


def rollout(net, archive, ids, steps, cfg, physics=None):
    """One batch. In training mode accumulate gradients, never step the optimizer.

    Exactly two analyses initialize the state. Future data only enter the score.
    Detaching both histories every N steps truncates gradients but keeps the
    predicted states unchanged. N=0 backpropagates through the entire rollout.
    """
    training = net.training
    if training and (physics is None or not torch.is_grad_enabled()):
        raise ValueError('Training requires Physics and gradients enabled')
    device, area = net.area.device, net.area
    ids = np.atleast_1d(ids)
    if not 1 <= steps <= 30 or (ids+steps >= len(archive.time)).any():
        raise ValueError('Missing rollout targets or invalid horizon')
    pair, _, _ = archive.batch(ids, 0)
    old, now = pair.to(device).unbind(1)
    times = archive.time[ids, None] + np.arange(-1, steps+1)*DT
    phases = clock(times.ravel()).reshape(len(ids), steps+2, 8).to(device)
    weights = lead_weights(cfg, steps)
    window = cfg['training']['detach_every'] or steps
    scores = []
    subtotal = 0.
    totals = {}
    for k, weight in enumerate(weights, 1):
        calendar = phases[:, k-1:k+2]
        mu, sd, balance = net(old, now, calendar, k)
        pred = net.decode(mu, calendar[:, 2])
        y, ps = _target(archive, ids+k, device, training)
        encoded = net.encode(y, calendar[:, 2])
        crps = _mean(gaussian_crps(mu, sd, encoded), area)
        scores.append(crps.detach())
        terms = {'crps': crps}
        if training:
            terms.update(mse=_mean((mu-encoded).square(), area), balance=balance)
            terms.update(physics(now, pred, y, area, ps))
            subtotal = subtotal + weight*sum(
                v if name == 'crps' else cfg['loss'][name]*v for name, v in terms.items())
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
def validate(net, archive, cases, steps, cfg):
    """Fixed, held-out starts. Selection never uses test data or stochastic members."""
    net.eval()
    per_lead = torch.stack([rollout(net, archive, [i], steps, cfg)[1] for i in cases]).mean(0)
    if not per_lead.isfinite().all():
        raise FloatingPointError('Nonfinite validation CRPS')
    score = per_lead @ per_lead.new_tensor(lead_weights(cfg, steps))
    return float(score), per_lead.cpu().tolist()
