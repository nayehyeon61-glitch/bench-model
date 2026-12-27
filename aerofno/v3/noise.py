"""Fit one residual correlation matrix on training data, stream ensemble shocks."""
import math

import numpy as np
import torch

from .codec import reconcile_poles
from .data import C


@torch.no_grad()
def calibrate(net, archive, ids, count, shrink):
    """Estimate a single cross-channel correlation shared over leads and locations."""
    if not len(ids) or count < 1 or not 0 < shrink <= 1:
        raise ValueError('Need training windows and positive diagonal shrinkage')
    net.eval()
    net.noise_ready.fill_(False)
    device = net.area.device
    selected = ids[np.linspace(0, len(ids)-1, min(len(ids), count), dtype=int)]
    first = torch.zeros(C, dtype=torch.float64, device=device)
    second = first.new_zeros(C, C)
    mass = first.new_zeros(())
    for i in selected:
        pair, phase, _ = archive.batch([i], 1)
        old, now, target = pair.to(device).unbind(1)
        phase = phase.to(device)
        mu, sd, _ = net(old, now, phase, 1)
        z = (net.encode(target, phase[:, 2]) - mu) / sd
        if not z.isfinite().all():
            raise FloatingPointError('Nonfinite residual during noise calibration')
        for r in range(0, net.shape[0], 16):
            x = z[0, :, r:r+16].flatten(1).clamp(-4, 4).double()
            w = net.area[0, 0, r:r+16].flatten().double()
            first.add_(x @ w)
            second.add_((x * w) @ x.T)
            mass.add_(w.sum())
    center = first / mass
    cov = second / mass - torch.outer(center, center)
    scale = cov.diagonal().clamp_min(1.e-12).sqrt()
    corr = (cov + cov.T) * .5 / torch.outer(scale, scale)
    corr.diagonal().fill_(1.)
    corr.mul_(1-shrink).diagonal().add_(shrink)
    net.noise_factor.copy_(torch.linalg.cholesky(corr))
    net.noise_ready.fill_(True)


def _smooth(x, strength, poles):
    """A normalized five-point filter. Continue across a pole by half a turn."""
    if not 0 <= strength <= 1:
        raise ValueError('spatial_filter must lie in [0,1]')
    if not strength:
        return x
    # All five source cells are distinct on a global grid with W >= 4.
    j = int(poles)
    y = x.roll(1, -1) + x.roll(-1, -1)
    y[:, 1:] += x[:, :-1]
    y[:, :-1] += x[:, 1:]
    y[:, 0] += x[:, j].roll(x.size(-1)//2, -1)
    y[:, -1] += x[:, -1-j].roll(x.size(-1)//2, -1)
    return (x + strength*y) / math.sqrt(1 + 4*strength**2)


@torch.no_grad()
def innovation(net, generators, strength):
    """One independent RNG per member. Preserve it across the entire trajectory."""
    out = net.noise_factor.new_empty(len(generators), C, *net.shape)
    for j, rng in enumerate(generators):
        raw = torch.randn(C, *net.shape, device=out.device, generator=rng, dtype=out.dtype)
        x = _smooth(raw, strength, net.poles)
        out[j].copy_((net.noise_factor @ x.flatten(1)).view_as(x))
    return reconcile_poles(out, net.longitude, single_draw=True) if net.poles else out
