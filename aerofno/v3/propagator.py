"""A fitted linear first guess of the next state.

The network predicts a correction to a linear forecast of the anomalies. The
forecast is the transfer operator of the 12 h transition restricted to a
fixed dictionary: the leading principal components (POD modes) of the
spherical harmonic coefficients of the encoded state. The state of the
present is the pair of the last two analyses, so the operator sees the
tendency as the network does. Outside the span of the modes the first guess
stays the damped persistence rho * x.

The operator is fitted as in "Learn from the Core, Fit to the Data: Deep
Koopman Learning of the Atmosphere" (Jeong, Cho, Yun and Ryu, ICLR 2027):
each feature is divided by its root mean square, a shrinkage times the
identity is added to both second moments, and the whitened cross moment is
truncated to its leading singular triplets. That paper shows that a rank or
shrinkage chosen on the pairs the operator was fitted to overstates what
holds out of sample. Both are therefore chosen on the last tenth of the
training period, which the fit does not read, and the spread of the
correction left to the network is measured on that tenth too. The dictionary
itself is the untrained POD basis that the paper uses as a baseline and
equates with the linear inverse model of Penland and Sardeshmukh (1995). The
paper's own proposal, a dictionary trained on the forecasts of a dynamical
core, is not implemented here. The core in dynamics.py enters the regressions
that follow this propagator with its forecast itself.
"""
from functools import partial
import math

import numpy as np
import torch
from torch import nn

from ..atlas_sphere import _harmonics, _latitude
from .codec import area_weights, transform
from .data import C, READERS, clock, read_ahead

SHRINKAGES = (0., .01, .1, .3, 1.)
EMBARGO = 28  # frames, 14 days: as between the two blocks of the paper
POD_STATES = 3000


class Propagator(nn.Module):
    """Spectral analysis, the fitted operator and synthesis back to the grid.

    The buffers live in spherical harmonic space, so their size does not
    depend on the grid. A new module is the zero operator: forward returns
    zeros, and the first guess is the damped persistence.
    """

    def __init__(self, lat, width, degree, modes):
        super().__init__()
        phi = _latitude(lat, width)
        if type(degree) is not int or not 1 <= degree < width // 2 or degree >= len(phi):
            raise ValueError("Propagator degree must be positive and resolved by the grid")
        if type(modes) is not int or modes < 1:
            raise ValueError("Expected a positive number of propagator modes")
        n = degree + 1
        basis, analysis = _harmonics(phi, degree)
        ell, order = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        # Real parts of all l >= m and imaginary parts of m > 0: n*n numbers per field.
        valid = torch.stack((ell >= order, (ell >= order) & (order > 0)), -1)
        # A real field carries each order m > 0 twice. With this gain the squared
        # norm of the features is the integral of the squared field over the sphere.
        gain = torch.where(order > 0, math.sqrt(2.), 1.)[..., None].expand(-1, -1, 2)[valid]
        self.width, self.degree, self.count = width, degree, modes
        self.register_buffer("basis", basis.float(), persistent=False)
        self.register_buffer("analysis", analysis.float(), persistent=False)
        # Integers, not a mask: a GPU would have to count the true values of a mask at every call.
        self.register_buffer("kept", valid.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer("gain", gain.float(), persistent=False)
        self.register_buffer("modes", torch.zeros(C * n * n, modes))
        self.register_buffer("feature_scale", torch.ones(modes))
        self.register_buffer("operator", torch.zeros(2 * modes, modes))

    def features(self, fields):
        """[B,83,H,W] encoded fields to [B,83*(degree+1)^2] real coefficients."""
        spectrum = torch.fft.rfft(fields.float(), norm="forward")[..., :self.degree + 1]
        parts = torch.view_as_real(spectrum.contiguous())
        coefficients = torch.einsum("bchmr,mlh->bclmr", parts, self.analysis)
        return (coefficients.flatten(2).index_select(2, self.kept) * self.gain).flatten(1)

    def fields(self, features):
        """Inverse of `features` for fields inside the truncation."""
        n = self.degree + 1
        coefficients = features.new_zeros(len(features), C, 2 * n * n).index_copy(
            2, self.kept, features.unflatten(1, (C, -1)) / self.gain)
        parts = torch.einsum("bclmr,mlh->bchmr", coefficients.unflatten(2, (n, n, 2)), self.basis)
        return torch.fft.irfft(torch.view_as_complex(parts.contiguous()), n=self.width, norm="forward")

    def forward(self, now, old, rho):
        """What to add to rho * now: the fitted forecast minus the damped part it replaces."""
        present = self.features(now) @ self.modes
        past = self.features(old) @ self.modes
        inputs = torch.cat((present, past), 1) / self.feature_scale.repeat(2)
        forecast = (inputs @ self.operator) * self.feature_scale
        damping = rho.flatten().repeat_interleave(self.modes.shape[0] // C)
        change = forecast @ self.modes.T - damping * (present @ self.modes.T)
        return self.fields(change).to(now.dtype)


def canonical(inputs, targets, shrinkage):
    """Whitened factors of the operator from scaled features, for any rank.

    Returns (left, singular values, right) such that the rank-k operator is
    (left[:, :k] * values[:k]) @ right[:k] and maps input rows to target rows.
    Without shrinkage and at full rank this is the least-squares regression.
    """
    def roots(moment):
        values, vectors = torch.linalg.eigh(moment)
        if values[0] <= 1e-10 * values[-1]:
            raise ValueError("Singular feature moments: use fewer modes or a positive shrinkage")
        return (vectors * values.rsqrt()) @ vectors.T, (vectors * values.sqrt()) @ vectors.T

    count = len(inputs)
    whiten_in, _ = roots(inputs.T @ inputs / count + shrinkage * torch.eye(inputs.shape[1], dtype=inputs.dtype))
    whiten_out, color_out = roots(targets.T @ targets / count
                                  + shrinkage * torch.eye(targets.shape[1], dtype=targets.dtype))
    u, s, vt = torch.linalg.svd(whiten_in @ (inputs.T @ targets / count) @ whiten_out, full_matrices=False)
    return whiten_in @ u, s, vt @ color_out


def _radius(operator):
    """Spectral radius of the two-step recurrence that the operator defines."""
    k = operator.shape[1]
    companion = torch.zeros(2 * k, 2 * k, dtype=operator.dtype)
    companion[:, :k] = operator
    companion[:k, k:] = torch.eye(k, dtype=operator.dtype)
    return float(torch.linalg.eigvals(companion).abs().max())


@torch.no_grad()
def fit(archive, ids, stats, degree, modes, count, device="cpu"):
    """Fit the propagator on training starts only: (buffers and spread, report).

    ids are the indices of the present frame, in time order. The first nine
    tenths give the modes and the moments. The last tenth, after an embargo,
    selects the shrinkage and the rank and measures the spread of what the
    operator leaves unexplained. The operator is then refitted on both parts
    with the selected settings.

    The fields are analysed on `device`, which needs float64. The small
    matrices of the modes are worked on by the host.
    """
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) < 20 or (np.diff(ids) <= 0).any() or ids[0] < 1:
        raise ValueError("Expected increasing training starts with one earlier frame")
    ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), count), dtype=int)]
    cut = int(.9 * len(ids))
    early, late = ids[:cut], ids[cut:]
    late = late[late - early[-1] >= EMBARGO]
    h, w = len(archive.lat), len(archive.lon)
    tool = Propagator(archive.lat, w, degree, modes).to(device)
    background, scale, rho = (stats[k].float().to(device) for k in ("background", "scale", "rho"))
    area = area_weights(archive.lat, w)[0, 0].to(device)
    area = area / area.sum()
    batch = max(1, min(64, 500_000 // (h * w)))

    def read(frames):
        x = torch.from_numpy(np.array(archive.state[frames], copy=True))
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite training analysis")
        return x, clock(archive.time[frames])

    def encoded(x, terms):
        climate = background
        if background.ndim == 2:
            climate = (terms.to(device) @ background).reshape(-1, C, h, w)
        return (transform(x.to(device)) - climate) / scale

    def spectral(frames, reduce=lambda x: x):
        """Coefficients of the states `frames`, or what `reduce` makes of those of a batch."""
        jobs = (partial(read, frames[i:i + batch]) for i in range(0, len(frames), batch))
        return torch.cat([reduce(tool.features(encoded(*got))) for got in read_ahead(jobs, READERS)])

    sample = early[::-(-len(early) // POD_STATES)]
    if modes > len(sample) or not len(late):
        raise ValueError("Too few training starts for the requested propagator modes")
    states = spectral(sample).double()
    values, vectors = torch.linalg.eigh(states @ states.T)
    values, vectors = values[-modes:].flip(0), vectors[:, -modes:].flip(1)
    if values[-1] <= 1e-10 * values[0]:
        raise ValueError("The training states span fewer directions than the requested modes")
    tool.modes.copy_((states.T @ vectors / values.sqrt()).float())
    del states

    frames = np.unique(np.concatenate((ids - 1, ids, ids + 1)))
    series = spectral(frames, lambda x: x @ tool.modes).double().cpu()

    def rows(starts, shift):
        return series[np.searchsorted(frames, starts + shift)]

    rms = rows(early, 0).square().mean(0).sqrt()
    tool.feature_scale.copy_(rms.float())

    def pairs(starts):
        return torch.cat((rows(starts, 0), rows(starts, -1)), 1) / rms.repeat(2), rows(starts, 1) / rms

    def error(operator, inputs, targets):
        return float((((inputs @ operator) - targets) * rms).square().sum(1).mean())

    def truncated(parts, rank):
        left, values, right = parts
        return (left[:, :rank] * values[:rank]) @ right[:rank]

    inputs, targets = pairs(early)
    held_in, held_out = pairs(late)
    ranks = sorted({int(v) for v in np.geomspace(min(5, modes), modes, 10).round()})
    factors = {}
    for shrinkage in SHRINKAGES:
        try:
            factors[shrinkage] = canonical(inputs, targets, shrinkage)
        except ValueError:
            continue
    trials = sorted((error(truncated(parts, rank), held_in, held_out), shrinkage, rank)
                    for shrinkage, parts in factors.items() for rank in ranks)
    # The members iterate the operator for 30 steps, so it must not amplify.
    for score, shrinkage, rank in trials:
        operator = truncated(factors[shrinkage], rank)
        if _radius(operator) < 1:
            break
    else:
        raise ValueError("No stable propagator: use fewer modes or more training starts")

    # Out of sample: the operator of the first part, read on grid cells of the last part.
    tool.operator.copy_(operator.float())
    squares = torch.zeros(2, C, dtype=torch.float64, device=device)
    for i in range(0, len(late), batch):
        block = late[i:i + batch]
        old, now, target = (encoded(*read(block + shift)) for shift in (-1, 0, 1))
        damped = target - rho * now
        for total, residual in zip(squares, (damped, damped - tool(now, old, rho))):
            total += (residual.double().square() * area).sum((-2, -1)).sum(0)
    damped, spread = (squares / len(late)).sqrt()
    if not spread.isfinite().all() or (spread <= 0).any():
        raise ValueError("Degenerate spread around the propagator")

    final = truncated(canonical(*pairs(ids), shrinkage), rank)
    if _radius(final) < 1:
        operator = final
    tool.operator.copy_(operator.float())
    report = dict(degree=degree, modes=modes, shrinkage=shrinkage, rank=rank, radius=_radius(operator),
                  fitted_starts=len(early), selection_starts=len(late), heldout_feature_error=score,
                  heldout_error_without_operator=float((held_out * rms).square().sum(1).mean()),
                  spread_over_damped_persistence=[round(float(v), 4) for v in spread / damped])
    fitted = dict(modes=tool.modes.cpu(), feature_scale=tool.feature_scale.cpu(),
                  operator=tool.operator.cpu(), spread=spread.float()[:, None, None].cpu())
    return fitted, report
