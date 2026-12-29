"""A closed-form local correction of the first guess.

The propagator of the first guess sees the leading modes of the globe. What it
misses at 12 h sits mostly at the scale of one or two grid cells. This module
regresses the error of the first guess, at every cell, on what is known around
that cell: its own column at both analyses, the first guess, the profiles that
the wind carries there, and the leading vertical principal components of the
eight neighbouring columns relative to its own.

There is one set of weights per latitude row, because the Coriolis parameter
and the width of a cell depend on latitude. All longitudes of a row share it.
The eastern and western neighbours lie about as far away as the northern and
southern ones: near the poles that is several cells. With the adjacent cells
instead, 30 km apart on the last row, the iterated forecast grows without
bound from those rows within three days.

A second pass repeats the correction with what the first one forecasts. The
profiles are carried again, now by the mean of the present and the forecast
wind, as the iterated trajectories of semi-Lagrangian models do, and the
forecast change of the neighbours replaces their past change. Further passes
work alike. Each has its own weights, fitted after those of the pass before.

The weights solve a ridge regression, so they need one pass over the training
data and no gradient step. Arcomano et al. (2022) train the local models of a
global atmospheric model in the same closed form. The advected profiles are a
nonlinear function of the state, so the forecast is linear in its weights but
not in the state.
"""
from functools import partial

import numpy as np
import torch
from torch import nn

from .data import C, DT, READERS, clock, read_ahead

RIDGES = (1e-4, 1e-3, 1e-2, 1e-1, 1.)
EMBARGO = 28  # frames, 14 days, as for the propagator
STEPS = 10  # The ridge is chosen for forecasts that are iterated over five days.


def geocyclic(x, pad, poles):
    """Pad [B,C,H,W] over the poles and across the date line by `pad` cells.

    Going over a pole continues on the opposite meridian. With poles=True the
    first and last row are the poles themselves and are not repeated.
    """
    shift = x.shape[-1] // 2
    j = 1 if poles else 0
    bottom = x[:, :, j:j + pad].flip(2).roll(shift, -1)
    top = x[:, :, x.size(2) - pad - j:x.size(2) - j].flip(2).roll(shift, -1)
    x = torch.cat((bottom, x, top), 2)
    return torch.cat((x[..., -pad:], x, x[..., :pad]), 3)


def neighbours(lat, width, poles):
    """Rows and columns [8,H,W] of the neighbours of every cell, from south-west to north-east."""
    h = len(lat)
    fold = 0 if poles else 1
    reach = np.rint(1 / np.cos(np.deg2rad(lat)).clip(1e-6)).clip(1, width // 4).astype(np.int64)
    rows, columns = [], []
    for north in (-1, 0, 1):
        for east in (-1, 0, 1):
            if north == east == 0:
                continue
            row = np.arange(h)[:, None] + north + np.zeros(width, dtype=np.int64)
            over = (row < 0) | (row >= h)
            # Over the pole lies the opposite meridian.
            row = np.where(row < 0, -row - fold, np.where(row >= h, 2 * (h - 1) - row + fold, row))
            rows.append(row)
            columns.append((np.arange(width) + east * reach[:, None] + over * (width // 2)) % width)
    return torch.from_numpy(np.stack(rows)), torch.from_numpy(np.stack(columns))


def tokens(field):
    """Fields [B,C,H,W] as one matrix [B*W, C] of cells for each latitude row."""
    return field.permute(2, 0, 3, 1).flatten(1, 2)


class LocalPropagator(nn.Module):
    """The fitted regressions, one per pass. A new module is the zero operator."""

    def __init__(self, lat, width, components, passes, poles, core=False):
        """core=True adds the forecast of the dynamical core to the predictors."""
        super().__init__()
        if type(components) is not int or not 1 <= components <= C:
            raise ValueError("local_components must be an integer in 1..83")
        if type(passes) is not int or passes < 1:
            raise ValueError("local_passes must be a positive integer")
        rows, columns = neighbours(lat, width, poles)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("columns", columns, persistent=False)
        self.register_buffer("axes", torch.eye(C, components))
        # Intercept, column now, its 12 h change, the forecast so far, carried profiles, two rings.
        # Later passes also keep the profiles that the first pass saw. Last come the core and its ring.
        extra = C + len(rows) * components if core else 0
        self.counts = [1 + 3 * C + (C - 5) * (1 + (p > 0)) + 2 * len(rows) * components + extra
                       for p in range(passes)]
        for p, count in enumerate(self.counts):
            self.register_buffer(f"weight{p}", torch.zeros(len(lat), count, C))
        # The passes in use. Only the fit lowers it, while the later ones have no weights yet.
        self.active = passes

    def ring(self, column):
        """[H, B*W, 8k] leading components of the neighbours relative to those of the cell itself."""
        q = column @ self.axes
        h, cells, k = q.shape
        width = self.rows.shape[-1]
        # Tokens are ordered by row, then case, then longitude.
        case = torch.arange(0, cells, width, device=q.device).view(-1, 1, 1)
        at = (self.rows * cells + self.columns).permute(1, 2, 0)[:, None] + case
        near = q.flatten(0, 1).index_select(0, at.flatten()).view(h, cells, -1, k)
        return (near - q[:, :, None]).flatten(2)

    def predictors(self, p, x, dx, forecast, carried, first, gap=None):
        """[H, B*W, counts[p]] predictors of pass p from the tokens of encoded fields."""
        blocks = [x.new_ones(*x.shape[:2], 1), x, dx, forecast, carried, self.ring(x)]
        blocks += [first, self.ring(forecast - x)] if p else [self.ring(dx)]
        if gap is not None:
            blocks += [gap, self.ring(gap)]
        return torch.cat(blocks, -1)

    def passes(self, x, dx, guess, carried, follow, outlook=None):
        """Yield (pass, predictors, forecast before that pass) and advance by the fitted weights.

        The core enters as the gap between its forecast `outlook` and the
        forecast so far. The gap is a constant for the gradient. That is the
        same as giving the core the gradient of the fitted forecast, instead
        of none at all.
        """
        b, _, h, w = x.shape
        now, change, first = tokens(x), tokens(dx), tokens(carried)
        forecast, latest = guess, carried
        for p in range(self.active):
            if p:
                latest = follow(forecast)
            gap = None if outlook is None else tokens((outlook - forecast).detach())
            rows = self.predictors(p, now, change, tokens(forecast), tokens(latest) if p else first, first, gap)
            yield p, rows, forecast, latest
            forecast = forecast + (rows @ getattr(self, f"weight{p}")).view(h, b, w, C).permute(1, 3, 0, 2)
        yield self.active, None, forecast, latest

    def forward(self, x, dx, guess, carried, follow, outlook=None):
        """The corrected forecast [B,83,H,W] and the profiles carried by its last wind [B,78,H,W].

        follow(forecast) returns the profiles carried by the mean of the
        present wind and that of an encoded forecast. outlook is the encoded
        forecast of the dynamical core, for a module that was made with it.
        """
        for _, _, forecast, latest in self.passes(x, dx, guess, carried, follow, outlook):
            pass
        return forecast, latest


def _solve(moment, cross, count, ridge):
    """One ridge regression for every matrix of the stack `moment`, in double precision a few at a time."""
    eye = ridge * torch.eye(moment.shape[-1], dtype=torch.float64, device=moment.device)
    few = max(1, 2**24 // moment.shape[-1]**2)
    return torch.cat([torch.cholesky_solve(b.double() / count, torch.linalg.cholesky(a.double() / count + eye)).float()
                      for a, b in zip(moment.split(few), cross.split(few))])


def iterations(net):
    """Number of iterated forecasts that choose a ridge. A core makes each of them several times slower."""
    return 32 if net.core is None else 8


def transitions(net, archive, ids, batch):
    """Yield (states [B,3,83,H,W], calendar, stored core forecast) of the starts `ids`, on the device of the network."""
    device = net.area.device

    def read(block):
        frames, phases, _ = archive.batch(block, 1)
        return frames, phases, None if net.core is None else archive.stored_outlook(block)
    for got in read_ahead((partial(read, ids[i:i + batch]) for i in range(0, len(ids), batch)), READERS):
        yield [None if x is None else x.to(device) for x in got]


@torch.no_grad()
def _iterated(net, archive, starts, steps):
    """Mean error of the first guess over its first `steps` repetitions, in anomaly units."""
    device = net.area.device
    old, now = torch.from_numpy(archive.state[np.stack((starts - 1, starts), 1)]).to(device).unbind(1)
    times = archive.time[starts][:, None] + np.arange(-1, steps + 1) * DT
    phases = clock(times.ravel()).reshape(len(starts), steps + 2, 8).to(device)
    total, ahead = 0., net.stored_outlook(archive, starts)
    for k in range(1, steps + 1):
        first = net.first_guess(old, now, phases[:, k - 1:k + 2], ahead if k == 1 else None)
        truth = net.encode(torch.from_numpy(archive.state[starts + k]).to(device), phases[:, k + 1])
        error = ((first - truth).square() * net.area).sum((-2, -1)).mean(0).sqrt().mean()
        if not torch.isfinite(error):
            return float("inf")
        total += float(error) / steps
        old, now = now, net.decode(first, phases[:, k + 1])
    return total


@torch.no_grad()
def fit(net, archive, ids, count):
    """Fit the regression on training starts only: (buffers and spread, report).

    ids are the indices of the present frame, in time order. The last tenth,
    after an embargo, is kept out of the fit. There the ridge of each pass is
    chosen, as the one with the smallest mean error over a five day iteration,
    and the spread that one step leaves to the network is measured.
    """
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) < 20 or (np.diff(ids) <= 0).any() or ids[0] < 1:
        raise ValueError("Expected increasing training starts with one earlier frame")
    last = ids[-1]
    ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), count), dtype=int)]
    cut = int(.9 * len(ids))
    early, late = ids[:cut], ids[cut:]
    late = late[late - early[-1] >= EMBARGO]
    # Every frame of an iteration must belong to the training period.
    long = late[late + STEPS <= last + 1]
    if not len(long):
        raise ValueError("Too few training starts to select the ridge")
    long = long[np.linspace(0, len(long) - 1, min(len(long), iterations(net)), dtype=int)]
    tool, (h, w), device = net.local, net.shape, net.area.device
    area = net.area[0, 0] / net.area.sum()
    # The predictors of one batch take a gigabyte at the most.
    batch = max(1, min(16, 2**28 // (h * w * max(tool.counts))))

    # Principal directions of the encoded column, area-weighted over the globe.
    moment = torch.zeros(C, C, dtype=torch.float64, device=device)
    sample = early[np.linspace(0, len(early) - 1, min(len(early), 256), dtype=int)]
    for i in range(0, len(sample), batch):
        frames, phases, _ = archive.batch(sample[i:i + batch], 0)
        x = net.encode(frames[:, 1].to(device), phases[:, 1].to(device))
        moment += torch.einsum("bchw,bdhw,hw->cd", x, x, area).double()
    tool.axes.copy_(torch.linalg.eigh(moment)[1][:, -tool.axes.shape[1]:].flip(1).float())

    def rows(starts, wanted):
        """Yield the predictors [H, cells, count] of one pass and what the forecast before it misses."""
        for frames, phases, outlook in transitions(net, archive, starts, batch):
            old, now, after = frames.unbind(1)
            for p, left, forecast, _ in net.passes(old, now, phases, outlook):
                if p == wanted:
                    break
            yield left, tokens(net.encode(after, phases[:, 2]) - forecast)

    def spread():
        """Root mean square error of the present first guess over the late starts, per variable."""
        total = torch.zeros(C, dtype=torch.float64, device=device)
        for _, goal in rows(late, tool.active):
            total += (goal.double().square().sum(1) * area[:, :1].double()).sum(0)
        return (total / len(late)).sqrt()

    everything = tool.active
    ridges, errors = [], []
    try:
        tool.active = 0
        broad = spread()
        for p, n in enumerate(tool.counts):
            tool.active = p + 1
            a, b = torch.zeros(h, n, n, device=device), torch.zeros(h, n, C, device=device)
            for left, goal in rows(early, p):
                for j in range(h):
                    a[j].addmm_(left[j].T, left[j])
                    b[j].addmm_(left[j].T, goal[j])
            weight = getattr(tool, f"weight{p}")
            trials, solved = {}, {}
            for ridge in RIDGES:
                solved[ridge] = _solve(a, b, len(early) * w, ridge)
                weight.copy_(solved[ridge])
                trials[ridge] = _iterated(net, archive, long, STEPS)
            best = min(trials, key=trials.get)
            if not np.isfinite(trials[best]):
                raise ValueError("No ridge keeps the iterated local first guess bounded")
            weight.copy_(solved[best])
            ridges.append(best)
            errors.append(trials[best])
        left_over = spread()
    finally:
        tool.active = everything
    if not left_over.isfinite().all() or (left_over <= 0).any():
        raise ValueError("Degenerate spread around the local first guess")
    fitted = dict(spread=left_over.float()[:, None, None],
                  **{k: getattr(tool, k).clone() for k in ("axes", *(f"weight{p}" for p in range(everything)))})
    report = dict(components=tool.axes.shape[1], predictors=tool.counts, ridges=ridges, fitted_starts=len(early),
                  selection_starts=len(late), five_day_error=errors,
                  error_over_broad_guess=[round(float(v), 4) for v in left_over / broad])
    return fitted, report
