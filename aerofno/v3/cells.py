"""A closed-form correction of the first guess that belongs to one grid cell at a time.

The passes in local.py share their weights along a latitude row. That fits
open ocean and lowland, but not the places that differ from the rest of their
row: over the Tibetan Plateau the levels below 500 hPa lie under the ground,
and over the Andes one cell holds both sides of a mountain range. Here every
cell has a small regression of its own, as forecast offices fit model output
statistics for each station (Glahn and Lowry, 1972).

Its predictors are its own column and the eight columns around it. The part
for its own column has separate weights at 00 and 12 UTC, which are day and
night at a fixed place, and varies over the year. Columns two and four rows
away lowered the error by 0.1% and the leading modes of the globe not at all:
the shared first guess, which is one of the predictors, already contains what
they say in a linear way.

A ridge pulls the weights of a cell towards zero, that is towards the shared
passes, so a cell departs from its row only as far as the data support it.
"""
import numpy as np
import torch
from torch import nn

from .data import C
from .local import EMBARGO, STEPS, _iterated, iterations, neighbours

RIDGES = (.03, .1, .3, 1., 3.)
SURFACE = 5
LATE = 320  # starts for the choice of the ridges, whose predictors stay in memory


class CellPropagator(nn.Module):
    """The fitted regressions. A new module is the zero operator."""

    def __init__(self, lat, width, components, around, poles, core=False):
        """components of the own column, and `around` of them for each neighbour. core as in local.py."""
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (components, around)):
            raise ValueError("Cell components must be positive integers")
        if around > components or components > C:
            raise ValueError("Neighbours cannot use more components than the own column")
        rows, columns = neighbours(lat, width, poles)
        self.register_buffer("at", (rows * width + columns).flatten(1).T, persistent=False)
        self.register_buffer("axes", torch.eye(C, components))
        self.around = around
        self.season = min(12, components)
        column = (3 if core else 2) * (SURFACE + components)
        self.count = 8 + 2 * column + 3 * self.season + 8 * around
        self.register_buffer("weight", torch.zeros(len(self.at), self.count, C))

    def predictors(self, x, dx, forecast, calendar, outlook=None):
        """[H*W, B, count] predictors from encoded fields and the calendar [B,8] of the present state."""
        now, change, ahead = (v.flatten(2).permute(2, 0, 1) for v in (x, dx, forecast))
        cells = len(now)
        q = ahead @ self.axes
        move = ahead - now
        column = [ahead[..., :SURFACE], move[..., :SURFACE], q, move @ self.axes]
        if outlook is not None:
            # As in local.py, the gradient takes what the core says beyond the forecast for a constant.
            gap = (outlook - forecast).detach().flatten(2).permute(2, 0, 1)
            column += [gap[..., :SURFACE], gap @ self.axes]
        column = torch.cat(column, -1)
        few = q[..., :self.around]
        ring = (few[self.at] - few[:, None]).transpose(1, 2).flatten(2)
        when = calendar.expand(cells, -1, -1)
        yearly = q[..., :self.season]
        return torch.cat((when, column, column * when[..., 5:6], yearly * when[..., 1:2], yearly * when[..., 2:3],
                          change @ self.axes[:, :self.season], ring), -1)

    def forward(self, x, dx, forecast, calendar, outlook=None):
        """The correction [B,83,H,W] of an encoded forecast."""
        out = self.predictors(x, dx, forecast, calendar, outlook) @ self.weight
        return out.permute(1, 2, 0).reshape(x.shape)


@torch.no_grad()
def fit(net, archive, ids, count):
    """Fit the cell regressions around the fitted shared passes: (buffers and spread, report).

    ids are the training starts in time order. The last tenth, after an
    embargo, is kept out of the fit. There the ridge of each variable is
    chosen by the error of one step, then all ridges are raised together if
    that lowers the error of a five day iteration. The spread that one step
    leaves to the network is measured on that tenth, for every cell.
    """
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) < 20 or (np.diff(ids) <= 0).any() or ids[0] < 1:
        raise ValueError("Expected increasing training starts with one earlier frame")
    last = ids[-1]
    ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), count), dtype=int)]
    cut = int(.9 * len(ids))
    early, late = ids[:cut], ids[cut:]
    late = late[late - early[-1] >= EMBARGO]
    long = late[late + STEPS <= last + 1]
    if not len(long):
        raise ValueError("Too few training starts to select the ridge")
    long = long[np.linspace(0, len(long) - 1, min(len(long), iterations(net)), dtype=int)]
    late = late[np.linspace(0, len(late) - 1, min(len(late), LATE), dtype=int)]
    tool, (h, w) = net.cells, net.shape
    area = (net.area[0, 0] / net.area.sum()).flatten()
    batch = max(1, min(16, 1_000_000 // (h * w)))
    tool.axes.copy_(net.local.axes[:, :tool.axes.shape[1]])
    tool.weight.zero_()
    without = _iterated(net, archive, long, STEPS)

    def rows(block):
        """Predictors [cells, B, count] and what the shared first guess misses [cells, B, 83]."""
        frames, phases, _ = archive.batch(block, 1)
        old, now, after = frames.unbind(1)
        forecast, inputs = net.shared_guess(old, now, phases, net.stored_outlook(archive, block))
        goal = net.encode(after, phases[:, 2]) - forecast
        return tool.predictors(*inputs), goal.flatten(2).permute(2, 0, 1)

    n = tool.count
    a, b = torch.zeros(h * w, n, n), torch.zeros(h * w, n, C)
    for i in range(0, len(early), batch):
        left, goal = rows(early[i:i + batch])
        a.baddbmm_(left.mT, left)
        b.baddbmm_(left.mT, goal)
    held = [rows(late[i:i + batch]) for i in range(0, len(late), batch)]

    def solve(ridge):
        eye = ridge * torch.eye(n, dtype=torch.float64)
        return torch.stack([torch.cholesky_solve(v.double() / len(early), torch.linalg.cholesky(m.double() / len(early) + eye))
                            for m, v in zip(a, b)]).float()

    def errors(weight):
        """Mean square error of one step over the late starts, per cell and variable."""
        return sum((goal - left @ weight).square().sum(1) for left, goal in held) / len(late)

    solved = {ridge: solve(ridge) for ridge in RIDGES}
    left_over = {ridge: errors(weight) for ridge, weight in solved.items()}
    chosen = torch.stack([area @ v for v in left_over.values()]).argmin(0)
    before = errors(tool.weight)
    trials = {}
    for up in range(len(RIDGES)):
        pick = (chosen + up).clamp_max(len(RIDGES) - 1)
        for c in range(C):
            tool.weight[..., c] = solved[RIDGES[pick[c]]][..., c]
        trials[up] = _iterated(net, archive, long, STEPS)
        if up and trials[up] >= trials[up - 1]:
            break
    up = min(trials, key=trials.get)
    if not trials[up] < without:
        raise ValueError("The cell corrections do not improve an iterated forecast")
    pick = (chosen + up).clamp_max(len(RIDGES) - 1)
    for c in range(C):
        tool.weight[..., c] = solved[RIDGES[pick[c]]][..., c]
    after = errors(tool.weight)
    spread = after.sqrt().T.reshape(C, h, w)
    if not spread.isfinite().all() or (spread <= 0).any():
        raise ValueError("Degenerate spread around the cell corrections")
    report = dict(components=tool.axes.shape[1], predictors=n, ridges=[RIDGES[i] for i in pick.tolist()],
                  fitted_starts=len(early), selection_starts=len(late), five_day_error=[without, trials[up]],
                  error_over_shared_guess=[round(float(v), 4) for v in ((area @ after) / (area @ before)).sqrt()])
    return dict(spread=spread, axes=tool.axes.clone(), weight=tool.weight.clone()), report
