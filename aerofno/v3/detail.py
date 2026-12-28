"""The fine part of the variational split, estimated from the cell means by a small neural operator.

The core of aerofno.v3.scales starts from the cell means and a fine part whose
cell means are zero. At the issue time an analysis on finer cells gives the
fine part. From the second step on the forecast holds cell means only, and the
smoothest field with these means is all that the core gets. Yet much of the
fine part follows from what surrounds a cell: wind and height are close to
balance, fronts line up over several cells, and terrain leaves its mark at the
same place every day.

A ridge regression per latitude row on the 5 x 5 cells around every cell comes
first, in closed form. A network with two hidden layers then learns what the
regression leaves. Both see the same predictors at every longitude. The
network also has offsets of its own for every row and every cell, and is told
the season. Pradhan and Duraisamy (2021) estimate the fine scales of a
variational split from the coarse ones with a network in the same way, for
turbulent flows.

The estimate consists of three numbers per cell. The values on the finer cells
follow from them in such a way that no cell mean changes, which is the
condition that the split puts on the fine part.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import area_weights
from .data import C, LEVELS, clock
from .local import EMBARGO, _solve, geocyclic

FIELDS = 5 * len(LEVELS)  # Temperature, humidity, two winds and geopotential: what the core starts from.
COLUMN = 48  # leading vertical principal components of the cell itself
NEAR = 24  # and of each cell around it
REACH = 2  # cells in every direction
RIDGE = 1e-4
FRAMES = 1500  # analyses for the regression
CHECKS = 100  # held-out analyses for the report


def halves(lat):
    """Latitudes of the finer rows when every row of the grid is cut in two."""
    lat = np.asarray(lat, dtype=np.float64)
    step = 180 / len(lat)
    if not np.allclose(lat, (np.arange(len(lat)) + .5) * step - 90, atol=1e-4):
        raise ValueError("The estimate of the fine part needs equal rows whose edges include the poles")
    return (lat[:, None] + step / 4 * np.array([-1, 1])).ravel()


class Detail(nn.Module):
    """The regression and the network. A new module estimates that there is no fine part."""

    def __init__(self, lat, width, hidden):
        super().__init__()
        rows = len(lat)
        count = 1 + COLUMN + NEAR * ((2 * REACH + 1)**2 - 1)
        area = area_weights(halves(lat), 2 * width)
        self.register_buffer("finer_area", area, persistent=False)
        # Area of the southern half of the cells in every row. With the northern half it makes two.
        south, north = area[..., 0::2, :1], area[..., 1::2, :1]
        self.register_buffer("south", 2 * south / (south + north), persistent=False)
        self.register_buffer("axes", torch.eye(C, COLUMN))
        self.register_buffer("weight", torch.zeros(rows, count, 3 * FIELDS))
        self.register_buffer("size", torch.ones(3 * FIELDS))
        self.register_buffer("scale", torch.ones(count))
        self.first = nn.Linear(count, hidden)
        self.second = nn.Linear(hidden, hidden)
        self.season = nn.Linear(8, hidden, bias=False)
        self.out = nn.Linear(hidden, 3 * FIELDS)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.rows = nn.Parameter(torch.zeros(4, rows, 1, hidden))
        self.places = nn.Parameter(torch.zeros(rows, width, hidden))
        # Numbers per cell that `estimate` hands on beside the estimate itself.
        self.known = count + hidden

    def split(self, fine):
        """The three numbers per cell [B,3*F,H,W] of a fine part [B,F,2H,2W].

        Of the finer columns every second one lies in the middle of a cell and
        the next one across its eastern edge. The numbers are the mean of the
        column at the edge, the difference between the northern and the
        southern half there, and the same difference in the middle.
        """
        south, north = fine[..., 0::2, :], fine[..., 1::2, :]
        mean = (self.south * south + (2 - self.south) * north) / 2
        return torch.cat((mean[..., 1::2], (north - south)[..., 1::2], (north - south)[..., 0::2]), 1)

    def merge(self, numbers):
        """The fine part [B,F,2H,2W] with the given numbers. Its mean over every cell is zero."""
        edge, tilt, inner = numbers.chunk(3, 1)
        # A cell holds its middle column and half of the column at either edge.
        middle = -(edge + edge.roll(1, -1)) / 2
        mean = torch.stack((middle, edge), -1).flatten(-2)
        tilt = torch.stack((inner, tilt), -1).flatten(-2) / 2
        return torch.stack((mean - (2 - self.south) * tilt, mean + self.south * tilt), -2).flatten(-3, -2)

    def predictors(self, x):
        """[B,H,W,count] from an encoded state [B,83,H,W]."""
        b, _, h, w = x.shape
        q = torch.einsum("bchw,ck->bkhw", x.clamp(-6, 6), self.axes)
        side = 2 * REACH + 1
        around = F.unfold(geocyclic(q[:, :NEAR], REACH, False), side).view(b, NEAR, side**2, h, w)
        middle = side**2 // 2
        around = torch.cat((around[:, :, :middle], around[:, :, middle + 1:]), 2).flatten(1, 2)
        return torch.cat((q.new_ones(b, 1, h, w), q, around), 1).permute(0, 2, 3, 1)

    def hidden(self, rows, season):
        """The last hidden layer of the network [B,H,W,hidden]."""
        gain, offset, gain2, offset2 = self.rows
        h = self.first(rows / self.scale) * (1 + gain) + offset + self.places + self.season(season)[:, None, None]
        h = F.gelu(h)
        return h + F.gelu(self.second(h) * (1 + gain2) + offset2)

    def learned(self, rows, season):
        """What the network adds to the regression [B,H,W,3*F], in units of the size of the numbers."""
        return self.out(self.hidden(rows, season))

    def estimate(self, x, season):
        """The numbers [B,H,W,3*F] in units of their size, and what is known about every cell [B,H,W,known].

        The second result holds the predictors and the last hidden layer. It
        is what aerofno.v3.flow reads to draw the part that the estimate leaves.
        """
        rows = self.predictors(x)
        h = self.hidden(rows, season)
        return rows @ self.weight + self.out(h), torch.cat((rows / self.scale, h), -1)

    def forward(self, x, season):
        """The fine part [B,F,2H,2W] in physical units for encoded states and the calendar [B,8] of their time."""
        return self.field(self.estimate(x, season)[0])

    def field(self, numbers):
        """The fine part [B,F,2H,2W] for numbers [B,H,W,3*F] in units of their size."""
        return self.merge((numbers * self.size).permute(0, 3, 1, 2))

    def start(self, core, now, numbers):
        """The state on finer cells from which `core` should start, for numbers [B,H,W,3*F] in units of their size.

        Only the channels 5 to 69 are filled, which the core reads.
        """
        with torch.autocast(now.device.type, enabled=False):
            return F.pad(core.smooth(now.float()) + self.field(numbers.float()), (0, 0, 0, 0, 5, 0))


def some(pool, count):
    """At most `count` entries of `pool`, evenly spaced."""
    return pool[np.linspace(0, len(pool) - 1, min(len(pool), count), dtype=int)]


def analyses(net, archive, finer, ids):
    """The starts to fit on, those held out, and a reader of one analysis with its fine part.

    The last tenth of the starts is held out. The reader returns the encoded
    state, the calendar of its time and the true fine part [1,F,2H,2W].
    """
    axes = (finer.lat, halves(archive.lat)), (finer.lon, np.arange(2 * len(archive.lon)) * 180 / len(archive.lon))
    if any(len(a) != len(b) or not np.allclose(a, b, rtol=0, atol=1e-4) for a, b in axes):
        raise ValueError("The finer analyses must have cells of half the size, the first ones centred on the same meridian")
    cut = int(.9 * len(ids))
    early, late = ids[:cut], ids[cut:]
    late = late[late - early[-1] >= EMBARGO]
    if not len(late):
        raise ValueError("Too few analyses to fit the fine part")
    device = net.area.device

    def case(i):
        now = torch.from_numpy(np.array(archive.state[[i]])).to(device)
        season = clock(archive.time[[i]]).to(device)
        whole = torch.from_numpy(np.array(finer.state[finer.index(archive.time[[i]])])).to(device)
        return net.encode(now, season), season, whole[:, 5:5 + FIELDS] - net.core.smooth(now)

    return early, late, case


def fit(net, archive, finer, ids, updates, seed):
    """Fit the module of `net` on analyses and the same states on finer cells. Returns a report.

    The last tenth of the starts is held out for the report, which gives the
    share of the variance of the fine part that the estimate explains, as a
    mean over the levels of each variable.
    """
    detail = net.detail
    early, late, case = analyses(net, archive, finer, ids)
    size = lambda x: (x.square() * detail.finer_area).sum((0, 2, 3))

    with torch.no_grad():
        moment = numbers = power = 0.
        first = some(early, 100)
        for i in first:
            x, _, fine = case(i)
            columns = x.clamp(-6, 6).permute(0, 2, 3, 1).flatten(0, 2)
            moment = moment + columns.T @ columns
            numbers = numbers + (detail.split(fine).square() * net.area).sum((0, 2, 3))
            power = power + size(fine) / len(first)
        detail.axes.copy_(torch.linalg.eigh(moment.double())[1].flip(1)[:, :COLUMN])
        detail.size.copy_((numbers / len(first) / net.area.sum()).sqrt().clamp_min(1e-12))
        moment = cross = 0.
        frames = some(early, FRAMES)
        for i in frames:
            x, _, fine = case(i)
            rows = detail.predictors(x)[0]
            moment = moment + rows.mT @ rows
            cross = cross + rows.mT @ (detail.split(fine)[0].permute(1, 2, 0) / detail.size)
        count = len(frames) * net.shape[1]
        detail.weight.copy_(_solve(moment, cross, count, RIDGE))
        detail.scale.copy_((moment.diagonal(dim1=1, dim2=2).mean(0) / count).sqrt().clamp_min(1e-6))

    rng = np.random.default_rng(seed)
    params = list(detail.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=.01)
    pace = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=updates, pct_start=.05)
    detail.requires_grad_(True)
    for _ in range(updates):
        with torch.no_grad():
            x, season, fine = case(rng.choice(early))
            rows = detail.predictors(x)
            left = fine - detail.field(rows @ detail.weight)
        # The share of the variance that stays unexplained.
        loss = (size(detail.field(detail.learned(rows, season)) - left) / power).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        pace.step()
    detail.requires_grad_(False)

    with torch.no_grad():
        whole = closed = both = 0.
        for i in some(late, CHECKS):
            x, season, fine = case(i)
            rows = detail.predictors(x)
            left = fine - detail.field(rows @ detail.weight)
            whole, closed = whole + size(fine), closed + size(left)
            both = both + size(left - detail.field(detail.learned(rows, season)))
    if not both.isfinite().all():
        raise FloatingPointError("Nonfinite estimate of the fine part")
    names = "temperature", "humidity", "eastward_wind", "northward_wind", "geopotential"
    share = lambda left: dict(zip(names, (1 - left / whole).view(5, -1).mean(1).double().cpu().numpy().round(4).tolist()))
    return dict(updates=updates, fitted_starts=len(early), selection_starts=len(late),
                explained_by_regression=share(closed), explained=share(both))
