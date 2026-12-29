"""The fine part that the estimate leaves, drawn by flow matching.

aerofno.v3.detail estimates the fine part of the variational split from the
cell means. That is one fine part, the expected one. Half to four fifths of
the variance stay, because cell means do not fix what lies inside the cells.
What they do fix is a law: how large the rest is on this day at this place,
and which shapes it prefers. This module draws from that law, so that every
member of an ensemble can start the core from a fine part of its own.

The law is described relative to a reference measure, one Gaussian law for
all days: in every latitude row the rest of a cell has the covariance that it
has there on average, and the cells are independent of each other, which
2.8 degree analyses in 5.6 degree cells confirm to a correlation of 0.01.
Given the cell means, the law of the rest has a density with respect to this
reference, its Radon-Nikodym derivative. A flow carries draws of the
reference to draws of that law: du/dtau = v(u, tau | cell means), from
tau = 0 to 1. Flow matching (Lipman et al., 2023) learns the velocity by
regression on paths between a draw of the reference and an observed rest,
with no simulation while training. The paths are arcs,
u(tau) = cos(pi tau / 2) chance + sin(pi tau / 2) rest. Along them the
variance stays that of the reference wherever the law is the reference, so
that the velocity is zero there: what the velocity holds is the departure of
the law from the reference and nothing else.

The reference follows Functional Flow Matching (Kerrigan et al., 2024). For
fields rather than vectors the velocity exists only if the paths to different
data are absolutely continuous with respect to each other, and for Gaussian
paths that holds when the data lie in the Cameron-Martin space of the
reference: the reference must be as rough as the data and no rougher. White
noise in the numbers of a cell is rougher. A reference with the covariance of
the rest itself is exactly as rough. The velocity acts on every cell by
itself, as that of CD-FFM (2026) does on every point, and reads what the
estimate knows about the cell and the 5 x 5 cells around it.

A new module has zero velocity and so draws the reference itself.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .detail import FIELDS, analyses, some

NUMBERS = 3 * FIELDS  # per cell, as in aerofno.v3.detail
FRAMES = 400  # analyses for the covariance of the reference
STEPS = 6  # midpoint steps of a draw, two evaluations of the velocity each
WAVES = 6  # frequencies that tell the velocity where on the path it is
CHECKS = 60  # held-out analyses for the report
DRAWS = 8  # draws per analysis for the report


class Flow(nn.Module):
    """The reference measure and the velocity. `known` is the count of numbers that the estimate hands on per cell."""

    def __init__(self, rows, known, width):
        super().__init__()
        # Directions of the rest in every row, as columns, and its spread along each: the reference.
        self.register_buffer("axes", torch.eye(NUMBERS).repeat(rows, 1, 1))
        self.register_buffer("spread", torch.ones(rows, NUMBERS))
        self.register_buffer("waves", 2 * math.pi * torch.arange(1, WAVES + 1) / 4, persistent=False)
        self.told = nn.Linear(known, width)
        self.rows = nn.Parameter(torch.zeros(rows, 1, width))
        self.wide = nn.Linear(width, NUMBERS)
        self.enter = nn.Linear(NUMBERS, width)
        self.again = nn.Linear(width, width, bias=False)
        self.clock = nn.Linear(2 * WAVES, width, bias=False)
        self.second = nn.Linear(width, width)
        self.out = nn.Linear(width, NUMBERS)
        for last in (self.wide, self.out):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def white(self, rest):
        """Coordinates [B,H,W,N] in which the reference is standard normal, of a rest in units of the size of the numbers."""
        return torch.einsum("bhwa,hak->bhwk", rest, self.axes) / self.spread[:, None]

    def colored(self, u):
        """The rest [B,H,W,N] in units of the size of the numbers, from its white coordinates."""
        return torch.einsum("bhwk,hak->bhwa", u * self.spread[:, None], self.axes)

    def context(self, known):
        """What the velocity takes from the cell means, the same at every tau.

        These are the squares of the widths of the law along every direction
        [B,H,W,N], as multiples of the reference, and offsets [B,H,W,width]
        for the free part of the velocity.
        """
        seen = F.gelu(self.told(known) + self.rows)
        return self.wide(seen).clamp(-3, 3).mul(2).exp(), self.again(seen)

    def velocity(self, u, tau, context):
        """du/dtau [B,H,W,N] at white coordinates u, for tau broadcastable to [B,H,W,1].

        It has two parts. If the law were Gaussian along the directions of
        the reference and only wider or narrower by s, the arcs would have
        the velocity pi / 2 sin cos (s^2 - 1) / (cos^2 + s^2 sin^2) u, with
        sin and cos of pi tau / 2. The first part is this, with widths that
        the cell means give. The second part is free and learns what is not
        Gaussian.
        """
        square, offset = context
        sin, cos = (tau * math.pi / 2).sin(), (tau * math.pi / 2).cos()
        gaussian = math.pi / 2 * sin * cos * (square - 1) / (cos.square() + square * sin.square()) * u
        angle = tau * self.waves
        h = F.gelu(self.enter(u) + offset + self.clock(torch.cat((angle.sin(), angle.cos()), -1)))
        h = h + F.gelu(self.second(h))
        return gaussian + self.out(h)

    def carry(self, chance, known, steps=STEPS):
        """White coordinates of a draw of the law, from standard normal chance [B,H,W,N]."""
        context = self.context(known)
        u = chance
        for k in range(steps):
            tau = u.new_full((1, 1, 1, 1), k / steps)
            half = u + self.velocity(u, tau, context) / (2 * steps)
            u = u + self.velocity(half, tau + .5 / steps, context) / steps
        return u

    def forward(self, chance, known, steps=STEPS):
        """A draw of the rest [B,H,W,N] in units of the size of the numbers."""
        with torch.autocast(chance.device.type, enabled=False):
            return self.colored(self.carry(chance.float(), known.float(), steps))


def _fair_crps(draws, truth, weight):
    """Fair CRPS of draws [M,H,W,N] against truth [H,W,N], as a sum with the given weights."""
    m = len(draws)
    gap = (draws[:, None] - draws[None]).abs().sum((0, 1)) / (m * (m - 1))
    return float((((draws - truth).abs().mean(0) - .5 * gap) * weight).sum())


def fit(net, archive, finer, ids, updates, seed):
    """Fit the reference and the velocity of `net` on analyses and the same states on finer cells. Returns a report.

    The estimate of the fine part must have been fitted before, on the same
    starts. The last tenth of them is held out for the report. It compares
    draws of the law with draws of the reference, which is what the module
    draws before any update: by the fair CRPS, and by how well the variance
    of the draws follows the size of the true rest over fifths of the cells,
    ordered by that variance. Both are in units of the size of the numbers
    and relative to the reference, whose variance is one in every cell.

    The loss is the squared error of the velocity in those units too, the
    norm of the space in which the rest lives, and not in the white
    coordinates, where a direction with little variance would count as much
    as one with much.
    """
    flow, detail, device = net.flow, net.detail, net.area.device
    early, late, case = analyses(net, archive, finer, ids)
    area = (net.area[0, 0] / net.area.sum())[..., None]

    def rest(i):
        """The part that the estimate leaves [1,H,W,N], in units of the size of the numbers, and what it knows."""
        x, season, fine = case(i)
        numbers, known = detail.estimate(x, season)
        return detail.split(fine).permute(0, 2, 3, 1) / detail.size - numbers, known

    with torch.no_grad():
        moment = 0.
        frames = some(early, FRAMES)
        for i in frames:
            left = rest(i)[0][0].double()
            moment = moment + left.mT @ left
        value, axes = torch.linalg.eigh(moment / (len(frames) * net.shape[1]))
        flow.axes.copy_(axes.flip(-1))
        # A direction without variance would divide by zero in the white coordinates.
        flow.spread.copy_(value.flip(-1).clamp_min(1e-8 * value.max()).sqrt())
        # Share of every direction in the variance of its row, times the share of the cell in the area of the globe.
        variance = flow.spread.square()
        weight = area * (variance / variance.sum(-1, keepdim=True))[:, None]
        linear = area * (flow.spread / flow.spread.sum(-1, keepdim=True))[:, None]

    chance = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(flow.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=.01)
    pace = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=updates, pct_start=.05)
    flow.requires_grad_(True)
    for _ in range(updates):
        with torch.no_grad():
            left, known = rest(rng.choice(early))
            end = flow.white(left)
            begin = torch.randn(end.shape, generator=chance, device=device)
            # Every cell is a sample of its own, so every cell gets its own place on the path.
            tau = torch.rand((*end.shape[:3], 1), generator=chance, device=device)
            sin, cos = (tau * math.pi / 2).sin(), (tau * math.pi / 2).cos()
            path, speed = cos * begin + sin * end, math.pi / 2 * (cos * end - sin * begin)
        loss = ((flow.velocity(path, tau, flow.context(known)) - speed).square() * weight).sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        pace.step()
    flow.requires_grad_(False)

    with torch.no_grad():
        score = np.zeros(2)
        sizes = []
        for i in some(late, CHECKS):
            left, known = rest(i)
            truth = flow.white(left)
            begin = torch.randn((DRAWS, *truth.shape[1:]), generator=chance, device=device)
            drawn = flow.carry(begin, known.expand(DRAWS, -1, -1, -1))
            score += [_fair_crps(drawn, truth[0], linear), _fair_crps(begin, truth[0], linear)]
            shares = weight / area
            sizes.append(torch.stack(((drawn.var(0) * shares).sum(-1), (truth[0].square() * shares).sum(-1))).flatten(1).cpu())
        if not np.isfinite(score).all():
            raise FloatingPointError("Nonfinite draws of the fine part")
        spread, true = torch.cat(sizes, 1)
        order = spread.argsort()
        fifths = [order[k * len(order) // 5:(k + 1) * len(order) // 5] for k in range(5)]
    return dict(updates=updates, fitted_starts=len(early), selection_starts=len(late),
                crps_over_reference=round(float(score[0] / score[1]), 4),
                # Equal in every fifth if the variance of the draws follows the size of the rest.
                drawn_variance_by_fifth=[round(float(spread[k].mean()), 3) for k in fifths],
                true_variance_by_fifth=[round(float(true[k].mean()), 3) for k in fifths])


def main():
    """Give a trained model the flow, or fit its flow again: its network and its estimate stay as they are."""
    from . import checkpoint
    from .data import Archive
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--model", type=Path, required=True, help="a V3 model.pt whose architecture has core_detail")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fine", type=Path, required=True, help="the same analyses on cells of half the size")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.width, args.updates) < 1:
        raise ValueError("Expected a positive width and count of updates")
    net, cfg = checkpoint.load(args.model)
    data = Archive(args.data)
    checkpoint.same_grid(net, data.lat, data.lon)
    if net.detail is None:
        raise ValueError("The flow draws what the estimate of the fine part leaves: the model needs core_detail")
    cfg = json.loads(json.dumps(cfg))
    cfg["architecture"]["core_flow"] = args.width
    cfg["training"]["flow_updates"] = args.updates
    net = checkpoint.with_core(net, cfg["architecture"], net.relief).to(args.device)
    period = cfg["period"]
    ids = data.starts(period["start"], period["validation"], 1)
    report = fit(net, data, Archive(args.fine), ids, args.updates, cfg["training"]["seed"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.save(args.out, net.cpu(), cfg, {})
    print(json.dumps(report))


if __name__ == "__main__":
    main()
