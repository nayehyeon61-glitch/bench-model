"""Scales below the grid: a dynamical core that computes finer than the state it forecasts.

A state holds the mean of every variable over each grid cell. The equations of
motion need the field itself. The variational multiscale method (Hughes et
al., 1998) splits it into the part that the grid resolves, here the cell
means, and a fine part whose cell means are zero. Of all fields with the given
means this module takes the one of least bending energy, the integral of the
squared Laplacian. That is a spline: as smooth as the means allow. It is
linear in the means, and they can be recovered from it.

The core then integrates the equations for the coarse and the fine part
together, and the cell means of the result are its forecast.

Everything is written in spherical harmonics up to a truncation beyond the
grid. A row of W cells shows the zonal wavenumbers m and W - m as the same
pattern. The energy decides how the pattern is shared between the two.
"""
import hashlib

import numpy as np
import torch
from torch import nn

from .data import LEVELS
from .dynamics import GAS, GRAVITY, Core, interpolate, legendre

SLACK = 1e-2  # How freely the means may be missed. Short waves cannot fill the polar cells, and need not.


def _edges(lat):
    """Boundaries of the latitude rows as sines of latitude."""
    lat = np.asarray(lat, dtype=np.float64)
    return np.sin(np.deg2rad(np.concatenate(([-90.], .5 * (lat[1:] + lat[:-1]), [90.]))))


def cell_means(lat, width, truncation):
    """[m, n, rows]: what a coefficient adds to the zonal waves of the means over the cells of every row."""
    edges = _edges(lat)
    x, w = np.polynomial.legendre.leggauss(max(8, 4 * truncation // len(lat) + 8))
    middle, half = .5 * (edges[1:] + edges[:-1]), .5 * np.diff(edges)
    wide = truncation + 1
    p = legendre((middle[:, None] + half[:, None] * x).ravel(), truncation)[0][:, :wide]
    n = np.arange(wide)
    p = (p.reshape(wide, wide, len(lat), len(x)) @ w) / 2 * (n[None] >= n[:, None])[..., None]
    return p * np.sinc(n / width)[:, None, None]


def spline(lat, width, means):
    """[m, rows, n]: the coefficients of the field of least bending energy from the zonal waves of its cell means.

    The coefficients of a wavenumber m above W / 2 follow from the conjugate wave W - m.
    """
    wide = len(means)
    area = np.diff(_edges(lat)) / 2
    n = np.arange(wide)
    energy = np.maximum(n * (n + 1.), 1.)**2
    slack = SLACK / energy[min(len(lat), wide - 1)] * np.diag(area.max() / area)
    out = np.zeros((wide, len(lat), wide))
    for k in range(width // 2 + 1):
        waves = [m for m in sorted({k, width - k}) if m < wide]
        if not waves:
            continue
        # At W / 2 a wave and its conjugate fall together.
        a = np.concatenate([means[m, m:] * (2 if 2 * m == width else 1) for m in waves])
        flat = a / np.concatenate([energy[m:] for m in waves])[:, None]
        # Lagrange multipliers of the cell means.
        solution, start = np.linalg.solve(flat.T @ a + slack, flat.T), 0
        for m in waves:
            out[m, :, m:] = solution[:, start:start + wide - m]
            start += wide - m
    return out


class Cells(nn.Module):
    """The cells of one grid: from their means to the smoothest field on the Gaussian grid of a core, and back."""

    def __init__(self, lat, width, core):
        super().__init__()
        truncation = core.truncation
        means = cell_means(lat, width, truncation)
        m = np.arange(truncation + 1)
        self.shape = (len(lat), width)
        # The wave of the cells that every wavenumber looks like, and the sign of its imaginary part there.
        folded = 2 * m > width
        self.register_buffer("looks", torch.from_numpy(np.where(folded, width - m, m)), persistent=False)
        turn = np.stack((np.ones(len(m)), np.where(folded, -1., 1.)), 1)[:, None, :, None]
        # In the pattern that alternates from cell to cell a wave meets its own conjugate.
        fold = turn * np.where(2 * m == width, 2., 1.)[:, None, None, None]
        # Winds are carried as u cos(latitude). Their mean over a cell is that of u times this factor.
        edges = np.arcsin(_edges(lat))
        shrink = (.5 * np.diff(edges) + .25 * np.diff(np.sin(2 * edges)))[:, None] / np.diff(np.sin(edges))[:, None]
        for name, value in (("turn", turn), ("fold", fold), ("shrink", shrink),
                            ("refine", spline(lat, width, means) @ core.synthesis.double().numpy()),
                            ("coarsen", core.analysis.double().numpy() @ means)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32), persistent=False)

    def fine(self, core, cells):
        """The smoothest fields [fields, Gaussian rows, columns] with the given cell means [fields, H, W]."""
        waves = torch.view_as_real(torch.fft.rfft(cells, dim=-1, norm="forward")).permute(2, 0, 3, 1)
        return core._grid(core._times(waves[self.looks] * self.turn, self.refine), core.columns)

    def means(self, core, fields):
        """The means [fields, H, W] over the cells of fields on the Gaussian grid."""
        waves = core._times(core._waves(fields), self.coarsen) * self.fold
        out = waves.new_zeros(self.shape[1] // 2 + 1, *waves.shape[1:]).index_add_(0, self.looks, waves)
        return core._grid(out, self.shape[1])


class FineCore(Core):
    """The core for a truncation beyond the grid of the analyses. Forecasts cell means from cell means.

    An analysis on finer cells may set the fine part of the start. It is known
    at the issue time only. Every later step starts from the smoothest field.
    """

    def __init__(self, lat, width, height, truncation, step, drag=0, relief=None):
        """relief [h,2h] is the height of the surface in metres on finer cells. Without it the surface is a spline too."""
        if relief is not None:
            relief = torch.as_tensor(relief, dtype=torch.float32)
        super().__init__(lat, width, height, truncation, step, drag)
        self.finer = None
        if relief is not None:
            rows, columns = relief.shape
            if truncation >= min(rows, columns // 2):
                raise ValueError("The relief is coarser than the core")
            size = 180 / rows
            fine = (np.arange(rows) + .5) * size - 90
            project = (cell_means(fine, columns, truncation) * np.diff(_edges(fine))).transpose(0, 2, 1)
            waves = self._waves(relief[None] * GRAVITY)
            self.orography.copy_(self._times(waves, torch.as_tensor(project, dtype=torch.float32)))
            self.fine_ground.copy_(self._grid(self._times(self.orography, self.synthesis), self.columns))
        self.register_buffer("relief", relief, persistent=False)

    def settings(self):
        relief = None if self.relief is None else hashlib.sha256(self.relief.cpu().numpy().tobytes()).hexdigest()
        return dict(super().settings(), relief=relief)

    @staticmethod
    def limit(rows, width):
        # The means of W cells determine no wave shorter than one cell.
        return min(2 * rows, width)

    def _connect(self, lat, keep):
        """Matrices between the cell means of the analyses and fields on the Gaussian grid."""
        self.cells = Cells(lat, self.width, self)
        ground = self.cells.fine(self, self.ground[None])
        self.register_buffer("fine_ground", ground, persistent=False)
        self.register_buffer("orography", self._times(self._waves(ground), self.analysis), persistent=False)

    def read_finer(self, lat, width):
        """Prepare for analyses on finer cells: latitudes of their rows, and cells per row."""
        if self.truncation >= min(len(lat), width // 2):
            raise ValueError("The finer analyses do not resolve the core")
        device = self.ground.device
        self.finer = Cells(lat, width, self.cpu()).to(device)
        self.to(device)

    def smooth(self, now):
        """The means over the finer cells [B,65,h,w] of the smoothest fields with the cell means `now` [B,83,H,W]."""
        n = len(LEVELS)
        winds = slice(2 * n, 4 * n)
        cells = now[:, 5:5 + 5 * n].clone()
        cells[:, winds] *= self.cells.shrink
        fine = self.finer.means(self, self.cells.fine(self, cells.flatten(0, 1)))
        fine = fine.view(*cells.shape[:2], *self.finer.shape)
        fine[:, winds] /= self.finer.shrink
        return fine

    def _begin(self, t, q, u, v, z):
        cells = self.cells if t.shape[-2:] == self.cells.shape else self.finer
        shape = (*t.shape[:2], self.rows, self.columns)
        fields = (t * (1 + .608 * q), q, u * cells.shrink, v * cells.shrink, z)
        t, q, u, v, z = (x.view(shape) for x in cells.fine(self, torch.cat([x.flatten(0, 1) for x in fields])).chunk(5))
        levels = self.levels.expand(shape)
        log_p = interpolate(levels.flip(1), z.flip(1), self.fine_ground.expand(len(t), 1, -1, -1), beyond=True)
        at = log_p + self.middle.log()
        t, q, u, v = (interpolate(x, levels, at).flatten(0, 1) for x in (t, q.clamp_min(0), u, v))
        scalars = self._times(self._waves(torch.cat((t, q, log_p[:, 0]))), self.analysis)
        return torch.cat((*self._curl_and_divergence(self._waves(u), self._waves(v)), scalars), 1)

    def _finish(self, state):
        cases, layers = state.shape[1] // (4 * self.layers + 1), self.layers
        shape = (cases, layers, self.rows, self.columns)
        vorticity, divergence, _ = state.split([cases * layers] * 2 + [cases * (2 * layers + 1)], 1)
        u, v = (x.view(shape) for x in self._winds(vorticity, divergence, self.east, self.north, self.columns))
        t, q, log_p = self._grid(self._times(state[:, 2 * cases * layers:], self.synthesis), self.columns).split(
            [cases * layers] * 2 + [cases])
        t, q, log_p = t.view(shape), q.view(shape), log_p[:, None]
        z = self.fine_ground + (self.hydrostatic @ t.flatten(2)).view(shape)
        at, levels = log_p + self.middle.log(), self.levels.expand(cases, -1, *shape[2:])
        fields = [interpolate(x, at, levels) for x in (t / (1 + .608 * q), q, u, v, z)]
        fields[4] = fields[4] - GAS * t[:, -1:] * (levels - at[:, -1:]).clamp_min(0)
        low = torch.cat([x[:, -1] for x in (t, u, v)])
        cells, shrink = self.cells.means(self, torch.cat([x.flatten(0, 1) for x in fields] + [low])), self.cells.shrink
        t, q, u, v, z = (x.view(cases, -1, *cells.shape[1:]) for x in cells[:-3 * cases].chunk(5))
        warm, x, y = cells[-3 * cases:, None].chunk(3)
        return [t, q, u / shrink, v / shrink, z], [warm, x / shrink, y / shrink], at

    def _on_levels(self, field, at):
        return self._sample(interpolate(field, at, self.levels.expand(at.shape)))

    def _sample(self, field):
        return self.cells.means(self, field.flatten(0, 1)).view(*field.shape[:2], -1, self.width)


def make_core(arch, lat, width, height, relief=None):
    """The dynamical core of an architecture: on the grid of the analyses, or finer where its truncation asks for that."""
    settings = lat, width, height, arch["core_truncation"], arch["core_step"], arch["core_drag"]
    if arch["core_truncation"] < Core.limit(len(lat), width):
        return Core(*settings)
    return FineCore(*settings, relief)
