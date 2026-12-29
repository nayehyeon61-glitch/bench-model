"""A small dynamical core: the next 12 hours from the equations of motion.

The fitted parts of the first guess are linear in the state, apart from their
trajectories. This part computes how the flow acts on itself. It integrates
the hydrostatic primitive equations from the present analysis, at the
resolution of the analyses and without a learned number: the spectral
transform method on sigma levels (Hoskins and Simmons, 1975), with the
vertical differences of Simmons and Burridge (1981) and a semi-implicit
leapfrog step.

Water vapour is carried along, makes air lighter, and condenses where the air
gets close to saturation. Its latent heat is the only heating. On request the
ground slows the wind near it. Radiation, convection and the surface fluxes of
heat and water are missing, so the core drifts. The regressions that read its
forecast remove what is systematic about that.

The forecast is the analysis plus the change that the core computes. Errors of
the interpolation between pressure and sigma levels mostly cancel that way.

The command line writes the forecasts from the analyses of an archive to
outlook.npy beside its state.npy. The fits and the first step of every
rollout read them there. Without that file they run the core themselves.
A core that is finer than the archive (scales.py) can take the start of these
forecasts from a second archive on finer cells.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .data import LEVELS, RELIEF, Archive, load_grid, load_relief

RADIUS, SPIN, GRAVITY, GAS, KAPPA = 6.371e6, 7.292e-5, 9.80665, 287.05, 2 / 7
LATENT = 2.5e6 / 1004.6  # K per unit of condensed specific humidity
# Layer boundaries. The layers lie around the pressure levels of the analyses.
EDGES = (0., .075, .125, .175, .225, .275, .35, .45, .55, .65, .775, .8875, .9625, 1.)
REFERENCE = 300.  # K, the isothermal state around which gravity waves are implicit
OFF_CENTRE = .8  # 0 is the trapezoidal rule. More damps the gravity waves of an unbalanced start.
ROBERT = .03  # filter of the leapfrog scheme
DIFFUSION = 6 * 3600.  # s. The shortest wave falls to 1/e in twice this time.
CALM = .7  # sigma level where the drag of the ground ends (Held and Suarez, 1994)
COURANT = .95  # Waves that the strongest wind of a layer carries further than this in one step are damped.
HUMID, CONDENSATION = .8, 2 * 3600.  # relative humidity above which water condenses, and how fast
LAST = 4  # steps whose vertical motion is averaged
ROWS = 24  # latitude rows that a processor works on at a time


@contextmanager
def full_products():
    """Matrix products of float32 with all their bits, also in a training that allows TF32 (--tf32).

    TF32 rounds the factors to 10 bits. A network does not notice, but the
    core and the regressions of the first guess lose small differences of
    large numbers: the error of the core's 12 h geopotential doubles.
    """
    rounded = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = rounded


def legendre(mu, truncation):
    """Normalized Legendre functions P [m, n, j] and (1 - mu^2) dP/dmu, for n up to truncation + 1."""
    top = truncation + 2
    p = np.zeros((truncation + 1, top + 1, len(mu)))
    cosine = np.sqrt(1 - mu**2)

    def eps(n, m):
        return math.sqrt((n * n - m * m) / (4 * n * n - 1))

    p[0, 0] = math.sqrt(.5)
    for m in range(1, truncation + 1):
        p[m, m] = -math.sqrt((2 * m + 1) / (2 * m)) * cosine * p[m - 1, m - 1]
    slope = np.zeros((truncation + 1, top, len(mu)))
    for m in range(truncation + 1):
        p[m, m + 1] = math.sqrt(2 * m + 3) * mu * p[m, m]
        for n in range(m + 2, top + 1):
            p[m, n] = (mu * p[m, n - 1] - eps(n - 1, m) * p[m, n - 2]) / eps(n, m)
        for n in range(m, top):
            slope[m, n] = -n * eps(n + 1, m) * p[m, n + 1]
            if n > m:
                slope[m, n] += (n + 1) * eps(n, m) * p[m, n - 1]
    return p[:, :top], slope


def _factors(n):
    """Prime factors. The FFT is fast for small ones."""
    found, p = [], 2
    while n > 1:
        while n % p == 0:
            found.append(p)
            n //= p
        p += 1
    return found


def interpolate(x, at, wanted, beyond=False):
    """Values at `wanted` [B,N,H,W] of profiles x [B,K,H,W] given at the increasing `at` [B,K,H,W].

    Linear between the levels. Past the first and the last one the profile is
    constant, or with `beyond` continues with its slope there.
    """
    at, wanted, x = (v.permute(0, 2, 3, 1).contiguous() for v in (at, wanted, x))
    upper = torch.searchsorted(at, wanted).clamp(1, at.shape[-1] - 1)
    a, b = at.gather(-1, upper - 1), at.gather(-1, upper)
    share = (wanted - a) / (b - a)
    if not beyond:
        share = share.clamp(0, 1)
    return torch.lerp(x.gather(-1, upper - 1), x.gather(-1, upper), share).permute(0, 3, 1, 2)


def saturation(temperature, pressure):
    """Saturation specific humidity over water and its derivative times LATENT."""
    vapour = 611.2 * (17.67 * (temperature - 273.15) / (temperature - 29.65)).exp()
    q = .622 * vapour / (pressure - .378 * vapour).clamp_min(vapour)
    return q, LATENT * q * 17.67 * 243.5 / (temperature - 29.65).square()


class Core(nn.Module):
    """Forecast 12 h ahead from one physical state [B,83,H,W], without gradients.

    Coefficients are real tensors [m, fields, 2, n]: zonal wavenumber, real and
    imaginary part, total wavenumber. The state holds vorticity, divergence,
    virtual temperature and specific humidity of every layer, then the
    logarithm of the surface pressure.
    """

    def __init__(self, lat, width, height, truncation, step, drag=0):
        """drag is the time in seconds in which the ground takes the wind at it to 1/e. Zero leaves it out."""
        super().__init__()
        lat = np.asarray(lat, dtype=np.float64)
        rows = len(lat)
        if type(truncation) is not int or not 2 <= truncation < self.limit(rows, width):
            raise ValueError("core_truncation must be an integer above one that the grid resolves")
        if not 0 < step <= 3600 or 12 * 3600 % step:
            raise ValueError("core_step must divide 12 h and not exceed one hour")
        if not (drag == 0 or 3600 <= drag < math.inf):
            raise ValueError("core_drag must be zero or at least one hour, in seconds")
        self.truncation, self.step, self.steps = truncation, float(step), round(12 * 3600 / step)
        self.drag = float(drag)
        self.layers = len(EDGES) - 1

        def keep(name, value):
            # Far beyond the rounding error the products with these would be denormal, which a processor computes slowly.
            value = np.where(np.abs(value) < 1e-20, 0., value)
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32), persistent=False)

        # A Gaussian grid that multiplies two fields without aliasing.
        self.rows = 2 * math.ceil((3 * truncation + 1) / 4)
        self.columns = next(n for n in range(3 * truncation + 1, 6 * truncation + 3)
                            if n % 2 == 0 and max(_factors(n)) <= 5)
        mu, weight = np.polynomial.legendre.leggauss(self.rows)
        wide = truncation + 1
        n = np.arange(wide)
        inside = (n[None] >= n[:, None])[..., None]
        p, slope = (v[:, :wide] * inside for v in legendre(mu, truncation))
        square = 1 - mu**2
        keep("synthesis", p)
        keep("east", p / RADIUS)
        keep("north", slope / RADIUS)
        keep("analysis", (p * weight).transpose(0, 2, 1))
        keep("flux_east", (p * weight / square / RADIUS).transpose(0, 2, 1))
        keep("flux_north", (slope * weight / square / RADIUS).transpose(0, 2, 1))
        laplace = -n * (n + 1) / RADIUS**2
        keep("n", n)
        keep("laplace", laplace)
        keep("inverse_laplace", np.divide(1, laplace, out=np.zeros(wide), where=n > 0))
        keep("m", n[:, None, None])
        keep("coriolis", 2 * SPIN * mu[:, None])
        keep("square", square[:, None])
        scale = n * (n + 1) / (truncation * (truncation + 1))
        keep("damping", np.exp(-self.step / DIFFUSION * scale**4))
        keep("one", np.ones(wide))

        # Vertical differences.
        edges = np.asarray(EDGES)
        thick, middle = np.diff(edges), .5 * (edges[1:] + edges[:-1])
        ratio = np.zeros(self.layers)
        ratio[1:] = np.log(edges[2:] / edges[1:-1])
        alpha = 1 - edges[:-1] / thick * ratio
        alpha[0] = math.log(2)
        hydrostatic = GAS * (np.triu(np.broadcast_to(ratio, (self.layers,) * 2), 1) + np.diag(alpha))
        warming = KAPPA * REFERENCE * (np.tril(ratio[:, None] * thick / thick[:, None], -1) + np.diag(alpha))
        # A state follows from the one two steps before it.
        slowing = 2 * self.step / self.drag * ((middle - CALM) / (1 - CALM)).clip(0) if drag else 0 * middle
        keep("slowed", np.exp(-slowing)[:, None, None])
        keep("inner", edges[1:-1, None, None])
        keep("thick", thick[:, None, None])
        keep("middle", middle[:, None, None])
        keep("ratio", ratio[:, None, None])
        keep("alpha", alpha[:, None, None])
        keep("hydrostatic", hydrostatic)
        keep("warming", warming)
        gravity = hydrostatic @ warming + GAS * REFERENCE * thick
        for name, dt in (("implicit", self.step), ("implicit_half", self.step / 2)):
            tau = dt * (1 + OFF_CENTRE)
            keep(name, np.stack([np.linalg.inv(np.eye(self.layers) - tau**2 * v * gravity) for v in laplace]))
        keep("levels", np.log(100. * np.asarray(LEVELS))[:, None, None])
        height = torch.as_tensor(height, dtype=torch.float32)
        if height.shape != (rows, width) or not height.isfinite().all():
            raise ValueError("Expected the height of the surface in metres at every cell")
        self.width = width
        self.register_buffer("ground", GRAVITY * height, persistent=False)
        self._connect(lat, keep)

    @staticmethod
    def limit(rows, width):
        """The truncation must stay below this."""
        return min(rows, width // 2)

    def _connect(self, lat, keep):
        """Matrices between the coefficients and the grid of the analyses: least squares, and synthesis."""
        truncation, rows, wide = self.truncation, len(lat), self.truncation + 1
        inside = (np.arange(wide)[None] >= np.arange(wide)[:, None])[..., None]
        sine, cosine = np.sin(np.deg2rad(lat)), np.cos(np.deg2rad(lat)).clip(1e-3)
        q, bend = legendre(sine, truncation)
        root = np.sqrt(cosine)
        fit, relay = np.zeros((wide, rows, wide)), np.zeros((wide, rows, self.rows))
        fine = legendre(np.polynomial.legendre.leggauss(self.rows)[0], truncation)[0]
        for k in range(wide):
            fit[k, :, k:] = (np.linalg.pinv(q[k, k:wide].T * root[:, None], rcond=1e-4) * root).T
            # The winds times cos(lat) have one more degree. They go to the Gaussian rows directly.
            coefficients = np.linalg.pinv(q[k, k:wide + 1].T * root[:, None], rcond=1e-4) * root
            relay[k] = coefficients.T @ fine[k, k:wide + 1]
        keep("fit", fit)
        keep("relay", relay)
        keep("synthesis_out", q[:, :wide] * inside)
        keep("east_out", q[:, :wide] * inside / RADIUS)
        keep("north_out", bend[:, :wide] * inside / RADIUS)
        keep("cosine", cosine[:, None])
        self.register_buffer("orography", self._times(self._waves(self.ground[None]), self.fit), persistent=False)

    def settings(self):
        """What a stored forecast depends on besides the analysis."""
        surface = hashlib.sha256(self.ground.cpu().numpy().tobytes()).hexdigest()
        return dict(truncation=self.truncation, step=self.step, edges=list(EDGES), reference=REFERENCE,
                    off_centre=OFF_CENTRE, robert=ROBERT, diffusion=DIFFUSION, drag=self.drag, calm=CALM, humid=HUMID,
                    condensation=CONDENSATION, courant=COURANT, last=LAST, surface=surface)

    # Transforms ---------------------------------------------------------------

    def _waves(self, field):
        """Zonal waves [m, fields, 2, rows] of fields [fields, rows, columns]."""
        waves = torch.fft.rfft(field, dim=-1, norm="forward")[..., :self.truncation + 1]
        return torch.view_as_real(waves).permute(2, 0, 3, 1)

    @staticmethod
    def _times(a, matrix):
        m, fields, two, n = a.shape
        return (a.reshape(m, fields * two, n) @ matrix).view(m, fields, two, -1)

    @staticmethod
    def _grid(waves, columns):
        waves = torch.view_as_complex(waves.permute(1, 3, 0, 2).contiguous())
        return torch.fft.irfft(waves, n=columns, dim=-1, norm="forward")

    def _along(self, a):
        """Derivative with respect to longitude."""
        return torch.stack((-a[:, :, 1] * self.m, a[:, :, 0] * self.m), 2)

    def _winds(self, vorticity, divergence, east, north, columns):
        """Eastward and northward wind times cos(latitude)."""
        psi, chi = vorticity * self.inverse_laplace, divergence * self.inverse_laplace
        u = self._times(self._along(chi), east) - self._times(psi, north)
        v = self._times(self._along(psi), east) + self._times(chi, north)
        return self._grid(torch.cat((u, v), 1), columns).chunk(2)

    def _curl_and_divergence(self, x, y):
        """Of vectors from the zonal waves x and y of their components times cos(latitude)."""
        curl = self._times(self._along(y), self.flux_east) + self._times(x, self.flux_north)
        return curl, self._times(self._along(x), self.flux_east) - self._times(y, self.flux_north)

    # Time stepping --------------------------------------------------------------

    def _tendency(self, state, wet=None):
        """Rate of change of the coefficients, the temperature, humidity and log surface pressure on the
        Gaussian grid, vertical velocity over pressure, condensation, and the strongest wind of every layer.

        Water condenses from the state whose grid fields are `wet`, by default from this one.
        """
        cases, layers = state.shape[1] // (4 * self.layers + 1), self.layers
        vorticity, divergence, temperature, _, surface = state.split([cases * layers] * 4 + [cases], 1)
        psi, chi = vorticity * self.inverse_laplace, divergence * self.inverse_laplace
        waves = torch.cat((self._times(state, self.synthesis),
                           self._times(self._along(chi), self.east) - self._times(psi, self.north),
                           self._times(self._along(psi), self.east) + self._times(chi, self.north),
                           self._times(self._along(surface), self.east), self._times(surface, self.north)), 1)
        # A processor works on a few rows at a time, so that their fields stay in its cache.
        block = self.rows if state.is_cuda else ROWS
        parts = []
        for low in range(0, self.rows, block):
            rows = slice(low, low + block)
            fields = self._grid(waves[..., rows], self.columns)
            parts.append(self._advect(fields, cases, rows, wet and [x[:, :, rows] for x in wet]))
        products, fields, omega, rain, fastest = zip(*parts)
        products = torch.cat(products, -1)
        fields = [torch.cat(x, 2) for x in zip(*fields)]
        omega, rain, fastest = torch.cat(omega, 2), torch.cat(rain, 2), torch.stack(fastest).amax(0)

        x, y, scalars = products.split([3 * cases * layers, 3 * cases * layers, (3 * layers + 1) * cases], 1)
        curl, spread = self._curl_and_divergence(x, y)
        energy, heating, wetting, sinking = self._times(scalars, self.analysis).split(
            [cases * layers] * 3 + [cases], 1)
        push, heat_flux, water_flux = spread.chunk(3, 1)
        height = self.orography + self._columns(self.hydrostatic, temperature)
        rate = torch.cat((curl[:, :cases * layers], push - self.laplace * (height + energy),
                          heating - heat_flux, wetting - water_flux, sinking), 1)
        return rate, fields, omega, rain, fastest

    def _advect(self, fields, cases, rows, wet):
        """Zonal waves of the products of the grid fields of some rows, and what else these rows give."""
        shape = (cases, self.layers, *fields.shape[1:])
        zeta, div, t, q, log_p, u, v, px, py = fields.split(
            [cases * self.layers] * 4 + [cases] + [cases * self.layers] * 2 + [cases] * 2)
        zeta, div, t, q, u, v = (x.view(shape) for x in (zeta, div, t, q, u, v))
        log_p, px, py = log_p[:, None], px[:, None], py[:, None]
        square = self.square[rows]

        along = (u * px + v * py) / square
        inflow = div + along
        column = (inflow * self.thick).cumsum(1)
        total = column[:, -1:]
        down = self.inner * total - column[:, :-1]  # sigma velocity between the layers

        def lifted(x):
            exchange = down * x.diff(dim=1)
            return (F.pad(exchange, (0, 0, 0, 0, 0, 1)) + F.pad(exchange, (0, 0, 0, 0, 1, 0))) / (2 * self.thick)

        above = F.pad(column[:, :-1], (0, 0, 0, 0, 1, 0))
        # Vertical velocity over pressure.
        omega = along - self.ratio * above / self.thick - self.alpha * inflow
        spin = zeta + self.coriolis[rows]
        rain = self._condense(*(wet or (t, q, log_p)))
        fx = spin * v - lifted(u) - GAS * t * px
        fy = -spin * u - lifted(v) - GAS * t * py
        heating = t * div - lifted(t) + KAPPA * t * omega + LATENT * rain
        wetting = q * div - lifted(q) - rain
        energy = (u.square() + v.square()) / (2 * square)
        products = (fx, u * t, u * q, fy, v * t, v * q, energy, heating, wetting, -total)
        products = self._waves(torch.cat([x.flatten(0, 1) for x in products]))
        return products, (t, q, log_p), omega, rain, (2 * energy.amax((-2, -1))).sqrt()

    def _columns(self, matrix, x):
        """Apply a matrix [layers, layers] to the layers of every case."""
        m, fields, two, n = x.shape
        x = x.reshape(m, -1, self.layers, two * n)
        return (matrix @ x).view(m, fields, two, n)

    def _condense(self, t, q, log_p):
        """Rate at which vapour condenses above a relative humidity of HUMID."""
        limit, slope = saturation(t / (1 + .608 * q.clamp_min(0)), self.middle * log_p.exp())
        return (q - HUMID * limit).clamp_min(0) / ((1 + HUMID * slope) * CONDENSATION)

    def _waves_of_gravity(self, divergence, temperature, surface):
        """The linear terms that carry gravity waves around a resting isothermal state."""
        m, cases, two, n = surface.shape
        pressure = GAS * REFERENCE * surface.repeat_interleave(self.layers, 1)
        push = -self.laplace * (self._columns(self.hydrostatic, temperature) + pressure)
        sink = (divergence.reshape(m, cases, self.layers, two, n) * self.thick).sum(2)
        return push, -self._columns(self.warming, divergence), -sink

    def _advance(self, old, now, rate, step, implicit):
        """old + 2 step rate, with the gravity waves taken from an average of the old and the new state."""
        size = old.shape[1] // (4 * self.layers + 1) * self.layers
        parts = [size] * 4 + [size // self.layers]
        change = 2 * (old - now) + 2 * step * rate
        _, d, t, _, p = (now - old).split(parts, 1)
        lead = [2 * step * OFF_CENTRE * v for v in self._waves_of_gravity(d, t, p)]
        vorticity, d, t, q, p = change.split(parts, 1)
        d, t, p = d + lead[0], t + lead[1], p + lead[2]
        tau = step * (1 + OFF_CENTRE)
        d = d + tau * self._waves_of_gravity(d, t, p)[0]
        m, fields, two, n = d.shape
        # One matrix per total wavenumber.
        d = d.view(m, -1, self.layers, two, n).permute(4, 2, 0, 1, 3).reshape(n, self.layers, -1)
        d = (implicit @ d).view(n, self.layers, m, -1, two).permute(2, 3, 1, 4, 0).reshape(m, fields, two, n)
        _, warm, sink = self._waves_of_gravity(d, t, p)
        return torch.cat((vorticity, d, t + tau * warm, q, p + tau * sink), 1) + 2 * now - old

    def _integrate(self, state):
        """The coefficients after 12 h, the vertical motion of the last steps and the condensed water (kg m-2)."""
        cases = state.shape[1] // (4 * self.layers + 1)
        damping = torch.cat((self.slowed.repeat(2 * cases, 1, 1) * self.damping,
                             self.damping.expand(2 * self.layers * cases, 1, -1), self.one.expand(cases, 1, -1)))
        old = now = state
        water = motion = 0.
        previous = None
        for k in range(self.steps):
            # A decay is unstable in a leapfrog step unless it reads the older of the two states.
            rate, fields, omega, rain, fastest = self._tendency(now, previous)
            pressure = fields[2].exp()
            water = water + (rain * self.thick).sum(1) * pressure[:, 0] * (self.step / GRAVITY)
            if k >= self.steps - LAST:
                motion = motion + omega * self.middle * pressure / LAST
            if k == 0:
                # Half a step forward, then a leapfrog over it.
                middle = now + .5 * self.step * rate
                rate = self._tendency(middle, fields)[0]
                new = self._advance(now, middle, rate, self.step / 2, self.implicit_half) * damping
            else:
                new = self._advance(old, now, rate, self.step, self.implicit) * damping
                carried = COURANT * RADIUS / (self.step * fastest.clamp_min(1.)).view(-1, 1)
                if (carried < self.truncation).any():
                    # A leapfrog step amplifies the shorter waves. The NCAR CCM3 damps them in the same way.
                    limit = (carried / self.n.clamp_min(1)).clamp_max(1)**10
                    new[:, :4 * len(limit)] *= limit.repeat(4, 1)[:, None]
                now = now + ROBERT * (old - 2 * now + new)
            old, now, previous = now, new, fields
        return now, motion, water

    # Between the analyses and the coefficients ------------------------------------

    def _begin(self, t, q, u, v, z):
        """Coefficients of an analysis on pressure levels."""
        levels = self.levels.expand(t.shape)
        # The surface lies where the geopotential equals that of the ground.
        log_p = interpolate(levels.flip(1), z.flip(1), self.ground.expand(len(t), 1, -1, -1), beyond=True)
        at = log_p + self.middle.log()
        columns = [interpolate(x, levels, at).flatten(0, 1) for x in (t * (1 + .608 * q), q, u, v)]
        wind = self._waves(torch.cat(columns[2:]) * self.cosine)
        x, y = self._grid(self._times(wind, self.relay), self.columns).chunk(2)
        scalars = self._times(self._waves(torch.cat((*columns[:2], log_p[:, 0]))), self.fit)
        return torch.cat((*self._curl_and_divergence(self._waves(x), self._waves(y)), scalars), 1)

    def _finish(self, state):
        """T, q, u, v, z on the pressure levels of the analyses, the lowest layer of T, u, v, and the log p of the layers."""
        cases, layers = state.shape[1] // (4 * self.layers + 1), self.layers
        shape = (cases, layers, len(self.cosine), self.width)
        vorticity, divergence, _ = state.split([cases * layers] * 2 + [cases * (2 * layers + 1)], 1)
        u, v = (x.view(shape) / self.cosine for x in
                self._winds(vorticity, divergence, self.east_out, self.north_out, self.width))
        scalars = torch.cat((state[:, 2 * cases * layers:], self.orography), 1)
        t, q, log_p, ground = self._grid(self._times(scalars, self.synthesis_out), self.width).split(
            [cases * layers] * 2 + [cases, 1])
        t, q, log_p = t.view(shape), q.view(shape), log_p[:, None]
        z = ground + (self.hydrostatic @ t.flatten(2)).view(shape)
        at, levels = log_p + self.middle.log(), self.levels.expand(cases, -1, *shape[2:])
        fields = [interpolate(x, at, levels) for x in (t / (1 + .608 * q), q, u, v, z)]
        # Below the ground the lowest layer continues.
        fields[4] = fields[4] - GAS * t[:, -1:] * (levels - at[:, -1:]).clamp_min(0)
        return fields, [x[:, -1:] for x in (t, u, v)], at

    @torch.no_grad()
    def forward(self, now, finer=None):
        """The physical state [B,83,H,W] that the core expects 12 h after the physical state `now`.

        `finer` is the same state on finer cells, for a FineCore that was told of them.

        A member whose winds are too strong for the time step would turn
        infinite. For such a member the core forecasts no change.
        """
        if now.is_cuda:
            return self._forecast(now, finer)
        # One member at a time stays in the cache of a processor.
        starts = [None] * len(now) if finer is None else finer.split(1)
        return torch.cat([self._forecast(*pair) for pair in zip(now.split(1), starts)])

    @full_products()
    def _forecast(self, now, finer):
        n = len(LEVELS)
        with torch.autocast(now.device.type, enabled=False):
            now = now.float()
            t = now[:, 5:5 + n]
            start = now if finer is None else finer.float()
            start = self._begin(*(start[:, i:i + n] for i in range(5, 5 + 5 * n, n)))
            end, motion, water = self._integrate(start)
            before, low_before, _ = self._finish(start)
            after, low_after, at = self._finish(end)
            change = torch.cat([b - a for a, b in zip(before, after)], 1)
            warm, x, y = (b - a for a, b in zip(low_before, low_after))
            pressure = now[:, 1:2] * change[:, -1:] / (GAS * t[:, -1:])
            # Vertical motion and rain come from the core itself. The wind at 10 m changes less than that of the lowest layer.
            motion = self._on_levels(motion, at)
            water = self._sample(water[:, None])
            upper = now[:, 5:5 + 5 * n] + change
            moist = upper[:, n:2 * n].clamp_min(0)
            forecast = torch.cat((now[:, :1] + warm, now[:, 1:2] + pressure, now[:, 2:3] + .7 * x, now[:, 3:4] + .7 * y,
                                  .001 * water, upper[:, :n], moist, upper[:, 2 * n:], motion), 1)
            return torch.where(forecast.isfinite().flatten(1).all(1)[:, None, None, None], forecast, now)

    def _on_levels(self, field, at):
        """A field of the layers at the pressure levels and cells of the analyses."""
        return interpolate(self._sample(field), at, self.levels.expand(at.shape))

    def _sample(self, field):
        """Fields on the Gaussian grid at the cells of the analyses."""
        b, k = field.shape[:2]
        c = self._times(self._waves(field.flatten(0, 1)), self.analysis)
        return self._grid(self._times(c, self.synthesis_out), self.width).view(b, k, len(self.cosine), self.width)


def check(core, archive):
    """Refuse stored forecasts of a core with other settings. They may have started from finer analyses."""
    if archive.outlook is None:
        return
    # Files from before there were a drag and a limit on the winds do not name them. Hardly any analysis meets the limit.
    settings = dict(dict(drag=0., calm=CALM, courant=COURANT), **archive.outlook_settings)
    settings.pop("start", None)
    if settings != core.settings():
        raise ValueError("outlook.npy belongs to another core. Write it again with aerofno.v3.dynamics")


@torch.no_grad()
def fit_drift(net, archive, ids, count):
    """Mean error of the core as a function of the calendar: [8,83*H*W] in encoded units.

    A least-squares fit of the eight calendar terms at every cell to what the
    core misses at the valid time, from `count` of the training starts ids.
    """
    ids = np.asarray(ids)[np.linspace(0, len(ids) - 1, min(len(ids), count), dtype=int)]
    batch = max(1, min(16, 1_000_000 // net.area.shape[-2] // net.area.shape[-1]))
    device = net.area.device
    gram = torch.zeros(8, 8, dtype=torch.float64)
    moment = torch.zeros(net.drift.shape, dtype=torch.float64, device=device)
    for i in range(0, len(ids), batch):
        frames, phases, _ = archive.batch(ids[i:i + batch], 1)
        frames, phases = frames.to(device), phases.to(device)
        terms = phases[:, 2].double()
        ahead = net.outlook(frames[:, 1], phases, net.stored_outlook(archive, ids[i:i + batch]))
        # net.outlook has taken off the present drift, which is put back here.
        miss = ahead - net.encode(frames[:, 2], phases[:, 2])
        moment += terms.T @ (miss.flatten(1) + phases[:, 2] @ net.drift).double()
        gram += (terms.T @ terms).cpu()
    if not torch.linalg.cond(gram) < 1e4:
        raise ValueError("The training starts do not resolve the annual and 00/12 UTC cycles. "
                         "Train a network with a core on at least one full year")
    return torch.linalg.solve(gram.to(device), moment).float()


def write(core, archive, root, start, stop, batch, finer=None):
    """Store the forecasts from the analyses in [start, stop) in outlook.npy. Continue an interrupted run.

    `finer` is an archive of the same analyses on finer cells, from which a
    FineCore takes its start.
    """
    path, settings = root / "outlook.npy", root / "outlook.json"
    source = archive if finer is None else finer
    cells = f"{len(source.lat)}x{len(source.lon)} cells"
    if finer is not None:
        core.read_finer(finer.lat, len(finer.lon))
    if archive.outlook is None:
        # The file is sparse until the forecasts are written: frames of zeros count as missing.
        np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=archive.state.shape).flush()
        settings.write_text(json.dumps(dict(core.settings(), start=cells), indent=2))
    else:
        check(core, archive)
        if archive.outlook_settings.get("start", cells) != cells:
            raise ValueError("The stored forecasts started from analyses on other cells. Remove outlook.npy first")
    out = np.lib.format.open_memmap(path, mode="r+")
    first, last = archive.time.searchsorted([np.datetime64(start), np.datetime64(stop)])
    missing = (last - first) * out[0].nbytes - path.stat().st_blocks * 512
    if missing > shutil.disk_usage(root).free:
        # The operating system kills a program that writes to a sparse file on a full disk.
        raise OSError(f"Storing the forecasts takes about {missing / 1e9:.0f} GB, more than is free in {root}")
    device = core.ground.device
    for i in range(first, last, batch):
        block = np.arange(i, min(i + batch, last))
        if out[block, 1].reshape(len(block), -1).all(1).all():
            continue
        states = [archive.state[block]]
        if finer is not None:
            states.append(finer.state[finer.index(archive.time[block])])
        states = [torch.from_numpy(np.array(x)).to(device) for x in states]
        if not all(x.isfinite().all() for x in states):
            raise ValueError("Nonfinite analysis")
        out[block] = core(*states).cpu().numpy()
        if (i - first) // batch % 50 == 0:
            print(f"{archive.time[block[-1]]} done", flush=True)
    out.flush()


def main():
    from .scales import make_core  # scales.py builds on this module.

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="ERA5 archive. The forecasts are written into it")
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="The training configuration, for core_* and period")
    parser.add_argument("--fine", type=Path, help="Archive of the same analyses on finer cells, to start from")
    parser.add_argument("--start", help="First analysis. By default the first one of the training period")
    parser.add_argument("--stop", help="Exclusive. By default the end of the training period")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    arch, period = cfg["architecture"], cfg["period"]
    archive = Archive(args.data)
    static, _ = load_grid(args.grid, archive.lat, archive.lon)
    core = make_core(arch, archive.lat, len(archive.lon), RELIEF * static[5], load_relief(args.grid))
    write(core.to(args.device), archive, args.data, args.start or period["start"], args.stop or period["validation"],
          args.batch, Archive(args.fine) if args.fine else None)


if __name__ == "__main__":
    main()
