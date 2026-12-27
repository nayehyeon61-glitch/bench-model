"""Spherical harmonic filtering and pressure-coordinate characteristic tracing."""
import math

import torch
from torch import nn
from torch.nn import functional as F


_RADIUS = 6_371_000.0  # metres
_STEP = 43_200.0      # seconds, both the history interval and the forecast lead


def _coordinate(values, name):
    x = torch.as_tensor(values).detach().to(device="cpu", dtype=torch.float64).clone()
    if x.ndim != 1 or len(x) < 2 or not torch.isfinite(x).all() or not (x.diff() > 0).all():
        raise ValueError(f"{name} must be a strictly increasing finite vector")
    return x


def _latitude(lat, width):
    x = _coordinate(lat, "latitude")
    if x[0] < -90 or x[-1] > 90 or not isinstance(width, int) or width < 2:
        raise ValueError("expected latitudes in [-90,90] and at least two longitudes")
    return x.deg2rad()


def _harmonics(lat, degree):
    """Return synthesis and area-weighted analysis matrices for each order m.

    P[m,l] is the fully normalized associated Legendre function of sin(latitude),
    including the Condon–Shortley phase. Y_lm = P[m,l] exp(i m longitude).
    The diagonal, first off-diagonal, and three-term recurrence are normalized
    throughout, with no factorials or unnormalized intermediate polynomials.
    """
    n = degree + 1
    z, c = lat.sin(), lat.cos().clamp_min(0)
    basis = lat.new_zeros(n, n, len(lat))
    basis[0, 0] = 1 / math.sqrt(4 * math.pi)
    for m in range(n):
        if m:
            basis[m, m] = -math.sqrt((2*m + 1) / (2*m)) * c * basis[m-1, m-1]
        if m + 1 < n:
            basis[m, m+1] = math.sqrt(2*m + 3) * z * basis[m, m]
        for ell in range(m + 2, n):
            r = (2*ell + 1) / (ell**2 - m**2)
            a = math.sqrt(r * (2*ell - 1))
            b = math.sqrt(r * ((ell-1)**2 - m**2) / (2*ell - 3))
            basis[m, ell] = a * z * basis[m, ell-1] - b * basis[m, ell-2]

    # Ring areas include the polar caps. Longitude FFT uses a normalized mean.
    edges = lat.new_empty(len(lat) + 1)
    edges[0], edges[-1] = -math.pi / 2, math.pi / 2
    edges[1:-1] = (lat[1:] + lat[:-1]) / 2
    area = 2 * math.pi * edges.sin().diff()
    analysis = torch.zeros_like(basis)
    for m in range(n):
        p = basis[m, m:]
        weighted = p * area
        # Midpoint quadrature on a regular latitude grid is not exactly
        # orthogonal. Invert its small Gram matrix for each resolvable order.
        analysis[m, m:] = torch.linalg.solve(weighted @ p.T, weighted)
    return basis, analysis


class SphericalOperator(nn.Module):
    """Band-limited scalar spherical convolution on [batch, channel, lat, lon].

    One real output-by-input channel matrix per degree, shared over all
    orders (including their negative-order conjugates). No longitude seam is
    duplicated. The selected maximum degree is inclusive.
    """
    def __init__(self, channels: int, lat: torch.Tensor, width: int, degree=10):
        super().__init__()
        phi = _latitude(lat, width)
        if (channels < 1 or not isinstance(degree, int) or degree < 0 or degree >= len(phi)
                or 2 * degree >= width or degree > int((phi.cos() > 1e-12).sum())):
            raise ValueError("invalid channels or unresolved spherical harmonic degree")
        self.channels, self.width, self.degree = channels, width, degree
        basis, analysis = _harmonics(phi, degree)
        self.register_buffer("basis", basis, persistent=False)
        self.register_buffer("analysis", analysis, persistent=False)
        self.weight = nn.Parameter(torch.randn(degree+1, channels, channels) / math.sqrt(channels))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.channels, self.basis.shape[-1], self.width):
            raise ValueError("expected [batch, channels, latitude, longitude] on configured grid")
        if not x.is_floating_point():
            raise TypeError("real floating point fields required")
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        n = self.degree + 1
        height = x.shape[-2]
        # Avoid keeping a full-resolution complex spectrum for a native grid.
        block = max(1, 4_000_000 // (x.size(0) * self.channels * self.width))
        coeff = None
        for start in range(0, height, block):
            rows = slice(start, start + block)
            spec = torch.fft.rfft(x[:, :, rows].to(dtype).contiguous(), norm="forward")
            modes = torch.view_as_real(spec[..., :n].contiguous())
            a = torch.einsum("bchmr,mlh->bclmr", modes, self.analysis[..., rows].to(dtype))
            coeff = a if coeff is None else coeff + a
            del spec
        mixed = torch.einsum("bclmr,loc->bolmr", coeff, self.weight.to(dtype))
        result = torch.empty_like(x)
        for start in range(0, height, block):
            rows = slice(start, start + block)
            parts = torch.einsum("bolmr,mlh->bohmr", mixed, self.basis[..., rows].to(dtype))
            spec = torch.view_as_complex(parts.contiguous())
            result[:, :, rows] = torch.fft.irfft(spec, n=self.width, norm="forward")
        return result


def _backstep(phi, u, v, seconds):
    """Great-circle exponential map of the negative local (east, north) wind."""
    speed = (u.square() + v.square()).clamp_min(1e-24).sqrt()
    distance = speed * (seconds / _RADIUS)
    scale = -(seconds / _RADIUS) * torch.sinc(distance / math.pi)
    # In float32 cos(±pi/2) rounds slightly negative. Without clamping,
    # even a calm polar endpoint would switch to the opposite meridian.
    c, s, k = phi.cos().clamp_min(0), phi.sin(), distance.cos()
    east, horizontal = scale * u, c * k - s * scale * v
    z = s * k + c * scale * v
    rho2 = horizontal.square() + east.square()
    # At an exact pole longitude is arbitrary. Preserve the incoming meridian.
    polar = rho2 < 1e-24
    dl = torch.atan2(east.masked_fill(polar, 0), horizontal.masked_fill(polar, 1))
    return torch.atan2(z, rho2.clamp_min(1e-24).sqrt()), dl


def _axis(value, knots):
    """Nonuniform coordinate → align_corners=True sampling coordinate."""
    i = torch.bucketize(value.contiguous(), knots[1:-1])
    fraction = (value - knots[i]) / (knots[i+1] - knots[i])
    return (i + fraction.clamp(0, 1)) * (2 / (len(knots) - 1)) - 1


def _sample(padded, grid):
    # For 5-D tensors PyTorch's "bilinear" mode performs trilinear interpolation.
    return F.grid_sample(padded, grid, mode="bilinear", padding_mode="border", align_corners=True)


class Trajectory(nn.Module):
    """Advect current profiles along a two-stage backward characteristic.

    Inputs are physical states at t and t−12 h. After five surface channels,
    profile groups are T, q, u, v, z, omega, each in ascending hPa order.
    Winds are east/north in m/s, omega is positive towards increasing pressure
    in Pa/s. Extrapolate linearly to t+12 h and t+6 h using only these inputs.
    Return [B, 6, levels, H, W] sampled at the inferred source at t. Vertical
    departures outside the pressure range use the closest boundary level.
    """
    def __init__(self, lat, width, levels):
        super().__init__()
        phi = _latitude(lat, width)
        levels = _coordinate(levels, "pressure")
        if levels[0] <= 0:
            raise ValueError("pressure must be positive in hPa")
        self.width = width
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("pressure", levels * 100, persistent=False)
        self.register_buffer("columns", torch.arange(width, dtype=torch.float64), persistent=False)

    def _trace(self, state, previous):
        batch, _, n, height, width = state.shape
        lat, pressure = self.phi.to(state), self.pressure.to(state)
        p = pressure.view(1, n, 1, 1)
        cols = self.columns.to(state)

        def grid(phi, dl, departure_p):
            # Last column is a copy of longitude 0, so interpolate across the seam.
            x = (cols + dl * (width / math.tau)).remainder(width) * (2 / width) - 1
            return torch.stack((x, _axis(phi, lat), _axis(departure_p, pressure)), -1)

        # Extrapolation commutes with sampling at a fixed midpoint. Prepare
        # only the three motion channels, once per batch, for that evaluation.
        motion = state.new_empty(batch, 3, n, height, width + 1)
        for j, k in enumerate((2, 3, 5)):
            motion[:, j, ..., :-1] = 1.5 * state[:, k] - 0.5 * previous[:, k]
            motion[:, j, ..., -1] = motion[:, j, ..., 0]
        padded = torch.cat((state, state[..., :1]), -1)
        out = torch.empty_like(state)
        block = max(1, 300_000 // (batch * n * width))
        for start in range(0, height, block):
            rows = slice(start, start + block)
            origin = lat[rows].view(1, 1, -1, 1)
            u, v, omega = (2*state[:, k, :, rows] - previous[:, k, :, rows] for k in (2, 3, 5))
            mid, dl = _backstep(origin, u, v, _STEP / 2)
            mid_grid = grid(mid, dl, p - (_STEP / 2) * omega)
            u, v, omega = _sample(motion, mid_grid).unbind(1)

            # Parallel transport the sampled vector into the arrival tangent
            # frame along the connecting great circle before the full step.
            angle = 2 * torch.atan2(((mid + origin)/2).sin() * (dl/2).sin(),
                                    ((mid - origin)/2).cos() * (dl/2).cos())
            c, s = angle.cos(), angle.sin()
            src, dl = _backstep(origin, c*u - s*v, s*u + c*v, _STEP)
            out[:, :, :, rows] = _sample(padded, grid(src, dl, p - _STEP * omega))
        return out

    def forward(self, now, previous):
        n = len(self.pressure)
        if (now.ndim != 4 or now.shape[1:] != (5 + 6*n, len(self.phi), self.width)
                or previous.shape != now.shape or previous.dtype != now.dtype
                or previous.device != now.device or now.dtype not in (torch.float32, torch.float64)):
            raise ValueError("expected matching physical states on the configured grid")
        x = now[:, 5:].unflatten(1, (6, n))
        old = previous[:, 5:].unflatten(1, (6, n))
        if x.numel() <= 10_000_000 or len(x) == 1:
            return self._trace(x, old)
        # Bound copies of global fields independently of the native batch size.
        result = torch.empty_like(x)
        for i in range(len(x)):
            result[i:i+1] = self._trace(x[i:i+1], old[i:i+1])
        return result
