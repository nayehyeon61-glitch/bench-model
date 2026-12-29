"""Four supervised, longitude-equivariant neural operators on latitude rings.

Real algebraic maps below are parametrizations, not penalty terms. All comparison
models have identical learned weights at initialization and identical widths.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("joint", "symmetry", "algebra", "free")
GROUPS = (12, 8, 10, 6)
STAGES = "ABCD"


def unit(x):
    # Resolve the singular parameter deterministically rather than emitting a zero vector.
    # Leave normal-sized inputs unchanged and prevent float32 overflow on large vectors.
    cap = math.sqrt(torch.finfo(x.dtype).max / (2 * x.shape[-1]))
    scale = x.abs().amax(-1, keepdim=True)
    x = x / torch.where(scale > cap, scale, torch.ones_like(scale))
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    base = torch.zeros_like(x)
    base[..., 0] = 1
    return torch.where(n > 1e-6, x / n.clamp_min(1e-6), base)


def veronese(x):
    a, b, c = x.unbind(-1)
    return torch.stack((a*a, a*b, a*c, b*b, b*c, c*c), -1)


def symmetric(i, x):
    """Three circles, S^5, RP^2 in projector coordinates, two 2-spheres."""
    if i == 0:
        return unit(x.unflatten(-1, (3, 2))).flatten(-2)
    if i == 1:
        return unit(x)
    if i == 2:
        return veronese(unit(x[..., :3] - x[..., 3:]))
    if i == 3:
        return unit(x.unflatten(-1, (2, 3))).flatten(-2)
    raise ValueError(i)


def algebraic(i, x):
    """Six coordinates per stage. Points may lie on the singular cone vertex."""
    a, b, c, d, e, f = x.tanh().unbind(-1)
    if i == 0:
        # Two rank-one binary quadrics, with separate positive scales.
        k, l = 1 + c / 2, 1 + f / 2
        return torch.stack((k*a*a, k*a*b, k*b*b, l*d*d, l*d*e, l*e*e), -1)
    if i == 1:
        return torch.stack((a*c, a*d, a*e, b*c, b*d, b*e), -1) * (1 + f[..., None] / 2)
    if i == 2:
        # 2x2 minors of [[1, a, b, c], [d, 1, e, f]] in lexicographic order.
        return torch.stack((1-a*d, e-b*d, f-c*d, a*e-b, a*f-c, b*f-c*e), -1)
    if i == 3:
        return veronese((x[..., :3] + x[..., 3:]).tanh())
    raise ValueError(i)


class RingKernel(nn.Module):
    """A learned complex Fourier multiplier along the entire latitude circle."""
    def __init__(self, channels=4, modes=96):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(channels, modes, 2) * 0.12)

    def forward(self, x):
        n = x.shape[1]
        z = torch.fft.rfft(x.transpose(1, 2).contiguous(), dim=-1)
        m = min(z.shape[-1], self.weight.shape[1])
        z = z[..., :m] * torch.view_as_complex(self.weight)[:, :m]
        return torch.fft.irfft(z, n=n, dim=-1).transpose(1, 2)


class Stage(nn.Module):
    def __init__(self, i, width, modes, variant):
        super().__init__()
        self.i, self.variant = i, variant
        self.lift = nn.Linear(width + GROUPS[i], width)
        self.wave = RingKernel(4, modes)
        self.map = nn.Linear(width + 4, 12)
        self.mix = nn.Linear(width + 4 + 12, width)
        self.readout = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, h, x):
        z = F.silu(self.lift(torch.cat((h, x), -1)))
        z = torch.cat((z, self.wave(z[..., :4])), -1)
        s, a = self.map(z).chunk(2, dim=-1)
        s = symmetric(self.i, s) if self.variant in ("joint", "symmetry") else s.tanh()
        a = algebraic(self.i, a) if self.variant in ("joint", "algebra") else a.tanh()
        h = h + F.silu(self.mix(torch.cat((z, s, a), -1)))
        return h, self.readout(h)


class QuarterFNO(nn.Module):
    """Input [rings, longitudes, features], output [4, rings, longitudes, 2].

    Each pair gives forecast temperature increment and standard deviation in K.
    Only the features already introduced up to the current stage can affect its head.
    """
    def __init__(self, variant="joint", width=20, modes=96):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.width = width
        self.blocks = nn.ModuleList(Stage(i, width, modes, variant) for i in range(4))

    def forward(self, features):
        h = features.new_zeros((*features.shape[:-1], self.width))
        # Reversal of part of the last 12-hour temperature change, common to all heads.
        prior = -0.55 * (features[..., 1] * 5)
        out = []
        for block, x in zip(self.blocks, features.split(GROUPS, dim=-1)):
            h, raw = block(h, x)
            out.append(torch.stack((prior + 3 * raw[..., 0],
                                    0.04 + 2 * F.softplus(raw[..., 1])), -1))
        return torch.stack(out)


def gaussian_loss(forecast, target):
    """Analytic CRPS, averaged separately for each supervised stage."""
    mean, sd = forecast.unbind(-1)
    z = (target - mean) / sd
    point = sd * (z * torch.erf(z / math.sqrt(2)) +
                  math.sqrt(2 / math.pi) * torch.exp(-0.5 * z.square()) - 1 / math.sqrt(math.pi))
    return point.mean((1, 2))
