"""Where the flow makes turbulence and chaos, and short steps for the scales that live shortly.

Signs reads from a state, by formulas of weather dynamics, how active each of
the processes is that make waves and eddies in a cell of the globe. The
Generator (experts.py) gets these signs, so the network that it makes for a
cell can depend on the process at work there, and hidden units that divide
(growth.py) can part by process.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..atlas_sphere import _backstep, _harmonics
from .data import LEVELS
from .local import geocyclic

RADIUS, SPIN, GRAVITY, GAS, KAPPA = 6.371e6, 7.292e-5, 9.80665, 287.05, 2 / 7
EKMAN_DEPTH = 1000.  # m, of the layer that the friction of the ground reaches
GROUPS = dict(T=5, q=18, u=31, v=44, z=57, w=70)


class Signs(nn.Module):
    """Nine signs [B,9,H,W] of a physical state [B,83,H,W], each divided by its usual size.

    ekman         vertical motion that friction makes at the top of the Ekman layer: depth / 2 pi times the vorticity
    shear         eddy exchange near the ground: shear between 1000 and 850 hPa times 1 / (1 + Ri) in stable and
                  sqrt(1 - 16 Ri) in unstable air, with Ri the Richardson number of that layer
    waves_aloft   divergence at 200 hPa. Balanced flow has little, gravity waves and convection have much
    waves_below   the same at 850 hPa
    mountains     wind across the slope of the ground times the stability: the source of mountain waves
    baroclinic    growth rate of the fastest baroclinic wave, 0.31 f shear / N (Eady)
    rossby        advection of absolute vorticity at 300 hPa, which moves Rossby waves
    stretching    rate at which neighbouring air parts at 500 hPa, the local Liapunov exponent of the resolved flow
    convective    equivalent potential temperature at 850 hPa less its saturation value at 500 hPa

    Horizontal derivatives are differences over the two neighbouring cells.
    A forecast that went astray still gets finite signs: temperature, humidity
    and the depth of a layer are kept within what the atmosphere can have.
    """
    NAMES = ('ekman', 'shear', 'waves_aloft', 'waves_below', 'mountains', 'baroclinic', 'rossby', 'stretching', 'convective')
    SIZE = (2e-3, 5e-4, 6e-6, 4e-6, 2.5e-5, 4e-6, 8e-10, 6e-6, 10.)

    def __init__(self, lat, width, height):
        """height [H,W] of the surface in metres."""
        super().__init__()
        phi = torch.as_tensor(lat, dtype=torch.float64).deg2rad()
        rows = len(phi)
        if rows * 2 != width or not torch.allclose(phi.diff(), torch.tensor(math.pi / rows, dtype=torch.float64)):
            raise ValueError('The signs need rows of cells between the poles, two columns per row')
        self.width = width
        for name, value in (('bend', phi.tan() / RADIUS), ('coriolis', 2 * SPIN * phi.sin()),
                            ('per_row', torch.full((1,), rows / (2 * math.pi * RADIUS))),
                            ('per_column', width / (4 * math.pi * RADIUS * phi.cos()))):
            self.register_buffer(name, value.float()[:, None], persistent=False)
        self.register_buffer('size', torch.tensor(self.SIZE)[:, None, None], persistent=False)
        height = torch.as_tensor(height, dtype=torch.float32)
        self.register_buffer('slope', torch.stack((self.east(height), self.north(height))), persistent=False)

    def east(self, x):
        return (x.roll(-1, -1) - x.roll(1, -1)) * self.per_column

    def north(self, x, sign=1):
        """Beyond a pole the opposite meridian continues. The components of a vector change their sign there."""
        half = self.width // 2
        x = torch.cat((sign * x[..., :1, :].roll(half, -1), x, sign * x[..., -1:, :].roll(half, -1)), -2)
        return (x[..., 2:, :] - x[..., :-2, :]) * self.per_row

    def forward(self, state):
        def at(name, level):
            return state[:, GROUPS[name] + LEVELS.index(level)]

        def temperature(level):
            return at('T', level).clamp(150, 350)

        def potential(level):
            return temperature(level) * (1000 / level)**KAPPA

        def stability(low, high):
            """Square of the buoyancy frequency between two levels."""
            depth = ((at('z', high) - at('z', low)) / GRAVITY).clamp_min(100)
            return GRAVITY / potential(low) * (potential(high) - potential(low)) / depth, depth

        def shear(low, high, depth):
            return torch.hypot(at('u', high) - at('u', low), at('v', high) - at('v', low)) / depth

        def motion(level):
            """Vorticity, divergence, stretching and shearing deformation. The meridians are not parallel."""
            u, v = at('u', level), at('v', level)
            ux, vx, uy, vy = self.east(u), self.east(v), self.north(u, -1), self.north(v, -1)
            u, v = u * self.bend, v * self.bend
            return vx - uy + u, ux + vy - v, ux - vy - v, vx + uy + u

        def moist(level, humidity):
            return potential(level) * (2.5e6 * humidity.clamp(0, .05) / (1004.6 * temperature(level))).exp()

        def saturated(level):
            t = temperature(level)
            vapour = 611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp()
            return .622 * vapour / (100 * level - .378 * vapour)

        def along(level, slope):
            return at('u', level) * slope[0] + at('v', level) * slope[1]

        ekman = EKMAN_DEPTH / (2 * math.pi) * motion(925)[0] * self.coriolis.sign()
        n2, depth = stability(1000, 850)
        rate = shear(1000, 850, depth)
        ri = n2 / rate.square().clamp_min(1e-8)
        mixing = rate * torch.where(ri > 0, 1 / (1 + ri.clamp_min(0)), (1 - 16 * ri.clamp_max(0)).clamp_max(100).sqrt())
        mountains = along(850, self.slope) * stability(850, 700)[0].clamp_min(0).sqrt()
        n2, depth = stability(850, 500)
        baroclinic = .31 * self.coriolis.abs() * shear(850, 500, depth) / n2.clamp_min(1e-6).sqrt()
        total = motion(300)[0] + self.coriolis
        rossby = -along(300, (self.east(total), self.north(total)))
        spin, _, stretch, strain = motion(500)
        stretching = .5 * (stretch.square() + strain.square() - spin.square()).clamp_min(0).sqrt()
        convective = moist(850, at('q', 850)) - moist(500, saturated(500))
        signs = torch.stack((ekman, mixing, motion(200)[1], motion(850)[1], mountains, baroclinic, rossby, stretching,
                             convective), 1)
        return (signs / self.size).clamp(-5, 5)


def sunshine(calendar, latitude, longitude, hours):
    """Cosine of the zenith angle of the sun [B,H,W], zero at night, `hours` after the time of the calendar terms [B,8].

    latitude [H,1] is in radians, longitude [W] in degrees.
    """
    year = calendar[:, 1:3]
    # The sun is lowest over the south, at -23.44 degrees, ten days before the new year.
    shift = 2 * math.pi * 10 / 365
    declination = -math.radians(23.44) * (year[:, 1] * math.cos(shift) - year[:, 0] * math.sin(shift))
    utc = 6 * (1 - calendar[:, 5]) + hours
    angle = torch.deg2rad(longitude + 15 * (utc[:, None] - 12))[:, None]
    tilt = declination[:, None, None]
    return (latitude.sin() * tilt.sin() + latitude.cos() * tilt.cos() * angle.cos()).clamp_min(0)


class Eddies(nn.Module):
    """Small scales of the latent field, carried through the 12 hours in short steps.

    The network forecasts 12 hours in one step. The large scales keep their
    shape for days, but the smallest waves of a 5.6 degree grid only for 10 to
    15 hours (see `lifetimes`). They move, decay and rain within the step.
    Short steps for all scales would harm the large ones, whose errors then
    add up over more steps. So only what lies beyond total wavenumber
    `degree` takes them.

    In each of the `steps` the wind carries the eddies on, bent from its
    present to its expected value. They decay, each channel at a rate of its
    own. Then a small network, the same in all steps, lets them react with
    their neighbours, with the latent field around them and with the height
    of the sun. The later stages are told where the eddies ended, and what
    they were on average at every place: rain, for one, falls on the way.
    That starts at zero.
    """
    CARRIERS = (925, 700, 500, 250)  # hPa, the winds that carry a quarter of the channels each
    PAD = 2

    def __init__(self, lat, lon, latent, channels, steps, degree, poles, linear):
        super().__init__()
        lat = torch.as_tensor(lat, dtype=torch.float64)
        phi = lat.deg2rad()
        rows, width = len(lat), len(lon)
        if channels % len(self.CARRIERS) or 12 % steps or not 0 <= degree < min(rows, width // 2):
            raise ValueError('Expected a multiple of four channels, steps that divide 12 hours and a resolved degree')
        self.channels, self.steps, self.poles = channels, steps, poles
        self.take = linear(latent, 2 * channels, bias=False)
        self.near = nn.Conv2d(channels, channels, 3, groups=channels, bias=False)
        hidden = 2 * channels
        self.up = nn.Linear(3 * channels + 1, hidden)
        self.down = nn.Linear(hidden, channels)
        nn.init.normal_(self.down.weight, std=.1 / math.sqrt(hidden))
        nn.init.zeros_(self.down.bias)
        # From six hours to four days.
        self.rate = nn.Parameter(-torch.logspace(math.log10(6), math.log10(96), channels // 4).repeat(4).log())
        self.give = linear(2 * channels, latent, bias=False)
        nn.init.zeros_(self.give.weight)
        basis, analysis = _harmonics(phi, degree)
        for name, value in (('phi', phi[:, None]), ('longitude', torch.as_tensor(lon, dtype=torch.float64)),
                            ('columns', torch.arange(width)), ('smooth', basis.mT @ analysis)):
            self.register_buffer(name, value.float(), persistent=False)
        self.size = rows, width
        self.first, self.spacing = float(phi[0]), float(phi[1] - phi[0])

    def small(self, x):
        """The part of [B,C,H,W] beyond the degree of the filter."""
        waves = torch.fft.rfft(x, dim=-1, norm='forward')
        few = torch.view_as_real(waves[..., :len(self.smooth)].contiguous())
        few = torch.view_as_complex(torch.einsum('mij,bcjmr->bcimr', self.smooth, few).contiguous())
        return x - torch.fft.irfft(few, n=x.shape[-1], dim=-1, norm='forward')

    def carry(self, x, u, v):
        """The channels [B,C,H,W] at the places from which the winds [B,4,H,W] come in one step."""
        b, _, h, w = x.shape
        phi, dl = _backstep(self.phi, u, v, 12 * 3600 / self.steps)
        row = (phi - self.first) / self.spacing + self.PAD
        column = (self.columns + dl * (w / (2 * math.pi))).remainder(w) + self.PAD
        # Column w is column 0 again. The padding holds it.
        grid = torch.stack((column * 2 / (w + 2 * self.PAD - 1) - 1, row * 2 / (h + 2 * self.PAD - 1) - 1), -1)
        padded = geocyclic(x, self.PAD, self.poles)
        carried = F.grid_sample(padded.reshape(b * u.shape[1], -1, *padded.shape[2:]), grid.flatten(0, 1),
                                mode='bicubic', padding_mode='border', align_corners=True)
        return carried.view_as(x)

    def forward(self, h, now, expected, calendar, lead):
        """What to add to the latent field h [B,H,W,D].

        now and expected are the physical states [B,83,H,W] at the start and,
        as the first guess has it, at the end. calendar [B,8] belongs to the start.
        """
        with torch.autocast(h.device.type, enabled=False):
            eddies, around = self.take(h.float(), lead).permute(0, 3, 1, 2).chunk(2, 1)
            eddies = self.small(eddies)
            around = around.permute(0, 2, 3, 1)
            level = [LEVELS.index(p) for p in self.CARRIERS]
            wind = [torch.stack([s[:, [GROUPS[k] + i for i in level]] for k in 'uv']).detach().float()
                    for s in (now, expected)]
            keep = (-12 / self.steps * self.rate.exp())[:, None, None].exp()
            mean = 0.
            for k in range(self.steps):
                middle = (k + .5) / self.steps
                eddies = self.carry(eddies, *torch.lerp(*wind, middle)) * keep
                sun = sunshine(calendar.float(), self.phi, self.longitude, 12 * middle)[..., None]
                near = self.near(geocyclic(eddies, 1, self.poles)).permute(0, 2, 3, 1)
                met = torch.cat((eddies.permute(0, 2, 3, 1), near, around, sun), -1)
                eddies = eddies + self.down(F.silu(self.up(met))).permute(0, 3, 1, 2)
                mean = mean + eddies / self.steps
            return self.give(torch.cat((eddies, mean), 1).permute(0, 2, 3, 1), lead)


@torch.no_grad()
def lifetimes(net, archive, ids):
    """How long the anomalies of every total wavenumber live, in hours, from the analyses `ids` and those 12 h later.

    A scale whose correlation over 12 hours is r lives for -12 / ln r hours.
    All variables count alike, in units of their spread.
    """
    rows, width = net.shape
    degree = min(rows, width // 2) - 1
    _, analysis = _harmonics(net.latitude.cpu().deg2rad(), degree)
    analysis = analysis.float()
    orders = torch.full((degree + 1,), 2.)
    orders[0] = 1.
    product = torch.zeros(3, degree + 1, dtype=torch.float64)
    for i in ids:
        frames, phases, _ = archive.batch([i], 1)
        waves = [torch.fft.rfft(net.encode(frames[:, k].to(net.area.device), phases[:, k].to(net.area.device))[0].cpu(),
                                dim=-1, norm='forward')[..., :degree + 1] for k in (1, 2)]
        a, b = (torch.einsum('mlh,chmr->cmlr', analysis, torch.view_as_real(w)) for w in waves)
        for k, (x, y) in enumerate(((a, b), (a, a), (b, b))):
            product[k] += torch.einsum('cmlr,cmlr,m->l', x, y, orders)
    r = product[0] / (product[1] * product[2]).sqrt()
    return -12 / r.clamp(1e-3, 1 - 1e-6).log()


def division(hours, long=24., kept=2 / 3):
    """Settings of Eddies for scales that live for the given hours, by total wavenumber.

    Scales that live for less than `long` hours, two steps of the network,
    take short steps. Over one of them the shortest-lived scale keeps a
    correlation of at least `kept`.
    """
    short = (hours < long).nonzero().flatten()
    if not len(short):
        raise ValueError('All scales outlive two steps of the network. None needs shorter ones')
    first = int(short[0])
    loss = 12 / float(hours[first:].min())
    steps = next(n for n in (2, 3, 4, 6, 12) if n == 12 or math.exp(-loss / n) >= kept)
    return dict(eddy_steps=steps, eddy_degree=max(0, first - 1))
