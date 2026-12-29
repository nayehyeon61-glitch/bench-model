"""The dynamical core and the network that reads its forecast."""
import argparse
import json
import math
from copy import deepcopy

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, dynamics, train
from aerofno.v3.codec import transform
from aerofno.v3.data import C, LEVELS, Archive, channels, clock
from aerofno.v3.dynamics import GAS, RADIUS, SPIN, Core
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure
from aerofno.v3.train import validate_config

H, W = 16, 32
LAT, LON = (np.arange(H) + .5) * 180 / H - 90, np.arange(W) * 360 / W
PHI, LAM = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing='ij')


@pytest.fixture(scope='module')
def flat():
    return Core(LAT, W, np.zeros((H, W)), 10, 1800)


def atmosphere(temperature=280., wind=0., vapour=0.):
    """An isothermal atmosphere over flat ground, turning like a solid body in gradient wind balance."""
    surface = np.log(1e5) - (SPIN * RADIUS * wind + wind**2 / 2) * np.sin(PHI)**2 / (GAS * temperature)
    x = torch.zeros(1, C, H, W, dtype=torch.float64)
    x[:, 0], x[:, 1] = temperature, torch.from_numpy(np.exp(surface))
    x[:, 5:18] = temperature
    x[:, 18:31] = torch.as_tensor(vapour)
    x[:, 2] = x[:, 31:44] = torch.from_numpy(wind * np.cos(PHI))
    x[:, 57:70] = torch.from_numpy(GAS * temperature * (surface - np.log(100. * np.array(LEVELS))[:, None, None]))
    return x.float()


def test_transforms_return_fields_that_the_truncation_resolves(flat):
    rng = np.random.default_rng(0)
    waves = torch.zeros(11, 3, 2, 11)
    for m in range(11):
        waves[m, :, :, m:] = torch.from_numpy(rng.standard_normal((3, 2, 11 - m)))
    waves[0, :, 1] = 0
    # On the grid of the analyses and on the Gaussian grid of the core.
    for there, back, width in ((flat.synthesis_out, flat.fit, W), (flat.synthesis, flat.analysis, flat.columns)):
        field = flat._grid(flat._times(waves, there), width)
        torch.testing.assert_close(flat._times(flat._waves(field), back), waves, atol=1e-4, rtol=1e-4)
    # Winds give their vorticity and divergence back. A constant has neither.
    waves[0, :, :, 0] = 0
    spin, spread = waves[:, :1], waves[:, 1:2]
    u, v = flat._winds(spin, spread, flat.east, flat.north, flat.columns)
    for found, given in zip(flat._curl_and_divergence(flat._waves(u), flat._waves(v)), (spin, spread)):
        torch.testing.assert_close(found, given, atol=1e-4, rtol=1e-4)


def test_an_atmosphere_in_balance_stays_as_it_is(flat):
    for wind in (0., 30.):
        now = atmosphere(wind=wind)
        change = (flat(now) - now)[0]
        assert change[5:18].abs().max() < .05  # K
        assert change[31:57].abs().max() < .15  # m/s
        assert change[57:70].abs().max() < 15  # m2/s2, 1.5 m
        assert change[70:].abs().max() < .02  # Pa/s
        assert change[1].abs().max() < 20  # Pa


def test_the_ground_slows_the_wind_near_it():
    rough, now = Core(LAT, W, np.zeros((H, W)), 10, 1800, 86400), atmosphere(wind=10.)
    before, after = now[0, 31:44, 6:10].mean((1, 2)), rough(now)[0, 31:44, 6:10].mean((1, 2))
    left = after / before
    assert (left[:LEVELS.index(600)] - 1).abs().max() < .02
    assert left[-1] < left[LEVELS.index(850)] < .95
    # A day is the time scale of the lowest layer. The pressure field pushes the wind on.
    assert math.exp(-.5) < left[-1] < .75


def test_the_wind_carries_vapour_around_the_globe(flat):
    wind, angle = 40., 3 * LAM
    pattern = lambda shift: 1e-4 * (1 + .5 * np.cos(angle - shift) * np.cos(PHI)**3)
    after = flat(atmosphere(wind=wind, vapour=pattern(0.)))[0, 18:31]
    turned = torch.from_numpy(pattern(3 * wind / RADIUS * 12 * 3600)).float()
    still = torch.from_numpy(pattern(0.)).float()
    # Away from the uppermost level, whose layer the core does not resolve.
    error = (after[1:] - turned).abs().mean()
    assert error < .1 * (turned - still).abs().mean()


def test_vapour_near_saturation_falls_as_rain_and_warms(flat):
    limit = dynamics.saturation(torch.tensor(280.), 100. * torch.tensor(LEVELS))[0].numpy()
    wet = np.where(np.array(LEVELS) >= 700, limit, 0)[:, None, None] * np.exp(-8 * (PHI**2 + (LAM - math.pi)**2))
    now = atmosphere(vapour=wet)
    change = (flat(now) - now)[0]
    here = H // 2, W // 2
    assert change[4][here] > .001 and change[4, -1, 0] < 1e-5
    assert change[18 + LEVELS.index(850)][here] < 0
    # What the columns lose is what falls, and its latent heat stays in the air.
    start = flat._begin(*(now[:, i:i + 13] for i in (5, 18, 31, 44, 57)))
    end, _, water = flat._integrate(start)
    weight = torch.from_numpy(np.polynomial.legendre.leggauss(flat.rows)[1])[:, None]

    def contents(state):
        """Vapour in kg/m2 and dry enthalpy over latent heat, as means over the globe."""
        t, q, log_p = (flat._grid(flat._times(state[:, part], flat.synthesis), flat.columns).double()
                       for part in (slice(26, 39), slice(39, 52), slice(52, 53)))
        mass = flat.thick * log_p.exp() / dynamics.GRAVITY * weight
        return float((q * mass).sum(0).mean()), float((t / (1 + .608 * q) * mass).sum(0).mean()) / dynamics.LATENT

    (vapour, heat), (less, more) = contents(start), contents(end)
    fallen = float((water[0] * weight).mean())
    assert vapour - less == pytest.approx(fallen, rel=.1)
    assert more - heat == pytest.approx(fallen, rel=.1)


def test_a_member_does_not_depend_on_the_others(flat):
    calm, windy = atmosphere(wind=20.), atmosphere(wind=-10., vapour=1e-3)
    wild = atmosphere(wind=20.)
    wild[:, 31:44] *= 100
    together = flat(torch.cat((calm, wild, windy)))
    torch.testing.assert_close(together[:1], flat(calm), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(together[2:], flat(windy), rtol=1e-4, atol=1e-4)
    # Winds of 2000 m/s are beyond the time step. The core then forecasts no change.
    assert torch.equal(together[1:2], wild)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_core_gives_the_same_forecast_on_each_device(flat, device):
    now = atmosphere(wind=20., vapour=1e-3 * (1 + np.cos(LAM)))
    expected = flat(now)
    actual = deepcopy(flat).to(device)(now.to(device))
    assert actual.device.type == device
    change = (expected - now).flatten(2).abs().amax(-1)[0]
    assert ((actual.cpu() - expected).flatten(2).abs().amax(-1)[0] <= .01 * change + 1e-3 * now.abs().amax((0, 2, 3))).all()


@pytest.mark.parametrize('bad', [dict(truncation=1), dict(truncation=16), dict(truncation=2.), dict(step=7000),
                                 dict(step=1700), dict(drag=60), dict(drag=-1), dict(drag=math.inf),
                                 dict(height=np.zeros((H, 3)))])
def test_core_rejects_what_it_cannot_resolve(bad):
    with pytest.raises(ValueError):
        Core(LAT, W, **{**dict(height=np.zeros((H, W)), truncation=10, step=1800), **bad})


@pytest.fixture
def weather(tmp_path, tiny):
    """Eight analyses of a disturbed jet that a core integrates, and a network that reads such a core."""
    cfg = deepcopy(tiny[2])
    cfg['architecture'].update(propagator_modes=2, local_components=2, cell_components=2, cell_around=1,
                               core_truncation=5, core_step=3600)
    validate_config(cfg)
    h, w = 8, 16
    lat, lon = (np.arange(h) + .5) * 180 / h - 90, np.arange(w) * 360 / w
    core = Core(lat, w, np.zeros((h, w)), 5, 3600)
    now = atmosphere(wind=25., vapour=1e-3)[:, :, ::2, ::2].repeat(2, 1, 1, 1)
    now = now + torch.randn(now.shape, generator=torch.Generator().manual_seed(0)) * now.std((0, 2, 3), keepdim=True) * .02
    frames = [now[:1]]
    for _ in range(7):
        frames.append(core(frames[-1]))
    states = torch.cat(frames)
    times = np.datetime64('2018-01-01T00', 'h') + np.arange(8) * np.timedelta64(12, 'h')
    names, units = channels()
    root = tmp_path / 'weather'
    root.mkdir()
    np.savez(root / 'coords.npz', time=times, names=names, units=units, levels=LEVELS, lat=lat, lon=lon)
    np.save(root / 'state.npy', states.numpy())
    seen = transform(states)
    stats = dict(background=seen.mean((0, 2, 3))[:, None, None], rho=torch.full((C, 1, 1), .9),
                 scale=seen.std((0, 2, 3)).clamp_min(1e-3)[:, None, None])
    regions = torch.zeros(h, w, 12)
    regions[..., 7] = 1.

    def build(**extra):
        torch.manual_seed(0)
        return SphereForecast({**cfg['architecture'], **extra}, lat, lon, torch.zeros(6, h, w), regions, stats)

    return build, root, cfg


def test_a_network_with_a_core_starts_as_without_it_and_uses_it_once_fitted(weather, tmp_path):
    build, root, cfg = weather
    data = Archive(root)
    old, now, after = data.batch([3], 1)[0].unbind(1)
    calendar = clock(data.time[2:5])[None]
    plain, net = build(core_truncation=0).eval(), build().eval()
    assert set(net.state_dict()) - set(plain.state_dict()) == {'drift', 'advice.weight', 'advice.A', 'advice.B'}
    noise = Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()
    with torch.no_grad():
        torch.testing.assert_close(net(old, now, calendar, 1, noise)[0], plain(old, now, calendar, 1, noise)[0])
        # Here the core made the analyses, so its forecast is the truth, up to the drift.
        ahead = net.core(now)
        torch.testing.assert_close(ahead, after)
        net.drift[0] = .5
        torch.testing.assert_close(net.outlook(now, calendar), net.encode(after, calendar[:, 2]) - .5)
        # A regression that adds the whole gap reproduces that forecast.
        last = net.local.weight1
        last[:, -(C + 16):-16] = torch.eye(C)
        torch.testing.assert_close(net.first_guess(old, now, calendar), net.outlook(now, calendar))
        last.mul_(.5)
        half = net.first_guess(old, now, calendar)
        net.cells.weight.normal_(std=.01)
        assert not torch.equal(net.first_guess(old, now, calendar), half)
        # The network is told about the rest of the gap.
        before = net(old, now, calendar, 1, noise)[0]
        net.advice.weight.normal_(std=.1)
        told = net(old, now, calendar, 1, noise)[0]
        assert not torch.equal(told, before)
        # A forecast of the core that is known already gives the same result.
        torch.testing.assert_close(net(old, now, calendar, 1, noise, ahead=ahead)[0], told)
    checkpoint.save(tmp_path / 'net.pt', net, cfg, {})
    restored, _ = checkpoint.load(tmp_path / 'net.pt')
    with torch.no_grad():
        torch.testing.assert_close(restored(old, now, calendar, 1, noise)[0], told)
    with pytest.raises(ValueError, match='local_components'):
        build(local_components=0, cell_components=0)


def test_stored_forecasts_replace_the_first_run_of_the_core(weather, monkeypatch):
    build, root, cfg = weather
    net, data = build(), Archive(root)
    with torch.no_grad():
        net.local.weight0.normal_(std=.001)
    configure(net.train(), 'joint')

    def train():
        net.zero_grad()
        terms, _ = rollout(net, data, [1, 4], 2, cfg, Physics(LEVELS), generator=torch.Generator().manual_seed(1))
        return float(terms['crps']), net.advice.weight.grad.clone()

    live, gradient = train()
    assert gradient.abs().sum() > 0
    with monkeypatch.context() as full:
        full.setattr(dynamics.shutil, 'disk_usage', lambda _: argparse.Namespace(free=1000))
        with pytest.raises(OSError, match='free'):
            dynamics.write(net.core, data, root, data.time[0], data.time[3], 2)
    data = Archive(root)
    dynamics.write(net.core, data, root, data.time[0], data.time[3], 2)
    data = Archive(root)
    dynamics.check(net.core, data)
    assert data.stored_outlook([0, 2]) is not None and data.stored_outlook([2, 3]) is None
    calls = []
    core = net.core.forward
    monkeypatch.setattr(net.core, 'forward', lambda now, finer=None: calls.append(len(now)) or core(now, finer))
    # Continue where the first run stopped.
    dynamics.write(net.core, data, root, data.time[0], data.time[7], 2)
    assert calls == [2, 2, 1]
    data = Archive(root)
    torch.testing.assert_close(data.stored_outlook([5]), core(torch.from_numpy(data.state[[5]])))
    calls.clear()
    stored, same = train()
    # Two cases with two members each: only the second step runs the core.
    assert calls == [4]
    assert stored == pytest.approx(live, rel=1e-5)
    torch.testing.assert_close(same, gradient, rtol=1e-3, atol=1e-5)
    settings = json.loads((root / 'outlook.json').read_text())
    # Files of the first version of the core do not name what it lacked.
    first = {k: v for k, v in settings.items() if k not in ('drag', 'calm', 'courant', 'start')}
    (root / 'outlook.json').write_text(json.dumps(first))
    dynamics.check(net.core, Archive(root))
    (root / 'outlook.json').write_text(json.dumps(dict(settings, step=1800.)))
    with pytest.raises(ValueError, match='another core'):
        dynamics.check(net.core, Archive(root))


def test_a_trained_network_can_get_a_core(weather, tmp_path, monkeypatch):
    build, root, cfg = weather
    net = build(core_truncation=0)
    rng = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for value in (net.guess.modes, net.local.weight0, net.cells.weight, net.hint.weight, net.lift.B):
            value.normal_(std=.01, generator=rng)
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-03T00', stop='2018-01-04T12')
    cfg['forecast']['steps'] = 1
    cfg['training'].update(validation_cases=1, batch=1, curriculum=[dict(steps=1, updates=1)], extend_knots=True)
    checkpoint.save(tmp_path / 'base.pt', net, dict(cfg, architecture=net.arch), {})
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg))
    fitted = []

    def fit(part):
        def stand_in(twin, archive, ids, count):
            fitted.append(part)
            if part == 'drift':
                # The network is the old one, around regressions that start again at zero.
                torch.testing.assert_close(twin.lift.weight, net.lift.weight, rtol=0, atol=0)
                torch.testing.assert_close(twin.guess.modes, net.guess.modes, rtol=0, atol=0)
                assert not twin.local.weight0.any() and not twin.advice.weight.any()
                return torch.full_like(twin.drift, .1)
            module = getattr(twin, part)
            names = ('axes', 'weight') if part == 'cells' else ('axes', 'weight0', 'weight1')
            return dict(spread=twin.prior * .5, **{k: getattr(module, k).clone() for k in names}), dict(part=part)
        return stand_in

    monkeypatch.setattr(train.dynamics, 'fit_drift', fit('drift'))
    monkeypatch.setattr(train.local, 'fit', fit('local'))
    monkeypatch.setattr(train.cells, 'fit', fit('cells'))
    args = dict(data=root, config=config, grid=None, atlas=None, relief=None, fine=None, focus=None, fit_only=False, mode='joint',
                device='cpu', tf32=False, readers=2, resume=False, save_every=1, rehearse=None, network=1)
    train.run(argparse.Namespace(**args, out=tmp_path / 'with_core', base=tmp_path / 'base.pt'))
    assert fitted == ['drift', 'local', 'cells']
    result = checkpoint.load(tmp_path / 'with_core' / 'model.pt')[0]
    assert (result.drift == .1).all()
    torch.testing.assert_close(result.prior, net.prior * .25)
    # The next run on that model keeps its first guess.
    train.run(argparse.Namespace(**args, out=tmp_path / 'next', base=tmp_path / 'with_core' / 'model.pt'))
    assert len(fitted) == 3
    # The first guess alone can be fitted, for several trainings from the same start.
    train.run(argparse.Namespace(**dict(args, fit_only=True), out=tmp_path / 'start', base=tmp_path / 'base.pt'))
    assert len(fitted) == 6 and not (tmp_path / 'start' / 'history.jsonl').exists()
    start, stored = checkpoint.load(tmp_path / 'start' / 'model.pt')
    torch.testing.assert_close(start.lift.weight, net.lift.weight, rtol=0, atol=0)
    torch.testing.assert_close(start.prior, result.prior, rtol=0, atol=0)
    # What longer rollouts taught the network belonged to the old first guess.
    assert (start.lift.B == net.lift.B[:1]).all()
    assert stored['architecture'] == start.arch and stored['training'] == cfg['training']
    with pytest.raises(ValueError, match='--fit-only'):
        train.run(argparse.Namespace(**dict(args, fit_only=True), out=tmp_path / 'never', base=None))
    with pytest.raises(ValueError, match='adapter keeps'):
        train.run(argparse.Namespace(**dict(args, mode='lora'), out=tmp_path / 'adapter', base=tmp_path / 'base.pt'))
    # Another core may follow the first one, but nothing else may be new.
    other = checkpoint.with_core(result, dict(result.arch, core_step=1800))
    assert other.core.step == 1800
    torch.testing.assert_close(other.advice.weight, result.advice.weight, rtol=0, atol=0)
    for before, arch in ((net, dict(result.arch, width=16)), (net, net.arch)):
        with pytest.raises(ValueError, match='architecture differ'):
            checkpoint.with_core(before, arch)
