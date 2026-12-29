"""The signs of the processes that make turbulence, and short steps for the scales that live shortly."""
import json
import math
import sys
from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, controller, growth, turbulence
from aerofno.v3.data import C, LEVELS, clock
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import TimeLinear, configure
from aerofno.v3.train import prepare, update, validate_config
from aerofno.v3.turbulence import GRAVITY, KAPPA, RADIUS, SPIN, Eddies, Signs, division, lifetimes, sunshine

ROWS, WIDTH = 32, 64
LAT = (np.arange(ROWS) + .5) * 180 / ROWS - 90
LON = np.arange(WIDTH) * 360 / WIDTH
linear = partial(TimeLinear, rank=2, alpha=2., knot_hours=[12, 360])


def resting(rows=ROWS):
    """A dry atmosphere at rest with a uniform buoyancy frequency of about 0.01 per second."""
    x = torch.zeros(1, C, rows, 2 * rows)
    x[:, 0], x[:, 1] = 288, 101325
    height = -7500 * torch.tensor(LEVELS).div(1000).log()
    potential = 290 * (1e-4 * height / GRAVITY).exp()
    x[0, 5:18] = (potential * (torch.tensor(LEVELS) / 1000)**KAPPA)[:, None, None]
    x[0, 57:70] = (GRAVITY * height)[:, None, None]
    return x


def names(signs, state):
    found = signs(state)[0] * signs.size
    return dict(zip(Signs.NAMES, found))


def compass():
    """Unit vectors [3,H,W] to the place itself, to the east and to the north."""
    phi, lam = torch.from_numpy(LAT).float().deg2rad()[:, None], torch.from_numpy(LON).float().deg2rad()
    ones = torch.ones(ROWS, WIDTH)
    return (torch.stack((phi.cos() * lam.cos(), phi.cos() * lam.sin(), phi.sin() * ones)),
            torch.stack((-lam.sin() * ones, lam.cos() * ones, 0 * ones)),
            torch.stack((-phi.sin() * lam.cos(), -phi.sin() * lam.sin(), phi.cos() * ones)))


def rotation(axis, rate):
    """Wind [H,W] to the east and to the north of an atmosphere that turns around an axis as a whole."""
    place, east, north = compass()
    speed = rate * RADIUS * torch.linalg.cross(torch.tensor(axis)[:, None, None].expand_as(place), place, dim=0)
    return (speed * east).sum(0), (speed * north).sum(0)


@pytest.mark.parametrize('axis', [(0., 0., 1.), (1., 0., 0.), (.6, 0., -.8)])
def test_a_rotating_atmosphere_has_the_ekman_pumping_of_its_vorticity_and_nothing_else(axis):
    x, omega, place = resting(), 5e-6, compass()[0]
    x[:, 31:44], x[:, 44:57] = rotation(axis, omega)
    found = names(Signs(LAT, WIDTH, torch.zeros(ROWS, WIDTH)), x)
    vorticity = 2 * omega * torch.einsum('c,chw->hw', torch.tensor(axis), place)
    want = turbulence.EKMAN_DEPTH / (2 * math.pi) * vorticity * place[2].sign()
    torch.testing.assert_close(found['ekman'], want, rtol=.02, atol=.02 * float(want.abs().max()))
    for name in ('waves_aloft', 'waves_below', 'stretching', 'mountains', 'baroclinic', 'shear'):
        assert found[name].abs().max() < .05 * Signs.SIZE[Signs.NAMES.index(name)], name


def test_shear_makes_baroclinic_waves_and_turbulence_that_stable_air_holds_back():
    x = resting()
    height = x[0, 57:70, 0, 0] / GRAVITY
    x[0, 31:44] = (3e-3 * height)[:, None, None]
    signs = Signs(LAT, WIDTH, torch.zeros(ROWS, WIDTH))
    found = names(signs, x)
    coriolis = 2 * SPIN * np.abs(np.sin(np.deg2rad(LAT)))
    # The buoyancy frequency is 0.01 per second between any two levels, to the accuracy of the logarithm.
    np.testing.assert_allclose(found['baroclinic'][:, 0], .31 * coriolis * 3e-3 / .01, rtol=.05)
    richardson = 1e-4 / 3e-3**2
    np.testing.assert_allclose(found['shear'].numpy(), 3e-3 / (1 + richardson), rtol=.05)
    x[0, 5 + LEVELS.index(1000)] += 5  # warm ground makes the lowest layer unstable
    assert (names(signs, x)['shear'] > 5 * found['shear']).all()


def test_slopes_make_mountain_waves_and_unequal_flow_stretches_the_air():
    phi, lam = np.deg2rad(LAT)[:, None], np.deg2rad(LON)
    height = torch.from_numpy(1000 * np.cos(phi) * np.sin(lam) * np.ones((ROWS, WIDTH))).float()
    x = resting()
    x[:, 31:44] = 10.
    signs = Signs(LAT, WIDTH, height)
    found = names(signs, x)
    inside = slice(4, -4)
    want = .01 * 10 * 1000 * np.cos(lam) / RADIUS
    np.testing.assert_allclose(found['mountains'][inside], np.broadcast_to(want, (ROWS, WIDTH))[inside], rtol=.05, atol=2e-6)
    # A saddle: air parts in one direction and closes up in the other, as fast as du/dx.
    y = resting()
    y[:, 31:44] = torch.from_numpy(20 * np.sin(lam) * np.ones((ROWS, WIDTH))).float()
    rate = names(signs, y)['stretching'][ROWS // 2, 0]
    assert rate == pytest.approx(.5 * 20 / RADIUS, rel=.05)
    # Its divergence is no wave of balanced flow. The sign says so.
    assert names(signs, y)['waves_aloft'][ROWS // 2, 0] == pytest.approx(20 / RADIUS, rel=.05)


def test_signs_are_finite_bounded_and_need_rows_between_the_poles():
    signs = Signs(LAT, WIDTH, torch.rand(ROWS, WIDTH) * 3000)
    for impossible in (torch.zeros(1, C, ROWS, WIDTH), 1e4 * torch.randn(1, C, ROWS, WIDTH)):
        assert signs(impossible).isfinite().all()
    x = resting() + torch.randn(3, C, ROWS, WIDTH) * torch.cat([torch.full((n,), v) for n, v in (
        (5, 1.), (13, 10.), (13, 1e-3), (13, 20.), (13, 20.), (13, 500.), (13, .1))])[:, None, None]
    found = signs(x)
    assert found.shape == (3, len(Signs.NAMES), ROWS, WIDTH) and found.isfinite().all() and found.abs().max() <= 5
    assert len(Signs.NAMES) == len(Signs.SIZE)
    with pytest.raises(ValueError, match='between the poles'):
        Signs(np.linspace(-90, 90, ROWS + 1), WIDTH, torch.zeros(ROWS + 1, WIDTH))


@pytest.mark.parametrize('time,hours,lat,lon', [
    ('2019-06-21T12', 0, 23.4, 0), ('2019-12-22T00', 0, -23.4, 180), ('2019-03-21T00', 6, 0, 90), ('2019-09-23T12', 3, 0, 315)])
def test_the_sun_stands_where_the_calendar_says(time, hours, lat, lon):
    fine, around = torch.arange(-89.5, 90)[:, None].deg2rad(), torch.arange(0., 360)
    height = sunshine(clock(np.array([time], 'datetime64[h]')), fine, around, hours)[0]
    row, column = divmod(int(height.argmax()), 360)
    assert abs(row - 89.5 - lat) < 1.6 and abs((column - lon + 180) % 360 - 180) < 2
    assert height.min() == 0 and height.max() > .999


def eddies(steps=4, degree=10, channels=8, lat=LAT, lon=LON):
    torch.manual_seed(0)
    return Eddies(lat, lon, 16, channels, steps, degree, False, linear)


@pytest.mark.parametrize('axis,start', [((0., 0., 1.), (.6, .5, .62)), ((1., 0., 0.), (0., .7, .71))])
def test_the_wind_carries_a_feature_around_the_globe_and_over_the_pole(axis, start):
    layer, place, count, angle = eddies(), compass()[0], 16, 1.6
    wind = rotation(axis, angle / (count * 3 * 3600))
    axis, start = torch.tensor(axis), torch.tensor(start)
    start = start / start.norm()

    def blob(centre):
        return (12 * (torch.einsum('c,chw->hw', centre, place) - 1)).exp()

    u, v = (part.expand(1, 4, -1, -1) for part in wind)
    x = blob(start).expand(1, 8, -1, -1)
    for _ in range(count):
        x = layer.carry(x, u, v)
    turned = start * math.cos(angle) + torch.linalg.cross(axis, start) * math.sin(angle) + axis * (axis @ start) * (1 - math.cos(angle))
    miss = (x[0] - blob(turned)).square().mean().sqrt() / blob(turned).square().mean().sqrt()
    assert miss < .12 and (blob(start) - blob(turned)).square().mean().sqrt() > blob(turned).square().mean().sqrt()


def test_only_small_scales_take_the_short_steps():
    layer = eddies(degree=6)
    phi, lam = np.deg2rad(LAT)[:, None], np.deg2rad(LON)
    wave = lambda m: torch.from_numpy(np.cos(phi)**m * np.cos(m * lam)).float()[None, None]
    assert layer.small(wave(5)).abs().max() < 1e-5
    torch.testing.assert_close(layer.small(wave(9)), wave(9), atol=1e-5, rtol=0)
    noise = torch.randn(2, 8, ROWS, WIDTH)
    torch.testing.assert_close(layer.small(layer.small(noise)), layer.small(noise), atol=1e-5, rtol=0)


def test_eddies_start_silent_and_then_learn():
    layer = eddies()
    h, now = torch.randn(2, ROWS, WIDTH, 16), resting().expand(2, -1, -1, -1)
    calendar = clock(np.array(['2019-01-01T00', '2019-07-01T12'], 'datetime64[h]'))
    out = layer(h, now, now, calendar, 1)
    assert out.shape == h.shape and not out.any()
    (out * torch.randn_like(out)).sum().backward()
    assert layer.give.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(layer.give.weight)
    layer(h, now, now, calendar, 1).square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for n, p in layer.named_parameters())
    assert all(p.grad.abs().sum() > 0 for n, p in layer.named_parameters() if not n.endswith('.A'))


@pytest.mark.parametrize('change', [dict(steps=5), dict(channels=6), dict(degree=ROWS)])
def test_eddies_refuse_steps_and_channels_that_do_not_fit(change):
    with pytest.raises(ValueError, match='multiple of four'):
        eddies(**change)


def test_scales_that_live_shorter_than_a_day_get_steps_that_fit_their_life():
    long, short = torch.full((10,), 100.), torch.full((6,), 9.)
    assert division(torch.cat((long, short))) == dict(eddy_steps=4, eddy_degree=9)
    assert division(torch.cat((long, short * 2))) == dict(eddy_steps=2, eddy_degree=9)
    assert division(torch.cat((long, short / 6))) == dict(eddy_steps=12, eddy_degree=9)
    with pytest.raises(ValueError, match='None needs shorter ones'):
        division(long)


@pytest.fixture
def dense(tiny):
    net, archive, cfg = tiny
    cfg['architecture'].update(trunk='dense', hidden=16)
    torch.manual_seed(5)
    made = SphereForecast(cfg['architecture'], archive.lat, archive.lon, net.static, net.regions,
                          {k: getattr(net, k) for k in checkpoint.STATS})
    return made, archive, cfg


def forecast(net, archive, i=1):
    frames, phases, _ = archive.batch([i], 1)
    with torch.no_grad():
        return net(frames[:, 0], frames[:, 1], phases, 1)[0]


def test_lifetimes_tell_long_lived_from_short_lived_scales(dense, tmp_path):
    net, archive, _ = dense
    rng, state = np.random.default_rng(0), np.load(tmp_path / 'state.npy')
    lam, phi = np.deg2rad(archive.lon), np.deg2rad(archive.lat)[:, None]
    base = state[:1].copy()
    for t in range(len(state)):
        # Wavenumber one stays. Wavenumber three is new at every time.
        slow = 2 * np.cos(phi) * np.cos(lam)
        fast = np.cos(phi)**3 * np.cos(3 * lam + rng.uniform(0, 2 * np.pi, (13, 1, 1)))
        state[t] = base[0]
        state[t, 5:18] += slow + fast
    np.save(tmp_path / 'state.npy', state)
    hours = lifetimes(net, type(archive)(tmp_path), range(1, 5))
    assert hours[1] > 200 and hours[3] < 24
    assert division(hours)['eddy_degree'] in (1, 2)


def test_new_parts_change_nothing_until_they_are_trained(dense, tmp_path):
    net, archive, cfg = dense
    before = forecast(net, archive)
    full = growth.equip(net, signals=3, signs=True, eddies=4, eddy_steps=2, eddy_degree=1)
    assert torch.equal(forecast(full, archive), before)
    assert {'generator', 'eddies'} <= set(full.trained()) and 'signs' not in full.trained()
    with pytest.raises(ValueError, match='already'):
        growth.equip(full, eddies=4)
    # A Generator that is trained already can get the signs later, too.
    told = growth.equip(net, signals=3)
    torch.nn.init.normal_(told.stages[0].wide.receptors.weight)
    assert torch.equal(forecast(growth.equip(told, signs=True), archive), forecast(told, archive))
    checkpoint.save(tmp_path / 'model.pt', full, dict(cfg, architecture=full.arch), {})
    again, _ = checkpoint.load(tmp_path / 'model.pt')
    assert again.arch['eddies'] == 4 and torch.equal(forecast(again, archive), before)


def test_signs_and_eddies_reach_the_forecast_once_their_weights_are_not_zero(dense):
    net, archive, _ = dense
    before = forecast(net, archive)
    full = growth.equip(net, signals=3, signs=True, eddies=4, eddy_steps=2, eddy_degree=1)
    torch.nn.init.normal_(full.eddies.give.weight)
    moved = forecast(full, archive)
    assert not torch.equal(moved, before)
    for stage in full.stages:
        torch.nn.init.normal_(stage.wide.receptors.weight)
    gated = forecast(full, archive)
    torch.nn.init.normal_(full.generator.sense.weight)
    assert not torch.equal(gated, moved) and not torch.equal(forecast(full, archive), gated)


def test_every_new_weight_gets_a_gradient_from_training(dense):
    net, archive, _ = dense
    full = growth.equip(net, signals=3, signs=True, eddies=4, eddy_steps=2, eddy_degree=1).train()
    for weight in [full.eddies.give.weight, full.generator.sense.weight] + [s.wide.receptors.weight for s in full.stages]:
        torch.nn.init.normal_(weight, std=.1)
    configure(full, 'joint')
    frames, phases, _ = archive.batch([1], 1)
    full(frames[:, 0], frames[:, 1], phases, 1)[0].square().mean().backward()
    for name, p in full.named_parameters():
        if name.startswith(('eddies.', 'generator.')) and name.rsplit('.', 1)[-1] not in ('A', 'B'):
            assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_the_controller_joins_networks_with_different_parts(dense):
    net, archive, _ = dense
    eddy = growth.equip(net, eddies=4, eddy_steps=2, eddy_degree=1)
    torch.nn.init.normal_(eddy.eddies.give.weight)
    told = growth.equip(net, signals=3, signs=True)
    for stage in told.stages:
        torch.nn.init.normal_(stage.wide.receptors.weight)
    both = controller.join([net, eddy, told])
    assert both.arch['networks'] == 3 and both.arch['signals'] == 3 and both.arch['signs'] and both.arch['eddies'] == 4
    frames, phases, _ = archive.batch([1], 1)
    with torch.no_grad():
        every = both.separate(frames[:, 0], frames[:, 1], phases, 1)
    for one, alone in zip(every, (net, eddy, told)):
        torch.testing.assert_close(one, forecast(alone, archive))
    other = growth.equip(net, eddies=4, eddy_steps=3, eddy_degree=1)
    with pytest.raises(ValueError, match='same architecture'):
        controller.join([eddy, other])


@pytest.mark.parametrize('change,match', [
    (dict(signs=True), 'signals'), (dict(eddies=4, eddy_steps=2, eddy_degree=1, loops=2), 'must run once')])
def test_parts_that_cannot_work_together_are_refused(dense, change, match):
    net, *_ = dense
    with pytest.raises(ValueError, match=match):
        checkpoint.like(net, dict(net.arch, **change))


def test_the_command_line_measures_the_scales_and_adds_the_parts(dense, tmp_path, monkeypatch, capsys):
    net, archive, cfg = dense
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-03T00', stop='2018-01-04T00')
    checkpoint.save(tmp_path / 'base.pt', net, cfg, {})
    monkeypatch.setattr(turbulence, 'lifetimes', lambda *a: torch.tensor([99., 50., 9., 9.]))
    monkeypatch.setattr(sys, 'argv', ['growth', '--data', str(tmp_path), '--base', str(tmp_path / 'base.pt'), '--out',
                                      str(tmp_path / 'out'), '--signals', '3', '--signs', '--eddies', '4', '--device', 'cpu'])
    growth.main()
    report = json.loads(capsys.readouterr().out)
    assert report['parts'] == dict(signals=3, signs=True, eddies=4, eddy_steps=4, eddy_degree=1)
    made, _ = checkpoint.load(tmp_path / 'out/model.pt')
    assert torch.equal(forecast(made, archive), forecast(net, archive))
    recipe = json.loads((tmp_path / 'out/config.json').read_text())
    validate_config(recipe)
    assert recipe['architecture'] == made.arch


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_a_network_with_every_part_grows_and_trains_on_each_device(dense, device):
    net, archive, cfg = dense
    full = growth.equip(net, signals=3, signs=True, eddies=4, eddy_steps=2, eddy_degree=1)
    for weight in [full.eddies.give.weight, full.generator.sense.weight] + [s.wide.receptors.weight for s in full.stages]:
        torch.nn.init.normal_(weight, std=.1)
    target = prepare(device)
    moved = deepcopy(full).to(target)
    assert all(v.device.type == target.type for v in (*moved.buffers(), *moved.parameters()))
    frames, phases, _ = archive.batch([1], 1)
    with torch.no_grad():
        made = moved(frames[:, 0].to(target), frames[:, 1].to(target), phases.to(target), 1)[0]
    torch.testing.assert_close(made.cpu(), forecast(full, archive), rtol=1e-3, atol=1e-3)
    assert lifetimes(moved, archive, range(1, 5)).isfinite().all()
    grown, report = growth.cycle(moved, archive, np.tile(np.arange(1, 5), 4), cfg, 4, tokens=16)
    assert np.isfinite(report['loss']) and len(report['tried']) == len(growth.STEPS)
    grown = grown.to(target).train()
    params, before = configure(grown, 'joint'), deepcopy(grown.state_dict())
    terms = update(grown, archive, np.array([1]), 1, dict(cfg, architecture=grown.arch), Physics(LEVELS).to(target),
                   params, torch.optim.SGD(params, lr=10.), 0)
    assert all(np.isfinite(float(v)) for v in terms.values())
    changed = {k for k, v in grown.state_dict().items() if not torch.equal(v, before[k])}
    assert {'eddies.rate', 'eddies.near.weight', 'generator.sense.weight'} <= changed


def members(net, archive, count=2, seed=0, i=1):
    frames, phases, _ = archive.batch([i], 1)
    noise = Stream(net, count, 1, torch.Generator().manual_seed(seed)).next()
    many = lambda v: v.expand(count, *v.shape[1:])
    with torch.no_grad():
        return net(many(frames[:, 0]), many(frames[:, 1]), many(phases), 1, noise)[0]


def test_grain_and_rest_change_nothing_until_they_are_trained(dense, tmp_path):
    net, archive, cfg = dense
    told = growth.equip(net, signals=3, signs=True)
    for stage in told.stages:
        torch.nn.init.normal_(stage.wide.receptors.weight)
    before, calm = members(told, archive), forecast(told, archive)
    full = growth.equip(told, grain=2, rest=5)
    assert full.arch['grain'] == 2 and full.arch['rest'] == 5 and 'rest' in full.trained()
    assert full.generator.chance.weight.shape == (6, 2 * (1 + 2 * len(Signs.NAMES)))
    # The same fields reach the old layers, and the new ones are silent.
    assert torch.equal(members(full, archive), before) and torch.equal(forecast(full, archive), calm)
    # Copies with weights that chance has transformed: the Generator hears the grains.
    torch.nn.init.normal_(full.generator.chance.weight)
    copies = members(full, archive)
    assert not torch.equal(copies, before)
    # The rest network adds to them directly.
    torch.nn.init.normal_(full.rest.amount.weight, std=.1)
    both = members(full, archive)
    assert not torch.equal(both, copies)
    # Without noise there is no chance: the forecast for inspection stays as it was.
    assert torch.equal(forecast(full, archive), calm)
    checkpoint.save(tmp_path / 'model.pt', full, dict(cfg, architecture=full.arch), {})
    again, _ = checkpoint.load(tmp_path / 'model.pt')
    assert again.arch['grain'] == 2 and torch.equal(members(again, archive), both)
    frames, phases, _ = archive.batch([1], 1)
    with pytest.raises(ValueError, match='grain of the cells'):
        full(frames[:, 0], frames[:, 1], phases, 1, Stream(told, 1, 1).next())


def test_members_with_grain_differ_at_the_scale_of_single_cells(dense):
    net, archive, _ = dense
    plain = growth.equip(net, signals=3)
    grainy = growth.equip(plain, grain=2, rest=5)
    torch.nn.init.normal_(grainy.rest.amount.weight, std=.3)

    def roughness(made):
        a, b = members(made, archive, seed=3)
        gap = a - b
        return ((gap - gap.roll(1, -1)).square().mean() / gap.square().mean()).item()

    # Differences between members that come from smooth fields alone are smooth. Grains make them rough.
    assert roughness(grainy) > 1.5 * roughness(plain)


def test_the_ensemble_loss_reaches_the_grain_and_the_rest(dense):
    net, archive, cfg = dense
    full = growth.equip(net, signals=3, signs=True, grain=2, rest=5).train()
    for stage in full.stages:
        torch.nn.init.normal_(stage.wide.receptors.weight, std=.1)
    configure(full, 'joint')
    rollout(full, archive, [1], 1, cfg, Physics(LEVELS), 2, torch.Generator().manual_seed(0))
    for weight in (full.generator.chance.weight, full.rest.amount.weight, full.rest.amount.bias):
        assert weight.grad is not None and weight.grad.abs().sum() > 0
    # The first layer of the rest network waits for the last one, which starts at zero.
    assert full.rest.expand.weight.grad is not None and not full.rest.expand.weight.grad.any()


def test_a_rest_network_can_read_the_grain_without_a_generator(dense):
    net, archive, _ = dense
    alone = growth.equip(net, grain=2, rest=5, signs=True)
    assert alone.generator is None and alone.signs is not None
    assert torch.equal(members(alone, archive), members(net, archive))
    torch.nn.init.normal_(alone.rest.amount.weight, std=.1)
    assert not torch.equal(members(alone, archive), members(net, archive))


@pytest.mark.parametrize('first,then,match', [
    (dict(), dict(grain=2), 'set grain with signals or rest'), (dict(), dict(rest=5), 'set grain with signals or rest'),
    (dict(signals=3, grain=2), dict(signs=True), 'before the grain'), (dict(grain=2, rest=5), dict(signals=3), 'before the grain'),
    (dict(signals=3, grain=2), dict(grain=4), 'already')])
def test_grain_needs_a_reader_and_parts_in_their_order(dense, first, then, match):
    net, *_ = dense
    made = growth.equip(net, **first) if first else net
    with pytest.raises(ValueError, match=match):
        growth.equip(made, **then)


def test_the_controller_gives_all_networks_the_grain_of_one(dense):
    net, archive, _ = dense
    told = growth.equip(net, signals=3)
    for stage in told.stages:
        torch.nn.init.normal_(stage.wide.receptors.weight)
    grainy = growth.equip(told, grain=2, rest=5)
    torch.nn.init.normal_(grainy.rest.amount.weight, std=.1)
    both = controller.join([net, grainy])
    assert both.arch['networks'] == 2 and both.arch['grain'] == 2 and both.arch['rest'] == 5
    frames, phases, _ = archive.batch([1], 1)
    noise = Stream(both, 1, 1, torch.Generator().manual_seed(0)).next()
    with torch.no_grad():
        first, second = both.separate(frames[:, 0], frames[:, 1], phases, 1, noise)
        torch.testing.assert_close(first, net(frames[:, 0], frames[:, 1], phases, 1, noise[:, :net.field.count])[0])
        torch.testing.assert_close(second, grainy(frames[:, 0], frames[:, 1], phases, 1, noise)[0])
