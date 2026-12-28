"""The dynamical core that is finer than the grid of the state."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import small
from aerofno.v3 import checkpoint, controller, detail, dynamics, train
from aerofno.v3.codec import transform
from aerofno.v3.data import C, LEVELS, Archive, channels, clock
from aerofno.v3.detail import Detail, halves
from aerofno.v3.dynamics import GAS, GRAVITY, RADIUS, SPIN, Core
from aerofno.v3.model import SphereForecast
from aerofno.v3.physics import Physics
from aerofno.v3.predict import trajectories
from aerofno.v3.scales import Cells, FineCore, cell_means, make_core, spline
from aerofno.v3.temporal import configure

H, W, T = 16, 32, 21


def grid(rows):
    size = 180 / rows
    return (np.arange(rows) + .5) * size - 90, np.arange(2 * rows) * size


LAT, LON = grid(H)


@pytest.fixture(scope='module')
def core():
    built = FineCore(LAT, W, np.zeros((H, W)), T, 1200)
    built.read_finer(grid(2 * H)[0], 2 * W)
    return built


def waves(seed, fields=3, top=T):
    """Random real fields with less in the shorter waves, as coefficients [m, fields, 2, n]."""
    rng = np.random.default_rng(seed)
    out = torch.zeros(T + 1, fields, 2, T + 1)
    for m in range(top + 1):
        n = np.arange(m, top + 1)
        out[m, :, :, m:top + 1] = torch.from_numpy(rng.standard_normal((fields, 2, len(n))) / (1 + n)**1.5)
    out[0, :, 1] = 0
    return out


def on_cells(coefficients, rows):
    """Cell means by averaging many points, without the matrices under test."""
    many = 24
    size = 180 / rows
    lat = (np.arange(rows * many) + .5) * size / many - 90
    p = dynamics.legendre(np.sin(np.deg2rad(lat)), T)[0][:, :T + 1]
    m = np.arange(T + 1)
    lon = (np.arange(2 * rows * many) + .5) * size / many - size / 2
    turn = np.exp(1j * m[:, None] * np.deg2rad(lon)) * np.where(m > 0, 2, 1)[:, None]
    c = coefficients[:, :, 0].double().numpy() + 1j * coefficients[:, :, 1].double().numpy()
    fields = (np.einsum('mfn,mnj->fjm', c, p) @ turn).real
    weight = np.cos(np.deg2rad(lat))
    split = (fields * weight[:, None]).reshape(len(fields), rows, many, 2 * rows, many).sum((2, 4))
    return torch.from_numpy(split / (weight.reshape(rows, many).sum(1)[:, None] * many)).float()


def test_cell_means_of_waves_are_exact(core):
    given = waves(0)
    field = core._grid(core._times(given, core.synthesis), core.columns)
    for cells, rows in ((core.cells, H), (core.finer, 2 * H)):
        torch.testing.assert_close(cells.means(core, field), on_cells(given, rows), atol=2e-3, rtol=0)


def test_the_finer_field_keeps_the_means_and_bends_least(core):
    given = waves(1)
    means = on_cells(given, H)
    field = core.cells.fine(core, means)
    miss = core.cells.means(core, field) - means
    weight = torch.cos(torch.deg2rad(torch.from_numpy(LAT))).float()[:, None]
    assert float((miss.square() * weight).mean().sqrt() / (means.square() * weight).mean().sqrt()) < .02
    # The field that made these means bends more.
    n = torch.arange(T + 1.)
    twice = torch.where(torch.arange(T + 1) > 0, 2., 1.)[:, None, None, None]
    bending = lambda c: (c.square() * (n * (n + 1))**2 * twice).sum((0, 2, 3))
    found = core._times(core._waves(field), core.analysis)
    assert (bending(found) < bending(given)).all()
    # Long waves come back as they were.
    long = waves(2, top=4)
    torch.testing.assert_close(core._times(core._waves(core.cells.fine(core, on_cells(long, H))), core.analysis), long,
                               atol=.01, rtol=0)
    # The means over cells of half the size say more.
    sharper = core._times(core._waves(core.finer.fine(core, on_cells(given, 2 * H))), core.analysis)
    assert ((sharper - given).square().sum((0, 2, 3)) < .1 * (found - given).square().sum((0, 2, 3))).all()


def test_a_pattern_of_the_cells_is_shared_by_two_waves():
    means = cell_means(LAT, W, 27)
    # Row in the tropics, where cells are widest: wave 12 and wave 20 look alike on 32 cells.
    inverse = spline(LAT, W, means)
    assert np.abs(inverse[20]).sum() > 0
    assert (inverse[20]**2).sum() < .5 * (inverse[12]**2).sum()
    # Together they give the pattern back.
    back = inverse[12] @ means[12] + inverse[20] @ means[20]
    assert np.abs(np.diag(back)[4:12] - 1).max() < .05


def balanced(rows, wind=25., temperature=280.):
    """An isothermal atmosphere over flat ground, turning like a solid body in gradient wind balance, as cell means."""
    lat = grid(rows)[0]
    many = 16
    fine = np.deg2rad((np.arange(rows * many) + .5) * 180 / rows / many - 90)
    mean = lambda f: ((f * np.cos(fine)).reshape(rows, many).sum(1) / np.cos(fine).reshape(rows, many).sum(1))[:, None]
    surface = np.log(1e5) - (SPIN * RADIUS * wind + wind**2 / 2) * np.sin(fine)**2 / (GAS * temperature)
    x = torch.zeros(1, C, rows, 2 * rows)
    x[:, 0], x[:, 1], x[:, 5:18] = temperature, torch.from_numpy(mean(np.exp(surface))), temperature
    x[:, 2] = x[:, 31:44] = torch.from_numpy(mean(wind * np.cos(fine)))
    for k, level in enumerate(LEVELS):
        x[:, 57 + k] = torch.from_numpy(mean(GAS * temperature * (surface - np.log(100. * level))))
    assert len(lat) == rows
    return x


def test_a_balanced_flow_stays(core):
    now = balanced(H)
    for ahead in (core(now), core(now, balanced(2 * H))):
        change = (ahead - now).abs()
        assert float(change[:, 31:57].max()) < .3 and float(change[:, 5:18].max()) < .1
        # Of 12,000 m2 s-2 between the equator and a pole. The polar cells are the least certain ones.
        assert float(change[:, 57:70, 1:-1].max()) < 40. and float(change[:, 57:70].max()) < 100.


def test_the_start_may_come_from_finer_cells(core):
    rng = torch.Generator().manual_seed(0)
    now = balanced(H)
    bumps = on_cells(waves(3, 26), H)[None]
    now[:, 31:57] += 6 * bumps
    smooth = core.cells.fine(core, now[0, 5:70])
    # The means of the smoothest field over the finer cells carry the same start.
    finer = torch.zeros(1, C, 2 * H, 2 * W)
    finer[0, 5:70] = core.finer.means(core, smooth)
    same, other = core(now), core(now, finer)
    reach = (same - now)[:, 31:57].std()
    assert float((same - other)[:, 31:57].std() / reach) < .05
    # Detail inside the cells changes the forecast.
    finer[0, 31:57] += 3 * torch.randn(26, 2 * H, 2 * W, generator=rng)
    assert float((core(now, finer) - same)[:, 31:57].std() / reach) > .05
    with pytest.raises(ValueError, match='do not resolve'):
        core.read_finer(LAT, W)


def test_the_truncation_picks_the_core(core):
    arch = dict(core_truncation=15, core_step=1800, core_drag=0)
    height = np.zeros((H, W))
    assert type(make_core(arch, LAT, W, height)) is Core
    relief = 1000 * np.random.default_rng(0).random((2 * H, 2 * W))
    finer = make_core(dict(arch, core_truncation=T), LAT, W, height, relief)
    assert type(finer) is FineCore and finer.settings()['relief'] != core.settings()['relief']
    # The relief of the core is the projection of the given one: same mean height.
    ground = finer.fine_ground[0] / GRAVITY
    weight = np.polynomial.legendre.leggauss(finer.rows)[1]
    given = np.cos(np.deg2rad(grid(2 * H)[0]))
    assert float((ground.mean(1).double().numpy() * weight).sum() / 2) == pytest.approx(
        (relief.mean(1) * given).sum() / given.sum(), rel=1e-3)
    with pytest.raises(ValueError, match='core_truncation'):
        make_core(dict(arch, core_truncation=W), LAT, W, height)
    with pytest.raises(ValueError, match='coarser than the core'):
        make_core(dict(arch, core_truncation=T), LAT, W, height, relief[::2, ::2])


@pytest.fixture
def weather(tmp_path):
    """Analyses of a slowly changing flow on two grids, and a network whose core is finer than the state."""
    cfg = small(json.loads((Path(__file__).parents[1] / 'configs/v3.json').read_text()))
    cfg['architecture'].update(propagator_modes=8, propagator_degree=5, local_components=8, local_passes=2,
                               cell_components=8, cell_around=2, core_truncation=15, core_step=3600)
    rows = 8
    names, units = channels()
    times = np.datetime64('2018-01-01T00', 'h') + np.arange(5) * np.timedelta64(12, 'h')
    roots = []
    for n in (rows, 2 * rows):
        states = balanced(n).repeat(5, 1, 1, 1)
        for k in range(5):
            states[k, 31:57] += .5 * k * on_cells(waves(5, 26, top=6), n)
        root = tmp_path / f'rows{n}'
        root.mkdir()
        lat, lon = grid(n)
        np.savez(root / 'coords.npz', time=times, names=names, units=units, levels=LEVELS, lat=lat, lon=lon)
        np.save(root / 'state.npy', states.numpy())
        roots.append(root)
    regions = torch.zeros(rows, 2 * rows, 12)
    regions[..., 7] = 1.
    stats = dict(background=torch.zeros(C, 1, 1), rho=torch.full((C, 1, 1), .9), scale=torch.ones(C, 1, 1))
    relief = torch.from_numpy(500 * np.random.default_rng(1).random((2 * rows, 4 * rows))).float()

    def build(relief=relief, **extra):
        torch.manual_seed(0)
        lat, lon = grid(rows)
        return SphereForecast({**cfg['architecture'], **extra}, lat, lon, torch.zeros(6, rows, 2 * rows), regions,
                              stats, relief)

    return build, roots, cfg


def test_a_network_carries_its_finer_core(weather, tmp_path):
    build, roots, cfg = weather
    data = Archive(roots[0])
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[:3])[None]
    net = build().eval()
    assert isinstance(net.core, FineCore) and 'relief' in net.state_dict()
    assert 'relief' not in build(relief=None).state_dict() and 'relief' not in build(core_truncation=5).state_dict()
    with torch.no_grad():
        net.advice.weight.normal_(std=.1)
        told = net(old, now, calendar, 1)[0]
        checkpoint.save(tmp_path / 'net.pt', net, dict(cfg, architecture=net.arch), {})
        restored = checkpoint.load(tmp_path / 'net.pt')[0]
        assert restored.core.settings() == net.core.settings()
        torch.testing.assert_close(restored(old, now, calendar, 1)[0], told)
        # A network with a coarse core can go on with a finer one.
        coarse = build(core_truncation=5)
        coarse.lift.weight.normal_()
        moved = checkpoint.with_core(coarse, net.arch, net.relief)
        torch.testing.assert_close(moved.lift.weight, coarse.lift.weight, rtol=0, atol=0)
        torch.testing.assert_close(moved.core(now), net.core(now))


def test_stored_forecasts_may_start_from_finer_analyses(weather):
    build, (coarse, fine), cfg = weather
    net, data, finer = build().eval(), Archive(coarse), Archive(fine)
    dynamics.write(net.core, data, coarse, data.time[0], data.time[3], 2, finer)
    data = Archive(coarse)
    dynamics.check(net.core, data)
    assert json.loads((coarse / 'outlook.json').read_text())['start'] == '16x32 cells'
    states = [torch.from_numpy(np.array(x.state[[1]])) for x in (data, finer)]
    stored = net.stored_outlook(data, [1])
    torch.testing.assert_close(stored, net.core(*states), rtol=1e-5, atol=1e-4)
    assert not torch.allclose(stored, net.core(states[0]), rtol=0, atol=1e-3)
    with pytest.raises(ValueError, match='other cells'):
        dynamics.write(net.core, data, coarse, data.time[3], data.time[4], 2)
    # A forecast that starts from the stored one differs from the first step on.
    settings = dict(cfg['forecast'], steps=2, members=3, member_batch=2)
    with torch.no_grad():
        net.advice.weight.normal_(std=.3)
    pair = data.batch([1], 0)[0][0]
    runs = [torch.cat([y for _, _, y in trajectories(net, pair, data.time[1], settings, ahead=ahead)])
            for ahead in (None, net.core(states[0]), stored)]
    torch.testing.assert_close(runs[0], runs[1])
    assert not torch.allclose(runs[0], runs[2])


def test_the_command_line_writes_from_two_archives(weather, tmp_path, monkeypatch):
    build, (coarse, fine), cfg = weather
    net = build()
    lat, lon = grid(8)
    np.savez(tmp_path / 'grid.npz', static=np.concatenate((np.zeros((5, 8, 16)), net.static[5:].numpy())),
             regions=net.regions.numpy(), lat=lat, lon=lon, relief=net.relief.numpy())
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T00', stop='2018-01-03T00')
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    monkeypatch.setattr('sys.argv', ['dynamics', '--data', str(coarse), '--fine', str(fine), '--grid',
                                     str(tmp_path / 'grid.npz'), '--config', str(tmp_path / 'config.json'),
                                     '--device', 'cpu', '--stop', '2018-01-02T12'])
    dynamics.main()
    data = Archive(coarse)
    dynamics.check(net.core, data)
    assert data.stored_outlook([0, 1, 2]) is not None and data.stored_outlook([3]) is None


def test_the_fine_part_leaves_the_means_of_the_cells():
    made = Detail(LAT, W, 8)
    rng = torch.Generator().manual_seed(0)
    np.testing.assert_allclose(halves(LAT), grid(2 * H)[0])
    area = torch.from_numpy(np.diff(np.sin(np.deg2rad(np.arange(2 * H + 1) * 90 / H - 90)))).float()[:, None]
    share = area / area.view(H, 2, 1).sum(1).repeat_interleave(2, 0)

    def means(fine):
        # Cells of both sizes are centred on the first meridian. Cut every finer one in two.
        pieces = (fine * share).repeat_interleave(2, -1).roll(1, -1)
        return pieces.unflatten(-1, (W, 4)).mean(-1).unflatten(-2, (H, 2)).sum(-2)

    numbers = torch.randn(2, 3 * 65, H, W, generator=rng)
    fine = made.merge(numbers)
    assert fine.shape == (2, 65, 2 * H, 2 * W) and float(means(fine).abs().max()) < 1e-5
    torch.testing.assert_close(made.split(fine), numbers, rtol=0, atol=1e-5)
    # Three numbers describe every field with these means.
    rough = torch.randn(1, 65, 2 * H, 2 * W, generator=rng)
    rough[..., 0::2] -= 2 * means(rough).repeat_interleave(2, 2)
    assert float(means(rough).abs().max()) < 1e-5
    torch.testing.assert_close(made.merge(made.split(rough)), rough, rtol=0, atol=1e-5)
    # So are the cells of the core. Only the two halves of a finer cell at an edge differ in a real field.
    waved = waves(3, 65)
    miss = means(on_cells(waved, 2 * H)) - on_cells(waved, H)
    assert float(miss.std() / on_cells(waved, H).std()) < .05
    with pytest.raises(ValueError, match='include the poles'):
        halves(np.linspace(-90, 90, H))


def test_the_estimate_serves_where_no_analysis_does(weather, tmp_path):
    build, roots, cfg = weather
    data = Archive(roots[0])
    pair = data.batch([1], 0)[0][0]
    now, calendar = pair[1:], clock(data.time[:3])[None]
    plain, net = build().eval(), build(core_detail=8).eval()
    smooth = plain.outlook(now, calendar)
    winds = slice(31, 57)
    away = lambda x: float((x - smooth)[:, winds].std() / (smooth - plain.encode(now, calendar[:, 1]))[:, winds].std())
    # A new module estimates nothing: the core starts from the smoothest field.
    assert away(net.outlook(now, calendar)) < .05
    with torch.no_grad():
        # Winds that differ from cell to cell. The core cannot carry a pattern that repeats in every cell.
        net.detail.places.normal_()
        net.detail.out.weight[26:52].normal_()
    told = net.outlook(now, calendar)
    assert away(told) > .1
    # The stored forecast from an analysis of the fine part goes first.
    stored = plain.core(now)
    torch.testing.assert_close(net.outlook(now, calendar, stored), smooth, rtol=0, atol=0)
    # A forecast that finds no stored one uses the estimate from its first step on.
    settings = dict(cfg['forecast'], steps=1, members=1)
    with torch.no_grad():
        net.advice.weight.normal_(std=.3)
        runs = [next(trajectories(net, pair, data.time[1], settings, ahead=ahead))[2]
                for ahead in (None, net.run_core(now, calendar[:, 1]), stored)]
    torch.testing.assert_close(runs[0], runs[1], rtol=0, atol=0)
    assert not torch.allclose(runs[0], runs[2], rtol=0, atol=1e-3)
    # Checkpoints and blends carry the estimate, and no training of the network moves it.
    checkpoint.save(tmp_path / 'net.pt', net, dict(architecture=net.arch), {})
    for other in (checkpoint.load(tmp_path / 'net.pt')[0], controller.join([net, net])):
        torch.testing.assert_close(other.outlook(now, calendar), told)
    for mode in ('joint', 'backbone', 'transfer', 'lora'):
        trained = {id(p) for p in configure(net, mode)}
        assert trained and not trained & {id(p) for p in net.detail.parameters()}
    with pytest.raises(ValueError, match='raise core_truncation'):
        build(core_truncation=5, core_detail=8)


def test_the_estimate_learns_from_finer_analyses(weather, monkeypatch):
    build, _, _ = weather
    for name, value in dict(COLUMN=70, NEAR=70, REACH=1, FRAMES=60, EMBARGO=2).items():
        monkeypatch.setattr(detail, name, value)
    net = build(core_detail=32)
    base = balanced(8)
    with torch.no_grad():
        net.background.copy_(transform(base).mean((0, 2, 3))[:, None, None])
        net.scale.copy_(torch.tensor([1., 100, 1, 1, .1] + [5.] * 13 + [.1] * 13 + [5.] * 26 + [500.] * 13 + [.1] * 13)[:, None, None])
    rng = torch.Generator().manual_seed(0)
    time = np.datetime64('2018-01-01T00', 'h') + np.arange(80) * np.timedelta64(12, 'h')
    # One vertical profile per variable, so that few numbers describe a column.
    z = torch.zeros(80, C, 8, 16)
    z[:, 5:70] = torch.randn(80, 5, 8, 16, generator=rng).repeat_interleave(13, 1)
    states = net.decode(z, clock(time))
    x = net.encode(states, clock(time))
    numbers = torch.zeros(80, 3, 5, 13, 8, 16)
    height, wind, heat = x[:, 60], x[:, 34], x[:, 8]
    # The wind follows the slope of the height, as in balance. The temperature follows a product.
    numbers[:, 0, 3] = (height.roll(-1, -1) - height.roll(1, -1))[:, None]
    numbers[:, 1, 0] = 2 * (wind * heat)[:, None]
    numbers += .1 * torch.randn(numbers.shape, generator=rng)
    fine = net.core.smooth(states) + net.detail.merge(numbers.flatten(1, 3))
    lat, lon = grid(8)
    finer = SimpleNamespace(lat=grid(16)[0], lon=grid(16)[1], time=time,
                            state=torch.nn.functional.pad(fine, (0, 0, 0, 0, 5, 13)).numpy(),
                            index=lambda wanted: np.searchsorted(time, wanted))
    archive = SimpleNamespace(lat=lat, lon=lon, time=time, state=states.numpy())
    report = detail.fit(net, archive, finer, np.arange(1, 80), 400, 0)
    closed, both = report['explained_by_regression'], report['explained']
    assert closed['northward_wind'] > .9 and both['northward_wind'] > .9
    assert closed['temperature'] < .3 < .6 < both['temperature']
    assert not any(p.requires_grad for p in net.detail.parameters())
    start = net.detail.start(net.core, states[-1:], net.detail.estimate(x[-1:], clock(time[-1:]))[0])
    miss, whole = start[:, 44:57] - fine[-1:, 39:52], (fine - net.core.smooth(states))[-1:, 39:52]
    assert float(miss.square().mean() / whole.square().mean()) < .1
    with pytest.raises(ValueError, match='half the size'):
        detail.fit(net, archive, archive, np.arange(1, 80), 1, 0)


def test_a_trained_network_can_get_the_estimate(weather, tmp_path, monkeypatch):
    build, roots, cfg = weather
    net = build()
    with torch.no_grad():
        for value in (net.local.weight0, net.advice.weight, net.lift.B):
            value.normal_(std=.01)
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T00', stop='2018-01-03T00')
    checkpoint.save(tmp_path / 'base.pt', net, dict(cfg, architecture=net.arch), {})
    cfg['architecture'] = dict(net.arch, core_detail=8)
    calls = []

    def fit(net, archive, finer, ids, updates, seed):
        calls.append((len(finer.lat), list(ids), updates))
        net.detail.weight.fill_(.5)
        return dict(explained={})

    monkeypatch.setattr(train.detail, 'fit', fit)
    data, ids = Archive(roots[0]), np.array([1])
    args = dict(base=tmp_path / 'base.pt', atlas=None, grid=None, relief=None, mode='joint')
    made, reports, learned = train._initialize(SimpleNamespace(**args, fine=roots[1]), cfg, data, ids)
    assert calls == [(16, [1], cfg['training']['detail_updates'])] and set(reports) == {'detail'}
    # The rest is the trained network with its first guess and the reach of its rollouts.
    assert learned == 30
    old, new = net.state_dict(), made.state_dict()
    assert all(torch.equal(v, new[k]) for k, v in old.items()) and (made.detail.weight == .5).all()
    with pytest.raises(ValueError, match='--fine'):
        train._initialize(SimpleNamespace(**args, fine=None), cfg, data, ids)
    # The next training finds it in the base model.
    checkpoint.save(tmp_path / 'next.pt', made, cfg, {})
    again, reports, _ = train._initialize(SimpleNamespace(**dict(args, base=tmp_path / 'next.pt'), fine=None), cfg, data, ids)
    assert len(calls) == 1 and not reports and (again.detail.weight == .5).all()


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_a_blend_around_the_finer_core_runs_on_each_device(weather, device):
    """What configs/v34.json adds to configs/v33.json, and the networks of the controller."""
    build, roots, cfg = weather
    data = Archive(roots[0])
    net = build(core_detail=8, networks=2).eval()
    rng = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for value in (net.advice.weight, net.twins[0].advice.weight, net.detail.places, net.detail.out.weight):
            value.normal_(std=.1, generator=rng)
    target = train.prepare(device)
    moved = deepcopy(net).to(target)
    assert all(v.device.type == target.type for v in (*moved.buffers(), *moved.parameters()))
    now, calendar = data.batch([1], 0)[0][:, 1], clock(data.time[:3])[None]
    expected = net.outlook(now, calendar)
    change = (expected - net.encode(now, calendar[:, 1])).abs().amax((0, 2, 3))
    miss = (moved.outlook(now.to(target), calendar.to(target)).cpu() - expected).abs().amax((0, 2, 3))
    assert (miss <= .02 * change + 1e-3 * now.abs().amax((0, 2, 3))).all()
    training = dict(cfg['training'], batch=1)
    params = configure(moved.train(), 'joint')
    opt = torch.optim.SGD(params, lr=1e-3)
    before = deepcopy(moved.state_dict())
    terms = train.update(moved, data, np.array([1]), 2, dict(cfg, architecture=net.arch, training=training),
                         Physics(LEVELS).to(target), params, opt, 0)
    assert all(np.isfinite(float(v)) for v in terms.values())
    changed = {name for name, value in moved.state_dict().items() if not torch.equal(value, before[name])}
    assert {'lift.weight', 'twins.0.lift.weight'} <= changed
    assert not any(name.startswith(('detail.', 'core.', 'local.', 'cells.', 'share')) for name in changed)
