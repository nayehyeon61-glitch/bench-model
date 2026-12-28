"""Offline contracts for the closed-form local first guess and the local mixing of the stages."""
import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint
from aerofno.v3.codec import area_weights, transform
from aerofno.v3.data import Archive, C, LEVELS, channels, clock
from aerofno.v3.dynamics import fit_drift
from aerofno.v3.local import LocalPropagator, fit, geocyclic, neighbours, tokens
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure
from aerofno.v3.train import validate_config


@pytest.mark.parametrize('poles', [False, True])
def test_padding_continues_over_the_poles(poles):
    h, w = 9, 16
    lat = np.linspace(-90, 90, h) if poles else (np.arange(h) + .5) * 180 / h - 90
    step = lat[1] - lat[0]
    lon = np.arange(w) * 360 / w

    def field(lat, lon):
        # Cartesian coordinates of the sphere continue smoothly over a pole.
        phi, lam = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None]
        return torch.from_numpy(np.stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam),
                                          np.sin(phi) + 0 * lam)))[None]

    for pad in (1, 3):
        wide = np.arange(-pad, h + pad) * step + lat[0]
        around = np.arange(-pad, w + pad) * 360 / w
        torch.testing.assert_close(geocyclic(field(lat, lon), pad, poles), field(wide, around))


def test_a_new_module_is_the_zero_operator_and_reads_the_eight_neighbours():
    lat = (np.arange(4) + .5) * 45 - 90
    tool = LocalPropagator(lat, 8, 2, 1, False)
    rng = torch.Generator().manual_seed(0)
    x, dx, guess = (torch.randn(2, C, 4, 8, generator=rng) for _ in range(3))
    carried = torch.randn(2, C - 5, 4, 8, generator=rng)
    forecast, latest = tool(x, dx, guess, carried, None)
    torch.testing.assert_close(forecast, guess, rtol=0, atol=0)
    assert latest is carried
    rows = tool.predictors(0, *map(tokens, (x, dx, guess, carried, carried)))
    assert rows.shape == (4, 2 * 8, tool.counts[0]) and tool.counts == [1 + 3 * C + C - 5 + 32]
    torch.testing.assert_close(rows[..., 1:1 + C], tokens(x))
    # The axes of a new module pick the first two channels. The fifth neighbour lies to the east:
    # one cell in the inner rows and two in the rows next to the poles, where cells are narrower.
    ring = rows[..., 1 + 3 * C + C - 5:].unflatten(-1, (2, 8, 2)).unflatten(1, (2, 8)).movedim(-1, 2)
    for row, reach in enumerate((2, 1, 1, 2)):
        east = x[:, :2, row].roll(-reach, -1) - x[:, :2, row]
        torch.testing.assert_close(ring[row, :, :, :, 0, 4], east)
    # The first one lies to the south-west. South of the first row is that row across the pole.
    torch.testing.assert_close(ring[1, :, :, :, 1, 0], dx[:, :2, 0].roll(1, -1) - dx[:, :2, 1])
    torch.testing.assert_close(ring[0, :, :, :, 1, 0], dx[:, :2, 0].roll(4 + 2, -1) - dx[:, :2, 0])
    # One set of weights per row.
    tool.weight0[2, 1 + 7, 7] = .5
    added = tool(x, dx, guess, carried, None)[0] - guess
    torch.testing.assert_close(added[:, 7, 2], .5 * x[:, 7, 2])
    assert not added[:, 7, [0, 1, 3]].any() and not added[:, :7].any()
    for bad in (dict(components=0), dict(components=84), dict(components=2.), dict(passes=0), dict(passes=True)):
        with pytest.raises(ValueError):
            LocalPropagator(lat, 8, **{**dict(components=2, passes=1, poles=False), **bad})


def test_a_later_pass_reads_the_forecast_of_the_one_before():
    lat = (np.arange(4) + .5) * 45 - 90
    tool = LocalPropagator(lat, 8, 2, 2, False)
    rng = torch.Generator().manual_seed(1)
    x, dx, guess = (torch.randn(1, C, 4, 8, generator=rng) for _ in range(3))
    carried, again = (torch.randn(1, C - 5, 4, 8, generator=rng) for _ in range(2))
    seen = []

    def follow(forecast):
        seen.append(forecast)
        return again

    tool.weight0[:, 1 + 3, 3] = 2.
    first = guess.clone()
    first[:, 3] += 2 * x[:, 3]
    # The second pass moves channel 9 by the new carried profile of its variable and by the
    # forecast change of the eastern neighbour, relative to that of the cell itself.
    tool.weight1[:, 1 + 3 * C + 4, 9] = 1.
    tool.weight1[:, tool.counts[1] - 16 + 4 * 2, 9] = 1.
    forecast, latest = tool(x, dx, guess, carried, follow)
    assert len(seen) == 1 and latest is again
    torch.testing.assert_close(seen[0], first)
    change = first[:, 0] - x[:, 0]
    east = torch.stack([change[:, row].roll(-reach, -1) for row, reach in enumerate((2, 1, 1, 2))], 1)
    torch.testing.assert_close(forecast[:, 9], guess[:, 9] + again[:, 4] + east - change)
    torch.testing.assert_close(forecast[:, 3], first[:, 3])
    # With fewer active passes the later ones are neither computed nor needed.
    tool.active = 1
    torch.testing.assert_close(tool(x, dx, guess, carried, None)[0], first)


def test_neighbours_lie_at_similar_distances_on_every_row():
    for h, w, poles in ((32, 64, False), (33, 64, True)):
        lat = np.linspace(-90, 90, h) if poles else (np.arange(h) + .5) * 180 / h - 90
        phi, lam = np.deg2rad(lat), np.deg2rad(np.arange(w) * 360 / w)
        point = np.stack((np.cos(phi)[:, None] * np.cos(lam), np.cos(phi)[:, None] * np.sin(lam),
                          np.sin(phi)[:, None] + 0 * lam), -1)
        rows, columns = (v.numpy() for v in neighbours(lat, w, poles))
        assert rows.shape == columns.shape == (8, h, w) and rows.min() == 0 and rows.max() == h - 1
        angle = np.rad2deg(np.arccos((point[rows, columns] * point).sum(-1).clip(-1, 1)))
        cell = 360 / w
        inner = slice(1, -1) if poles else slice(None)
        # East and west: within 40% of the height of the cells. The nearest cell of the last
        # row would be 0.3 degrees away. A row that is too short for that uses a quarter of
        # its circle.
        long = np.cos(phi) * w / 4 >= 1
        beside = angle[3:5, long]
        assert beside.min() > .6 * cell and beside.max() < 1.4 * cell
        assert long.sum() >= h - 4
        # North and south are one row away, also across a pole.
        np.testing.assert_allclose(angle[[1, 6]][:, inner], 180 / (h - poles), rtol=1e-5)


@pytest.fixture
def travelling(tmp_path, tiny):
    """Two fields that move east by one neighbour per step in one hemisphere and west in the other."""
    rng = np.random.default_rng(3)
    h, w, n = 8, 16, 700
    lat, lon = (np.arange(h) + .5) * 180 / h - 90, np.arange(w) * 360 / w
    time = np.datetime64('2018-01-01T00', 'h') + np.arange(n) * np.timedelta64(12, 'h')
    names, units = channels()
    np.savez(tmp_path / 'coords.npz', time=time, names=names, units=units, levels=LEVELS, lat=lat, lon=lon)
    # Close to the poles the neighbour to the east is several cells away.
    columns = neighbours(lat, w, False)[1].numpy()
    source = np.where(np.arange(h)[:, None] < h // 2, columns[3], columns[4])
    innovation, grain, damping = .4, .02, .9
    latent = np.zeros((n, 2, h, w))
    latent[0] = rng.normal(size=(2, h, w))
    for t in range(1, n):
        moved = np.take_along_axis(latent[t-1], source[None], -1)
        latent[t] = damping * moved + innovation * rng.normal(size=(2, h, w))
    loading = rng.normal(size=(C, 2))
    anomaly = np.einsum('ck,tkhw->tchw', loading, latent) + grain * rng.normal(size=(n, C, h, w))
    encoded = 8. + .3 * anomaly
    state = encoded.copy()
    for block in (slice(4, 5), slice(18, 31)):
        state[:, block] = encoded[:, block] ** 2 / 1000
    np.save(tmp_path / 'state.npy', state.astype(np.float32))
    cfg = tiny[2]
    arch = dict(cfg['architecture'], propagator_modes=1, local_components=2, local_passes=2)
    area = area_weights(lat, w)[0, 0].double().numpy()
    rho = (anomaly[1:] * anomaly[:-1] * area).sum((-2, -1)).mean(0) / (anomaly ** 2 * area).sum((-2, -1)).mean(0)
    stats = dict(background=torch.full((C, 1, 1), 8.), scale=torch.full((C, 1, 1), .3),
                 rho=torch.from_numpy(rho).float().clamp(-.9, .9)[:, None, None])
    regions = torch.zeros(h, w, 12)
    regions[..., 7] = 1.
    net = SphereForecast(arch, lat, lon, torch.zeros(6, h, w), regions, stats)
    floor = np.sqrt(innovation ** 2 * (loading ** 2).sum(1) + grain ** 2)
    return net, Archive(tmp_path), dict(cfg, architecture=arch), floor


def test_fit_finds_transport_that_the_broad_guess_misses(travelling, tmp_path):
    net, archive, cfg, floor = travelling
    ids = archive.starts(archive.time[0], archive.time[-1] + np.timedelta64(12, 'h'), 1)
    fitted, report = fit(net, archive, ids, 5000)
    assert report['predictors'] == net.local.counts and report['components'] == 2 == net.local.active
    assert report['fitted_starts'] + report['selection_starts'] <= len(ids) - 28 + 1
    assert len(report['ridges']) == len(report['five_day_error']) == 2
    # Out of sample the regression comes close to what no forecast can know.
    spread = fitted['spread'].flatten().numpy()
    np.testing.assert_allclose(spread, floor, rtol=.15)
    assert np.mean(report['error_over_broad_guess']) < .65
    net.install_local(fitted)
    torch.testing.assert_close(net.prior, fitted['spread'])
    frames, phases, _ = archive.batch(ids[-20:], 1)
    left = net.encode(frames[:, 2], phases[:, 2]) - net.first_guess(frames[:, 0], frames[:, 1], phases)
    error = (left.square() * net.area).sum((-2, -1)).mean(0).sqrt()
    np.testing.assert_allclose(error.numpy(), floor, rtol=.25)
    # The forecast is that first guess plus the network output in units of the new spread.
    old, now, calendar = frames[:1, 0], frames[:1, 1], phases[:1]
    noise = Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()
    with torch.no_grad():
        sample = net.eval()(old, now, calendar, 1, noise)[0]
        for value in (net.final[-1].weight, net.final[-1].bias):
            value.zero_()
        torch.testing.assert_close(net(old, now, calendar, 1, noise)[0], net.first_guess(old, now, calendar))
    assert (sample - net.first_guess(old, now, calendar)).abs().max() > 0
    path = tmp_path / 'local.pt'
    checkpoint.save(path, net, cfg, {})
    restored, saved = checkpoint.load(path)
    assert saved['architecture']['local_components'] == 2
    torch.testing.assert_close(restored.local.weight1, net.local.weight1)
    torch.testing.assert_close(restored.prior, net.prior)
    with pytest.raises(ValueError, match='Too few'):
        fit(net, archive, ids[:40], 5000)
    with pytest.raises(ValueError, match='spread'):
        net.install_local(dict(fitted, spread=torch.zeros(C, 1, 1)))
    with pytest.raises(ValueError, match='local weight1'):
        net.install_local(dict(fitted, weight1=fitted['weight1'][:2]))


class Oracle(torch.nn.Module):
    """In place of the core: the movement of `travelling` without its noise."""

    def __init__(self, h, w):
        super().__init__()
        columns = neighbours((np.arange(h) + .5) * 180 / h - 90, w, False)[1]
        self.source = torch.where(torch.arange(h)[:, None] < h // 2, columns[3], columns[4])

    def forward(self, now, finer=None):
        return squared(8. + .9 * (transform(now) - 8.).gather(-1, self.source.expand(now.shape)))


def squared(x):
    """Inverse of transform, without the limits of physical."""
    x = x.clone()
    for block in (slice(4, 5), slice(18, 31)):
        x[:, block] = x[:, block] ** 2 / 1000
    return x


def test_fit_reads_the_core_without_its_mean_error(travelling):
    net, archive, cfg, floor = travelling
    stats = {k: getattr(net, k) for k in checkpoint.STATS}
    twin = SphereForecast(dict(net.arch, core_truncation=3), archive.lat, archive.lon, net.static, net.regions, stats)
    twin.core = Oracle(*net.shape)
    ids = archive.starts(archive.time[0], archive.time[-1] + np.timedelta64(12, 'h'), 1)
    # The stored forecasts know half of what nothing else can know, and err by a constant at every cell.
    state = torch.from_numpy(np.array(archive.state))
    half = .5 * (transform(twin.core(state[:-1])) + transform(state[1:]))
    error = .5 * torch.randn(net.shape, generator=torch.Generator().manual_seed(5))
    archive.outlook = squared(torch.cat((half + error, half[-1:]))).numpy()
    drift = fit_drift(twin, archive, ids, 5000)
    torch.testing.assert_close((drift[0] * twin.scale.flatten().repeat_interleave(128)).view(C, 8, 16),
                               error.expand(C, -1, -1), atol=.12, rtol=0)
    twin.drift.copy_(drift)
    # The fit takes the present drift into account.
    torch.testing.assert_close(fit_drift(twin, archive, ids, 5000), drift, atol=1e-3, rtol=1e-3)
    fitted, report = fit(twin, archive, ids, 5000)
    assert report['predictors'] == twin.local.counts == [n + C + 16 for n in net.local.counts]
    # Together with the transport that the regression finds by itself, half of the noise tells the rest.
    assert (fitted['spread'].flatten().numpy() < .5 * floor).all()
    with pytest.raises(ValueError, match='one full year'):
        fit_drift(twin, archive, ids[:100], 100)


def test_local_parts_start_without_effect_and_train(tiny):
    net, data, cfg = tiny
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[0:3])[None]
    noise = Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()
    stats = {k: getattr(net, k) for k in checkpoint.STATS}

    def build(**extra):
        arch = dict(cfg['architecture'], **extra)
        torch.manual_seed(0)
        return SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions, stats)

    plain = build(propagator_modes=3)
    twin = build(propagator_modes=3, local_components=2, local_kernel=3)
    extra = set(twin.state_dict()) - set(plain.state_dict())
    assert extra == {'local.axes', 'local.weight0', 'local.weight1',
                     *(f'stages.{i}.{part}.weight' for i in range(4) for part in ('few', 'near'))}
    with torch.no_grad():
        # Every other weight starts as without the new parts, and they start at zero.
        a, b = (n.eval()(old, now, calendar, 1, noise)[0] for n in (plain, twin))
    torch.testing.assert_close(a, b)
    configure(twin.train(), 'joint')
    rollout(twin, data, [1, 2], 2, dict(cfg, architecture=twin.arch), Physics(LEVELS),
            generator=torch.Generator().manual_seed(1))
    assert all(stage.near.weight.grad.abs().sum() > 0 for stage in twin.stages)
    with torch.no_grad():
        # A kernel that copies the eastern neighbour: the stage reads the sum of both normalized cells.
        stage, d = twin.stages[0], twin.arch['width']
        torch.nn.init.eye_(stage.few.weight)
        stage.near.weight[range(d), range(d), 1, 2] = 1.
        h = torch.randn(1, 4, 8, d, generator=torch.Generator().manual_seed(2))
        args = (twin.pool, twin.regions, 1, calendar[:, 2, 1:5], twin.tilt)
        mixed = stage(h, *args)[0]
        stage.near = None
        stage.norm.register_forward_hook(lambda module, args, x: x + x.roll(-1, 2))
        torch.testing.assert_close(mixed, stage(h, *args)[0])
    with pytest.raises(ValueError, match='propagator'):
        build(local_components=2)
    for bad in (dict(local_components=-1), dict(local_kernel=1.5)):
        with pytest.raises(ValueError):
            validate_config(dict(cfg, architecture=dict(cfg['architecture'], **bad)))
    for bad in (2, 1, 9):
        with pytest.raises(ValueError, match='local_kernel'):
            build(local_kernel=bad)


def test_the_second_trajectories_use_the_forecast_wind(tiny):
    """A forecast of the present wind must carry the profiles as a steady wind does."""
    net, data, cfg = tiny
    arch = dict(cfg['architecture'], propagator_modes=1, local_components=2)
    twin = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions,
                          {k: getattr(net, k) for k in checkpoint.STATS})
    rng = torch.Generator().manual_seed(4)
    old, now = data.batch([1], 0)[0].unbind(1)
    now = now.clone()
    now[:, 5:18] += 20 * torch.rand(1, 13, 4, 8, generator=rng)
    now[:, 31:57] = 30 * torch.randn(1, 26, 4, 8, generator=rng)
    old = now.clone()
    old[:, 31:57] = 0
    calendar = clock(data.time[0:3])[None]
    x = twin.encode(now, calendar[:, 1])
    *_, follow, _ = twin._local_inputs(old, now, calendar, x, x, x)
    steady = twin.encode(now, calendar[:, 2])
    torch.testing.assert_close(follow(steady), twin.carried(now, now), rtol=1e-3, atol=1e-3)
    assert (follow(steady) - twin.carried(old, now)).abs().max() > .1
