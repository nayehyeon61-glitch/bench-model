"""Closed-form corrections of single cells: predictors, fit, and their place in the first guess."""
import numpy as np
import pytest
import torch

from aerofno.v3 import cells, checkpoint, local
from aerofno.v3.cells import SURFACE, CellPropagator
from aerofno.v3.codec import area_weights
from aerofno.v3.data import Archive, C, LEVELS, channels
from aerofno.v3.model import SphereForecast
from aerofno.v3.train import validate_config


def test_predictors_are_the_column_and_its_surroundings():
    h, w, b, k, m = 6, 12, 2, 3, 2
    lat = (np.arange(h) + .5) * 180 / h - 90
    tool = CellPropagator(lat, w, k, m, False)
    rng = torch.Generator().manual_seed(0)
    x, dx, forecast = (torch.randn(b, C, h, w, generator=rng) for _ in range(3))
    calendar = torch.randn(b, 8, generator=rng)
    assert not tool(x, dx, forecast, calendar).any()
    rows = tool.predictors(x, dx, forecast, calendar)
    assert rows.shape == (h * w, b, tool.count)
    # One cell on the equator side, where a neighbour is one column away.
    i, j, case = 2, 5, 1
    own, change = forecast[case, :, i, j], (forecast - x)[case, :, i, j]
    column = torch.cat((own[:SURFACE], change[:SURFACE], own[:k], change[:k]))
    ring = torch.cat([forecast[case, :m, i + south, j + east] - own[:m]
                      for south in (-1, 0, 1) for east in (-1, 0, 1) if south or east])
    when = calendar[case]
    expected = torch.cat((when, column, column * when[5], own[:k] * when[1], own[:k] * when[2],
                          dx[case, :k, i, j], ring))
    torch.testing.assert_close(rows[i * w + j, case], expected)
    # A weight acts at its own cell only.
    tool.weight[i * w + j, 0, 7] = 2.
    out = tool(x, dx, forecast, calendar)
    torch.testing.assert_close(out[:, 7, i, j], 2 * calendar[:, 0])
    assert out.count_nonzero() == b
    for bad in (dict(components=0), dict(components=84), dict(around=4), dict(around=1.)):
        with pytest.raises(ValueError):
            CellPropagator(lat, w, **{**dict(components=k, around=m, poles=False), **bad})


PLATEAU = np.s_[2:6, 4:12]


@pytest.fixture
def plateau(tmp_path, tiny):
    """Two fields that turn into each other, at a different rate on a plateau than elsewhere."""
    rng = np.random.default_rng(5)
    h, w, n = 8, 16, 700
    lat, lon = (np.arange(h) + .5) * 180 / h - 90, np.arange(w) * 360 / w
    time = np.datetime64('2018-01-01T00', 'h') + np.arange(n) * np.timedelta64(12, 'h')
    names, units = channels()
    np.savez(tmp_path / 'coords.npz', time=time, names=names, units=units, levels=LEVELS, lat=lat, lon=lon)
    angle = np.full((h, w), np.deg2rad(20))
    angle[PLATEAU] = np.deg2rad(110)
    turn = .95 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    latent = np.zeros((n, 2, h, w))
    for t in range(1, n):
        latent[t] = np.einsum('ij...,j...->i...', turn, latent[t-1]) + .3 * rng.normal(size=(2, h, w))
    loading, grain = rng.normal(size=(C, 2)), .05
    anomaly = np.einsum('ck,tkhw->tchw', loading, latent) + grain * rng.normal(size=(n, C, h, w))
    # Inside the limits of the codec, or an iterated forecast would be clipped.
    base = np.zeros(C)
    base[0], base[1], base[4], base[5:18], base[18:31], base[57:70] = 280, 1e5, 4, 250, 4, 5e4
    encoded = base[:, None, None] + .3 * anomaly
    state = encoded.copy()
    for block in (slice(4, 5), slice(18, 31)):
        state[:, block] = encoded[:, block] ** 2 / 1000
    np.save(tmp_path / 'state.npy', state.astype(np.float32))
    cfg = tiny[2]
    arch = dict(cfg['architecture'], propagator_modes=2, local_components=2, local_passes=1,
                cell_components=2, cell_around=1)
    stats = dict(background=torch.from_numpy(base).float()[:, None, None], scale=torch.full((C, 1, 1), .3),
                 rho=torch.full((C, 1, 1), .75))
    regions = torch.zeros(h, w, 12)
    regions[..., 7] = 1.
    torch.manual_seed(0)
    net = SphereForecast(arch, lat, lon, torch.zeros(6, h, w), regions, stats)
    return net, Archive(tmp_path), dict(cfg, architecture=arch), np.sqrt(.09 * (loading ** 2).sum(1) + grain ** 2)


def test_fit_learns_what_a_plateau_does_differently(plateau, tmp_path):
    net, archive, cfg, floor = plateau
    validate_config(cfg)
    ids = np.arange(1, 640)
    net.install_local(local.fit(net, archive, ids, 640)[0])
    assert net.prior.shape == (C, 8, 16)
    fitted, report = cells.fit(net, archive, ids, 640)
    # The late starts choose the ridge. The spread they measure is the one the network gets.
    assert report['five_day_error'][1] < report['five_day_error'][0]
    net.install_cells(fitted)
    torch.testing.assert_close(net.prior, fitted['spread'].float())

    def error(guess):
        frames, phases, _ = archive.batch(np.arange(640, 690), 1)
        left = net.encode(frames[:, 2], phases[:, 2]) - guess(frames[:, 0], frames[:, 1], phases)
        return (left.square().mean(0).sqrt() / torch.from_numpy(floor).float()[:, None, None]).mean(0)

    shared, own = error(lambda *a: net.shared_guess(*a)[0]), error(net.first_guess)
    # The weights of the row are far off on the plateau. Its own are not, and the other rows lose little.
    assert shared[PLATEAU].mean() > 1.3 and own[PLATEAU].mean() < 1.15
    assert own[[0, 1, 6, 7]].mean() < 1.04 * shared[[0, 1, 6, 7]].mean()
    # The network is told a similar spread everywhere, because little of the difference is left.
    assert (net.prior.mean(0) / net.prior.mean() - 1).abs().max() < .25
    path = tmp_path / 'model.pt'
    checkpoint.save(path, net, cfg, {})
    restored = checkpoint.load(path)[0]
    torch.testing.assert_close(restored.cells.weight, net.cells.weight, rtol=0, atol=0)
    torch.testing.assert_close(restored.prior, net.prior, rtol=0, atol=0)
    with pytest.raises(ValueError, match='Too few'):
        cells.fit(net, archive, ids[:30], 30)
    with pytest.raises(ValueError, match='cell weight'):
        net.install_cells(dict(fitted, weight=fitted['weight'][:5]))


def test_cell_corrections_need_the_local_first_guess(plateau):
    net, _, cfg, _ = plateau
    stats = {k: getattr(net, k) for k in checkpoint.STATS}
    with pytest.raises(ValueError, match='local'):
        SphereForecast(dict(cfg['architecture'], local_components=0), net.latitude.numpy(), net.longitude.numpy(),
                       net.static, net.regions, stats)
