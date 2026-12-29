"""Checks of analysis scripts that hold logic of their own."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from aerofno.v3.data import C
from aerofno.v3.evaluate import score
from aerofno.v3.scores import crps, verify


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_block_moments_match_the_scorecard_on_cells_and_tell_shared_from_independent_spread():
    moments = load('spread_by_scale').moments
    torch.manual_seed(4)
    area = torch.tensor([1., 2., 2., 1.], dtype=torch.float64).view(1, 1, 4, 1).expand(1, 1, 4, 8)
    area = area / area.sum()
    x, truth = torch.randn(6, 3, 4, 8, dtype=torch.float64), torch.randn(3, 4, 8, dtype=torch.float64)
    scored = verify(x, truth, area)
    error, spread, score = moments(x, truth, area, 1)
    torch.testing.assert_close(error, scored['mse'])
    torch.testing.assert_close(spread, scored['var'])
    torch.testing.assert_close(score, scored['fair'])
    # Block 0 is the global mean.
    error, spread, score = moments(x, truth, area, 0)
    mean, target = (x * area).sum((-2, -1)), (truth * area[0]).sum((-2, -1))
    torch.testing.assert_close(error, (mean.mean(0) - target).square())
    torch.testing.assert_close(spread, mean.var(0))
    torch.testing.assert_close(score, crps(mean, target, 1.))
    # Members that differ by one offset everywhere keep their spread at every scale.
    offset = torch.randn(6, 3, 1, 1, dtype=torch.float64)
    for block in (1, 2, 4, 0):
        torch.testing.assert_close(moments(offset.expand(6, 3, 4, 8), truth, area, block)[1], offset[:, :, 0, 0].var(0))
    # Independent cells average out, so their spread shrinks as the blocks grow.
    cells = moments(x, truth, area, 1)[1]
    assert (moments(x, truth, area, 2)[1] < .5 * cells).all() and (moments(x, truth, area, 0)[1] < .2 * cells).all()


def test_places_partition_the_globe_and_name_the_high_plateaus():
    places = load('skill_by_place').places
    lat, lon = (np.arange(32)+.5)*180/32-90, np.arange(64)*360/64
    # An ocean planet with two continents of 300 m, one plateau of 4500 m in Tibet and one of 1200 m in Africa.
    land, height = np.zeros((32, 64)), np.zeros((32, 64))
    land[8:26, 2:26] = 1
    land[:, 40:44] = .3
    height[8:26, 2:26] = 300
    def cell(y, x):
        return abs(lat-y).argmin(), abs(lon-x).argmin()
    height[cell(34, 88)] = 4500
    height[cell(5, 30)] = 1200
    masks = places(lat, lon, land, height)
    assert masks['전 지구'].all()
    assert [k for k, v in masks.items() if v[cell(34, 88)]] == ['전 지구', '티베트 고원'] and masks['티베트 고원'].sum() == 1
    assert masks['그 밖의 높은 육지'].sum() == 1 and masks['그 밖의 높은 육지'][cell(5, 30)]
    parts = np.stack([v for k, v in masks.items() if k != '전 지구'])
    assert (parts.sum(0) == 1).all()


def test_errors_by_place_agree_with_the_scorecard(tiny):
    errors = load('skill_by_place').errors
    net, data, cfg = tiny
    net.eval()
    settings = dict(cfg['forecast'], members=3, member_batch=3)
    mse, fair, spread = errors(net, data, [1, 2], [12, 24], settings)
    card = score(net, data, [1, 2], [12, 24], settings)
    assert mse.shape == (2, C, *net.shape) and (spread >= 0).all()
    # Channels that are not transformed differ from the scorecard by the unit alone.
    upper = slice(5, 18)
    unit = net.scale[upper, 0, 0]
    total = (mse*net.area).sum((-2, -1))[:, upper]*unit.square()
    torch.testing.assert_close(total, torch.as_tensor(card.mse.mean(0)[:, upper], dtype=total.dtype), rtol=1e-3, atol=1e-4)
    total = (fair*net.area).sum((-2, -1))[:, upper]*unit
    torch.testing.assert_close(total, torch.as_tensor(card.fair.mean(0)[:, upper], dtype=total.dtype), rtol=1e-3, atol=1e-4)


def test_forecasts_with_known_surroundings_blend_analysis_and_climatology(tiny):
    reach, errors = load('reach'), load('skill_by_place').errors
    net, data, cfg = tiny
    net.eval()
    mask = np.zeros(net.shape, dtype=bool)
    mask[1, 2] = True
    far = reach.distance(data.lat, data.lon, mask)
    assert far[mask] == 0 and far.max() < 6371*np.pi+1
    # The antipode of the cell is half a circle away.
    row, column = abs(data.lat+data.lat[1]).argmin(), (2+len(data.lon)//2) % len(data.lon)
    np.testing.assert_allclose(far[row, column], 6371*np.pi, rtol=1e-3)
    settings = dict(cfg['forecast'], members=3, member_batch=3)
    whole = errors(net, data, [2], [12], settings)
    for a, b in zip(whole, errors(net, data, [2], [12], settings, torch.ones(net.shape))):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
    # Without any analysis the forecast is that of the climatology, whatever the weather was.
    nothing = errors(net, data, [2], [12], settings, torch.zeros(net.shape))[0]
    old = data.state
    data.state = np.array(old)
    data.state[1:3] = data.state[1:3][:, :, :, ::-1]
    again = errors(net, data, [2], [12], settings, torch.zeros(net.shape))[0]
    torch.testing.assert_close(nothing, again)
    assert not torch.allclose(nothing, whole[0])


def test_an_interrupted_download_continues_and_rain_is_summed_over_twelve_hours(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / 'scripts')
    era = load('atlas_era')
    rng = np.random.default_rng(1)
    values = {key: rng.random((47, *([len(era.LEVELS)] if key in era.UPPER else []), 64, 32), dtype=np.float32)
              for key in era.VARIABLES}
    calls = []

    class Store:
        """Frames every 6 h, in chunks of `size` frames. Reading fails at the call `dies`."""
        size, dies = 5, None

        def __init__(self, columns):
            self.meta = {key + '/.zarray': dict(chunks=[self.size]) for key in era.VARIABLES}
            self.dates = np.datetime64('2019-12-31T18', 'h') + 6 * np.arange(47)
            self.lat, self.lon, self.levels = np.arange(32.), np.arange(64.), np.array(era.LEVELS)

        def read(self, key, j):
            calls.append(key)
            if len(calls) == self.dies:
                raise OSError('connection lost')
            return values[key][j * self.size:(j + 1) * self.size]
    monkeypatch.setattr(era, 'Archive', Store)

    def build(name):
        era.build(tmp_path / name, '2020-01-01', '2020-01-11T12', workers=2)
        return np.load(tmp_path / name / 'state.npy')
    whole = build('whole')
    assert whole.shape == (21, C, 32, 64)
    rain = values[era.RAIN].swapaxes(-1, -2)
    np.testing.assert_array_equal(whole[:, 4], rain[1:42:2] + rain[0:41:2])
    np.testing.assert_array_equal(whole[:, 5:18], values['temperature'].swapaxes(-1, -2)[1:42:2])
    # One frame per chunk makes 231 chunks. The journal takes note after 200 of them.
    calls.clear()
    Store.size, Store.dies = 1, 245
    with pytest.raises(OSError):
        build('parts')
    assert not (tmp_path / 'parts/state.npy').exists()
    calls.clear()
    Store.dies = None
    with pytest.raises(ValueError, match='another period'):
        era.build(tmp_path / 'parts', '2020-01-01', '2020-01-11', workers=2)
    np.testing.assert_array_equal(build('parts'), whole)
    assert len(calls) < 60 and not (tmp_path / 'parts/state.done').exists()
    # A finished download is not repeated.
    calls.clear()
    np.testing.assert_array_equal(build('parts'), whole)
    assert not calls
