"""Scores of a published ensemble that is stored in chunks of several leads and levels."""
import argparse
import json
from urllib.error import HTTPError

import numcodecs
import numpy as np
import pytest
import torch

from aerofno.v3 import reference
from aerofno.v3.codec import area_weights
from aerofno.v3.data import C, LEVELS, channels
from aerofno.v3.scores import Scorecard, verify


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A Zarr store of three issue times, four members, ten leads and three levels, and an ERA5 archive around it."""
    rng = np.random.default_rng(3)
    lat, lon = np.linspace(-90, 90, 5), np.arange(8) * 45.
    time = np.datetime64('2020-01-01T00', 'h') + 12 * np.arange(20)
    names, units = channels()
    np.savez(tmp_path / 'coords.npz', time=time, names=names, units=units, levels=LEVELS, lat=lat, lon=lon)
    truth = rng.normal(size=(20, C, 5, 8)).astype(np.float32)
    np.save(tmp_path / 'state.npy', truth)
    objects, meta, blosc = {}, {}, numcodecs.Blosc()

    def put(name, values, dims, chunks, **attributes):
        values = np.asarray(values)
        meta[name + '/.zattrs'] = dict(_ARRAY_DIMENSIONS=dims, **attributes)
        meta[name + '/.zarray'] = dict(zarr_format=2, filters=None, order='C', compressor=dict(id='blosc'),
                                       dtype=values.dtype.str, shape=list(values.shape), chunks=chunks,
                                       fill_value='NaN' if values.dtype.kind == 'f' else 0)
        for at in np.ndindex(*(-(-n // c) for n, c in zip(values.shape, chunks))):
            part = values[tuple(slice(i * c, (i + 1) * c) for i, c in zip(at, chunks))]
            full = np.full(chunks, np.nan if values.dtype.kind == 'f' else 0, dtype=values.dtype)
            full[tuple(slice(n) for n in part.shape)] = part
            objects[f"{name}/{'.'.join(map(str, at))}"] = blosc.encode(np.ascontiguousarray(full))
    levels = [500, 700, 850]
    put('time', np.array([0, 12, 24]), ['time'], [3], units='hours since 2020-01-01 00:00:00')
    put('prediction_timedelta', 12 * np.arange(1, 11), ['prediction_timedelta'], [10], units='hours')
    put('level', np.array(levels), ['level'], [3])
    put('latitude', lat, ['latitude'], [5])
    put('longitude', lon, ['longitude'], [8])
    dims = ['time', 'sample', 'prediction_timedelta']
    surface = rng.normal(size=(3, 4, 10, 8, 5)).astype(np.float32)
    upper = rng.normal(size=(3, 4, 10, 3, 8, 5)).astype(np.float32)
    surface[2, 1, 6, 3, 3] = np.nan
    put('2m_temperature', surface, [*dims, 'longitude', 'latitude'], [1, 4, 4, 8, 5])
    put('temperature', upper, [*dims, 'level', 'longitude', 'latitude'], [1, 4, 4, 2, 8, 5])
    objects['.zmetadata'] = json.dumps(dict(metadata=meta)).encode()
    # The chunk with 850 hPa of the second issue time for the first four leads is not there.
    del objects['temperature/1.0.0.1.0.0']

    def fetch(url):
        if url.split('/x.zarr/')[1] not in objects:
            raise HTTPError(url, 404, 'Not Found', None, None)
        return objects[url.split('/x.zarr/')[1]]
    monkeypatch.setattr(reference, 'fetch', fetch)
    select = [0, *(5 + LEVELS.index(p) for p in levels)]
    both = np.concatenate((surface[:, :, :, None], upper), 3).swapaxes(-1, -2)
    return tmp_path, both, truth, select, lat


def test_chunks_of_several_leads_and_levels_are_put_together(store):
    root, forecast, truth, select, lat = store
    leads = [12, 48, 60, 84, 120]
    args = dict(dataset='x.zarr', data=root, out=root / 'card.npz', start='2020-01-01', stop='2020-01-03', stride=1, block=1,
                leads=leads, members=3, label='x', workers=3)
    reference.run(argparse.Namespace(**args))
    card = Scorecard.load(root / 'card.npz')
    assert card.members == 3 and card.crps.shape == (3, 5, C)
    area = area_weights(lat, 8)
    for case in range(3):
        for j, lead in enumerate(leads):
            k = lead // 12
            expected = verify(torch.from_numpy(forecast[case, :3, k - 1].copy()), torch.from_numpy(truth[case + k][select]), area)
            for field in ('crps', 'fair', 'mse', 'var'):
                wanted = expected[field].numpy()
                if case == 2 and lead == 84:
                    wanted = np.array([np.nan, *wanted[1:]])  # One missing number, and only its variable is left out.
                if case == 1 and lead <= 48:
                    wanted = np.array([*wanted[:-1], np.nan])
                np.testing.assert_allclose(getattr(card, field)[case, j, select], wanted, rtol=1e-12)
    assert np.isnan(np.delete(card.crps, select, 2)).all()
