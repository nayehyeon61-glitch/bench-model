"""Networks that were trained apart and share the members of one ensemble."""
import argparse
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, evaluate, predict
from aerofno.v3.evaluate import score
from aerofno.v3.predict import groups, trajectories
from aerofno.v3.scores import verify


@pytest.fixture
def pair(tiny, tmp_path):
    """Two models on disk that differ in every trained weight."""
    net, data, cfg = tiny
    other = deepcopy(net)
    rng = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in (*net.parameters(), *other.parameters()):
            p.add_(.05 * torch.randn(p.shape, generator=rng))
    paths = [tmp_path / 'one.pt', tmp_path / 'two.pt']
    for path, made in zip(paths, (net, other)):
        checkpoint.save(path, made, cfg, {})
    return checkpoint.load_all(paths)[0], paths, data, cfg


def members(net, data, i, settings, step):
    """The members of a network that makes the whole ensemble."""
    return torch.cat([y for _, k, y in trajectories(net, data.batch([i], 0)[0][0], data.time[i], settings) if k == step])


def test_the_groups_are_consecutive_and_as_equal_as_possible():
    assert groups(50, 4) == [range(0, 12), range(12, 25), range(25, 37), range(37, 50)]
    assert groups(3, 1) == [range(0, 3)] and groups(3, 3) == [range(i, i + 1) for i in range(3)]
    with pytest.raises(ValueError, match='at least as many members'):
        groups(3, 4)


def test_every_network_makes_the_members_of_its_group(pair):
    (one, two), _, data, cfg = pair
    settings = dict(cfg['forecast'], members=5, member_batch=2)
    card = score([one, two], data, [1, 2], [12, 24], settings)
    pooled = torch.cat((members(one, data, 2, settings, 2)[:2], members(two, data, 2, settings, 2)[2:]))
    direct = verify(pooled, torch.from_numpy(np.array(data.state[4])), one.area)
    np.testing.assert_allclose(card.crps[1, 1], direct['crps'], rtol=1e-6)
    np.testing.assert_allclose(card.var[1, 1], direct['var'], rtol=1e-6)
    alone = score(one, data, [1, 2], [12, 24], settings)
    assert not np.allclose(card.crps, alone.crps)
    # A network that is pooled with itself makes the ensemble that it makes alone.
    twice = score([one, one], data, [1, 2], [12, 24], settings)
    for field in alone.FIELDS:
        np.testing.assert_allclose(getattr(twice, field), getattr(alone, field), rtol=1e-6, atol=1e-12)


def test_the_commands_take_several_models(pair, tmp_path):
    (one, two), paths, data, cfg = pair
    root = tmp_path
    common = dict(model=paths, adapter=None, fine=None, start_draw=None, device='cpu', members=3, member_batch=2, seed=None)
    evaluate.run(argparse.Namespace(**common, data=root, out=root / 'card.npz', start=str(data.time[1]),
                                    stop=str(data.time[3]), stride=1, block=1, leads=[12, 24], label=None, max_bytes=1 << 30))
    settings = dict(cfg['forecast'], members=3, member_batch=2)
    with np.load(root / 'card.npz') as z:
        np.testing.assert_allclose(z['crps'], score([one, two], data, [1, 2], [12, 24], settings).crps, rtol=1e-6)
        assert str(z['label']) == f'{paths[0]} + {paths[1]}'
    predict.run(argparse.Namespace(**common, input=root, init=str(data.time[1]), out=root / 'forecast', steps=2,
                                   keep_members=True))
    want = torch.cat((members(one, data, 1, settings, 2)[:1], members(two, data, 1, settings, 2)[1:])).numpy()
    folder = root / 'forecast/024h'
    for i, field in enumerate(want):
        np.testing.assert_allclose(np.load(folder / f'member_{i:03d}.npy'), field, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.load(folder / 'mean.npy'), want.mean(0), rtol=1e-5, atol=1e-5)
    assert json.loads((root / 'forecast/complete.json').read_text())['model_sha256'] == [checkpoint.digest(p) for p in paths]
    with pytest.raises(ValueError, match='single model'):
        checkpoint.load_all(paths, adapter=paths[0])
