"""Attention between tiles of cells: cutting, joining, distances, and its place in the network."""
import json

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint
from aerofno.v3.links import EARTH
from aerofno.v3.mesh import Mesh, Tiles
from aerofno.v3.model import SphereForecast
from aerofno.v3.objective import rollout
from aerofno.v3.data import LEVELS
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure


@pytest.mark.parametrize('height, poles', ((8, False), (9, True), (10, False), (11, True)))
def test_tiles_continue_over_the_poles_and_come_back(height, poles):
    width, cells = 16, 4
    tiles = Tiles(height, width, cells, poles)
    x = torch.randn(2, height, width, 3, generator=torch.Generator().manual_seed(0))
    cut = tiles.cut(x)
    assert cut.shape == (2, tiles.rows * tiles.columns, cells * cells * 3)
    assert torch.equal(tiles.join(cut), x)
    for row, column in ((0, 1), (tiles.rows - 1, 2)):
        for i in range(cells):
            for j in range(cells):
                r, c = row * cells + i - tiles.before, column * cells + j
                if not 0 <= r < height:
                    # The row beyond the pole, half way around. A row of poles is not repeated.
                    edge = 0 if poles else 1
                    r, c = -r - edge if r < 0 else 2 * (height - 1) - r + edge, (c + width // 2) % width
                got = cut[:, row * tiles.columns + column].unflatten(1, (cells, cells, 3))[:, i, j]
                assert torch.equal(got, x[:, r, c])
    lat = np.linspace(-90, 90, height) if poles else (np.arange(height) + .5) * 180 / height - 90
    distance = tiles.distances(lat, np.arange(width) * 360 / width)
    torch.testing.assert_close(distance, distance.T)
    assert distance.diagonal().max() < 1e-3 and distance.max() <= EARTH * np.pi + 1e-4
    with pytest.raises(ValueError, match='tiles'):
        Tiles(height, 18, cells, poles)


def test_a_tile_hears_the_far_side_of_the_globe_and_starts_silent():
    lat, lon = np.linspace(-90, 90, 9), np.arange(16) * 22.5
    mesh = Mesh(6, lat, lon, True, dict(cells=4, channels=2, heads=2, blocks=1))
    x = torch.randn(1, 9, 16, 6, generator=torch.Generator().manual_seed(1))
    assert not mesh(x).any()
    with torch.no_grad():
        mesh.back.weight.normal_()
    far = x.clone()
    far[0, 8, 8] += 1.
    assert ((mesh(far) - mesh(x))[0, 1, 0].abs() > 0).all()


def test_the_mesh_starts_without_effect_trains_and_is_stored(tiny, tmp_path):
    net, data, cfg = tiny
    stats = {k: getattr(net, k) for k in checkpoint.STATS}

    def build(**changes):
        torch.manual_seed(0)
        arch = dict(cfg['architecture'], trunk='dense', **changes)
        return SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions, stats)
    plain, tiled = build(), build(mesh=dict(cells=2, channels=2, heads=2, blocks=2))
    physics = Physics(LEVELS)
    states = data.batch([1], 1)
    ask = lambda model: model(states[0][:, 0], states[0][:, 1], states[1], 1)[0]
    assert torch.equal(ask(plain), ask(tiled))
    configure(tiled.train(), 'joint')
    tiled.use_checkpoint = False
    rollout(tiled, data, [1], 1, cfg, physics, members=1)
    for stage in tiled.stages:
        # The first gradient reaches the output only. The rest follows once that has moved.
        assert stage.mesh.back.weight.grad.abs().sum() > 0
        with torch.no_grad():
            stage.mesh.back.weight.normal_(std=.1)
    tiled.zero_grad()
    rollout(tiled, data, [1], 1, cfg, physics, members=1)
    assert all(p.grad.abs().sum() > 0 for stage in tiled.stages for p in stage.mesh.parameters())
    assert {n.split('.')[3] for n, p in tiled.named_parameters() if '.mesh.' in n} == {'place', 'few', 'blocks', 'norm', 'back'}
    path = tmp_path / 'model.pt'
    checkpoint.save(path, tiled, json.loads(json.dumps(dict(cfg, architecture=tiled.arch))), {})
    assert torch.equal(ask(checkpoint.load(path)[0]), ask(tiled.eval()))
    # An Atlas backbone lacks the mesh, so the transfer mode learns it.
    assert all(p.requires_grad for p in configure(tiled, 'transfer'))
    assert tiled.stages[0].mesh.place.requires_grad and not tiled.lift.weight.requires_grad
