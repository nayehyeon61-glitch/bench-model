"""Attention from every cell to blocks of the globe, and the learned modulation of single cells."""
import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint
from aerofno.v3.codec import area_weights
from aerofno.v3.data import LEVELS, clock
from aerofno.v3.links import EARTH, Links, blocks
from aerofno.v3.model import SphereForecast
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure


@pytest.mark.parametrize('h,w,poles', [(32, 64, False), (33, 64, True)])
def test_blocks_are_area_means_with_great_circle_distances(h, w, poles):
    lat = np.linspace(-90, 90, h) if poles else (np.arange(h) + .5) * 180 / h - 90
    lon = np.arange(w) * 360 / w
    area = area_weights(lat, w).expand(1, 1, h, w)[0, 0]
    pool, distance = blocks(lat, lon, area)
    assert pool.shape == (128, h * w) and distance.shape == (h * w, 128)
    torch.testing.assert_close(pool.sum(1), torch.ones(128))
    # Every cell belongs to one block.
    assert ((pool > 0).sum(0) <= 1).all() and (pool.sum(0) > 0).sum() >= (h - 2 * poles) * w
    # A cell lies in or beside its own block and its antipode is half the circumference away.
    own = distance.gather(1, pool.argmax(0)[:, None])
    assert own.max() < EARTH * np.deg2rad(180 / 8)
    assert distance.max() <= EARTH * np.pi and distance.max() > .95 * EARTH * np.pi


def test_heads_weigh_blocks_by_content_and_distance():
    rng = torch.Generator().manual_seed(0)
    b, h, w, d, n = 2, 3, 4, 6, 5
    tool = Links(d, 2, n)
    x = torch.randn(b, h, w, d, generator=rng)
    pool, distance = torch.rand(n, h * w, generator=rng).softmax(-1), 10 * torch.rand(h * w, n, generator=rng)
    assert not tool(x, pool, distance).any()
    torch.testing.assert_close(tool.reach.exp(), torch.tensor([1., 20.]))
    with torch.no_grad():
        torch.nn.init.eye_(tool.out.weight)
    result = tool(x, pool, distance)
    tokens = pool @ x.flatten(1, 2) + tool.place
    i, cell = 1, 7
    q, k, v = tool.query(x.flatten(1, 2)[i, cell]), tool.key(tokens[i]), tool.value(tokens[i])
    for head, reach in enumerate((1., 20.)):
        part = slice(3 * head, 3 * head + 3)
        share = (k[:, part] @ q[part] / 3 ** .5 - distance[cell] / reach).softmax(0)
        torch.testing.assert_close(result.flatten(1, 2)[i, cell, part], share @ v[:, part])
    for bad in (4, -1, 2.):
        with pytest.raises(ValueError, match='links'):
            Links(d, bad, n)


def test_links_and_places_start_without_effect_and_train(tiny, tmp_path):
    net, data, cfg = tiny
    stats = {k: getattr(net, k) for k in checkpoint.STATS}

    def build(**extra):
        torch.manual_seed(0)
        return SphereForecast(dict(cfg['architecture'], trunk='dense', **extra), net.latitude.numpy(),
                              net.longitude.numpy(), net.static, net.regions, stats)

    old, now = data.batch([1], 0)[0].unbind(1)
    state = (old, now, clock(data.time[0:3])[None])
    plain, full = build(), build(links=2, places=3)
    with torch.no_grad():
        torch.testing.assert_close(*(v.eval()(*state, 1)[0] for v in (plain, full)), rtol=0, atol=0)
    cfg = dict(cfg, architecture=full.arch)
    params = configure(full.train(), 'joint')
    opt = torch.optim.SGD(params, lr=1.)
    for turn in range(2):
        # The outputs start at zero, so what feeds them learns from the second step on.
        opt.zero_grad()
        rollout(full, data, [1, 2], 2, cfg, Physics(LEVELS), generator=torch.Generator().manual_seed(1))
        opt.step()
    for stage in full.stages:
        for part in (stage.links.query.weight, stage.links.place, stage.links.reach, stage.modulation.place):
            assert part.grad.abs().sum() > 0
    path = tmp_path / 'model.pt'
    checkpoint.save(path, full, cfg, {})
    restored = checkpoint.load(path)[0]
    with torch.no_grad():
        torch.testing.assert_close(*(v.eval()(*state, 1)[0] for v in (full, restored)), rtol=0, atol=0)
    with pytest.raises(ValueError, match='places'):
        SphereForecast(dict(cfg['architecture'], trunk='routed'), net.latitude.numpy(), net.longitude.numpy(),
                       net.static, net.regions, stats)
