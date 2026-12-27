"""The dense trunk: a wide layer in every stage, with modulation by region, season and noise."""
from functools import partial

import pytest
import torch

from aerofno.v3 import checkpoint
from aerofno.v3.data import LEVELS, clock
from aerofno.v3.experts import Modulation
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import TimeLinear, configure
from aerofno.v3.train import validate_config

KNOTS = [12, 24, 48, 72, 120, 240, 360]


def test_modulation_follows_region_season_hemisphere_and_noise():
    rng = torch.Generator().manual_seed(0)
    b, h, w, d, k = 2, 3, 4, 5, 2
    linear = partial(TimeLinear, rank=2, alpha=2., knot_hours=KNOTS, bias=False)
    tool = Modulation(d, k, True, linear)
    x, noise = torch.randn(b, h, w, d, generator=rng), torch.randn(b, h, w, k, generator=rng)
    regions = torch.rand(h, w, 12, generator=rng).softmax(-1)
    season, tilt = torch.randn(b, 4, generator=rng), torch.rand(h, w, generator=rng)
    # A new module changes nothing.
    torch.testing.assert_close(tool(x, regions, 1, season, tilt, noise), x, rtol=0, atol=0)
    with torch.no_grad():
        for p in tool.parameters():
            p.normal_(generator=rng)
    result = tool(x, regions, 3, season, tilt, noise)
    table, lean = tool.weight[:60].view(12, 5, 2 * d), tool.weight[60:]
    for i, j, m in ((0, 0, 0), (1, 2, 3), (1, 0, 1)):
        phase = torch.cat((torch.ones(1), season[i]))
        both = sum(regions[j, m, r] * phase @ table[r] for r in range(12))
        both = both + tilt[j, m] * (season[i, 0] * lean[0] + season[i, 1] * lean[1])
        both = both + tool.noise.weight_at(3) @ noise[i, j, m]
        torch.testing.assert_close(result[i, j, m], x[i, j, m] * (1 + both[:d]) + both[d:])
    # Without noise and without seasonal routing only the regions are left.
    plain = Modulation(d, k, False, linear)
    with torch.no_grad():
        plain.weight.normal_(generator=rng)
    both = regions @ plain.weight
    torch.testing.assert_close(plain(x, regions, 1, None, None, None), x * (1 + both[..., :d]) + both[..., d:])


@pytest.fixture
def dense(tiny):
    net, data, cfg = tiny

    def build(**extra):
        arch = dict(cfg['architecture'], trunk='dense', hidden=32, **extra)
        torch.manual_seed(0)
        stats = {k: getattr(net, k) for k in checkpoint.STATS}
        return SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions, stats)

    old, now = data.batch([1], 0)[0].unbind(1)
    return build, data, cfg, (old, now, clock(data.time[0:3])[None])


def test_dense_trunk_trains_every_part_and_round_trips(dense, tmp_path):
    build, data, cfg, state = dense
    net = build(local_kernel=3)
    assert not any('.moe.' in name for name in net.state_dict())
    noise = Stream(net, 1, 2, torch.Generator().manual_seed(0))
    first, second = noise.next(), noise.next()
    # The modulation starts without effect.
    twin = build(local_kernel=3)
    for stage in twin.stages:
        stage.modulation.forward = lambda x, *rest: x
    with torch.no_grad():
        torch.testing.assert_close(*(v.eval()(*state, 1, first)[0] for v in (net, twin)), rtol=0, atol=0)
    configure(net.train(), 'joint')
    loss, _ = rollout(net, data, [1, 2], 2, dict(cfg, architecture=net.arch), Physics(LEVELS),
                      generator=torch.Generator().manual_seed(1))
    assert loss['balance'] == 0
    for stage in net.stages:
        for part in (stage.wide.up.weight, stage.wide.down.weight, stage.modulation.weight,
                     stage.modulation.noise.weight, stage.near.weight):
            assert part.grad.abs().sum() > 0
    with torch.no_grad():
        for stage in net.stages:
            stage.modulation.noise.weight.normal_(std=.1, generator=torch.Generator().manual_seed(2))
        net.stir.weight.zero_(), net.spark.weight.zero_()
        # The noise of the stages alone makes members differ.
        one, two = (net.eval()(*state, 1, v)[0] for v in (first, second))
    assert (one - two).abs().max() > 1e-4
    path = tmp_path / 'model.pt'
    checkpoint.save(path, net, dict(cfg, architecture=net.arch), {})
    restored = checkpoint.load(path)[0].eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(*state, 1, first)[0], one, rtol=0, atol=0)
    # A transfer trains what an Atlas backbone lacks, and nothing else.
    configure(net, 'transfer')
    trained = {name for name, p in net.named_parameters() if p.requires_grad}
    assert {'stages.0.wide.up.weight', 'stages.3.modulation.weight', 'stages.1.few.weight'} <= trained
    assert 'stages.0.project.weight' not in trained


def test_half_precision_stays_close_and_returns_float32(dense):
    build, data, cfg, state = dense
    full, half = build(), build(precision='bf16')
    noise = Stream(full, 1, 1, torch.Generator().manual_seed(0)).next()
    with torch.no_grad():
        a, b = (net.eval()(*state, 1, noise)[0] for net in (full, half))
        base = full.first_guess(*state)
    assert a.dtype == b.dtype == torch.float32
    # The rounding error of the trunk is a small share of what the trunk adds to the first guess.
    assert 0 < (a - b).abs().max() < .05 * (a - base).abs().max()
    configure(half.train(), 'joint')
    rollout(half, data, [1, 2], 1, dict(cfg, architecture=half.arch), Physics(LEVELS),
            generator=torch.Generator().manual_seed(1))
    assert all(p.grad is None or p.grad.dtype == torch.float32 for p in half.parameters())


def test_unknown_trunk_or_precision_is_refused(tiny):
    net, _, cfg = tiny
    stats = {k: getattr(net, k) for k in checkpoint.STATS}
    for bad in (dict(trunk='wide'), dict(precision='float16')):
        arch = dict(cfg['architecture'], **bad)
        with pytest.raises(ValueError, match='trunk'):
            SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions, stats)
        with pytest.raises(ValueError, match='trunk'):
            validate_config(dict(cfg, architecture=arch))
