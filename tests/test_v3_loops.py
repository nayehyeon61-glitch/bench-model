"""Looping the two middle stages with shared weights."""
import pytest
import torch

from aerofno.v3 import checkpoint, prune
from aerofno.v3.data import LEVELS, clock
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure
from aerofno.v3.train import validate_config


def looped(tiny, loops=2, **extra):
    """The tiny network and a twin with the same weights that loops its middle stages."""
    net, data, cfg = tiny
    arch = dict(cfg['architecture'], loops=loops, **extra)
    cfg = dict(cfg, architecture=arch)
    validate_config(cfg)
    twin = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions,
                          {k: getattr(net, k) for k in checkpoint.STATS})
    keys = twin.load_state_dict(net.state_dict(), strict=False)
    assert not keys.unexpected_keys
    return net, twin, data, cfg, set(keys.missing_keys)


def inputs(net, data):
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[0:3])[None]
    return old, now, calendar, Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()


def calls(net, sample):
    """How often each stage runs in one forward pass, and the pass itself."""
    count = [0] * 4
    hooks = [stage.register_forward_hook(lambda module, args, result, i=i: count.__setitem__(i, count[i] + 1))
             for i, stage in enumerate(net.stages)]
    with torch.no_grad():
        out = net.eval()(*sample[:3], 1, sample[3])
    for hook in hooks:
        hook.remove()
    return count, out


def test_looping_repeats_the_middle_stages_with_the_same_weights(tiny):
    net, twin, data, _, missing = looped(tiny)
    # Depth grows from four to six stage calls. The only new parameters are the two normalizations.
    assert missing == {'entry_norm.weight', 'loop_norm.weight'}
    width = net.arch['width']
    assert sum(p.numel() for p in twin.parameters()) - sum(p.numel() for p in net.parameters()) == 2 * width
    assert net.loops == 1 and not hasattr(net, 'entry_norm')
    sample = inputs(net, data)
    once, plain = calls(net, sample)
    twice, deeper = calls(twin, sample)
    assert once == [1, 1, 1, 1] and twice == [1, 2, 2, 1]
    assert (deeper[0] - plain[0]).abs().max() > 1e-5 and deeper[0].isfinite().all()
    thrice = looped(tiny, 3)[1]
    assert calls(thrice, sample)[0] == [1, 3, 3, 1]
    for bad in (0, 9, 2., True):
        with pytest.raises(ValueError, match='loops'):
            validate_config(dict(tiny[2], architecture=dict(tiny[2]['architecture'], loops=bad)))


def test_a_later_pass_starts_from_the_normalized_entry_and_previous_state(tiny):
    _, twin, data, _, _ = looped(tiny)
    rng = torch.Generator().manual_seed(1)
    with torch.no_grad():
        twin.entry_norm.weight.copy_(torch.rand(twin.entry_norm.weight.shape, generator=rng) + .5)
        twin.loop_norm.weight.copy_(torch.rand(twin.loop_norm.weight.shape, generator=rng) + .5)
    received, returned = [], []
    hooks = [twin.stages[1].register_forward_pre_hook(lambda module, args: received.append(args[0].clone())),
             twin.stages[2].register_forward_hook(lambda module, args, result: returned.append(result[0].clone()))]
    with torch.no_grad():
        twin.eval()(*inputs(twin, data)[:3], 1, inputs(twin, data)[3])
    for hook in hooks:
        hook.remove()
    assert len(received) == 2 == len(returned)

    def rms(x, weight):
        return x * x.square().mean(-1, keepdim=True).rsqrt() * weight
    expected = .5 * (rms(received[0], twin.entry_norm.weight) + rms(returned[0], twin.loop_norm.weight))
    torch.testing.assert_close(received[1], expected, rtol=1e-5, atol=1e-6)
    # Neither part swamps the other, whatever its size was.
    assert rms(received[0], 1.).square().mean() == pytest.approx(1., rel=1e-4)


def test_looped_network_trains_through_both_passes_and_round_trips(tiny, tmp_path):
    _, twin, data, cfg, _ = looped(tiny, checkpoint_stages=True)
    physics = Physics(LEVELS)
    params = configure(twin.train(), 'joint')
    terms, _ = rollout(twin, data, [1], 2, cfg, physics, generator=torch.Generator().manual_seed(2))
    assert all(torch.isfinite(v) for v in terms.values())
    for p in (twin.entry_norm.weight, twin.loop_norm.weight, twin.stages[1].project.weight, twin.stages[2].project.weight):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert any(p is twin.entry_norm.weight for p in params)
    assert any(p is twin.loop_norm.weight for p in configure(twin, 'transfer'))
    path = tmp_path / 'looped.pt'
    checkpoint.save(path, twin, cfg, {})
    restored, saved = checkpoint.load(path)
    assert saved['architecture']['loops'] == 2 and restored.loops == 2
    sample = inputs(twin, data)
    with torch.no_grad():
        torch.testing.assert_close(restored(*sample[:3], 1, sample[3])[0], twin.eval()(*sample[:3], 1, sample[3])[0])
    # A file written before the loop existed does not loop.
    payload = torch.load(path, weights_only=True)
    del payload['config']['architecture']['loops']
    payload['state'] = {k: v for k, v in payload['state'].items() if not k.startswith(('entry_norm.', 'loop_norm.'))}
    torch.save(payload, path)
    earlier, saved = checkpoint.load(path)
    assert earlier.loops == 1 and saved['architecture']['loops'] == 1


def test_concepts_are_stated_once_from_the_last_pass(tiny):
    _, twin, data, _, missing = looped(tiny, concepts=['10m_u_component_of_wind'])
    assert {'entry_norm.weight', 'loop_norm.weight', 'concept.weight', 'inform.weight'} <= missing
    left, surveyed = [], []
    hooks = [twin.stages[1].register_forward_hook(lambda module, args, result: left.append(result[0].clone())),
             twin.survey.register_forward_pre_hook(lambda module, args: surveyed.append(args[0].clone()))]
    sample = inputs(twin, data)
    with torch.no_grad():
        _, _, stated = twin.eval()(*sample[:3], 1, sample[3])
    for hook in hooks:
        hook.remove()
    assert stated.shape == (1, 12, 1) and len(left) == 2 and len(surveyed) == 1
    torch.testing.assert_close(surveyed[0], left[1], rtol=0, atol=0)


def test_reconstruction_errors_of_a_looped_network_are_kept_by_stage(tiny):
    _, twin, data, _, _ = looped(tiny)
    twin.eval()
    samples = prune.calibration(twin, data, [1, 2], 1, 2, 1, False, 0)
    sparse = prune.masked_copy(twin)
    prune.prune(sparse, .5, 'magnitude')
    errors = prune.errors(sparse, twin, samples)
    assert len(errors) == 4 and all(0 < e < float('inf') for e in errors)
    # The middle stages are recorded once per pass.
    assert len(prune.record(twin, 1, samples)) == 2 and len(prune.record(twin, 0, samples)) == 1
