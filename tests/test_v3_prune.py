"""Pruning with masks, and reconstruction of the dense model's stages."""
import argparse
import copy
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from aerofno.v3 import checkpoint, prune
from aerofno.v3.data import Archive, DT, LEVELS, channels, clock
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import TimeLinear
from aerofno.v3.train import validate_config


def test_mask_zeroes_the_merged_weight_at_every_lead_and_its_gradient():
    layer = TimeLinear(4, 3, rank=2, alpha=4, knot_hours=[12, 24, 48, 360], masked=True)
    plain = TimeLinear(4, 3, rank=2, alpha=4, knot_hours=[12, 24, 48, 360])
    assert 'mask' in layer.state_dict() and 'mask' not in plain.state_dict() and plain.mask is None
    plain.load_state_dict(layer.state_dict(), strict=False)
    rng = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in (layer.B, plain.B):
            p.copy_(torch.randn(layer.B.shape, generator=torch.Generator().manual_seed(1)))
    x = torch.randn(5, 4, generator=rng)
    # A mask of ones changes nothing.
    torch.testing.assert_close(layer(x, 3), plain(x, 3), rtol=0, atol=0)
    with torch.no_grad():
        layer.mask[0, 1] = layer.mask[2, 3] = False
    for lead in (1, 3, 30):
        merged = layer.weight_at(lead)
        assert merged[0, 1] == 0 and merged[2, 3] == 0
        expected = plain.weight_at(lead).clone()
        expected[0, 1] = expected[2, 3] = 0
        torch.testing.assert_close(merged, expected, rtol=0, atol=0)
        torch.testing.assert_close(layer(x, lead), F.linear(x, expected, layer.bias))
    layer(x, 3).square().sum().backward()
    assert layer.weight.grad[0, 1] == 0 and layer.weight.grad[2, 3] == 0
    assert layer.weight.grad.abs().sum() > 0 and layer.B.grad.abs().sum() > 0


def test_masked_copy_computes_the_same_until_it_is_pruned(tiny):
    net, data, cfg = tiny
    twin = prune.masked_copy(net)
    assert twin.arch['sparse'] and not net.arch['sparse']
    names = prune.layers(twin)
    # Three shared layers and two per expert, in each of the four stages.
    assert len(names) == 4 * (3 + 2 * 2 * 2) and all(layer.mask.all() for layer in names.values())
    assert all(layer.mask is None for layer in prune.layers(net).values()) and twin.lift.mask is None
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[0:3])[None]
    noise = Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()
    with torch.no_grad():
        torch.testing.assert_close(twin(old, now, calendar, 1, noise)[0], net.eval()(old, now, calendar, 1, noise)[0],
                                   rtol=0, atol=0)
    with pytest.raises(ValueError, match='no masks'):
        prune.prune(net, .5, 'magnitude')
    for bad in (dict(sparsity=1., criterion='magnitude'), dict(sparsity=.5, criterion='random'),
                dict(sparsity=.5, criterion='wanda')):
        with pytest.raises(ValueError):
            prune.prune(twin, **bad)
    with pytest.raises(ValueError):
        validate_config(dict(cfg, architecture=dict(cfg['architecture'], sparse=1)))


def test_magnitude_cuts_the_smallest_of_a_layer_and_wanda_weighs_by_the_input(tiny):
    net, _, _ = tiny
    twin = prune.masked_copy(net)
    before = {name: torch.stack([layer.weight_at(s) for s in prune.LEADS]).abs().mean(0)
              for name, layer in prune.layers(twin).items()}
    share = prune.prune(twin, .5, 'magnitude')
    assert share == pytest.approx(.5, abs=.01)
    for name, layer in prune.layers(twin).items():
        kept, cut = before[name][layer.mask], before[name][~layer.mask]
        assert (~layer.mask).sum() == round(.5 * layer.mask.numel()) and kept.min() >= cut.max()
        assert not layer.weight[~layer.mask].any() and not layer.weight_at(7)[~layer.mask].any()
    # Wanda removes the same number of inputs from every output, and prefers inputs that carry no signal.
    twin = prune.masked_copy(net)
    norms = {name: torch.ones(layer.in_features) for name, layer in prune.layers(twin).items()}
    name = '0.project'
    with torch.no_grad():
        prune.layers(twin)[name].weight[:, 5] = 100.
    norms[name][5] = 0.
    del norms['1.map']
    prune.prune(twin, .25, 'wanda', norms)
    for key, layer in prune.layers(twin).items():
        assert ((~layer.mask).sum(1) == round(.25 * layer.in_features)).all(), key
    assert not prune.layers(twin)[name].mask[:, 5].any()
    # A layer without norms is cut by magnitude, still per output.
    layer = prune.layers(twin)['1.map']
    row = before['1.map'][0]
    assert row[layer.mask[0]].min() >= row[~layer.mask[0]].max()


def test_calibration_holds_analyses_or_the_states_of_the_model_s_own_forecast(tiny):
    net, data, cfg = tiny
    net.eval()
    starts = np.array([1, 2, 3])
    real = prune.calibration(net, data, starts, 2, 2, 2, False, 7)
    own = prune.calibration(net, data, starts, 2, 2, 2, True, 7)
    assert [s[3] for s in real] == [1, 2] == [s[3] for s in own]
    assert all(s[0].shape == (2, len(channels()[0]), 4, 8) and s[4].shape[0] == 2 for s in real)
    ids = np.sort(np.random.default_rng(7).choice(starts, 2, replace=False))
    # The first step starts from analyses either way. The same seed gives the same starts and noise.
    for a, b in zip(real[0], own[0]):
        assert a == b if isinstance(a, int) else torch.equal(a, b)
    torch.testing.assert_close(real[0][1], torch.from_numpy(data.state[ids]))
    torch.testing.assert_close(real[1][0], torch.from_numpy(data.state[ids]))
    torch.testing.assert_close(real[1][1], torch.from_numpy(data.state[ids + 1]))
    torch.testing.assert_close(real[1][2], clock((data.time[ids, None] + np.arange(0, 3) * DT).ravel()).reshape(2, 3, 8))
    # The second step of the generated set continues the forecast of the first.
    old, now, calendar, lead, noise = own[0]
    with torch.no_grad():
        forecast = net.decode(net(old, now, calendar, lead, noise)[0], calendar[:, 2])
    torch.testing.assert_close(own[1][1], forecast)
    torch.testing.assert_close(own[1][0], now)
    assert (own[1][1] - real[1][1]).abs().max() > 0
    assert torch.equal(real[1][4], own[1][4])
    with pytest.raises(ValueError):
        prune.calibration(net, data, starts[:1], 2, 2, 2, False, 7)


def test_reconstruction_brings_a_pruned_stage_back_to_the_dense_one(tiny):
    net, data, _ = tiny
    net.eval()
    torch.manual_seed(0)
    samples = prune.calibration(net, data, np.array([1, 2, 3]), 2, 2, 2, True, 3)
    norms = prune.input_norms(net, samples)
    assert set(norms) <= set(prune.layers(net)) and '0.project' in norms
    tokens = 2 * 2 * 4 * 8
    seen = []
    hook = net.stages[0].project.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    with torch.no_grad():
        for sample in samples:
            net(*sample)
    hook.remove()
    stacked = torch.cat([x.reshape(-1, x.shape[-1]) for x in seen])
    assert len(stacked) == tokens
    torch.testing.assert_close(norms['0.project'], torch.linalg.vector_norm(stacked, dim=0), rtol=1e-4, atol=1e-6)

    plain = prune.masked_copy(net)
    prune.prune(plain, .5, 'wanda', norms)
    start = prune.errors(plain, net, samples)
    assert len(start) == 4 and all(e > 0 for e in start)
    assert prune.errors(prune.masked_copy(net), net, samples) == [0.] * 4
    results = {}
    for propagate_dense in (True, False):
        twin = copy.deepcopy(plain)
        masks = {name: layer.mask.clone() for name, layer in prune.layers(twin).items()}
        last = prune.reconstruct(twin, net, samples, propagate_dense, epochs=40, lr=3e-3, seed=1)
        assert len(last) == 4 and all(np.isfinite(last))
        for name, layer in prune.layers(twin).items():
            assert torch.equal(layer.mask, masks[name]) and not layer.weight[~layer.mask].any()
            assert not layer.weight_at(2)[~layer.mask].any()
        results[propagate_dense] = prune.errors(twin, net, samples)
        # Every stage ends closer to the dense model than the pruned stage started.
        assert all(after < before for after, before in zip(results[propagate_dense], start))
    # The two ways of propagating give the first stage the same inputs, and the later ones different inputs.
    assert results[True][0] == pytest.approx(results[False][0], rel=1e-5)
    assert results[True][1:] != results[False][1:]
    with pytest.raises(ValueError):
        prune.reconstruct(plain, net, samples, epochs=0)


def test_record_gives_what_a_stage_receives_under_either_propagation(tiny):
    net, data, _ = tiny
    net.eval()
    samples = prune.calibration(net, data, np.array([1, 2, 3]), 1, 2, 2, False, 5)
    twin = prune.masked_copy(net)
    prune.prune(twin, .5, 'magnitude')
    dense, sparse = prune.record(net, 1, samples), prune.record(twin, 1, samples)
    (h, lead, season), out = dense[0]
    assert h.shape == (2, 4, 8, 12) and lead == samples[0][3] and season.shape == (2, 4)
    with torch.no_grad():
        torch.testing.assert_close(prune._stage(net, 1, dense[0][0]), out)
        # The pruned first stage passes on something else, and the pruned second stage answers differently.
        assert (sparse[0][0][0] - h).abs().max() > 0
        assert (prune._stage(twin, 1, dense[0][0]) - out).abs().max() > 0


def longer(data, root, frames=14):
    """The tiny archive repeated to `frames` analyses, with a wind that keeps changing."""
    state = np.concatenate([np.array(data.state)] * 3)[:frames].copy()
    state[:, 2] = np.sin(np.arange(frames))[:, None, None] * .3
    names, units = channels()
    np.savez(root / 'coords.npz', time=data.time[0] + np.arange(frames) * DT, names=names, units=units,
             levels=LEVELS, lat=data.lat, lon=data.lon)
    np.save(root / 'state.npy', state)
    return Archive(root)


def test_pruning_entry_point_writes_a_sparse_model_that_loads_and_trains(tiny, tmp_path):
    net, data, cfg = tiny
    root = tmp_path / 'long'
    root.mkdir()
    data = longer(data, root)
    cfg = dict(cfg, period=dict(start=str(data.time[0]), validation=str(data.time[9]), stop=str(data.time[-1] + DT)))
    validate_config(cfg)
    checkpoint.save(tmp_path / 'dense.pt', net, cfg, {})
    out = tmp_path / 'sparse.pt'
    args = argparse.Namespace(model=tmp_path / 'dense.pt', data=root, out=out, sparsity=.5, criterion='wanda',
                              reconstruct=True, inputs='dense', calibration='generated', samples=4, heldout=2,
                              batch=2, epochs=2, lr=1e-3, seed=0, validate=True, device='cpu')
    prune.run(args)
    report = json.loads(out.with_suffix('.json').read_text())
    assert report['sparsity'] == pytest.approx(.5, abs=.02) and report['base_sha256'] == checkpoint.digest(args.model)
    assert report['weights']['removed'] == sum(int((~layer.mask).sum()) for layer in
                                               prune.layers(checkpoint.load(out)[0]).values())
    assert report['weights']['prunable'] < report['weights']['parameters']
    assert len(report['error']['calibration']) == 4 == len(report['error']['heldout']) == len(report['last_loss'])
    assert set(report['validation_crps']) == {'dense', 'pruned'}
    assert all(np.isfinite(list(report['validation_crps'].values())))
    sparse, saved = checkpoint.load(out)
    assert saved['architecture']['sparse'] and sparse.arch['sparse']
    assert all(not layer.mask.all() for layer in prune.layers(sparse).values())
    dense, kept = checkpoint.load(args.model)
    assert not kept['architecture']['sparse']
    assert all(layer.mask is None for layer in prune.layers(dense).values())
    # Further training keeps the removed weights at zero.
    params = [p for p in sparse.train().parameters()]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=.1)
    rollout(sparse, data, [1], 2, saved, Physics(LEVELS), generator=torch.Generator().manual_seed(0))
    opt.step()
    for layer in prune.layers(sparse).values():
        assert not layer.weight[~layer.mask].any() and layer.weight[layer.mask].any()
    for bad in (dict(samples=3), dict(heldout=0)):
        with pytest.raises(ValueError):
            prune.run(argparse.Namespace(**{**vars(args), **bad, 'out': tmp_path / 'never.pt'}))
    # An analysis-only calibration and inputs from the pruned stages run through the same entry point.
    other = argparse.Namespace(**{**vars(args), 'out': tmp_path / 'other.pt', 'criterion': 'magnitude',
                                  'inputs': 'pruned', 'calibration': 'analyses', 'validate': False})
    prune.run(other)
    assert json.loads(other.out.with_suffix('.json').read_text())['inputs'] == 'pruned'
