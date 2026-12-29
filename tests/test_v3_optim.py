"""The hybrid optimizer: which parameters Muon trains, and what one step does. The training entry point with it."""
import argparse
import json
import math

import pytest
import torch

from aerofno.v3 import checkpoint, optim
from aerofno.v3.data import LEVELS
from aerofno.v3.model import SphereForecast
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure, extend
from aerofno.v3.train import run, validate_config


def test_orthogonalized_matrices_keep_their_directions_and_lose_their_scale():
    rng = torch.Generator().manual_seed(0)
    left = torch.linalg.qr(torch.randn(24, 24, generator=rng))[0][:, :16]
    right = torch.linalg.qr(torch.randn(40, 40, generator=rng))[0][:, :16]
    x = (left * torch.logspace(0, -1, 16)) @ right.T
    for matrix, u, v in ((x, left, right), (x.T, right, left), (1e6 * x, left, right)):
        # An odd polynomial of x: the singular vectors stay and every singular value ends near one.
        inner = u.T @ optim.orthogonalize(matrix) @ v
        values = inner.diagonal()
        assert values.min() > .6 and values.max() < 1.3
        torch.testing.assert_close(inner, torch.diag(values), rtol=0, atol=1e-4)
        # What x does not span stays out.
        assert torch.linalg.svdvals(optim.orthogonalize(matrix))[16:].max() < 1e-3
    batch = torch.stack((x, -2 * x))
    torch.testing.assert_close(optim.orthogonalize(batch)[1], -optim.orthogonalize(x), rtol=1e-4, atol=1e-5)
    assert not optim.orthogonalize(torch.zeros(3, 5)).any()


def test_every_parameter_has_one_optimizer_and_muon_gets_the_wide_weights(tiny):
    _, _, cfg = tiny
    t = dict(cfg['training'], optimizer='muon', muon_lr=.01)
    net = SphereForecast(dict(cfg['architecture'], width=24, hidden=32, harmonics=4), tiny[0].latitude.numpy(),
                         tiny[0].longitude.numpy(), tiny[0].static, tiny[0].regions,
                         dict(background=tiny[0].background, scale=tiny[0].scale, rho=tiny[0].rho))
    params = configure(net, 'joint')
    opt = optim.build(net, params, t)
    others, matrices = opt.param_groups
    assert others['lr'] == t['lr'] and matrices['lr'] == .01 and matrices['matrix'] and not others['matrix']
    owned = [id(p) for group in opt.param_groups for p in group['params']]
    assert sorted(owned) == sorted(id(p) for p in params)
    names = {id(p): name for name, p in net.named_parameters()}
    muon = {names[id(p)] for p in matrices['params']}
    assert {'lift.weight', 'mix.weight', 'spatial.weight', 'final.3.weight', 'stages.0.project.weight',
            'stages.0.moe.bank.0.0.up.weight'} <= muon
    # Low-rank factors, routers, spectral multipliers, normalizations and biases stay with AdamW.
    assert not any(n.endswith(('.A', '.B', '.bias')) or '.wave.' in n or '.norm.' in n or 'parent' in n
                   or n.startswith(('memory.', 'sphere.', 'stir.')) for n in muon)
    # A partial training mode hands over only the parameters that it trains.
    low = configure(net, 'lora')
    assert [len(g['params']) for g in optim.build(net, low, t).param_groups] == [len(low)]
    assert isinstance(optim.build(net, params, dict(t, optimizer='adamw')), torch.optim.AdamW)
    with pytest.raises(ValueError):
        optim.build(net, params, dict(t, optimizer='sgd'))


def test_adam_group_matches_adamw_and_matrix_group_moves_by_the_learning_rate():
    rng = torch.Generator().manual_seed(1)
    start = torch.randn(20, 30, generator=rng)
    ours, theirs, matrix = (torch.nn.Parameter(start.clone()) for _ in range(3))
    muon = optim.Muon([dict(params=[ours], lr=.01, weight_decay=.1),
                       dict(params=[matrix], lr=.02, weight_decay=0., matrix=True)])
    adamw = torch.optim.AdamW([theirs], lr=.01, weight_decay=.1)
    for _ in range(4):
        grad = torch.randn(20, 30, generator=rng)
        before = matrix.detach().clone()
        for p in (ours, theirs, matrix):
            p.grad = grad.clone()
        muon.step(), adamw.step()
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-6)
        moved = torch.linalg.svdvals((matrix - before).detach()) / .02
        assert moved.min() > .5 and moved.max() < 1.4
    # A parameter without a gradient is left alone, as an expert that no token reached.
    ours.grad = matrix.grad = None
    kept = matrix.detach().clone()
    muon.step()
    torch.testing.assert_close(matrix.detach(), kept, rtol=0, atol=0)
    # The learning rate schedule drives both groups.
    decay = torch.optim.lr_scheduler.LambdaLR(muon, lambda step: .5)
    assert [g['lr'] for g in muon.param_groups] == pytest.approx([.005, .01]) and decay is not None


def test_half_precision_products_give_nearly_the_same_step():
    rng = torch.Generator().manual_seed(2)
    start, grad = torch.randn(64, 32, generator=rng), torch.randn(64, 32, generator=rng)
    moved = []
    for half in (False, True):
        p = torch.nn.Parameter(start.clone())
        p.grad = grad.clone()
        optim.Muon([dict(params=[p], lr=.1, matrix=True)], half=half).step()
        assert p.dtype == torch.float32
        moved.append(p.detach() - start)
    assert 0 < (moved[0] - moved[1]).norm() < .05 * moved[0].norm()


def test_one_member_trains_without_noise_on_the_absolute_error(tiny):
    net, data, cfg = tiny
    configure(net.train(), 'joint')
    terms, scores = rollout(net, data, [1, 2], 2, cfg, Physics(LEVELS), members=1)
    assert all(v.isfinite() for v in terms.values())
    # The noise projections and the memory learn nothing, everything else does.
    assert net.stir.weight.grad is None and net.spark.weight.grad is None
    assert all(p.grad is None for p in net.memory.parameters())
    assert net.lift.weight.grad.abs().sum() > 0
    again = rollout(net, data, [1, 2], 2, cfg, Physics(LEVELS), members=1)[1]
    torch.testing.assert_close(again, scores, rtol=0, atol=0)
    t = cfg['training']
    fine = [dict(steps=1, updates=2, members=1), dict(steps=1, updates=1), dict(steps=2, updates=1)]
    validate_config(dict(cfg, training=dict(t, curriculum=fine)))
    for bad in (dict(curriculum=[dict(steps=1, updates=2, members=1)]), dict(curriculum=fine[::-1]),
                dict(optimizer='sgd'), dict(muon_lr=0.), dict(muon_lr=math.inf), dict(local_frames=0)):
        with pytest.raises(ValueError):
            validate_config(dict(cfg, training=dict(t, **bad)))


def test_training_continues_a_base_and_extends_only_the_knots_that_it_has_not_trained(tiny, tmp_path):
    net, _, cfg = tiny
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T12', stop='2018-01-04T00')
    cfg['forecast']['steps'] = 1
    cfg['training'].update(optimizer='muon', extend_knots=True, validation_cases=1, batch=1)
    for longest in (2, 1):
        with torch.no_grad():
            for layer in (net.lift, net.mix):
                layer.B.normal_(generator=torch.Generator().manual_seed(0))
        extend(net, longest)
        base = tmp_path / f'base{longest}.pt'
        checkpoint.save(base, net, cfg, {})
        config = tmp_path / 'config.json'
        config.write_text(json.dumps(dict(cfg, training=dict(cfg['training'], curriculum=[
            dict(steps=1, updates=1, members=1, peak=1.), dict(steps=1, updates=1, peak=.5)]))))
        out = tmp_path / f'out{longest}'
        run(argparse.Namespace(data=tmp_path, config=config, out=out, grid=None, atlas=None, base=base, fine=None, focus=None,
                               fit_only=False, mode='joint', device='cpu', tf32=False, readers=2, resume=False, save_every=1, rehearse=None, network=1))
        result = checkpoint.load(out / 'model.pt')[0]
        assert not torch.equal(result.lift.weight, net.lift.weight)
        later = result.lift.B[1:]
        if longest == 1:
            assert (later == result.lift.B[:1]).all()
        else:
            # Muon and AdamW decay weights that got no gradient, so the direction is what stays.
            torch.testing.assert_close(later / later.norm(), net.lift.B[1:] / net.lift.B[1:].norm())
        history = [json.loads(line) for line in (out / 'history.jsonl').read_text().splitlines()]
        assert [r['update'] for r in history] == [1, 2] and all('validation_crps' in r for r in history)
