"""Hidden units that divide and die, and the controller that lets its clones grow."""
import argparse
import copy
import itertools
import json

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, controller, growth, train
from aerofno.v3.data import LEVELS, Archive, clock
from aerofno.v3.model import SphereForecast
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import TimeLinear


@pytest.fixture
def tissue(tiny, tmp_path):
    """Dense networks with something to say at every lead, and an archive with weather in it."""
    net, data, cfg = tiny
    cfg['architecture'].update(trunk='dense', hidden=20)
    cfg['loss'].update(mass=0., water=0., energy=0., hydrostatic=0.)
    rng = torch.Generator().manual_seed(0)
    state = torch.from_numpy(np.array(data.state))
    for some, size in ((slice(5, 18), 3.), ([0, 2, 3], 1.), (slice(31, 70), 1.)):
        state[:, some] += size * torch.randn(state[:, some].shape, generator=rng)
    np.save(tmp_path / 'state.npy', state.numpy())

    def build(**extra):
        stats = {k: getattr(net, k) for k in checkpoint.STATS}
        with torch.random.fork_rng():
            torch.manual_seed(1)
            made = SphereForecast(dict(cfg['architecture'], **extra), net.latitude.numpy(), net.longitude.numpy(),
                                  net.static, net.regions, stats)
            with torch.no_grad():
                for layer in made.modules():
                    if isinstance(layer, TimeLinear):
                        layer.B.normal_(std=.1)
                made.final[-1].weight.normal_(std=.3)
                for stage in made.stages:
                    stage.moe_gain.fill_(1.)
                    if stage.wide.receptors is not None:
                        stage.wide.receptors.weight.normal_(std=.4)
        return made.eval()
    return build, Archive(tmp_path), cfg


def forecasts(net, data):
    """Noise-free forecasts at a trained knot, between two knots and at the last lead."""
    old, now = data.batch([1, 2], 0)[0].unbind(1)
    calendar = torch.stack([clock(data.time[i - 1:i + 2]) for i in (1, 2)])
    with torch.no_grad():
        return torch.stack([net(old, now, calendar, lead)[0] for lead in (1, 3, 30)])


@pytest.mark.parametrize('sparse,signals', [(False, 0), (True, 0), (False, 3)])
def test_daughters_that_do_not_part_change_no_forecast(tissue, sparse, signals):
    build, data, cfg = tissue
    net = build(sparse=sparse, signals=signals)
    if sparse:
        with torch.no_grad():
            for layer in growth.wide(net):
                for part in (layer.up, layer.down):
                    part.mask.copy_(torch.rand(part.mask.shape, generator=torch.Generator().manual_seed(2)) > .4)
    signals = growth.listen(net, data, np.arange(1, 5), cfg, tokens=32, batch=1)
    chosen = [(index, way, torch.arange(20) % 3 == i % 3, torch.zeros(20, dtype=torch.bool))
              for i, (index, way, _, _) in enumerate(growth.plan(net, signals, 0))]
    made, predicted = growth.develop(net, signals, chosen, 0.)
    assert predicted == 0 and growth.widths(made) == made.arch['hidden'] == [27, 27, 26, 27]
    torch.testing.assert_close(forecasts(made, data), forecasts(net, data), rtol=1e-5, atol=1e-5)
    # With a step they part in opposite directions around the mother.
    apart = growth.develop(net, signals, chosen, .5)[0].stages[0].wide.up.weight
    torch.testing.assert_close((apart[0] + apart[20]) / 2, net.stages[0].wide.up.weight[0])
    assert (apart[0] - apart[20]).norm() > .1 * apart[0].norm()


@pytest.mark.parametrize('signals', [0, 3])
def test_the_splitting_matrix_predicts_the_change_of_the_loss(tissue, signals):
    build, data, cfg = tissue
    net, ids = build(signals=signals), np.arange(1, 5)
    # Both halves hear the same cases, so the index is the plain lowest eigenvalue.
    signals = growth.listen(net, data, np.concatenate((ids, ids)), cfg, tokens=32)
    for curvature, _, _ in signals:
        torch.testing.assert_close(growth.splitting(curvature)[0], torch.linalg.eigvalsh(curvature[0])[:, 0],
                                   atol=1e-6, rtol=1e-3)
    chosen, start = growth.plan(net, signals, 12), growth.loss(net, data, ids, cfg)
    assert sum(int(c[2].sum()) for c in chosen) == 12 and not any(c[3].any() for c in chosen)
    for step in (.02, .04):
        made, predicted = growth.develop(net, signals, chosen, step)
        assert predicted < 0 and growth.loss(made, data, ids, cfg) - start == pytest.approx(predicted, rel=.1)
    # A direction that only one half of the cases likes is worth what the other half says.
    a, b = torch.diag(torch.tensor([-1., 0., 2.])), torch.diag(torch.tensor([3., -.1, 2.]))
    index, way = growth.splitting(torch.stack((a, b))[:, None])
    assert float(index) == pytest.approx((3. + 0.) / 2) and way.abs().argmax() == 1


def test_units_compete_for_divisions_and_for_their_lives(tissue):
    build, data, cfg = tissue
    net = build()
    with torch.no_grad():
        # Four units of stage B pass on almost nothing, and two of stage C always the same.
        net.stages[1].wide.down.weight[:, :4] *= 1e-4
        net.stages[1].wide.down.A[:, :4] *= 1e-4
        net.stages[2].wide.up.weight[:2] = 0.
        net.stages[2].wide.up.B[:, :2] = 0.
        net.stages[2].wide.up.bias[:2] = 2.
    signals = growth.listen(net, data, np.arange(1, 5), cfg, tokens=32, batch=1)
    chosen = growth.plan(net, signals, 10, limit=74)
    divided, died = ([c[k].nonzero()[:, 0].tolist() for c in chosen] for k in (2, 3))
    count = sum(map(len, divided))
    assert 0 < count <= 10 and sum(map(len, died)) == 80 + count - 74
    assert set(range(4)) - set(divided[1]) <= set(died[1]) and set(range(2)) - set(divided[2]) <= set(died[2])
    # The ones that divide have the lowest indices of all, and all of them would lower the loss.
    index = torch.cat([c[0] for c in chosen])
    marked = torch.cat([c[2] for c in chosen])
    assert index[marked].max() < 0 and index[marked].max() <= index[~marked].min()
    # What the silent and the constant units gave is still there without them.
    alone = [(i, way, torch.zeros_like(a), torch.zeros_like(a)) for i, way, a, _ in chosen]
    alone[1][3][:4] = alone[2][3][:2] = True
    made, _ = growth.develop(net, signals, alone, .1)
    assert growth.widths(made) == [20, 16, 18, 20]
    torch.testing.assert_close(forecasts(made, data)[0], forecasts(net, data)[0], rtol=1e-3, atol=1e-3)
    # No stage is left with fewer units than its low-rank updates need.
    assert all(int((~c[3]).sum()) >= 2 for c in growth.plan(net, signals, 1, limit=1))


def test_nothing_divides_where_no_step_lowers_the_loss(tissue, monkeypatch):
    build, data, cfg = tissue
    net = build()
    scores = itertools.count(1.)
    monkeypatch.setattr(growth, 'loss', lambda *args: next(scores))
    made, report = growth.cycle(net, data, np.tile(np.arange(1, 5), 4), cfg, 8, tokens=32)
    assert made is net and report['step'] == 0 and report['units_after'] == report['units_before'] == [20] * 4


def test_networks_of_different_width_are_blended(tissue):
    build, data, cfg = tissue
    net = build()
    signals = growth.listen(net, data, np.arange(1, 5), cfg, tokens=32, batch=1)
    wider = growth.develop(net, signals, growth.plan(net, signals, 7), .4)[0]
    # The blend of a blend and a third network, all of different width.
    third = growth.develop(net, signals, growth.plan(net, signals, 3), .4)[0]
    both = controller.join([controller.join([net, wider]), third])
    assert both.arch['networks'] == 3 and growth.widths(both) == growth.widths(wider)
    mean = (forecasts(net, data) + forecasts(wider, data) + forecasts(third, data)) / 3
    torch.testing.assert_close(forecasts(both, data), mean, rtol=1e-5, atol=1e-5)
    # Idle units go when a network leaves the blend.
    alone = growth.strip(controller.build(both, [controller.sets(both)[2]]))
    assert growth.widths(alone) == growth.widths(third)
    torch.testing.assert_close(forecasts(alone, data), forecasts(third, data), rtol=1e-5, atol=1e-5)
    assert growth.strip(net) is net
    with pytest.raises(ValueError, match='single network'):
        growth.wide(both)


def test_a_grown_network_goes_on_training(tissue, tmp_path):
    build, data, cfg = tissue
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T12', stop='2018-01-04T00')
    cfg['forecast']['steps'] = 1
    cfg['training'].update(validation_cases=1, batch=1, curriculum=[dict(steps=1, updates=1)])
    net, config = build(), tmp_path / 'config.json'
    checkpoint.save(tmp_path / 'base.pt', net, dict(cfg, architecture=net.arch), {})
    config.write_text(json.dumps(cfg))
    args = dict(data=tmp_path, base=tmp_path / 'base.pt', config=config, device='cpu')
    sizes = dict(divide=6, limit=82, signals=3, signs=False, eddies=0, grain=0, rest=0, fine=False, cases=3, tokens=32)
    # Three starts are too few for two halves of batches of four.
    with pytest.raises(ValueError, match='two batches'):
        growth.run(argparse.Namespace(**args, **sizes, out=tmp_path / 'grown'))
    with pytest.MonkeyPatch.context() as patch:
        listen = growth.listen
        patch.setattr(growth, 'listen', lambda *a: listen(*a, batch=1))
        patch.setattr(growth, 'listeners', lambda *a: np.array([1, 2, 1, 2, 1, 2, 1, 2]))
        growth.run(argparse.Namespace(**args, **sizes, out=tmp_path / 'grown'))
        made, stored = checkpoint.load(tmp_path / 'grown/model.pt')
        report = torch.load(tmp_path / 'grown/model.pt', weights_only=True)['selection']['growth']
        assert growth.widths(made) == stored['architecture']['hidden'] == report['units_after']
        assert made.arch['signals'] == 3
        assert sum(report['units_after']) == 80 + sum(report['divided']) - sum(report['died']) <= 82
        assert sum(report['divided']) > 0 and report['loss'] > min(t['loss'] for t in report['tried'])
        train.run(argparse.Namespace(data=tmp_path, base=tmp_path / 'grown/model.pt', out=tmp_path / 'trained',
                                     config=tmp_path / 'grown/config.json', grid=None, atlas=None, relief=None,
                                     fine=None, focus=None, fit_only=False, mode='joint', device='cpu', tf32=False, readers=2, resume=False, save_every=1, rehearse=None, network=1))
        assert growth.widths(checkpoint.load(tmp_path / 'trained/model.pt')[0]) == growth.widths(made)
        # The controller lets both clones grow, each by the signals of its own part of the globe.
        controller.run(argparse.Namespace(**args, join=[], out=tmp_path / 'shared', rounds=1, networks=3, jobs=2,
                                          cases=4, km=1000., pull=.02, tolerance=0., alike=.98, outside=.25,
                                          divide=6, limit=None))
    told = json.loads((tmp_path / 'shared/controller.json').read_text())['history']
    grown = [g['units_after'] for g in told[0]['growth']]
    assert told[0]['action'] == 'clone' and all(sum(units) > 80 for units in grown)
    for i, units in enumerate(grown):
        assert growth.widths(checkpoint.load(tmp_path / f'shared/round1/network{i}/model.pt')[0]) == units


def test_the_generator_makes_a_network_for_every_cell(tissue):
    build, data, cfg = tissue
    plain = build()
    net = growth.equip(plain, signals=3)
    assert net.arch['signals'] == 3 and set(net.trained()) == {*plain.trained(), 'generator'}
    # Units without receptors do not react.
    torch.testing.assert_close(forecasts(net, data), forecasts(plain, data), rtol=0, atol=0)
    with pytest.raises(ValueError, match='already'):
        growth.equip(net, signals=3)
    rng = torch.Generator().manual_seed(3)
    layer = net.stages[1].wide
    with torch.no_grad():
        layer.receptors.weight.normal_(generator=rng)
    h, x = torch.randn(2, 2, 4, 8, 12, generator=rng)
    signals = net.generator(h, 5)
    torch.testing.assert_close(signals.square().mean(-1), torch.ones(2, 4, 8), rtol=.05, atol=0)
    made = layer(x, 5, signals)
    for b, i, j in ((0, 0, 0), (1, 3, 6)):
        own = layer.down.weight_at(5) * (1 + (layer.receptors.weight @ signals[b, i, j]).tanh())
        torch.testing.assert_close(made[b, i, j], own @ torch.nn.functional.silu(
            layer.up.weight_at(5) @ x[b, i, j] + layer.up.bias) + layer.down.bias)
    # Daughters with opposite receptors share what the mother said, and all of it reaches the loss.
    signals = growth.listen(net, data, np.arange(1, 5), cfg, tokens=32, batch=1)
    chosen = growth.plan(net, signals, 9)
    apart = growth.develop(net, signals, chosen, .4)[0]
    for stage, mother, (_, _, dividing, _) in zip(apart.stages, net.stages, chosen):
        first = stage.wide.receptors.weight[:20][dividing]
        second = stage.wide.receptors.weight[20:]
        torch.testing.assert_close((first + second) / 2, mother.wide.receptors.weight[dividing])
        assert ((first - second).norm(dim=1) > 0).all()
    apart.train()
    rollout(apart, data, [1], 1, cfg, Physics(LEVELS), 2)
    # A waits for B, which starts at zero as in every low-rank update.
    assert all(p.grad.abs().sum() > 0 for name, p in apart.generator.named_parameters() if not name.endswith('.A'))
    # A blend carries one generator per network.
    both = controller.join([net, apart.eval()])
    torch.testing.assert_close(forecasts(both, data), (forecasts(net, data) + forecasts(apart, data)) / 2,
                               rtol=1e-5, atol=1e-5)
    # A network without one gets a generator that none of its units hears.
    mixed = controller.join([plain, net])
    assert mixed.arch['signals'] == 3 and growth.widths(mixed) == growth.widths(net)
    torch.testing.assert_close(forecasts(mixed, data), (forecasts(plain, data) + forecasts(net, data)) / 2,
                               rtol=1e-5, atol=1e-5)


def test_the_width_of_every_stage_is_checked(tissue):
    cfg = copy.deepcopy(tissue[2])
    cfg['architecture']['hidden'] = [20, 24, 28, 20]
    train.validate_config(cfg)
    for wrong in ([20, 24, 28], [20, 24, 28, 0], 0, 20.):
        cfg['architecture']['hidden'] = wrong
        with pytest.raises(ValueError, match='hidden'):
            train.validate_config(cfg)
    cfg['architecture'].update(hidden=[20] * 4, trunk='routed')
    with pytest.raises(ValueError, match='hidden'):
        train.validate_config(cfg)
    with pytest.raises(ValueError, match='signals'):
        tissue[0](trunk='routed', signals=3)
