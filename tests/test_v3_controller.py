"""Several networks around one first guess, and the controller that shares the globe between them."""
import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, controller
from aerofno.v3.data import C, LEVELS, clock
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout
from aerofno.v3.physics import Physics
from aerofno.v3.temporal import configure
from aerofno.v3.train import load_focus

SETTINGS = dict(networks=4, km=1000., pull=1e-6, tolerance=.002, alike=.98, outside=.25)


def moved(net, seed, size=.05):
    """A network with other trained layers around the same first guess."""
    rng = torch.Generator().manual_seed(seed)
    layers = {k: v + size * torch.randn(v.shape, generator=rng) if v.is_floating_point() else v
              for k, v in controller.sets(net)[0].items()}
    return controller.build(net, [layers])


def products(*fields):
    """Mean products [83,H,W,K,K] of errors [cases,H,W] that all variables share."""
    e = torch.stack(fields)
    return torch.einsum('kbhw,lbhw->hwkl', e, e).expand(C, -1, -1, -1, -1) / e.shape[1]


def test_a_neighbourhood_mean_keeps_constants_and_spreads_as_far_as_asked():
    lat = (np.arange(32) + .5) * 180 / 32 - 90
    torch.testing.assert_close(controller.smooth(torch.full((2, 32, 64), 3.), lat, 1000.), torch.full((2, 32, 64), 3.))
    point = torch.zeros(32, 64)
    point[16, 10] = 1.
    near = controller.smooth(point, lat, 1000.)
    assert near.argmax() == 16 * 64 + 10
    # A Gaussian falls to exp(-1/2) after 1000 km: 1.6 cells of 625 km at the equator.
    for value in (near[16, 11], near[17, 10]):
        assert float(value / near[16, 10]) == pytest.approx(np.exp(-.5 * (625.5 / 1000)**2), rel=.02)


def test_parts_follow_the_errors():
    rng = torch.Generator().manual_seed(0)
    lat = (np.arange(8) + .5) * 180 / 8 - 90
    a, b, other = torch.randn(3, 16000, 8, 16, generator=rng)
    # Independent errors: parts in inverse proportion to the square errors.
    part = controller.shares(products(a, 2 * b), lat, 1000., 1e-6)
    torch.testing.assert_close(part[0], torch.full((C, 8, 16), .8), atol=.02, rtol=0)
    torch.testing.assert_close(part.sum(0), torch.ones(C, 8, 16))
    # A worse network whose errors contain those of the better one gets nothing, and the rest still adds to one.
    part = controller.shares(products(a, a + .5 * b, other), lat, 1000., 1e-6)
    assert part.min() >= 0 and part[1].max() < .05
    torch.testing.assert_close(part[0], part[2], atol=.05, rtol=0)
    # A strong pull makes them equal.
    torch.testing.assert_close(controller.shares(products(a, 2 * b), lat, 1000., 1e4)[0], torch.full((C, 8, 16), .5),
                               atol=1e-3, rtol=0)
    # Where one network is better it gets more.
    north = torch.where(torch.arange(8) >= 4, .3, 3.)[:, None]
    part = controller.shares(products(a * north, b), lat, 500., 1e-6)
    assert part[0, :, 6].min() > .85 and part[0, :, 1].max() < .15


def test_the_marked_cells_hold_the_load_on_the_smallest_area():
    density, area = torch.tensor([[5., 1., 1.], [1., 4., 1.]]), torch.full((2, 3), 1 / 6)
    assert controller.mark(density, area).tolist() == [[True, False, False], [False, True, False]]
    assert controller.mark(density, area, .3).sum() == 1
    assert controller.mark(torch.ones(2, 3), area).sum() == 3


def test_a_blend_is_the_weighted_mean_of_its_networks(tiny, tmp_path):
    net, data, cfg = tiny
    pair = [net.eval(), moved(net, 1)]
    both = controller.join(pair)
    old, now = data.batch([1, 2], 0)[0].unbind(1)
    calendar = torch.stack([clock(data.time[i - 1:i + 2]) for i in (1, 2)])
    noise = Stream(net, 2, 1, torch.Generator().manual_seed(0)).next()
    with torch.no_grad():
        alone = torch.stack([n(old, now, calendar, 1, noise)[0] for n in pair])
        assert not torch.allclose(alone[0], alone[1])
        torch.testing.assert_close(both.separate(old, now, calendar, 1, noise), alone)
        torch.testing.assert_close(both(old, now, calendar, 1, noise)[0], alone.mean(0))
        both.share[0], both.share[1] = .25, .75
        both.share[:, 3] = torch.tensor([1., 0.])[:, None, None]
        blend = both(old, now, calendar, 1, noise)[0]
        torch.testing.assert_close(blend[:, 3], alone[0][:, 3])
        torch.testing.assert_close(blend[:, 4:], .25 * alone[0][:, 4:] + .75 * alone[1][:, 4:])
    checkpoint.save(tmp_path / 'both.pt', both, dict(cfg, architecture=both.arch), {})
    restored, stored = checkpoint.load(tmp_path / 'both.pt')
    assert stored['architecture']['networks'] == 2
    with torch.no_grad():
        torch.testing.assert_close(restored(old, now, calendar, 1, noise)[0], blend, rtol=0, atol=0)
    # The parts of the state are found again.
    for found, given in zip(controller.sets(both), pair):
        for k, v in controller.sets(given)[0].items():
            torch.testing.assert_close(found[k], v, rtol=0, atol=0)
    # The modes of training treat all networks alike.
    configure(both, 'transfer')
    learns = [{n for n, p in part.named_parameters() if p.requires_grad and n.split('.')[0] in net.trained()}
              for part in (both, both.twins[0])]
    assert learns[0] == learns[1] and 'stir.weight' in learns[0] and 'lift.weight' not in learns[0]
    # All of them learn when a blend is trained as a whole.
    configure(both.train(), 'joint')
    rollout(both, data, [1], 1, cfg, Physics(LEVELS), generator=torch.Generator().manual_seed(1))
    assert both.lift.weight.grad.abs().sum() > 0 and both.twins[0].lift.weight.grad.abs().sum() > 0


def test_only_networks_around_the_same_first_guess_are_joined(tiny):
    net = tiny[0].eval()
    other = moved(net, 1)
    other.scale[0] *= 2
    with pytest.raises(ValueError, match='same first guess'):
        controller.join([net, other])


def test_the_controller_drops_copies_and_keeps_what_helps(tiny):
    net, data, cfg = tiny
    rng = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 500, *net.shape, generator=rng)
    trio = controller.join([net.eval(), moved(net, 1), moved(net, 2)])
    # The third network errs exactly like the first one.
    made, density, report = controller.rebalance(trio, products(a, b, a), cfg, SETTINGS)
    assert len(report['dropped']) == 1 and report['dropped'][0] in (0, 2) and made.arch['networks'] == 2
    assert report['blend'] == pytest.approx(.5**.5, rel=.05) and report['after'] == pytest.approx(report['blend'], rel=1e-3)
    assert report['part'] == pytest.approx([.5, .5], abs=.05) and sum(report['load']) == pytest.approx(1, abs=1e-3)
    names = controller.sets(trio)
    for found, k in zip(controller.sets(made), report['kept']):
        torch.testing.assert_close(found['lift.weight'], names[k]['lift.weight'], rtol=0, atol=0)
    # A limit on their number drops the least useful one.
    made, _, report = controller.rebalance(trio, products(a, b, 3 * (a + b)), cfg, dict(SETTINGS, networks=1))
    assert made.arch['networks'] == 1 and not made.twins and report['part'] == [1.]


def test_the_plan_splits_the_busiest_network_or_asks_for_a_new_one(tiny):
    net, data, cfg = tiny
    h, w = net.shape
    pair = controller.join([net.eval(), moved(net, 1)])
    density = torch.ones(2, h, w)
    density[1, :, :2] = 50.
    report = dict(kept=[0, 1], correlation=[[1., .9], [.9, 1.]], load=[.3, .7])
    jobs = controller.plan(pair, density, report, SETTINGS, 0)
    assert report['action'] == 'clone' and report['parent'] == 1 and len(jobs) == 2
    for start, focus in jobs:
        torch.testing.assert_close(start.lift.weight, pair.twins[0].lift.weight, rtol=0, atol=0)
        assert set(focus.unique().tolist()) == {.25, 1.}
    # Together they cover the globe once.
    assert ((jobs[0][1] == 1) ^ (jobs[1][1] == 1)).all()
    report = dict(kept=[0, 1], correlation=[[1., .99], [.99, 1.]], load=[.3, .7])
    (start, focus), = controller.plan(pair, density, report, SETTINGS, 0)
    assert report['action'] == 'create' and focus is None and start.arch['networks'] == 1
    assert not torch.allclose(start.lift.weight, net.lift.weight)
    torch.testing.assert_close(start.scale, net.scale)


def test_the_focus_weights_the_score(tiny, tmp_path):
    net, data, cfg = tiny
    np.save(tmp_path / 'focus.npy', np.where(np.arange(8) < 4, 1., .25) * np.ones((4, 1)))
    focus = load_focus(tmp_path / 'focus.npy', net)
    area = net.area[0, 0]
    assert float((focus * area).sum() / area.sum()) == pytest.approx(1)
    score = lambda focus: rollout(net.eval(), data, [1], 1, cfg, generator=torch.Generator().manual_seed(1), focus=focus)[1]
    with torch.no_grad():
        even = score(None)
        torch.testing.assert_close(score(torch.ones(4, 8)), even)
        halves = [score(torch.where((torch.arange(8) < 4) == first, 2., 1e-9).expand(4, 8)) for first in (True, False)]
    torch.testing.assert_close((halves[0] + halves[1]) / 2, even)
    np.save(tmp_path / 'bad.npy', np.zeros((4, 8)))
    with pytest.raises(ValueError, match='positive weight'):
        load_focus(tmp_path / 'bad.npy', net)


def test_the_controller_runs_by_itself(tiny, tmp_path):
    net, data, cfg = tiny
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T12', stop='2018-01-04T00')
    cfg['forecast']['steps'] = 1
    cfg['training'].update(validation_cases=1, batch=1, curriculum=[dict(steps=1, updates=1)])
    checkpoint.save(tmp_path / 'base.pt', net, dict(cfg, architecture=net.arch), {})
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(cfg))
    args = dict(data=tmp_path, base=tmp_path / 'base.pt', join=[], config=config, networks=3, jobs=2, cases=4, km=1000.,
                pull=.02, tolerance=0., alike=.98, outside=.25, divide=0, limit=None, device='cpu')
    out = tmp_path / 'shared'
    controller.run(argparse.Namespace(**args, out=out, rounds=1))
    told = json.loads((out / 'controller.json').read_text())['history']
    assert [step['step'] for step in told] == ['start', 'round 1'] and told[0]['action'] == 'clone'
    assert told[1]['networks_seen'] == 3 and told[1]['blend'] <= min(told[1]['error_alone']) + 1e-5
    # The clones learned from the parent, each with its own focus and its own order of cases.
    runs = [json.loads((out / 'round1' / f'network{i}' / 'run.json').read_text()) for i in range(2)]
    assert runs[0]['focus'] != runs[1]['focus']
    assert runs[0]['config']['training']['seed'] != runs[1]['config']['training']['seed']
    made, stored = checkpoint.load(out / 'model.pt')
    assert made.arch['networks'] == stored['architecture']['networks'] == len(told[1]['kept'])
    # Networks that were trained elsewhere can be joined to it without any training.
    controller.run(argparse.Namespace(**dict(args, join=[Path(out / 'round1' / 'network0' / 'model.pt')]),
                                      out=tmp_path / 'joined', rounds=0))
    assert json.loads((tmp_path / 'joined' / 'controller.json').read_text())['history'][0]['networks_seen'] == 2
