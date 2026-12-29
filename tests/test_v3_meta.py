"""A generator of extra terms that learns from reward (aerofno.v3.meta) and the term that it adds."""
import argparse
import json
import math

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, controller, growth, meta
from aerofno.v3.data import C, DT
from aerofno.v3.model import SphereForecast
from aerofno.v3.objective import channel_weights


@pytest.fixture
def dense(tiny):
    net, archive, cfg = tiny
    cfg['architecture'].update(trunk='dense', hidden=16)
    torch.manual_seed(5)
    made = SphereForecast(cfg['architecture'], archive.lat, archive.lon, net.static, net.regions,
                          {k: getattr(net, k) for k in checkpoint.STATS})
    return made, archive, cfg


def forecast(net, archive, i=1):
    frames, phases, _ = archive.batch([i], 1)
    with torch.no_grad():
        return net(frames[:, 0], frames[:, 1], phases, 1)[0]


def planted(count, inputs, generator):
    """Cells whose error is a bent function of two of the inputs, plus as much that nothing explains."""
    seen = torch.randn(count, inputs, generator=generator)
    left = .1 * torch.randn(count, C, generator=generator)
    left[:, :5] += (seen[:, :1] * seen[:, 1:2]).tanh()
    return seen, left, torch.ones(count, C)


def test_the_generator_takes_mean_and_variance_from_the_better_half():
    source = meta.MetaGenerator(torch.zeros(3), variance=.04, last=.01, fade=.5)
    drawn = source.draw(2000, torch.Generator().manual_seed(0))
    assert drawn.shape == (2000, 3) and drawn.var(0).mean().item() == pytest.approx(.04, rel=.1)
    population = torch.tensor([[1., 0, 0], [0, 2., 0], [0, 0, 3.], [9., 9, 9]])
    source.learn(population, torch.tensor([.1, .5, .2, -1.]))
    share = torch.tensor([math.log(3), math.log(3) / 2])
    share = share / share.sum()
    elite = population[[1, 2]]
    torch.testing.assert_close(source.mean, share @ elite)
    # Around the old mean, plus what fades from the first variance to the last.
    torch.testing.assert_close(source.variance, share @ elite.square() + .025)
    source.learn(population, torch.tensor([.1, .5, .2, -1.]))
    assert source.added == pytest.approx(.0175)
    with pytest.raises(ValueError):
        source.learn(population[:1], torch.tensor([1.]))
    with pytest.raises(ValueError):
        meta.MetaGenerator(torch.zeros(3), variance=1e-5, last=1e-3)


def test_the_search_finds_a_planted_term_and_the_reward_decides():
    rng = torch.Generator().manual_seed(1)
    fit, reward, back = (planted(n, 6, rng) for n in (4000, 2000, 2000))
    shapes = meta.sizes(6, 8)
    start = torch.cat([.4 * torch.randn(8 * 6, generator=rng), torch.zeros(8 + C * 8 + C)])
    how = dict(population=6, batch=256, rate=3e-3, generator=rng)
    found, history = meta.search(start, shapes, fit, reward, 25, steps=20, **how)
    share = meta.explained(found, shapes, *back)
    # The term can explain 5 of the 87 units of weighted error at most, here 0.67 of all.
    assert share > .3 and history[-1]['mean'] > history[0]['mean'] and len(history) == 25
    assert sum(h['learned_in_elite'] for h in history) > 25
    blind, _ = meta.search(start, shapes, fit, reward, 25, steps=0, **how)
    assert meta.explained(blind, shapes, *back) < share / 2
    # Candidates that learn from days with another error get no reward, and the generator does not follow them.
    misled = (fit[0], fit[1][torch.randperm(len(fit[1]), generator=rng)].neg(), fit[2])
    kept, told = meta.search(found, shapes, misled, reward, 5, steps=20, **how)
    assert meta.explained(kept, shapes, *back) > share - .05
    with pytest.raises(ValueError):
        meta.search(start, shapes, fit, reward, 0, **how)


def test_a_term_alone_stops_where_the_reward_liked_it_best():
    rng = torch.Generator().manual_seed(3)
    seen, left, weight = planted(600, 6, rng)
    fit, reward = (seen[:40], left[:40], weight[:40]), (seen[40:], left[40:], weight[40:])
    shapes = meta.sizes(6, 8)
    start = torch.cat([.4 * torch.randn(8 * 6, generator=rng), torch.zeros(8 + C * 8 + C)])
    # Forty cells are learned by heart: the reward falls while the fit still improves.
    last, kept = meta.stopped(start, shapes, fit, reward, 30, 20, batch=40, rate=1e-2, generator=rng)
    assert meta.explained(last, shapes, *fit) > meta.explained(kept, shapes, *fit)
    assert meta.explained(kept, shapes, *reward) > meta.explained(last, shapes, *reward)
    assert meta.explained(kept, shapes, *reward) >= 0
    same, untouched = meta.stopped(start, shapes, fit, reward, 0, 20)
    assert torch.equal(same, start) and torch.equal(untouched, start)


def test_an_added_term_does_in_the_model_what_the_search_saw(dense):
    net, archive, cfg = dense
    made = growth.equip(net, extra=5)
    assert made.arch['extra'] == 5 and 'extra' in made.trained() and torch.equal(forecast(made, archive), forecast(net, archive))
    weights, ids = channel_weights(cfg), np.arange(1, 5)
    draw = lambda: torch.Generator().manual_seed(2)
    seen, left, weight = meta.collect(made, archive, ids, weights, 16, draw())
    cells = math.prod(net.shape)
    assert seen.shape == (4 * 16, made.extra.expand.in_features) and left.shape == weight.shape == (4 * 16, C)
    # Latent field, both input states with the static and calendar fields, no signs.
    assert seen.shape[1] == net.arch['width'] + 2 * C + 14
    genome = meta.genome_of(made.extra)
    assert not meta.explained(genome, meta.sizes(seen.shape[1], 5), seen, left, weight)
    genome = genome + .2 * torch.randn(genome.shape, generator=draw())
    told = meta.term(genome, meta.sizes(seen.shape[1], 5), seen)
    meta.install(made, genome)
    again, after, _ = meta.collect(made, archive, ids, weights, 16, draw())
    torch.testing.assert_close(again, seen)
    torch.testing.assert_close(after, left - told, atol=2e-4, rtol=1e-4)
    assert not torch.equal(forecast(made, archive), forecast(net, archive))
    with pytest.raises(ValueError, match='tokens'):
        meta.collect(made, archive, ids, weights, cells + 1)
    with pytest.raises(ValueError, match='one network'):
        meta.collect(net, archive, ids, weights, 16)
    # The term reads the signs if the network computes them, and other networks join it silently.
    signed = growth.equip(net, extra=5, signs=True)
    assert signed.extra.expand.in_features == seen.shape[1] + 4 * 9
    both = controller.join([net, made])
    assert both.arch['networks'] == 2 and both.arch['extra'] == 5
    frames, phases, _ = archive.batch([1], 1)
    with torch.no_grad():
        first, second = both.separate(frames[:, 0], frames[:, 1], phases, 1)
    torch.testing.assert_close(first, forecast(net, archive))
    torch.testing.assert_close(second, forecast(made, archive))
    with pytest.raises(ValueError, match='before the grain and the extra term'):
        growth.equip(made, signs=True)


def test_meta_writes_a_model_with_the_generated_term_and_a_report(dense, tmp_path):
    net, archive, cfg = dense
    # A week around the turn of a month: two days train, and the reward days lie in two months.
    with np.load(tmp_path / 'coords.npz') as coords:
        coords = dict(coords)
    coords['time'] = np.datetime64('2018-01-29T00', 'h') + np.arange(14) * DT
    np.savez(tmp_path / 'coords.npz', **coords)
    state = np.load(tmp_path / 'state.npy')
    rng = np.random.default_rng(0)
    np.save(tmp_path / 'state.npy', state[np.arange(14) % 6] + rng.normal(0, .1, (14, *state.shape[1:])).astype('float32'))
    cfg['period'] = dict(start='2018-01-29T00', validation='2018-01-31T00', stop='2018-02-05T00')
    checkpoint.save(tmp_path / 'base.pt', net, cfg, {})
    args = argparse.Namespace(data=tmp_path, base=tmp_path / 'base.pt', out=tmp_path / 'added', units=4, signs=True,
                              population=4, generations=3, steps=5, batch=32, rate=1e-3, variance=1e-4, last=1e-6,
                              cases=4, days=2, tokens=16, compare=True, device='cpu')
    meta.run(args)
    report = json.loads((tmp_path / 'added/meta.json').read_text())
    assert report['gradient_steps'] == 3 * 2 * 5 and len(report['history']) == 3
    assert set(report['explained_on_days_kept_back']) == {'generated', 'gradient_alone', 'gradient_stopped_by_reward',
                                                          'cross_entropy_alone'}
    made, told = checkpoint.load(tmp_path / 'added/model.pt')
    assert made.arch['extra'] == 4 and made.arch['signs'] and told['architecture']['extra'] == 4
    assert json.loads((tmp_path / 'added/config.json').read_text())['architecture'] == told['architecture']
    with pytest.raises(ValueError, match='already'):
        meta.run(argparse.Namespace(**{**vars(args), 'base': tmp_path / 'added/model.pt', 'out': tmp_path / 'twice'}))
    with pytest.raises(ValueError, match='at least two candidates'):
        meta.run(argparse.Namespace(**{**vars(args), 'population': 1, 'out': tmp_path / 'few'}))
