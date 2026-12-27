"""The concept layer: what it states, how it is scored and how an intervention reaches the forecast."""
import argparse
import copy
import json

import numpy as np
import pytest
import torch

from aerofno.v3 import checkpoint, concepts
from aerofno.v3.data import LEVELS, channels, clock
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout, validate
from aerofno.v3.physics import Physics
from aerofno.v3.predict import trajectories
from aerofno.v3.scores import Scorecard, crps
from aerofno.v3.temporal import configure
from aerofno.v3.train import validate_config

# The 10 m wind is the only field of the tiny archive that changes in time.
NAMED = ['geopotential_500', '10m_u_component_of_wind', 'temperature_850']


@pytest.fixture
def stated(tiny):
    """The tiny network and a twin with three concepts on a grid of two regions."""
    net, data, cfg = tiny
    regions = torch.zeros(4, 8, 12)
    regions[:, :4, 7] = 1.
    regions[:, 4:, 1] = .75
    regions[:, 4:, 7] = .25
    static = net.static.clone()
    # The land fraction must agree with the seven land regions.
    static[4, :, 4:] = .75
    arch = dict(cfg['architecture'], concepts=NAMED)
    cfg = dict(cfg, architecture=arch)
    validate_config(cfg)
    stats = {k: getattr(net, k) for k in checkpoint.STATS}
    plain = SphereForecast(dict(arch, concepts=[]), net.latitude.numpy(), net.longitude.numpy(),
                           static, regions, stats)
    plain.load_state_dict({k: v for k, v in net.state_dict().items() if k not in ('static', 'regions')},
                          strict=False)
    twin = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), static, regions, stats)
    return plain, twin, data, cfg


def encoded(net, data, j):
    return net.encode(torch.from_numpy(np.array(data.state[j:j+1])), clock(data.time[j:j+1]))


def inputs(net, data):
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[0:3])[None]
    return old, now, calendar, Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()


def test_concept_layer_starts_without_effect_on_the_forecast(stated):
    plain, twin, data, _ = stated
    keys = twin.load_state_dict(plain.state_dict(), strict=False)
    assert not keys.unexpected_keys
    assert set(keys.missing_keys) == {'concept_scale', 'survey.weight', 'survey.bias', 'concept.weight',
                                      'concept.bias', 'concept.A', 'concept.B', 'inform.weight',
                                      'inform.A', 'inform.B'}
    assert not twin.inform.weight.any() and twin.inform.weight.requires_grad
    old, now, calendar, noise = inputs(plain, data)
    with torch.no_grad():
        expected, _, nothing = plain.eval()(old, now, calendar, 1, noise)
        actual, _, own = twin.eval()(old, now, calendar, 1, noise)
    assert nothing is None and own.shape == (1, 12, 3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match='no concepts'):
        plain.regional(expected)
    with pytest.raises(ValueError, match='concept layer'):
        plain(old, now, calendar, 1, noise, own, torch.ones_like(own, dtype=torch.bool))


def test_concepts_are_area_weighted_regional_means_of_the_named_variables(stated):
    _, twin, _, _ = stated
    names = channels()[0]
    z = torch.randn(2, len(names), 4, 8, generator=torch.Generator().manual_seed(1))
    got = twin.regional(z)
    area = twin.area[0, 0]
    for j, name in enumerate(NAMED):
        field = z[:, names.index(name)]
        west = (field[:, :, :4] * area[:, :4]).sum((1, 2)) / area[:, :4].sum()
        east = (field[:, :, 4:] * area[:, 4:]).sum((1, 2)) / area[:, 4:].sum()
        torch.testing.assert_close(got[:, 1, j], east)
        # The Pacific holds the western half and a quarter of every eastern cell.
        share = area[:, :4].sum() / (area[:, :4].sum() + .25 * area[:, 4:].sum())
        torch.testing.assert_close(got[:, 7, j], share * west + (1 - share) * east, rtol=1e-5, atol=1e-6)
    absent = [r for r in range(12) if r not in (1, 7)]
    assert not got[:, absent].any()
    with pytest.raises(ValueError, match='distinct channel names'):
        SphereForecast(dict(twin.arch, concepts=['geopotential_500', 'geopotential_500']),
                       twin.latitude.numpy(), twin.longitude.numpy(), twin.static, twin.regions,
                       {k: getattr(twin, k) for k in checkpoint.STATS})


def test_statement_adds_to_the_first_guess_and_an_intervention_reaches_the_forecast(stated):
    _, twin, data, _ = stated
    rng = torch.Generator().manual_seed(2)
    with torch.no_grad():
        twin.concept_scale.copy_(torch.rand(12, 3, generator=rng) + .5)
        twin.concept.weight.normal_(std=.3, generator=rng)
        twin.inform.weight.normal_(std=.3, generator=rng)
    old, now, calendar, noise = inputs(twin, data)
    seen = []
    hook = twin.inform.register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
    with torch.no_grad():
        sample, _, own = twin.eval()(old, now, calendar, 1, noise)
        x, before = twin.encode(now, calendar[:, 1]), twin.encode(old, calendar[:, 0])
        base = twin.regional(twin.first_guess(x, x - before)[0])
        # The later stages are told the departure from the first guess in units of its spread.
        torch.testing.assert_close(seen[0], (own - base) / twin.concept_scale, rtol=1e-4, atol=1e-5)
        guide = own + 2 * twin.concept_scale
        known = torch.zeros_like(own, dtype=torch.bool)
        same, _, again = twin(old, now, calendar, 1, noise, guide, known)
        torch.testing.assert_close(same, sample, rtol=0, atol=0)
        known[0, 7, 1] = True
        moved, _, kept = twin(old, now, calendar, 1, noise, guide, known)
    hook.remove()
    # The network still reports its own statement. Only what the later stages hear changes.
    torch.testing.assert_close(again, own, rtol=0, atol=0)
    torch.testing.assert_close(kept, own, rtol=0, atol=0)
    told = seen[2] - seen[0]
    assert told[0, 7, 1] == pytest.approx(2., abs=1e-4) and told.abs().sum() == pytest.approx(2., abs=1e-4)
    assert (moved - sample).abs().max() > 1e-4
    for bad in ((guide, None), (guide[:, :, :2], known[:, :, :2]), (guide, known.float())):
        with pytest.raises(ValueError):
            twin(old, now, calendar, 1, noise, *bad)


def test_concept_term_scores_the_own_statement_and_teaching_tells_true_values(stated):
    _, twin, data, cfg = stated
    physics = Physics(LEVELS)
    with torch.no_grad():
        twin.inform.weight.normal_(std=.3, generator=torch.Generator().manual_seed(3))
    cfg = copy.deepcopy(cfg)
    cfg['training']['concept_teacher'] = 0.
    twin.train()
    heard, own = [], []
    hooks = [twin.inform.register_forward_pre_hook(lambda module, args: heard.append(args[0].detach().clone())),
             twin.register_forward_hook(lambda module, args, out: own.append(out[2].detach().clone()))]
    terms, _ = rollout(twin, data, [1], 1, cfg, physics, generator=torch.Generator().manual_seed(4))
    assert set(terms) == set(cfg['loss']) | {'crps'}
    m = cfg['training']['members']
    truth = twin.regional(encoded(twin, data, 2))
    expected = (crps(own[0].unflatten(0, (1, m)).transpose(0, 1), truth, cfg['training']['fairness'])
                / twin.concept_scale).mean()
    torch.testing.assert_close(terms['concept'], expected)
    assert twin.concept.weight.grad.abs().sum() > 0 and twin.inform.weight.grad.abs().sum() > 0
    without = twin.lift.weight.grad.clone()
    # Without the weight of the term, the concepts still get gradients through what they tell.
    twin.zero_grad()
    rollout(twin, data, [1], 1, dict(cfg, loss=dict(cfg['loss'], concept=0.)), physics,
            generator=torch.Generator().manual_seed(4))
    assert (twin.lift.weight.grad - without).abs().max() > 0

    cfg['training']['concept_teacher'] = 1.
    heard.clear(), own.clear()
    twin.zero_grad()
    rollout(twin, data, [1], 1, cfg, physics, generator=torch.Generator().manual_seed(4))
    x, before = encoded(twin, data, 1), encoded(twin, data, 0)
    base = twin.regional(twin.first_guess(x, x - before)[0])
    # Every member is told the truth, so the later stages hear the same from all of them.
    torch.testing.assert_close(heard[0], ((truth - base) / twin.concept_scale).clamp(-6, 6).expand(m, -1, -1),
                               rtol=1e-4, atol=1e-5)
    assert (own[0][0] - own[0][1]).abs().max() > 0
    # Told the truth, the later stages no longer depend on the statement. Its own score still teaches it.
    assert twin.concept.weight.grad.abs().sum() > 0
    twin.zero_grad()
    rollout(twin, data, [1], 1, dict(cfg, loss=dict(cfg['loss'], concept=0.)), physics,
            generator=torch.Generator().manual_seed(4))
    assert not twin.concept.weight.grad.any()
    for hook in hooks:
        hook.remove()
    # Validation never tells the truth, whatever the training setting.
    heard.clear()
    hook = twin.inform.register_forward_pre_hook(lambda module, args: heard.append(args[0].detach().clone()))
    validate(twin, data, [1], 1, cfg)
    hook.remove()
    assert (heard[0][0] - heard[0][1]).abs().max() > 0
    for bad in (dict(concept_teacher=1.5), dict(concept_teacher=-.1)):
        with pytest.raises(ValueError):
            validate_config(dict(cfg, training=dict(cfg['training'], **bad)))
    for bad in (['geopotential_500'] * 2, ['no_such_field'], 'geopotential_500'):
        with pytest.raises(ValueError):
            validate_config(dict(cfg, architecture=dict(cfg['architecture'], concepts=bad)))
    with pytest.raises(ValueError):
        validate_config(dict(cfg, loss={k: v for k, v in cfg['loss'].items() if k != 'concept'}))


def test_scale_is_the_spread_around_the_first_guess_and_round_trips(stated, tmp_path):
    _, twin, data, cfg = stated
    ids = np.array([1, 2, 3, 4])
    scale = concepts.fit_scale(twin, data, ids, 16)
    total = torch.zeros(12, 3, dtype=torch.float64)
    for i in ids:
        before, now, after = (encoded(twin, data, j) for j in (i - 1, i, i + 1))
        total += twin.regional(after - twin.first_guess(now, now - before)[0])[0].double().square()
    expected = (total / len(ids)).sqrt().float()
    moving = expected > 0
    # Only the wind departs from the first guess, and only in the two regions of this grid.
    assert moving.nonzero().tolist() == [[1, 1], [7, 1]]
    torch.testing.assert_close(scale[moving], expected[moving], rtol=1e-5, atol=1e-7)
    # A concept without spread gets the scale one, so nothing divides by zero.
    assert (scale[~moving] == 1).all()
    # Fewer frames than starts: an evenly spaced subset is used.
    assert not torch.equal(concepts.fit_scale(twin, data, ids, 2), scale)
    with torch.no_grad():
        twin.concept_scale.copy_(scale)
    path = tmp_path / 'concepts.pt'
    checkpoint.save(path, twin, cfg, {})
    restored, saved = checkpoint.load(path)
    assert saved['architecture']['concepts'] == NAMED and restored.named == NAMED
    torch.testing.assert_close(restored.concept_scale, scale)
    old, now, calendar, noise = inputs(twin, data)
    with torch.no_grad():
        for a, b in zip(restored(old, now, calendar, 1, noise), twin.eval()(old, now, calendar, 1, noise)):
            torch.testing.assert_close(a, b)
    # A file written before the concept layer existed names no concepts.
    payload = torch.load(path, weights_only=True)
    del payload['config']['architecture']['concepts']
    payload['state'] = {k: v for k, v in payload['state'].items()
                        if not k.startswith(('survey.', 'concept.', 'inform.', 'concept_scale'))}
    torch.save(payload, path)
    earlier, saved = checkpoint.load(path)
    assert earlier.named == [] and saved['architecture']['concepts'] == []
    assert set(configure(twin, 'transfer')) >= {twin.concept.weight, twin.inform.weight, twin.survey.weight}


def test_accuracy_scores_the_first_guess_the_statement_and_the_output(stated):
    _, twin, data, _ = stated
    twin.eval()
    with torch.no_grad():
        twin.concept.weight.zero_()
    silent = concepts.accuracy(twin, data, [1, 2], 3)
    assert set(silent) == {'first_guess', 'stated', 'output'}
    assert all(set(scores) == {'error', 'spread', 'crps'} for scores in silent.values())
    # One value has no spread. Its score is its mean absolute error, which its root mean square error bounds.
    assert silent['first_guess']['spread'] == 0
    assert 0 < silent['first_guess']['crps'] <= silent['first_guess']['error']
    # A layer that adds nothing states the first guess with every member.
    assert silent['stated']['error'] == pytest.approx(silent['first_guess']['error'], rel=1e-5)
    assert silent['stated']['crps'] == pytest.approx(silent['first_guess']['crps'], rel=1e-5)
    assert silent['stated']['spread'] == pytest.approx(0, abs=1e-6)
    truth = twin.regional(encoded(twin, data, 2))[0]
    x, before = encoded(twin, data, 1), encoded(twin, data, 0)
    departure = (twin.regional(twin.first_guess(x, x - before)[0])[0] - truth) / twin.concept_scale
    alone = concepts.accuracy(twin, data, [1], 3)
    assert alone['first_guess']['error'] == pytest.approx(float(departure.square().mean().sqrt()), rel=1e-5)
    assert alone['first_guess']['crps'] == pytest.approx(float(departure.abs().mean()), rel=1e-5)
    with torch.no_grad():
        twin.concept.weight.normal_(std=.3, generator=torch.Generator().manual_seed(9))
    speaking = concepts.accuracy(twin, data, [1, 2], 3)
    assert speaking['stated']['spread'] > 0
    assert speaking['stated']['error'] != pytest.approx(silent['stated']['error'], rel=1e-3)
    # The score of members never exceeds the error of their mean plus their spread.
    assert 0 <= speaking['stated']['crps'] <= speaking['stated']['error'] + speaking['stated']['spread']
    assert speaking['first_guess'] == pytest.approx(silent['first_guess'], rel=1e-6)
    # Nothing listens to the layer yet, so the finished step is as before.
    assert speaking['output'] == pytest.approx(silent['output'], rel=1e-6)
    for bad in (dict(issues=[1], members=1), dict(issues=[], members=3)):
        with pytest.raises(ValueError, match='two members'):
            concepts.accuracy(twin, data, **bad)


def test_choice_takes_the_most_uncertain_concepts_or_a_random_set_of_the_same_size():
    rng = torch.Generator().manual_seed(5)
    members = torch.randn(4, 12, 3, generator=rng)
    scale = torch.rand(12, 3, generator=rng) + .5
    members[:, 2, 1] *= 30
    members[:, 9, 0] *= 20
    known = concepts.choose(members, scale, 2 / 36, 'spread')
    assert known.shape == (12, 3) and known.sum() == 2 and known[2, 1] and known[9, 0]
    # A wide concept is not uncertain when that is its usual scale.
    wide = scale.clone()
    wide[2, 1] *= 1000
    assert not concepts.choose(members, wide, 2 / 36, 'spread')[2, 1]
    first = concepts.choose(members, scale, .25, 'random', torch.Generator().manual_seed(6))
    again = concepts.choose(members, scale, .25, 'random', torch.Generator().manual_seed(6))
    assert first.sum() == 9 and torch.equal(first, again)
    assert not torch.equal(first, concepts.choose(members, scale, .25, 'random', torch.Generator().manual_seed(7)))
    assert concepts.choose(members, scale, 0., 'spread').sum() == 0
    assert concepts.choose(members, scale, 1., 'random', rng).all()
    for bad in (dict(share=1.2, order='spread'), dict(share=.5, order='entropy')):
        with pytest.raises(ValueError):
            concepts.choose(members, scale, **bad)
    with pytest.raises(ValueError, match='two members'):
        concepts.choose(members[:1], scale, .5, 'spread')


def test_told_true_concepts_change_the_trajectories_only_where_the_layer_listens(stated):
    _, twin, data, cfg = stated
    settings = dict(cfg['forecast'], members=2, member_batch=2)
    pair = data.batch([1], 0)[0][0]
    free = [y for _, _, y in trajectories(twin.eval(), pair, data.time[1], settings)]
    told = concepts.oracle(twin, data, 1, 2, 1., 'spread')
    # The layer does not tell anything yet, so an intervention cannot change the forecast.
    for a, b in zip(free, (y for _, _, y in trajectories(twin, pair, data.time[1], settings, told))):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with torch.no_grad():
        twin.inform.weight.normal_(std=.3, generator=torch.Generator().manual_seed(8))
    free = [y for _, _, y in trajectories(twin, pair, data.time[1], settings)]
    heard = []
    hook = twin.inform.register_forward_pre_hook(lambda module, args: heard.append(args[0].clone()))
    moved = [y for _, _, y in trajectories(twin, pair, data.time[1], settings, told)]
    hook.remove()
    assert (moved[0] - free[0]).abs().max() > 1e-5
    # Each step runs twice: once to hear the members, once with the truth of that valid time.
    assert len(heard) == 4
    truth = twin.regional(encoded(twin, data, 2))
    x, before = encoded(twin, data, 1), encoded(twin, data, 0)
    base = twin.regional(twin.first_guess(x, x - before)[0])
    torch.testing.assert_close(heard[1], ((truth - base) / twin.concept_scale).clamp(-6, 6).expand(2, -1, -1),
                               rtol=1e-4, atol=1e-5)
    none = concepts.oracle(twin, data, 1, 2, 0., 'random')
    for a, b in zip(free, (y for _, _, y in trajectories(twin, pair, data.time[1], settings, none))):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_diagnostic_entry_point_scores_told_concepts_and_reports_the_accuracy(stated, tmp_path):
    _, twin, data, cfg = stated
    with torch.no_grad():
        twin.inform.weight.normal_(std=.3, generator=torch.Generator().manual_seed(10))
    checkpoint.save(tmp_path / 'model.pt', twin, cfg, {})
    common = dict(model=tmp_path / 'model.pt', data=tmp_path, start=str(data.time[1]), stop=str(data.time[3]),
                  stride=1, block=1, leads=[12, 24], members=3, device='cpu')
    cards = {}
    for name, share, order in (('free', 0., 'spread'), ('told', 1., 'spread'), ('some', .5, 'random')):
        concepts.run(argparse.Namespace(**common, out=tmp_path / f'{name}.npz', share=share, order=order))
        cards[name] = Scorecard.load(tmp_path / f'{name}.npz')
        note = json.loads((tmp_path / f'{name}.json').read_text())
        assert note['share'] == share and note['order'] == order and note['cases'] == 2 and note['members'] == 3
        assert set(note['concepts']) == {'first_guess', 'stated', 'output'}
    wind = list(cards['free'].names).index('10m_u_component_of_wind')
    assert cards['free'].crps.shape[:2] == (2, 2) and np.isfinite(cards['free'].crps[..., wind]).all()
    # The accuracy is that of the free forecast, whatever is told afterwards.
    assert json.loads((tmp_path / 'told.json').read_text())['concepts'] == \
        json.loads((tmp_path / 'free.json').read_text())['concepts']
    for name in ('told', 'some'):
        assert np.abs(cards[name].crps[..., wind] - cards['free'].crps[..., wind]).max() > 1e-6
    with pytest.raises(ValueError, match='no concepts'):
        concepts.oracle(stated[0], data, 1, 2, 1., 'spread')
