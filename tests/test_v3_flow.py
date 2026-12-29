"""Draws of the fine part inside the cells by flow matching."""
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_v3_scales import grid, weather  # noqa: F401  The second is a fixture.
from aerofno.v3 import checkpoint, controller, detail, dynamics, flow, growth, train
from aerofno.v3.codec import transform
from aerofno.v3.data import C, LEVELS, Archive, clock
from aerofno.v3.evaluate import score
from aerofno.v3.flow import NUMBERS, Flow
from aerofno.v3.noise import Stream
from aerofno.v3.objective import rollout, validate
from aerofno.v3.physics import Physics
from aerofno.v3.predict import trajectories
from aerofno.v3.temporal import configure


def test_a_new_flow_draws_its_reference():
    torch.manual_seed(0)
    made = Flow(4, 7, 16)
    chance, known = torch.randn(3, 4, 8, NUMBERS), torch.randn(3, 4, 8, 7)
    # No velocity yet: the chance arrives as it left.
    torch.testing.assert_close(made(chance, known), chance)
    with torch.no_grad():
        made.axes.copy_(torch.linalg.qr(torch.randn(4, NUMBERS, NUMBERS))[0])
        made.spread.copy_(torch.rand(4, NUMBERS) + .5)
    torch.testing.assert_close(made.white(made(chance, known)), chance, atol=1e-4, rtol=1e-4)
    # Standard normal chance gets the covariance of the reference of its row.
    image = made.colored(torch.eye(NUMBERS).expand(1, 4, -1, -1))[0]
    expected = torch.einsum('hak,hk,hbk->hab', made.axes, made.spread.square(), made.axes)
    torch.testing.assert_close(image.mT @ image, expected, atol=1e-4, rtol=1e-4)
    # Draws of two cells do not depend on each other, whatever the velocity is.
    with torch.no_grad():
        made.out.weight.normal_()
    other = chance.clone()
    other[:, 2, 5] += 1
    changed = (made(other, known) - made(chance, known)).abs().amax((0, 3))
    assert changed[2, 5] > .1 and changed.sum() == changed[2, 5]


@pytest.mark.parametrize('width', [2., .4])
def test_a_law_that_is_only_wider_needs_the_gaussian_part_alone(width):
    made = Flow(2, 3, 4)
    with torch.no_grad():
        made.wide.bias.fill_(float(np.log(width)))
    chance = torch.randn(5, 2, 6, NUMBERS, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(made.carry(chance, torch.zeros(5, 2, 6, 3)), width * chance, atol=.02, rtol=.01)


def analysed(net, loud):
    """Analyses on two grids. On the finer one the rest of a cell has the size that `loud` gives it from the encoded state."""
    with torch.no_grad():
        net.background.copy_(transform(net.decode(torch.zeros(1, C, 8, 16), clock(np.array(['2018-01-01T00'], 'M8[h]'))))
                             .mean((0, 2, 3))[:, None, None])
    rng = torch.Generator().manual_seed(0)
    time = np.datetime64('2018-01-01T00', 'h') + np.arange(80) * np.timedelta64(12, 'h')
    # One vertical profile per variable, so that few numbers describe a column.
    z = torch.zeros(80, C, 8, 16)
    z[:, 5:70] = torch.randn(80, 5, 8, 16, generator=rng).repeat_interleave(13, 1)
    states = net.decode(z, clock(time))
    x = net.encode(states, clock(time))
    numbers = loud(x)[:, None] * torch.randn(80, NUMBERS, 8, 16, generator=rng)
    fine = net.core.smooth(states) + net.detail.merge(numbers)
    finer = SimpleNamespace(lat=grid(16)[0], lon=grid(16)[1], time=time,
                            state=torch.nn.functional.pad(fine, (0, 0, 0, 0, 5, 13)).numpy(),
                            index=lambda wanted: np.searchsorted(time, wanted))
    return SimpleNamespace(lat=grid(8)[0], lon=grid(8)[1], time=time, state=states.numpy()), finer


def test_the_flow_learns_how_large_the_rest_is(weather, monkeypatch):
    build, _, _ = weather
    monkeypatch.setattr(detail, 'REACH', 1)
    monkeypatch.setattr(detail, 'EMBARGO', 2)
    monkeypatch.setattr(flow, 'FRAMES', 60)
    monkeypatch.setattr(flow, 'CHECKS', 8)
    net = build(core_detail=8, core_flow=48)
    # Where the air is warm the rest is four times as large as where it is cold. The estimate knows the temperature.
    archive, finer = analysed(net, lambda x: torch.where(x[:, 8] > 0, 2., .5))
    report = flow.fit(net, archive, finer, np.arange(1, 80), 500, 0)
    drawn, true = report['drawn_variance_by_fifth'], report['true_variance_by_fifth']
    # In units of the reference, whose variance is the mean of 4 and 1/4: the two sizes are 0.12 and 1.88.
    assert true[0] < .3 and true[-1] > 1.6
    assert drawn[0] < .45 and drawn[-1] > 1.3
    # One Gaussian law for all cells scores worse than draws that know the size.
    assert report['crps_over_reference'] < .96
    assert not any(p.requires_grad for p in net.flow.parameters())
    with pytest.raises(ValueError, match='half the size'):
        flow.fit(net, archive, archive, np.arange(1, 80), 1, 0)


def test_members_start_the_core_from_fine_parts_of_their_own(weather, tmp_path):
    build, roots, cfg = weather
    data = Archive(roots[0])
    pair = data.batch([1], 0)[0]
    old, now = pair.unbind(1)
    calendar = clock(data.time[:3])[None]
    plain, net = build(core_detail=8).eval(), build(core_detail=8, core_flow=16).eval()
    net.load_state_dict(plain.state_dict(), strict=False)
    assert (plain.chance, net.chance) == (0, NUMBERS)
    with torch.no_grad():
        for value in (net.advice.weight, plain.advice.weight):
            value.fill_(.05)
        net.flow.out.weight.normal_(std=.05, generator=torch.Generator().manual_seed(2))
        # The rest is in the winds alone, half a metre per second in each of their numbers.
        net.flow.spread.zero_()
        net.flow.spread.view(-1, 3, 5, 13)[:, :, 2:4] = .5
    many = lambda v: v.expand(3, *v.shape[1:])
    stream = Stream(net, 3, 2, torch.Generator().manual_seed(1))
    noise = stream.next()
    fields = noise[:, :net.field.count]
    assert noise.shape == (3, net.field.count + NUMBERS, 8, 16)
    chance = noise[:, net.field.count:].permute(0, 2, 3, 1)
    # Without chance the core starts from the estimate alone, as it does without a flow.
    calm = net.run_core(now, calendar[:, 1])
    torch.testing.assert_close(calm, plain.run_core(now, calendar[:, 1]), rtol=0, atol=0)
    # With chance every member gets another fine part and so another forecast of the core.
    ahead = net.run_core(many(now), many(calendar[:, 1]), chance)
    winds = slice(31, 57)
    spread, change = ahead[:, winds].std(0).mean(), (calm - now)[:, winds].abs().mean()
    assert spread > .01 * change
    # The cell means from which the core starts are those of the state, whatever is drawn.
    numbers, known = net.detail.estimate(net.encode(many(now), many(calendar[:, 1])), many(calendar[:, 1]))
    start = net.detail.start(net.core, many(now), numbers + net.flow(chance, known))
    smooth = net.detail.start(net.core, many(now), torch.zeros_like(numbers))
    assert (start - smooth)[:, winds].abs().amax() > .1
    area = torch.from_numpy(np.diff(np.sin(np.deg2rad(np.arange(17) * 180 / 16 - 90)))).float()[:, None]
    share = area / area.view(8, 2, 1).sum(1).repeat_interleave(2, 0)
    # Cells of both sizes are centred on the first meridian. Cut every finer one in two.
    means = lambda fine: ((fine * share).repeat_interleave(2, -1).roll(1, -1)
                          .unflatten(-1, (16, 4)).mean(-1).unflatten(-2, (8, 2)).sum(-2))
    assert means(start - smooth)[:, winds].abs().amax() < 1e-5
    # In a forecast the draws act wherever the core has to run, and members then differ in their first guess.
    with torch.no_grad():
        sample = net(many(old), many(now), many(calendar), 2, noise)[0]
        given = net(many(old), many(now), many(calendar), 1, noise, ahead=many(calm))[0]
        same = plain(many(old), many(now), many(calendar), 1, fields, ahead=many(calm))[0]
        silent = net(old, now, calendar, 2)[0]
    assert sample.isfinite().all()
    # A forecast of the core that is given leaves nothing to draw, and no noise means no draw.
    torch.testing.assert_close(given, same, rtol=0, atol=0)
    torch.testing.assert_close(silent, plain(old, now, calendar, 2)[0], rtol=0, atol=0)
    with pytest.raises(ValueError, match='chance of the flow'):
        net(many(old), many(now), many(calendar), 2, fields)
    # A member draws the same whatever the other members of its batch are.
    seeds = lambda: [torch.Generator().manual_seed(k) for k in (5, 6, 7)]
    together = Stream(net, seeds(), 1).next()
    alone = Stream(net, seeds()[1:2], 1).next()
    torch.testing.assert_close(together[1:2], alone, rtol=0, atol=0)
    # Checkpoints and blends carry the flow, and no training of the network moves it.
    checkpoint.save(tmp_path / 'net.pt', net, dict(architecture=net.arch), {})
    for other in (checkpoint.load(tmp_path / 'net.pt')[0], controller.join([net, net])):
        assert other.chance == NUMBERS
        torch.testing.assert_close(other.run_core(many(now), many(calendar[:, 1]), chance), ahead)
    for mode in ('joint', 'backbone', 'transfer', 'lora'):
        trained = {id(p) for p in configure(net, mode)}
        assert trained and not trained & {id(p) for p in net.flow.parameters()}
    with pytest.raises(ValueError, match='set core_detail'):
        build(core_flow=16)


def test_a_trained_network_can_get_the_flow(weather, tmp_path, monkeypatch):
    build, roots, cfg = weather
    net = build(core_detail=8)
    with torch.no_grad():
        for value in (net.local.weight0, net.advice.weight, net.lift.B, net.detail.places):
            value.normal_(std=.01)
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T12', stop='2018-01-03T00')
    checkpoint.save(tmp_path / 'base.pt', net, dict(cfg, architecture=net.arch), {})
    cfg['architecture'] = dict(net.arch, core_flow=16)
    with pytest.raises(ValueError, match='Counts must be positive'):
        train.validate_config(dict(cfg, training={k: v for k, v in cfg['training'].items() if k != 'flow_updates'}))
    calls = []

    def fit(name):
        def stub(net, archive, finer, ids, updates, seed):
            calls.append((name, len(finer.lat), list(ids), updates))
            if name == 'flow':
                net.flow.spread.fill_(.5)
            return {}
        return stub

    monkeypatch.setattr(train.detail, 'fit', fit('detail'))
    monkeypatch.setattr(train.flow, 'fit', fit('flow'))
    data, ids = Archive(roots[0]), np.array([1])
    args = dict(base=tmp_path / 'base.pt', atlas=None, grid=None, relief=None, mode='joint')
    made, reports, learned = train._initialize(SimpleNamespace(**args, fine=roots[1]), cfg, data, ids)
    # Only the flow is fitted: the estimate, the first guess and the reach of the rollouts stay.
    assert calls == [('flow', 16, [1], cfg['training']['flow_updates'])] and set(reports) == {'flow'}
    assert learned == 30
    old, new = net.state_dict(), made.state_dict()
    assert all(torch.equal(v, new[k]) for k, v in old.items()) and (made.flow.spread == .5).all()
    with pytest.raises(ValueError, match='--fine'):
        train._initialize(SimpleNamespace(**args, fine=None), cfg, data, ids)
    # The next training finds it in the base model.
    checkpoint.save(tmp_path / 'next.pt', made, cfg, {})
    again, reports, _ = train._initialize(SimpleNamespace(**dict(args, base=tmp_path / 'next.pt'), fine=None), cfg, data, ids)
    assert len(calls) == 1 and not reports and (again.flow.spread == .5).all()
    # A base without the estimate gets both, the estimate first.
    del calls[:]
    bare = build(core_detail=0, core_flow=0)
    checkpoint.save(tmp_path / 'bare.pt', bare, dict(cfg, architecture=bare.arch), {})
    _, reports, _ = train._initialize(SimpleNamespace(**dict(args, base=tmp_path / 'bare.pt'), fine=roots[1]), cfg, data, ids)
    assert [c[0] for c in calls] == ['detail', 'flow'] and set(reports) == {'detail', 'flow'}
    # The command line does the same for a model.pt, and writes the report.
    del calls[:]
    monkeypatch.setattr(flow, 'fit', fit('flow'))
    monkeypatch.setattr(sys, 'argv', ['flow', '--model', str(tmp_path / 'base.pt'), '--data', str(roots[0]),
                                      '--fine', str(roots[1]), '--out', str(tmp_path / 'out' / 'model.pt'),
                                      '--width', '24', '--updates', '7'])
    flow.main()
    written, saved = checkpoint.load(tmp_path / 'out' / 'model.pt')
    assert calls == [('flow', 16, [1], 7)]
    assert saved['architecture']['core_flow'] == 24 and saved['training']['flow_updates'] == 7
    assert written.flow.enter.out_features == 24 and (written.flow.spread == .5).all()
    new = written.state_dict()
    assert all(torch.equal(v, new[k]) for k, v in old.items())
    monkeypatch.setattr(sys, 'argv', ['flow', '--model', str(tmp_path / 'bare.pt'), '--data', str(roots[0]),
                                      '--fine', str(roots[1]), '--out', str(tmp_path / 'no.pt')])
    with pytest.raises(ValueError, match='needs core_detail'):
        flow.main()


def told(build, **extra):
    """A network on the dense trunk whose hidden units answer to the signals of its Generator."""
    net = build(**{**dict(core_detail=8, core_flow=16, trunk='dense', hidden=20, signals=4), **extra}).eval()
    rng = torch.Generator().manual_seed(3)
    with torch.no_grad():
        net.advice.weight.normal_(std=.1, generator=rng)
        if net.flow is not None:
            net.flow.spread.fill_(.5)
        for stage in net.stages:
            stage.moe_gain.fill_(1.)
            stage.wide.receptors.weight.normal_(std=.4, generator=rng)
    return net


def stored(net, coarse, fine):
    """The two archives, the coarse one with forecasts of the core that started from the finer analyses."""
    data, finer = Archive(coarse), Archive(fine)
    dynamics.write(net.core, data, coarse, data.time[0], data.time[3], 2, finer)
    return Archive(coarse), finer


def test_the_generator_is_told_the_inside_of_the_cells(weather):
    build, (coarse, fine), cfg = weather
    plain, net = told(build), told(build, fine=True)
    net.load_state_dict(plain.state_dict(), strict=False)
    assert net.generator.inside.weight.shape == (8, NUMBERS) and not net.generator.inside.weight.any()
    for lacking in (dict(core_detail=8), dict(trunk='dense', hidden=20, signals=4)):
        with pytest.raises(ValueError, match='set signals and core_detail'):
            build(fine=True, **lacking)
    # What an analysis holds beyond the estimate brings the estimate back to the analysis.
    probe = told(build, fine=True)
    archive, exact = analysed(probe, lambda x: torch.ones_like(x[:, 8]))
    states, phases, whole = torch.from_numpy(archive.state[:3]), clock(archive.time[:3]), torch.from_numpy(exact.state[:3])
    rest = probe.inside(states, phases, whole)
    numbers = probe.detail.estimate(probe.encode(states, phases), phases)[0] + rest
    torch.testing.assert_close(probe.detail.start(probe.core, states, numbers)[:, 5:70], whole[:, 5:70], rtol=1e-4, atol=1e-3)
    assert rest.shape == (3, 8, 16, NUMBERS) and rest.std() > .5
    data, finer = stored(net, coarse, fine)
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[:3])[None]
    ahead, inside = net.stored_outlook(data, [1]), net.stored_inside(data, finer, [1])
    torch.testing.assert_close(inside, net.inside(now, calendar[:, 1], torch.from_numpy(np.array(finer.state[[1]]))))
    assert inside.abs().amax() > 0 and plain.stored_inside(data, finer, [1]) is None
    with pytest.raises(ValueError, match='--fine'):
        net.stored_inside(data, None, [1])
    with pytest.raises(ValueError, match='did not start from these analyses'):
        net.stored_inside(data, data, [1])
    many = lambda v: v.expand(2, *v.shape[1:])
    states = many(old), many(now), many(calendar)
    known = dict(ahead=many(ahead), inside=many(inside))
    noise = Stream(net, 2, 2, torch.Generator().manual_seed(1)).next()
    keen = deepcopy(net)
    with torch.no_grad():
        keen.generator.inside.weight.normal_(std=.3, generator=torch.Generator().manual_seed(5))
        # Weights of zero: the forecast is that of the network without them.
        same = plain(*states, 1, noise, ahead=many(ahead))[0]
        torch.testing.assert_close(net(*states, 1, noise, **known)[0], same, rtol=0, atol=0)
        # At the issue time the Generator reads what the analysis on finer cells holds.
        first = keen(*states, 1, noise, **known)[0]
        assert (first - same).abs().amax() > 1e-4
        torch.testing.assert_close(keen(*states, 1, noise, ahead=many(ahead), inside=torch.zeros_like(many(inside)))[0],
                                   same, rtol=0, atol=0)
        torch.testing.assert_close(keen.separate(*states, 1, noise, **known)[0], first, rtol=0, atol=0)
        # Afterwards the core starts from the fine part that the flow drew for the member, and the Generator reads the draw.
        later = keen(*states, 2, noise)[0]
        assert (later - net(*states, 2, noise)[0]).abs().amax() > 1e-4
        chance = noise[:, net.field.count:].permute(0, 2, 3, 1)
        season = many(calendar[:, 1])
        drawn = keen.started(many(now), season, chance)[1]
        torch.testing.assert_close(drawn, keen.flow(chance, keen.detail.estimate(keen.encode(many(now), season), season)[1]))
        assert (drawn[0] - drawn[1]).abs().amax() > .1
        # Without noise nothing is drawn: the Generator reads that the estimate is all that is known.
        assert keen.started(now, calendar[:, 1])[1] is None
        torch.testing.assert_close(keen(old, now, calendar, 2)[0], net(old, now, calendar, 2)[0], rtol=0, atol=0)
    for run in (keen, keen.separate):
        with pytest.raises(ValueError, match='must be told the inside'):
            run(*states, 1, noise, ahead=many(ahead))
    for wrong in (dict(inside=many(inside)), dict(known, inside=many(inside)[..., :5])):
        with pytest.raises(ValueError, match='goes with ahead'):
            keen(*states, 1, noise, **wrong)
    with pytest.raises(ValueError, match='goes with ahead'):
        plain(*states, 1, noise, **known)


def test_training_forecasts_and_scores_read_the_analyses_on_finer_cells(weather):
    build, (coarse, fine), cfg = weather
    net = told(build, fine=True)
    with torch.no_grad():
        net.generator.inside.weight.normal_(std=.3, generator=torch.Generator().manual_seed(5))
    data, finer = stored(net, coarse, fine)
    assert isinstance(train.told_analyses(net, data, fine), Archive)
    # Without stored forecasts the core starts from the cell means, and there is no analysis to tell of.
    assert train.told_analyses(net, Archive(fine), None) is None and train.told_analyses(told(build), data, None) is None
    with pytest.raises(ValueError, match='--fine'):
        train.told_analyses(net, data, None)
    settings = dict(cfg['forecast'], steps=2, members=2, member_batch=2)
    pair = data.batch([1], 0)[0][0]
    ahead, inside = net.stored_outlook(data, [1]), net.stored_inside(data, finer, [1])
    run = lambda inside: torch.cat([y for _, _, y in trajectories(net, pair, data.time[1], settings, ahead=ahead, inside=inside)])
    assert (run(inside) - run(torch.zeros_like(inside))).abs().amax() > 1e-4
    # Without a stored forecast every member of a model with a flow draws the start of its core, at the first step too.
    first = lambda model, **given: torch.cat([y for _, k, y in trajectories(model, pair, data.time[1], settings, **given)
                                              if k == 1])
    nothing = torch.zeros_like(inside)
    with torch.no_grad():
        estimated = net.run_core(pair[1:], clock(data.time[[1]]))
    assert (first(net) - first(net, ahead=estimated, inside=nothing)).abs().amax() > 1e-4
    # Without a flow all members start from the estimate, and the Generator reads that nothing more is known.
    lone = told(build, core_flow=0, fine=True)
    with torch.no_grad():
        lone.generator.inside.weight.normal_(std=.3, generator=torch.Generator().manual_seed(5))
        estimated = lone.run_core(pair[1:], clock(data.time[[1]]))
    torch.testing.assert_close(first(lone), first(lone, ahead=estimated, inside=nothing), rtol=0, atol=0)
    card = score(net, data, [1], [12, 24], settings, finer=finer)
    assert np.isfinite(card.fair[..., :5]).all()
    with pytest.raises(ValueError, match='--fine'):
        score(net, data, [1], [12], settings)
    # In training the first step of a rollout is told the analysis, and its weights learn from that.
    configure(net.train(), 'joint')
    rollout(net, data, [1], 2, cfg, Physics(LEVELS), 2, torch.Generator().manual_seed(1), finer=finer)
    assert net.generator.inside.weight.grad.abs().sum() > 0
    validate(net.eval(), data, [1], 2, cfg, finer)
    for run in (rollout, validate):
        with pytest.raises(ValueError, match='--fine'):
            run(net, data, [1], 2, cfg)


def test_members_can_start_from_draws_around_the_analysis(weather):
    build, (coarse, fine), cfg = weather
    net = told(build, fine=True)
    with torch.no_grad():
        net.generator.inside.weight.normal_(std=.3, generator=torch.Generator().manual_seed(5))
    data, finer = stored(net, coarse, fine)
    pair = data.batch([1], 0)[0][0]
    now, season = pair[1:], clock(data.time[[1]])
    whole = torch.from_numpy(np.array(finer.state[[1]]))
    ahead, inside = net.stored_outlook(data, [1]), net.stored_inside(data, finer, [1])
    # From the analysis alone the core gives the stored forecast, and the start holds what the analysis holds.
    alone, beyond = net.started(now, season, finer=whole)
    torch.testing.assert_close(alone, ahead, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(beyond, inside)
    many = lambda v: v.expand(2, *v.shape[1:])
    noise = Stream(net, 2, 1, torch.Generator().manual_seed(1)).next()
    chance = noise[:, -net.chance:].permute(0, 2, 3, 1)
    drawn = net.started(many(now), many(season), chance)[1]
    starts, forward = [], net.core.forward
    net.core.forward = lambda state, start=None: (starts.append(start), forward(state, start))[1]
    # A share of the draw moves the start of every member, and the Generator is told of the moved start. The share is
    # small because the few waves of this core do not survive a rough start: a member that blows up keeps its state.
    moved, known = net.started(many(now), many(season), chance, many(whole), .01)
    torch.testing.assert_close(starts[-1][:, 5:70], many(whole)[:, 5:70] + net.detail.field(.01 * drawn))
    torch.testing.assert_close(starts[-1][:, :5], many(whole)[:, :5], rtol=0, atol=0)
    torch.testing.assert_close(known, many(inside) + .01 * drawn)
    assert (moved[0] - moved[1]).abs().amax() > 1e-3 and (moved - alone).abs().amax() > 1e-3
    # No share, or no chance: the analysis itself.
    for nothing in (net.started(many(now), many(season), chance, many(whole), 0.), net.started(many(now), many(season), None, many(whole))):
        torch.testing.assert_close(nothing[0], many(alone), rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(nothing[1], many(inside))
    del net.core.forward
    settings = dict(cfg['forecast'], steps=2, members=2, member_batch=2)
    first = lambda model=net, share=None, **given: torch.cat([y for _, k, y in trajectories(
        model, pair, data.time[1], dict(settings, start_draw=share), ahead=ahead, inside=inside if model.fine else None, **given)
        if k == 1])
    shared = first()
    torch.testing.assert_close(first(share=0., analysis=whole), shared, rtol=0, atol=0)
    apart = first(share=.01, analysis=whole)
    assert (apart - shared).abs().amax() > 1e-4
    # The members move apart by more than their noise alone moves them.
    assert (apart[0] - apart[1]).square().mean() > (shared[0] - shared[1]).square().mean()
    plain = told(build)
    assert (first(plain, share=.01, analysis=whole) - first(plain)).abs().amax() > 1e-4
    for wrong in (dict(share=.5), dict(share=-1., analysis=whole), dict(model=told(build, core_flow=0), share=.5, analysis=whole)):
        with pytest.raises(ValueError, match='start_draw'):
            first(**wrong)
    with pytest.raises(ValueError, match='half the size'):
        first(share=.5, analysis=whole[..., ::2, ::2])
    card = score(net, data, [1], [12, 24], dict(settings, start_draw=.01), finer=finer)
    assert np.isfinite(card.fair[..., :5]).all()
    with pytest.raises(ValueError, match='--fine'):
        score(plain, data, [1], [12], dict(settings, start_draw=.5))


def test_trained_networks_get_a_generator_that_reads_the_fine_part(weather, tmp_path, monkeypatch):
    build, (coarse, fine), cfg = weather
    one = build(core_detail=8, core_flow=16, trunk='dense', hidden=20).eval()
    with torch.no_grad():
        one.advice.weight.normal_(std=.1, generator=torch.Generator().manual_seed(3))
        one.flow.spread.fill_(.5)
    both = controller.join([one, one])
    made = growth.equip(both, signals=4, fine=True)
    assert made.fine and made.arch['fine'] is True and len(made.twins) == 1
    assert all(part.generator.inside.weight.shape == (8, NUMBERS) for part in (made, *made.twins))
    data, finer = stored(made, coarse, fine)
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[:3])[None]
    noise = Stream(made, 1, 2, torch.Generator().manual_seed(1)).next()
    with torch.no_grad():
        # The new parts are silent until they are trained.
        torch.testing.assert_close(made(old, now, calendar, 2, noise)[0], both(old, now, calendar, 2, noise)[0], rtol=0, atol=0)
        known = dict(ahead=made.stored_outlook(data, [1]), inside=made.stored_inside(data, finer, [1]))
        torch.testing.assert_close(made(old, now, calendar, 1, noise, **known)[0],
                                   both(old, now, calendar, 1, noise, ahead=known['ahead'])[0], rtol=0, atol=0)
    with pytest.raises(ValueError, match='already'):
        growth.equip(made, fine=True)
    # A Generator that is there already can be told later, and networks are joined with those that are told.
    heard = growth.equip(one, signals=4)
    assert growth.equip(heard, fine=True).generator.inside is not None
    assert controller.join([heard, growth.equip(heard, fine=True)]).fine
    with pytest.raises(ValueError, match='set signals and core_detail'):
        growth.equip(one, fine=True)
    # Checkpoints keep the setting, and those from before it have none.
    checkpoint.save(tmp_path / 'made.pt', made, dict(cfg, architecture=made.arch), {})
    again, saved = checkpoint.load(tmp_path / 'made.pt')
    assert again.fine and saved['architecture']['fine'] is True
    before = {k: v for k, v in one.arch.items() if k != 'fine'}
    checkpoint.save(tmp_path / 'before.pt', one, dict(cfg, architecture=before), {})
    assert checkpoint.load(tmp_path / 'before.pt')[1]['architecture']['fine'] is False
    with pytest.raises(ValueError, match='must be true or false'):
        train.validate_config(dict(cfg, architecture=dict(one.arch, fine=1)))
    # Units do not divide in such a network: the signals of division are measured without the finer analyses.
    cfg['period'] = dict(start='2018-01-01T00', validation='2018-01-02T12', stop='2018-01-03T00')
    checkpoint.save(tmp_path / 'one.pt', one, dict(cfg, architecture=one.arch), {})
    monkeypatch.setattr(sys, 'argv', ['growth', '--data', str(coarse), '--base', str(tmp_path / 'one.pt'), '--out',
                                      str(tmp_path / 'grown'), '--signals', '4', '--fine', '--divide', '2'])
    with pytest.raises(ValueError, match='cannot divide'):
        growth.main()
    # The command gives a trained network the Generator and tells it the fine part.
    monkeypatch.setattr(sys, 'argv', sys.argv[:-2])
    growth.main()
    grown, recipe = checkpoint.load(tmp_path / 'grown' / 'model.pt')
    assert grown.fine and recipe['architecture']['fine'] is True
    assert json.loads((tmp_path / 'grown' / 'config.json').read_text())['architecture']['signals'] == 4
