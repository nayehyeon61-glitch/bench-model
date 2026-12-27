"""Offline integration contracts. No external data or external model required."""
import hashlib
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from aerofno.v3 import checkpoint, concepts
from aerofno.v3.data import C, LEVELS
from aerofno.v3.evaluate import score
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import Stream
from aerofno.v3.objective import Relay, Rollout, channel_weights, ensemble_score, pool, rollout, validate
from aerofno.v3.physics import Physics
from aerofno.v3.predict import _update, trajectories
from aerofno.v3.scores import crps
from aerofno.v3.temporal import TimeLinear, configure, extend, is_adapter
from aerofno.v3.train import reshuffled, schedule, update, validate_config


def test_exact_knot_interpolation_and_gradient_support():
    layer = TimeLinear(4,3,rank=2,alpha=4,knot_hours=[12,24,48,360])
    x = torch.randn(2,4)
    torch.testing.assert_close(layer(x,30), F.linear(x,layer.weight,layer.bias))
    with torch.no_grad():
        layer.B[1].fill_(.1)
        layer.B[2].fill_(.3)
    torch.testing.assert_close(layer.right(3), torch.full_like(layer.B[0], .2))
    torch.testing.assert_close(layer(x,3), F.linear(x,layer.weight_at(3),layer.bias))
    low = layer.factor*F.linear(F.linear(x,layer.A),layer.right(3))
    torch.testing.assert_close(layer(x,3), F.linear(x,layer.weight,layer.bias)+low)
    layer(x,3).sum().backward()
    torch.testing.assert_close(layer.B.grad[1], layer.B.grad[2])
    assert layer.B.grad[1].abs().sum() > 0 and not layer.B.grad[[0,3]].any()
    for step in (0,31):
        with pytest.raises(ValueError):
            layer(x,step)


def test_later_knots_can_inherit_what_short_rollouts_learned(tiny):
    layer = TimeLinear(4,3,rank=2,alpha=4,knot_hours=[12,24,48,120,360])
    with torch.no_grad():
        layer.B[0].fill_(1.)
        layer.B[1].fill_(2.)
        layer.B[2].fill_(3.)
    layer.extend(1)
    assert (layer.B == 1).all()
    with torch.no_grad():
        layer.B[1].fill_(2.)
        layer.B[2].fill_(3.)
    # Three steps reach into the interval that ends at the 48 h knot.
    layer.extend(3)
    torch.testing.assert_close(layer.B.detach()[:, 0, 0], torch.tensor([1., 2., 3., 3., 3.]))
    layer.extend(30)
    torch.testing.assert_close(layer.B.detach()[:, 0, 0], torch.tensor([1., 2., 3., 3., 3.]))
    net = tiny[0]
    with torch.no_grad():
        net.lift.B[0].fill_(.5)
    extend(net, 1)
    assert (net.lift.B == .5).all()


@pytest.mark.parametrize('mode', ['joint','backbone','lora','transfer'])
def test_parameter_ownership(tiny, mode):
    net, _, _ = tiny
    params = configure(net, mode)
    assert params
    for key, p in net.named_parameters():
        low = is_adapter(key)
        branch = '.moe.' in key or key.endswith('.moe_gain') or key.startswith(('stir.', 'spark.', 'hint.'))
        assert p.requires_grad == dict(joint=True, backbone=not low,
                                        lora=low, transfer=low or branch)[mode]
    assert is_adapter('memory.decay') and is_adapter('stir.A') and not is_adapter('stir.weight')
    # The noise projections are new relative to Atlas, so transfer must not leave them at their random start.
    assert net.stir.weight.requires_grad == (mode != 'lora')


def test_members_share_the_mean_path_only_without_noise(tiny):
    net, data, _ = tiny
    pair, phase, _ = data.batch([1, 1], 0)
    old, now = pair.unbind(1)
    stream = Stream(net, 2, 1, torch.Generator().manual_seed(0))
    quiet, _, _ = net.eval()(old, now, torch.cat((phase, phase[:, -1:]), 1), 1)
    noisy, _, _ = net(old, now, torch.cat((phase, phase[:, -1:]), 1), 1, stream.next())
    torch.testing.assert_close(quiet[0], quiet[1])
    assert (noisy[0]-noisy[1]).abs().max() > 1e-4
    assert noisy.shape == (2, C, *net.shape)
    with pytest.raises(ValueError):
        net(old, now, torch.cat((phase, phase[:, -1:]), 1), 1, torch.zeros(2, 5, *net.shape))


def test_two_step_recurrence_and_adapter_gradients(tiny):
    net, data, cfg = tiny
    configure(net, 'lora')
    states = []
    handle = net.register_forward_pre_hook(lambda m, args: states.append(args[1].detach().clone()))
    rng = torch.Generator().manual_seed(5)
    terms, scores = rollout(net.train(), data, [1], 2, cfg, Physics(LEVELS), generator=rng)
    handle.remove()
    assert len(states) == 2 and scores.shape == (2,)
    assert states[1].shape[0] == cfg['training']['members']
    # After the first step every member carries its own state.
    assert (states[1][0]-states[1][1]).abs().max() > 0
    # This network has no concept layer, so nothing carries the weight of that term.
    assert set(terms) == set(cfg['loss']) - {'concept'} | {'crps'}
    assert all(v.isfinite() for v in terms.values())
    assert net.lift.B.grad is not None and net.lift.B.grad.isfinite().all()
    assert net.memory.white.grad is not None and net.memory.white.grad.abs().sum() > 0
    assert net.lift.weight.grad is None
    # Perturb future labels only. The next recurrent input must be unchanged.
    data.state = np.array(data.state)
    data.state[2:, 0] += 10
    handle = net.register_forward_pre_hook(lambda m, args: states.append(args[1].detach().clone()))
    with torch.no_grad():
        rollout(net.eval(), data, [1], 2, cfg, generator=rng.manual_seed(5))
    handle.remove()
    torch.testing.assert_close(states[1], states[3])


def test_training_needs_a_member_and_validation_is_reproducible(tiny):
    net, data, cfg = tiny
    with pytest.raises(ValueError):
        rollout(net.train(), data, [1], 1, cfg, Physics(LEVELS), members=0)
    first = validate(net, data, [1, 2], 2, cfg)
    assert first == validate(net, data, [1, 2], 2, cfg)
    assert len(first[1]) == 2 and all(np.isfinite(first[1]))


def test_channel_weights_and_pooled_score():
    w = channel_weights(dict(loss_channels='graphcast'))
    assert w.shape == (C,) and w.sum().item() == pytest.approx(1.)
    assert w[1] == pytest.approx(.1*w[0]) and w[17]/w[5] == pytest.approx(1000/50)
    torch.testing.assert_close(w[5:18], w[57:70])
    uniform = channel_weights(dict(loss_channels='uniform'))
    assert uniform.min() == uniform.max() and uniform.sum().item() == pytest.approx(1.)
    with pytest.raises(ValueError):
        channel_weights(dict(loss_channels='other'))

    area = torch.tensor([1., 3., 3., 1.]).view(1, 1, 4, 1).expand(1, 1, 4, 6)/48
    x = torch.randn(3, 2, 5, 4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    coarse, block = pool(x, area.double(), 2)
    assert coarse.shape == (3, 2, 5, 2, 3) and block.sum().item() == pytest.approx(1.)
    expected = (x[..., :2, :2]*area[..., :2, :2]).sum((-2, -1))/area[..., :2, :2].sum()
    torch.testing.assert_close(coarse[..., 0, 0], expected)
    # Odd sizes keep the partial edge block instead of dropping it.
    edge, weight = pool(x[..., :3, :5], area[..., :3, :5].double(), 2)
    assert edge.shape[-2:] == (2, 3)
    torch.testing.assert_close(edge[..., 1, 2], x[..., 2, 4])
    assert weight[0, 0, 1, 2].item() == pytest.approx(area[0, 0, 2, 4].item())

    y = x[0]
    members = x[1:]
    uniform = torch.full((5,), .2, dtype=torch.float64)
    direct = (crps(members, y, 1.)*area).sum((-2, -1)).mean(-1)
    torch.testing.assert_close(ensemble_score(members, y, area.double(), uniform, 1.), direct)
    # Averaging over blocks removes the part of the spread that is not shared.
    assert (ensemble_score(members, y, area.double(), uniform, 1., 2) < direct).all()


def test_sharpness_radius_follows_the_learning_rate_and_weights_return(tiny):
    net, data, cfg = tiny
    params = configure(net, 'joint')
    peak = cfg['training']['lr']
    opt = torch.optim.SGD(params, lr=peak/2)
    before = [p.detach().clone() for p in params]
    cfg['training']['sharpness'] = .1
    calls = []
    handle = net.register_forward_pre_hook(lambda m, args: calls.append([p.detach().clone() for p in params]))
    terms = update(net.train(), data, np.array([1]), 1, cfg, Physics(LEVELS), params, opt, 3)
    handle.remove()
    assert len(calls) == 2 and all(v.isfinite() for v in terms.values())
    moved = sum((a-b).square().sum() for a, b in zip(*calls)).sqrt()
    # At half the peak learning rate the second gradient is taken half the radius away.
    assert moved.item() == pytest.approx(.05, rel=1e-3)
    # The step itself starts from the original weights.
    for p, old in zip(params, before):
        step = 0 if p.grad is None else peak/2*p.grad
        torch.testing.assert_close(p, old-step, rtol=0, atol=1e-6)


def test_cosine_schedule_and_reshuffled_passes(tiny):
    _, _, cfg = tiny
    cfg['training'].update(warmup=2, lr_floor=.25, curriculum=[{'steps': 1, 'updates': 6}])
    factor = schedule(cfg)
    assert [factor(0), factor(1), factor(2)] == pytest.approx([.5, 1., 1.])
    assert factor(6) == pytest.approx(.25) and factor(4) == pytest.approx(.625)
    ids = np.arange(10, 20)
    order = reshuffled(ids, np.random.default_rng(0))
    passes = np.fromiter(order, np.int64, 30).reshape(3, 10)
    # Every pass visits each start exactly once, in a new order.
    assert all(sorted(row) == ids.tolist() for row in passes)
    assert not (passes[0] == passes[1]).all() and not (passes[1] == passes[2]).all()


def test_adapter_binding_and_trajectories(tiny, tmp_path):
    net, data, cfg = tiny
    base, patch = tmp_path/'base.pt', tmp_path/'adapter.pt'
    checkpoint.save(base, net, cfg, {})
    with torch.no_grad():
        net.lift.B[1].fill_(.05)
        net.memory.white.fill_(1.5)
    checkpoint.save(patch, net, cfg, {}, checkpoint.digest(base))
    restored, _ = checkpoint.load(base, patch)
    torch.testing.assert_close(restored.lift.B, net.lift.B)
    torch.testing.assert_close(restored.memory.white, net.memory.white)
    pair = data.batch([1], 0)[0][0]
    items = list(trajectories(restored, pair, data.time[1], cfg['forecast']))
    assert [(offset,k,len(y)) for offset,k,y in items] == [(0,1,2),(0,2,2),(2,1,1),(2,2,1)]
    assert all(y.isfinite().all() and (y[:,4]>=0).all() and (y[:,18:31]>=0).all()
               for _,_,y in items)
    # A member is the same whatever batch it was computed in.
    single = list(trajectories(restored, pair, data.time[1], dict(cfg['forecast'], member_batch=1)))
    torch.testing.assert_close(single[3][2][0], items[1][2][1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(single[5][2][0], items[3][2][0], rtol=1e-5, atol=1e-5)
    assert (items[1][2][0]-items[1][2][1]).abs().max() > 0
    other = tmp_path/'other.pt'
    checkpoint.save(other, net, cfg, {})
    with pytest.raises(ValueError, match='different base'):
        checkpoint.load(other, patch)


def test_scorecard_from_model_matches_direct_verification(tiny):
    net, data, cfg = tiny
    settings = dict(cfg['forecast'], members=4, member_batch=3)
    card = score(net.eval(), data, [1, 2], [12, 24], settings, 'tiny')
    assert card.crps.shape == (2, 2, C) and np.isfinite(card.crps).all()
    members = torch.cat([y for _, k, y in trajectories(net, data.batch([2], 0)[0][0], data.time[2], settings) if k == 2])
    truth = torch.from_numpy(np.array(data.state[4]))
    direct = (crps(members.double(), truth.double())*net.area[0].double()).sum((-2, -1))
    np.testing.assert_allclose(card.crps[1, 1], direct.numpy(), rtol=1e-9)
    with pytest.raises(ValueError):
        score(net, data, [4], [12, 24], settings)


def test_atlas_import_keeps_mean_readout_and_fresh_noise_branches(tiny, tmp_path):
    net, _, cfg = tiny
    arch = cfg['architecture']
    state = {k: v.clone() for k, v in net.state_dict().items()
             if not is_adapter(k) and '.moe.' not in k and not k.startswith(('stir.', 'spark.'))}
    torch.manual_seed(1)
    state['final.3.weight'] = torch.randn(2*C, 2*arch['width'])
    state['final.3.bias'] = torch.randn(2*C)
    h, w = 32, 64
    lat, lon = np.arange(h)*5.625-87.1875, np.arange(w)*5.625
    route = torch.zeros(h*w, 12)
    route[:, 7] = 1.
    state.update(route=route, static=torch.zeros(6, h, w), beta=net.background.clone(),
                 rho=net.rho.clone(), scale=net.scale.clone())
    for key in ('latitude', 'longitude', 'regions', 'background'):
        state.pop(key)
    root = tmp_path/'atlas'
    root.mkdir()
    torch.save(state, root/'weights.pt')
    digest = hashlib.sha256((root/'weights.pt').read_bytes()).hexdigest()
    (root/'lock.json').write_text(json.dumps(dict(hashes={'weights.pt': digest},
                                                 config=dict(architecture=dict(width=arch['width'])))))
    arch = dict(arch, noise_degree=4)
    loaded = checkpoint.from_atlas(root, arch, lat, lon)
    torch.testing.assert_close(loaded.final[3].weight, state['final.3.weight'][:C])
    torch.testing.assert_close(loaded.final[3].bias, state['final.3.bias'][:C])
    torch.testing.assert_close(loaded.lift.weight, net.lift.weight)
    assert all(stage.moe_gain.item() == 0 for stage in loaded.stages)
    assert loaded.stir.weight.abs().sum() > 0 and not loaded.lift.B.any()


def test_disk_population_spread(tmp_path):
    x = np.arange(48, dtype=np.float32).reshape(3,2,2,4)
    _update(tmp_path, 0, x[:2], 3, True)
    _update(tmp_path, 2, x[2:], 3, True)
    np.testing.assert_allclose(np.load(tmp_path/'mean.npy'), x.mean(0))
    np.testing.assert_allclose(np.load(tmp_path/'spread.npy'), x.std(0))
    np.testing.assert_array_equal(np.load(tmp_path/'member_002.npy'), x[2])


def test_poles_share_scalar_and_rotate_one_tangent_wind():
    from aerofno.v3.codec import reconcile_poles
    lon = torch.arange(4, dtype=torch.float64)*90
    x = torch.zeros(1,C,3,4,dtype=torch.float64)
    x[:,0] = torch.arange(4)
    x[:, 2, :, 0] = 1.
    z = reconcile_poles(x, lon, single_draw=True)
    assert not z[:,0,[0,-1]].any()
    torch.testing.assert_close(z[:,:,1], x[:,:,1])
    torch.testing.assert_close(z[0,2,0], lon.deg2rad().cos())
    torch.testing.assert_close(z[0,3,0], lon.deg2rad().sin())
    torch.testing.assert_close(z[0,3,-1], -lon.deg2rad().sin())
    torch.testing.assert_close(reconcile_poles(z,lon), z)


def test_zero_mode_pairs_gives_independent_noise_at_every_step(tiny):
    net, data, cfg = tiny
    arch = dict(cfg['architecture'], noise_pairs=0)
    stats = {k: getattr(net, k) for k in ('background', 'scale', 'rho')}
    plain = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions, stats)
    assert plain.memory is None and not any(k.startswith('memory.') for k in plain.state_dict())
    stream = Stream(plain, 4000, 2, torch.Generator().manual_seed(0))
    first, second = stream.next(), stream.next()
    assert (first*second).mean().abs() < .02 and second.var().item() == pytest.approx(1., abs=.1)
    remembered = Stream(net, 4000, 2, torch.Generator().manual_seed(0))
    assert (remembered.next()*remembered.next()).mean() > .2
    terms, _ = rollout(plain.train(), data, [1], 2, dict(cfg, architecture=arch), Physics(LEVELS))
    assert all(v.isfinite() for v in terms.values())
    validate_config(dict(cfg, architecture=arch))
    with pytest.raises(ValueError):
        validate_config(dict(cfg, architecture=dict(arch, noise_pairs=-1)))


def test_harmonic_background_follows_the_calendar_and_round_trips(tiny):
    net, data, cfg = tiny
    h, w = net.shape
    beta = torch.zeros(8, C, h, w)
    beta[0] = net.background
    beta[5, 0] = 2.  # 2 m temperature is 4 K higher at 00 UTC than at 12 UTC.
    stats = dict(background=beta.flatten(1), scale=net.scale, rho=net.rho)
    seasonal = SphereForecast(cfg['architecture'], net.latitude.numpy(), net.longitude.numpy(),
                              net.static, net.regions, stats)
    states, phase, _ = data.batch([1, 2], 1)
    midnight, noon = seasonal.climate(phase[:1, 0]), seasonal.climate(phase[:1, 1])
    assert phase[0, 0, 5] == 1 and phase[0, 1, 5] == -1
    torch.testing.assert_close((midnight-noon)[0, 0], torch.full((h, w), 4.))
    assert not (midnight-noon)[0, 1:].any()
    # The first case is valid at 12 UTC and the second at 00 UTC.
    encoded = seasonal.encode(states[:, 1], phase[:, 1])
    torch.testing.assert_close(encoded[:, 0], torch.tensor([2., -2.]).view(2, 1, 1).expand(2, h, w))
    torch.testing.assert_close(seasonal.decode(encoded, phase[:, 1]), states[:, 1], rtol=1e-5, atol=1e-5)
    terms, _ = rollout(seasonal.train(), data, [1, 2], 2, cfg, Physics(LEVELS))
    assert all(v.isfinite() for v in terms.values())
    with pytest.raises(ValueError):
        SphereForecast(cfg['architecture'], net.latitude.numpy(), net.longitude.numpy(),
                       net.static, net.regions, dict(stats, background=beta.flatten(1)[:4]))


def test_first_guess_is_damped_persistence_until_a_propagator_is_installed(tiny, tmp_path):
    from aerofno.v3.data import clock

    net, data, cfg = tiny
    assert net.guess is None
    torch.testing.assert_close(net.prior, (1 - net.rho.square()).sqrt())
    arch = dict(cfg['architecture'], propagator_modes=3)
    twin = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions,
                          {k: getattr(net, k) for k in checkpoint.STATS})
    keys = twin.load_state_dict(net.state_dict(), strict=False)
    assert set(keys.missing_keys) == {'guess.modes', 'guess.feature_scale', 'guess.operator',
                                      'hint.weight', 'hint.A', 'hint.B'}
    assert not twin.hint.weight.any() and twin.hint.weight.requires_grad
    assert not keys.unexpected_keys
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[0:3])[None]
    noise = Stream(net, 1, 1, torch.Generator().manual_seed(0)).next()
    net.eval(), twin.eval()
    with torch.no_grad():
        plain = net(old, now, calendar, 1, noise)[0]
        torch.testing.assert_close(twin(old, now, calendar, 1, noise)[0], plain)

    rng = torch.Generator().manual_seed(3)
    fitted = dict(modes=torch.linalg.qr(torch.randn(twin.guess.modes.shape, generator=rng))[0],
                  feature_scale=torch.rand(3, generator=rng) + .5,
                  operator=torch.randn(6, 3, generator=rng) * .3,
                  spread=torch.rand(C, 1, 1, generator=rng) * .4 + .1)
    twin.install(fitted)
    torch.testing.assert_close(twin.prior, fitted['spread'])
    x, before = twin.encode(now, calendar[:, 1]), twin.encode(old, calendar[:, 0])
    with torch.no_grad():
        first = twin.rho * x + twin.guess(x, before, twin.rho)
        moved = twin(old, now, calendar, 1, noise)[0]
        # The network output is unchanged. It is now scaled by the installed spread.
        delta = (plain - net.rho * x) / net.prior
        torch.testing.assert_close(moved, first + twin.prior * delta, rtol=1e-4, atol=1e-5)
    assert (first - twin.rho * x).abs().max() > 1e-3
    # The objective measures the members, not how they are parameterized. Twice the
    # spread with half the readout gives the same members, so it must give the same score.
    import copy
    other = copy.deepcopy(twin)
    with torch.no_grad():
        other.prior.mul_(2)
        for value in (other.final[-1].weight, other.final[-1].bias, other.final[-1].B):
            value.mul_(.5)
        torch.testing.assert_close(other(old, now, calendar, 1, noise)[0], moved, rtol=0, atol=0)
    assert validate(other, data, [1, 2], 2, cfg)[0] == validate(twin, data, [1, 2], 2, cfg)[0]
    torch.testing.assert_close(twin.innovation, (1 - twin.rho.square()).sqrt())
    assert 'innovation' not in twin.state_dict() and 'prior' in twin.state_dict()
    # The trunk reads the first guess through its own projection, once that has weights.
    with torch.no_grad():
        twin.hint.weight.normal_(std=.2, generator=rng)
        told = twin(old, now, calendar, 1, noise)[0]
    assert (told - moved).abs().max() > 1e-4
    moved = told
    path = tmp_path / 'guess.pt'
    checkpoint.save(path, twin, dict(cfg, architecture=arch), {})
    restored, saved = checkpoint.load(path)
    assert saved['architecture']['propagator_modes'] == 3
    torch.testing.assert_close(restored.prior, twin.prior)
    torch.testing.assert_close(restored.guess.operator, twin.guess.operator)
    with torch.no_grad():
        torch.testing.assert_close(restored(old, now, calendar, 1, noise)[0], moved)
    with pytest.raises(ValueError, match='no propagator'):
        net.install(fitted)
    with pytest.raises(ValueError, match='spread'):
        twin.install(dict(fitted, spread=torch.zeros(C, 1, 1)))
    for bad in (dict(propagator_modes=-1), dict(seasonal_routing=1), dict(propagator_degree=0)):
        with pytest.raises(ValueError):
            validate_config(dict(cfg, architecture=dict(cfg['architecture'], **bad)))
    with pytest.raises(ValueError):
        validate_config(dict(cfg, training=dict(cfg['training'], propagator_frames=0)))


def test_seasonal_routing_reaches_every_stage_and_can_be_switched_off(tiny):
    from aerofno.v3.data import clock

    net, data, cfg = tiny
    assert cfg['architecture']['seasonal_routing'] and all(s.moe.seasonal for s in net.stages)
    old, now = data.batch([1], 0)[0].unbind(1)
    winter = clock(data.time[0:3])[None]
    summer = clock(data.time[0:3] + np.timedelta64(182, 'D'))[None]
    # Only the routers may see the difference: give both calls the same other calendar inputs.
    seen = []
    hook = net.stages[0].moe.register_forward_pre_hook(lambda module, args: seen.append(args[3]))
    net.eval()
    with torch.no_grad():
        net(old, now, winter, 1)
        net(old, now, summer, 1)
    hook.remove()
    torch.testing.assert_close(seen[0], winter[:, 2, 1:5])
    assert (seen[0] - seen[1]).abs().max() > 1
    plain = SphereForecast(dict(cfg['architecture'], seasonal_routing=False), net.latitude.numpy(),
                           net.longitude.numpy(), net.static, net.regions,
                           {k: getattr(net, k) for k in checkpoint.STATS})
    keys = plain.load_state_dict(net.state_dict(), strict=False)
    assert not keys.missing_keys and len(keys.unexpected_keys) == 8
    assert all(k.endswith(('parent_season', 'local_season')) for k in keys.unexpected_keys)
    with torch.no_grad():
        # The seasonal weights start at zero, so both networks agree until they are trained.
        torch.testing.assert_close(plain.eval()(old, now, winter, 1)[0], net(old, now, winter, 1)[0])


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
def test_training_validation_and_forecast_run_on_each_device(tiny, device):
    """One pass through every entry point. The cuda case runs wherever a GPU is present."""
    import copy
    import math

    from aerofno.v3.data import clock
    from aerofno.v3.train import prepare

    net, data, cfg = tiny
    arch = dict(cfg['architecture'], propagator_modes=3, loops=2,
                concepts=['geopotential_500', '10m_u_component_of_wind'])
    cfg = dict(cfg, architecture=arch, training=dict(cfg['training'], concept_teacher=.5))
    twin = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions,
                          {k: getattr(net, k) for k in checkpoint.STATS})
    twin.load_state_dict(net.state_dict(), strict=False)
    rng = torch.Generator().manual_seed(3)
    twin.install(dict(modes=torch.linalg.qr(torch.randn(twin.guess.modes.shape, generator=rng))[0],
                      feature_scale=torch.rand(3, generator=rng) + .5,
                      operator=torch.randn(6, 3, generator=rng) * .3,
                      spread=torch.rand(C, 1, 1, generator=rng) * .4 + .1))
    with torch.no_grad():
        twin.hint.weight.normal_(std=.2, generator=rng)
        twin.inform.weight.normal_(std=.2, generator=rng)
    target = prepare(device)
    moved = copy.deepcopy(twin).to(target)
    assert all(v.device.type == target.type for v in (*moved.buffers(), *moved.parameters()))
    old, now = data.batch([1], 0)[0].unbind(1)
    calendar = clock(data.time[0:3])[None]
    # A router picks one expert here, and rounding may pick another on another device.
    # Compare the two devices with the expert branch muted. It still runs.
    gains = [stage.moe_gain.detach().clone() for stage in moved.stages]
    with torch.no_grad():
        for reference_stage, stage in zip(twin.stages, moved.stages):
            reference_stage.moe_gain.zero_(), stage.moe_gain.zero_()
        noise = Stream(twin, 1, 1, torch.Generator().manual_seed(0)).next()
        expected = twin.eval()(old, now, calendar, 1, noise)[0]
        actual = moved.eval()(old.to(target), now.to(target), calendar.to(target), 1, noise.to(target))[0]
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-4)
        for stage, gain in zip(moved.stages, gains):
            stage.moe_gain.copy_(gain)
    params = configure(moved.train(), 'joint')
    opt = torch.optim.AdamW(params, lr=1e-3)
    before = moved.lift.weight.detach().clone()
    terms = update(moved, data, np.array([1]), 2, cfg, Physics(LEVELS).to(target), params, opt, 0)
    assert all(math.isfinite(float(v)) for v in terms.values())
    assert not torch.equal(moved.lift.weight, before) and moved.hint.weight.grad is not None
    assert moved.concept.weight.grad is not None and math.isfinite(float(terms['concept']))
    score_, curve = validate(moved, data, [1, 2], 2, cfg)
    assert math.isfinite(score_) and len(curve) == 2
    fields = [y for _, _, y in trajectories(moved.eval(), data.batch([1], 0)[0][0], data.time[1], cfg['forecast'])]
    assert len(fields) == 4 and all(y.device.type == 'cpu' and y.isfinite().all() for y in fields)
    pair = dict(cfg['forecast'], members=2, member_batch=2)
    for order in ('spread', 'random'):
        told = concepts.oracle(moved, data, 1, 2, .5, order)
        guided = [y for _, _, y in trajectories(moved, data.batch([1], 0)[0][0], data.time[1], pair, told)]
        assert len(guided) == 2 and all(y.isfinite().all() for y in guided)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match='CUDA'):
            prepare('cuda')
    with pytest.raises(RuntimeError, match='float64'):
        prepare('mps')


def test_a_rollout_can_pause_between_windows_without_changing_anything(tiny):
    net, data, cfg = tiny
    cfg['training']['detach_every'] = 1
    physics = Physics(LEVELS)
    gradients = []
    for pieces in ([4], [1, 3]):
        net.zero_grad()
        whole = Rollout(net.train(), data, [1], 4, cfg, physics, generator=torch.Generator().manual_seed(3))
        parts = [whole.advance(n) for n in pieces]
        scores = torch.cat([part[1] for part in parts])
        total = {name: sum(part[0][name] for part in parts) for name in parts[0][0]}
        gradients.append((scores, total, [p.grad.clone() for p in net.parameters() if p.grad is not None]))
    one, two = gradients
    assert torch.equal(one[0], two[0]) and len(one[2]) == len(two[2])
    assert all(torch.equal(a, b) for a, b in zip(one[2], two[2]))
    for name in one[1]:
        torch.testing.assert_close(one[1][name], two[1][name])
    with pytest.raises(ValueError):
        whole.advance(1)


def test_a_relay_spreads_its_updates_evenly_over_the_lead_times(tiny):
    net, data, cfg = tiny
    cfg['training'].update(detach_every=1, batch=1)
    physics = Physics(LEVELS)
    drawn = []

    def cases():
        while True:
            drawn.append(len(drawn))
            yield 1

    relay = Relay(net.train(), data, cases(), 4, cfg, physics)
    # The first window is that of an ordinary rollout with the same noise, as if the lead weights
    # of that window summed to its share of the horizon.
    relay.run(7)
    first = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    net.zero_grad()
    Rollout(net, data, [1], 4, cfg, physics, generator=torch.Generator().manual_seed(7)).advance(1)
    for mine, plain in zip(first, (p.grad for p in net.parameters() if p.grad is not None)):
        torch.testing.assert_close(mine, 4*plain)
    seen = [1]
    for turn in range(1, 32):
        runner = relay.runners[turn % 4]
        seen.append(1 if runner is None else runner.done + 1)
        relay.run(7 + turn)
    rounds = [seen[i:i+4] for i in range(0, 32, 4)]
    # It moves out by one window per round. From then on each round covers every lead time once.
    assert rounds[:4] == [[1, 1, 1, 1], [1, 2, 2, 2], [2, 1, 3, 3], [3, 2, 1, 4]]
    assert all(sorted(r) == [1, 2, 3, 4] for r in rounds[3:])
    assert len(drawn) == sum(r.count(1) for r in rounds)

    stage = dict(steps=4, updates=1, relay=True)
    good = dict(cfg, forecast=dict(cfg['forecast'], steps=4))
    validate_config(dict(good, training=dict(cfg['training'], curriculum=[stage])))
    for wrong in (dict(detach_every=0), dict(detach_every=4), dict(sharpness=.01), dict(curriculum=[dict(stage, relay=1)])):
        with pytest.raises(ValueError):
            validate_config(dict(good, training=dict(cfg['training'], **dict(dict(curriculum=[stage]), **wrong))))
    with pytest.raises(ValueError):
        Relay(net, data, cases(), 1, cfg, physics)
