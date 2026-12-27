"""Offline integration contracts. No external data or external model required."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from aerofno.v3 import checkpoint
from aerofno.v3.codec import transform
from aerofno.v3.data import Archive, C, DT, LEVELS, channels
from aerofno.v3.model import SphereForecast
from aerofno.v3.noise import calibrate
from aerofno.v3.objective import gaussian_crps, rollout
from aerofno.v3.physics import Physics
from aerofno.v3.predict import _update, trajectories
from aerofno.v3.temporal import TimeLinear, configure, is_adapter
from aerofno.v3.train import validate_config


@pytest.fixture
def tiny(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / 'configs/v3.json').read_text())
    validate_config(cfg)
    cfg['architecture'].update(width=12, degree=2, harmonics=4, modes=3, rank=2,
                               hidden=16, groups=2, experts=2, top_groups=1, top_experts=1)
    cfg['training']['curriculum'] = [{'steps': 2, 'updates': 1}]
    cfg['forecast'].update(steps=2, members=3, member_batch=2)
    validate_config(cfg)
    h, w = 4, 8
    lat = (np.arange(h)+.5)*180/h-90
    lon = np.arange(w)*360/w
    times = np.datetime64('2018-01-01T00', 'h')+np.arange(6)*DT
    names, units = channels()
    np.savez(tmp_path/'coords.npz', time=times, names=names, units=units, levels=LEVELS,
             lat=lat, lon=lon)
    x = torch.zeros(6, C, h, w)
    x[:, 0] = 290
    x[:, 1] = 100000
    x[:, 4] = .001
    x[:, 5:18] = 270
    x[:, 18:31] = .002
    x[:, 2] = torch.arange(6)[:, None, None]*.1
    np.save(tmp_path/'state.npy', x.numpy())
    static = torch.zeros(6,h,w)
    regions = torch.zeros(h,w,12)
    regions[..., 7] = 1.
    stats = dict(background=transform(x[:1])[0, :, :1, :1], scale=torch.ones(C,1,1),
                 rho=torch.full((C,1,1), .91))
    net = SphereForecast(cfg['architecture'], lat, lon, static, regions, stats)
    return net, Archive(tmp_path), cfg


def test_exact_knot_interpolation_and_gradient_support():
    layer = TimeLinear(4,3,rank=2,alpha=4,knot_hours=[12,24,48,360])
    x = torch.randn(2,4)
    torch.testing.assert_close(layer(x,30), F.linear(x,layer.weight,layer.bias))
    with torch.no_grad():
        layer.B[1].fill_(.1)
        layer.B[2].fill_(.3)
    torch.testing.assert_close(layer.right(3), torch.full_like(layer.B[0], .2))
    torch.testing.assert_close(layer(x,3), F.linear(x,layer.weight_at(3),layer.bias))
    layer(x,3).sum().backward()
    torch.testing.assert_close(layer.B.grad[1], layer.B.grad[2])
    assert layer.B.grad[1].abs().sum() > 0 and not layer.B.grad[[0,3]].any()
    for step in (0,31):
        with pytest.raises(ValueError):
            layer(x,step)


def test_standard_normal_crps_at_center():
    z = torch.zeros(1)
    assert gaussian_crps(z,z+1,z).item() == pytest.approx((math.sqrt(2)-1)/math.sqrt(math.pi))


@pytest.mark.parametrize('mode', ['joint','backbone','lora','transfer'])
def test_parameter_ownership(tiny, mode):
    net, _, _ = tiny
    params = configure(net, mode)
    assert params
    for key, p in net.named_parameters():
        low = is_adapter(key)
        branch = '.moe.' in key or key.endswith('.moe_gain')
        assert p.requires_grad == dict(joint=True, backbone=not low,
                                        lora=low, transfer=low or branch)[mode]


def test_two_step_recurrence_and_adapter_gradients(tiny):
    net, data, cfg = tiny
    configure(net, 'lora')
    states = []
    handle = net.register_forward_pre_hook(lambda m, args: states.append(args[1].detach().clone()))
    terms, scores = rollout(net.train(), data, [1], 2, cfg, Physics(LEVELS))
    handle.remove()
    assert len(states) == 2 and scores.shape == (2,)
    assert set(terms) == set(cfg['loss']) | {'crps'}
    assert all(v.isfinite() for v in terms.values())
    assert net.lift.B.grad is not None and net.lift.B.grad.isfinite().all()
    assert net.lift.weight.grad is None
    # Perturb future labels only. The next recurrent input must be unchanged.
    data.state = np.array(data.state)
    data.state[2:, 0] += 10
    handle = net.register_forward_pre_hook(lambda m, args: states.append(args[1].detach().clone()))
    with torch.no_grad():
        rollout(net.eval(), data, [1], 2, cfg)
    handle.remove()
    torch.testing.assert_close(states[1], states[3])


def test_adapter_binding_and_calibrated_trajectories(tiny, tmp_path):
    net, data, cfg = tiny
    base, patch = tmp_path/'base.pt', tmp_path/'adapter.pt'
    checkpoint.save(base, net, cfg, {})
    with torch.no_grad():
        net.lift.B[1].fill_(.05)
    calibrate(net, data, np.array([1,2]), 2, .1)
    checkpoint.save(patch, net, cfg, {}, checkpoint.digest(base))
    restored, _ = checkpoint.load(base, patch)
    torch.testing.assert_close(restored.lift.B, net.lift.B)
    torch.testing.assert_close(restored.noise_factor, net.noise_factor)
    pair = data.batch([1], 0)[0][0]
    items = list(trajectories(restored, pair, data.time[1], cfg['forecast']))
    assert [(offset,k,len(y)) for offset,k,y in items] == [(0,1,2),(0,2,2),(2,1,1),(2,2,1)]
    assert all(y.isfinite().all() and (y[:,4]>=0).all() and (y[:,18:31]>=0).all()
               for _,_,y in items)
    other = tmp_path/'other.pt'
    checkpoint.save(other, net, cfg, {})
    with pytest.raises(ValueError, match='different base'):
        checkpoint.load(other, patch)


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
