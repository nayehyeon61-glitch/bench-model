"""A small network on a 4 x 8 grid with a six-frame archive, shared by the integration tests."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aerofno.v3.codec import transform
from aerofno.v3.data import Archive, C, DT, LEVELS, channels
from aerofno.v3.model import SphereForecast
from aerofno.v3.train import validate_config


def small(cfg):
    cfg['architecture'].update(width=12, degree=2, harmonics=4, modes=3, rank=2,
                               hidden=16, groups=2, experts=2, top_groups=1, top_experts=1,
                               noise_degree=2, noise_lengths_km=[4000, 0], noise_pairs=2,
                               propagator_degree=2, propagator_modes=0)
    cfg['training'].update(curriculum=[{'steps': 2, 'updates': 1}], pool_factors=[2],
                           validation_members=3, validation_cases=2, warmup=0)
    cfg['forecast'].update(steps=2, members=3, member_batch=2)
    validate_config(cfg)
    return cfg


@pytest.fixture
def tiny(tmp_path):
    cfg = json.loads((Path(__file__).parents[1] / 'configs/v3.json').read_text())
    validate_config(cfg)
    small(cfg)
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
