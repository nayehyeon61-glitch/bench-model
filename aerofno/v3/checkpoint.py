"""Self-contained V3 weights, base-bound temporal adapters and Atlas import."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import _geometry
from .model import SphereForecast
from .temporal import ADDED, IN_STAGES, is_adapter

FORMAT = 'quarterfno-v3.2'
STATS = ('background', 'scale', 'rho')
# Architecture keys that later versions added, with the value that leaves the feature out.
LATER = dict(concepts=[], sparse=False, loops=1, trunk='routed', precision='float32', local_kernel=0,
             local_components=0, local_passes=2, cell_components=0, cell_around=6, links=0,
             places=0, core_truncation=0, core_step=1800, core_drag=0, core_detail=0, networks=1,
             signals=0, signs=False, eddies=0, eddy_steps=4, eddy_degree=15, grain=0, rest=0, extra=0, core_flow=0,
             fine=False, mesh={})


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def same_grid(net, lat, lon):
    for axis, values in ((net.latitude, lat), (net.longitude, lon)):
        if not np.array_equal(axis.detach().cpu().numpy(), values):
            raise ValueError('The data and model must use exactly the same grid')


def save(path, net, config, record, base_hash=None):
    """Atomic replacement inside a run. A delta includes the noise memory."""
    state = net.state_dict()
    kind = 'full'
    if base_hash is not None:
        state = {k: v for k, v in state.items() if is_adapter(k)}
        kind = 'adapter'
    payload = dict(format=FORMAT, kind=kind, config=config, selection=record,
                   state=state, base_sha256=base_hash)
    path = Path(path)
    temp = path.with_suffix('.pt.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def _read(path, kind):
    obj = torch.load(path, weights_only=True, map_location='cpu')
    if obj.get('format') != FORMAT or obj.get('kind') != kind:
        raise ValueError(f'Expected a V3 {kind} checkpoint')
    obj['config']['architecture'] = {**LATER, **obj['config']['architecture']}
    return obj


def load(path, adapter=None):
    payload = _read(path, 'full')
    cfg, s = payload['config'], payload['state']
    if adapter is not None:
        patch = _read(adapter, 'adapter')
        if patch['base_sha256'] != digest(path):
            raise ValueError('Adapter belongs to a different base file')
        keys = {k for k in s if is_adapter(k)}
        if keys != set(patch['state']) or cfg['architecture'] != patch['config']['architecture']:
            raise ValueError('Incompatible adapter keys or architecture')
        s.update(patch['state'])
        cfg = patch['config']
    lat, lon = s['latitude'].numpy(), s['longitude'].numpy()
    _geometry(s['static'].numpy(), s['regions'].numpy(), lat, lon)
    net = SphereForecast(cfg['architecture'], lat, lon, s['static'], s['regions'],
                         {k: s[k] for k in STATS}, s.get('relief'))
    net.load_state_dict(s, strict=True)
    return net.eval(), cfg


def load_all(paths, adapter=None):
    """The networks that make one ensemble together, and the configuration of the first one."""
    if adapter is not None and len(paths) > 1:
        raise ValueError('An adapter belongs to a single model')
    nets, configs = zip(*(load(path, adapter) for path in paths))
    if any(cfg['forecast']['steps'] != configs[0]['forecast']['steps'] for cfg in configs):
        raise ValueError('The models forecast different horizons')
    return list(nets), configs[0]


def like(net, arch):
    """A new network of the given architecture on the grid and with the normalization of `net`."""
    return SphereForecast(arch, net.latitude.cpu().numpy(), net.longitude.cpu().numpy(), net.static.cpu(),
                          net.regions.cpu(), {k: getattr(net, k).cpu() for k in STATS},
                          None if net.relief is None else net.relief.cpu())


def with_core(net, arch, relief=None):
    """A trained network in an architecture with another dynamical core, or with its first one.

    Its weights stay. The regressions of the first guess read the core and
    must be fitted again, unless only the estimate of its fine part or the
    flow that draws the rest of it is new.
    """
    core = ('core_truncation', 'core_step', 'core_drag', 'core_detail', 'core_flow')
    if not arch['core_truncation'] or any(arch[k] != v for k, v in net.arch.items() if k not in core):
        raise ValueError('Base and new architecture differ')
    grown = SphereForecast(arch, net.latitude.numpy(), net.longitude.numpy(), net.static, net.regions,
                           {k: getattr(net, k) for k in STATS}, relief)
    state = grown.state_dict()
    # Without a core before, the regressions have other shapes and start at zero.
    state.update({k: v for k, v in net.state_dict().items()
                  if k in state and k != 'relief' and v.shape == state[k].shape})
    grown.load_state_dict(state, strict=True)
    return grown


@torch.no_grad()
def from_atlas(root, arch, lat, lon):
    """Import the original 5.625-degree Atlas backbone, with new branches gated off.

    Atlas has no noise input and reads out a mean and a spread. The mean
    rows of its readout initialize the sample readout. The noise projections,
    the noise memory, the projection of the first guess and the concept layer
    keep their fresh initial values. The training entry point then fits a
    propagator and the spread of the concepts.
    """
    root = Path(root)
    lock = json.loads((root / 'lock.json').read_text())
    if digest(root / 'weights.pt') != lock['hashes']['weights.pt']:
        raise ValueError('Atlas weights do not match lock.json')
    if any(arch[k] != v for k, v in lock['config']['architecture'].items()):
        raise ValueError('Atlas requires matching backbone dimensions')
    if not (np.array_equal(lat, np.arange(32)*5.625-87.1875)
            and np.array_equal(lon, np.arange(64)*5.625)):
        raise ValueError('Atlas transfer requires the 32x64 Atlas grid')
    s = torch.load(root / 'weights.pt', weights_only=True, map_location='cpu')
    regions = s['route'].reshape(32, 64, 12)
    _geometry(s['static'].numpy(), regions.numpy(), lat, lon)
    stats = dict(background=s['beta'], rho=s['rho'], scale=s['scale'])
    net = SphereForecast(arch, lat, lon, s['static'], regions, stats)
    for name, param in net.named_parameters():
        if name.endswith('.moe_gain'):
            param.zero_()
        elif not (is_adapter(name) or name.startswith(ADDED) or any(part in name for part in IN_STAGES)):
            if name not in s:
                raise ValueError(f'Atlas parameter mismatch at {name}')
            value = s[name]
            if name.startswith('final.3.') and len(value) == 2*len(param):
                value = value[:len(param)]
            if param.shape != value.shape:
                raise ValueError(f'Atlas parameter mismatch at {name}')
            param.copy_(value)
    return net
