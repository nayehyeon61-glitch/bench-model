"""Memory and operations of a training on one GPU, counted without a GPU.

It runs real updates of every curriculum stage on a pretended device whose
tensors have shapes but no numbers (aerofno.v3.pretend), and reports the
largest memory in use and the floating point operations of matrix products and
convolutions. No archive is read, so it needs only a configuration.

What a real device needs on top is not counted: the CUDA context, the kernels'
own work space and the gaps between blocks of memory, together some 5 to 15
percent. `aerofno.v3.train --rehearse` measures all of that, and the time, on
the machine itself.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import optim
from .data import C, LEVELS, channels
from .model import SphereForecast
from .physics import Physics
from .pretend import GPU, Meter, pretended_gpu
from .temporal import configure
from .train import Average, update, validate_config

GIB = 2**30


def grid(rows, columns):
    """Coordinates of a WeatherBench 2 grid. One with an odd number of rows has both poles."""
    lat = np.linspace(-90, 90, rows) if rows % 2 else (np.arange(rows) + .5) * 180 / rows - 90
    return lat, np.arange(columns) * 360 / columns


def blank(arch, rows, columns):
    """A network of the right sizes without a fitted first guess. Its geography is flat."""
    lat, lon = grid(rows, columns)
    spread = dict(background=torch.zeros(C, 1, 1), scale=torch.ones(C, 1, 1), rho=torch.full((C, 1, 1), .5))
    return SphereForecast(arch, lat, lon, torch.zeros(6, rows, columns), torch.full((rows, columns, 12), 1 / 12), spread)


def window(shape, batch, steps, outlook, surface):
    """What a data.Window of one batch holds, as one repeated number."""
    def fill(*size):
        return torch.ones(1).expand(size)
    after = (fill(batch, C, *shape), fill(batch, *shape) if surface else None)
    return SimpleNamespace(ids=np.arange(1, batch + 1), pair=fill(batch, 2, C, *shape), targets=[after] * steps,
                           outlook=fill(batch, C, *shape) if outlook else None)


def measure(cfg, rows, columns, surface=False):
    """Bytes and operations of one update of every curriculum stage, and what the network takes.

    surface: the archive has the mask of cells below the ground.

    A long rollout repeats the window between two cuts of the gradient. Its
    memory is that of two windows, and every further window costs the same.
    """
    t = cfg['training']
    net = blank(cfg['architecture'], rows, columns)
    archive = SimpleNamespace(time=np.datetime64('2000-01-01T00', 'h') + 12 * np.arange(1000), outlook_settings=None)
    meter, known, records = Meter(), {}, []
    with pretended_gpu('meta', meter):
        net = net.to(GPU).train()
        params = configure(net, 'joint')
        net.drop = t.get('dropout', 0.)
        fixed = meter.live
        opt, average, physics = optim.build(net, params, t), Average(params, t.get('average', 0)), Physics(LEVELS).to(GPU)

        def cost(steps, size, members, again):
            """Peak bytes and operations of one update."""
            key = steps, size, members, again
            if key not in known:
                net.use_checkpoint = again
                read = window(net.shape, size, steps, net.core is not None, surface)
                meter.reset()
                update(net, archive, read.ids, steps, cfg, physics, params, opt, 0, members, window=read)
                known[key] = meter.peak, meter.work
            return known[key]

        cost(1, 1, 1, True)  # The first update makes the states of the optimizer.
        cut = t['detach_every']
        for stage in t['curriculum']:
            steps, size, members = stage['steps'], stage.get('batch', t['batch']), stage.get('members', t['members'])
            again = stage.get('checkpoint', cfg['architecture']['checkpoint_stages'])
            short = min(steps, 2 * cut) if cut else steps
            peak, work = cost(short, size, members, again)
            if steps > short:
                work += (steps - short) / cut * (work - cost(cut, size, members, again)[1])
            records.append(dict(steps=steps, batch=size, members=members, checkpoint=again, peak=peak, work=work,
                                updates=stage['updates']))
        held = meter.live
    return dict(trainable=sum(p.numel() for p in params), network=fixed, between_updates=held, stages=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=121)
    parser.add_argument('--columns', type=int, default=240)
    parser.add_argument('--memory', type=float, default=96, help='Memory of the GPU in GB, to compare with')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    result = measure(cfg, args.rows, args.columns)
    print(f"{result['trainable'] / 1e6:.1f} M trained parameters. The network takes {result['network'] / GIB:.1f} GiB, "
          f"with its gradients, optimizer and averages {result['between_updates'] / GIB:.1f} GiB")
    print('steps  batch  members  checkpoint  peak GiB  TFLOP per update  updates  all updates, EFLOP')
    for r in result['stages']:
        print(f"{r['steps']:5d} {r['batch']:6d} {r['members']:8d} {str(r['checkpoint']):>11s} {r['peak'] / GIB:9.1f} "
              f"{r['work'] / 1e12:17.1f} {r['updates']:8d} {r['work'] * r['updates'] / 1e18:19.2f}")
    most, total = max(r['peak'] for r in result['stages']), sum(r['work'] * r['updates'] for r in result['stages'])
    again = sum(r['work'] * r['updates'] for r in result['stages'] if r['members'] > 1)
    print(f'Largest peak {most / GIB:.1f} GiB, {100 * most / (args.memory * 1e9):.0f}% of {args.memory:g} GB. '
          f'All updates together {total / 1e18:.2f} EFLOP, and {again / 1e18:.2f} for every further network')


if __name__ == '__main__':
    main()
