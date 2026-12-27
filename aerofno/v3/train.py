"""Explicit training entry point. Importing this file never starts a run."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import checkpoint
from .codec import fit_stats
from .data import Archive, LEVELS, load_grid
from .model import SphereForecast
from .noise import calibrate
from .objective import lead_weights, rollout, validate
from .physics import Physics
from .temporal import configure, knots_in_steps


def validate_config(cfg):
    a, t, f, dates = (cfg[k] for k in ('architecture', 'training', 'forecast', 'period'))
    knots_in_steps(a['knot_hours'])
    start, valid, stop = (np.datetime64(dates[k]) for k in ('start', 'validation', 'stop'))
    if not start < valid < stop:
        raise ValueError('Expected start < validation < stop')
    if set(cfg['loss']) != {'mse','balance','mass','water','energy','hydrostatic'}:
        raise ValueError('Incomplete or unrecognized loss configuration')
    if any(not 0 <= v < math.inf for v in cfg['loss'].values()):
        raise ValueError('Expected finite nonnegative loss weights')
    if not (0 < t['lr'] < math.inf and 0 <= t['weight_decay'] < math.inf
            and 0 < t['grad_clip'] < math.inf and 0 < t['noise_shrinkage'] <= 1):
        raise ValueError('Invalid optimizer or noise settings')
    if type(t['detach_every']) is not int or t['detach_every'] < 0:
        raise ValueError('detach_every must be a nonnegative integer')
    counts = [t[k] for k in ('batch','validation_cases','normalization_frames',
                               'noise_frames','check_every')]
    counts += [f[k] for k in ('steps','members','member_batch')]
    counts += [v[k] for v in t['curriculum'] for k in ('steps','updates')]
    if any(type(v) is not int or v <= 0 for v in counts):
        raise ValueError('Counts must be positive integers')
    horizons = [v['steps'] for v in t['curriculum']]
    if not horizons or horizons != sorted(set(horizons)) or horizons[-1] != f['steps']:
        raise ValueError('Increase curriculum steps up to the forecast horizon')
    if f['steps'] > 30 or not 0 <= f['spatial_filter'] <= 1:
        raise ValueError('Invalid forecast settings')
    if any(str(h) not in {str(k*12) for k in range(1,31)} for h in t['lead_weights']):
        raise ValueError('Lead weight keys must be multiples of 12 in hours')
    lead_weights(cfg, f['steps'])


def _initialize(args, cfg, data, train_ids):
    arch = cfg['architecture']
    if args.mode == 'lora' and not args.base:
        raise ValueError('LoRA-only training requires a V3 --base model')
    if args.grid and args.mode == 'transfer':
        raise ValueError('Transfer requires --atlas or --base')
    if args.base:
        net, old = checkpoint.load(args.base)
        checkpoint.same_grid(net, data.lat, data.lon)
        if old['architecture'] != arch:
            raise ValueError('Base and new architecture differ')
        parent = old['period']
    elif args.atlas:
        net = checkpoint.from_atlas(args.atlas, arch, data.lat, data.lon)
        source = json.loads((args.atlas / 'lock.json').read_text())['config']
        parent = dict(validation=source['validation_start'], stop=source['test_start'])
    else:
        static, regions = load_grid(args.grid, data.lat, data.lon)
        stats = fit_stats(data, train_ids, cfg['training']['normalization_frames'])
        return SphereForecast(arch, data.lat, data.lon, static, regions, stats)
    for key in ('validation','stop'):
        if np.datetime64(parent[key]) > np.datetime64(cfg['period'][key]):
            raise ValueError('Base used data beyond the new training or selection cutoff')
    net.noise_ready.fill_(False)
    return net


def run(args):
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    t, p = cfg['training'], cfg['period']
    torch.manual_seed(t['seed'])
    rng = np.random.default_rng(t['seed'])
    data = Archive(args.data)
    horizon = cfg['forecast']['steps']
    windows = {s['steps']: data.starts(p['start'], p['validation'], s['steps'])
               for s in t['curriculum']}
    initial = data.starts(p['start'], p['validation'], 1)
    heldout = data.starts(p['validation'], p['stop'], horizon)
    if any(not len(ids) for ids in windows.values()) or not len(heldout):
        raise ValueError('Each split needs both history frames and the full forecast horizon')
    cases = heldout[np.linspace(0, len(heldout)-1, min(len(heldout), t['validation_cases']), dtype=int)]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    net = _initialize(args, cfg, data, initial).to(args.device)
    physics = Physics(LEVELS).to(args.device)
    params = configure(net, args.mode)
    opt = torch.optim.AdamW(params, lr=t['lr'], weight_decay=t['weight_decay'])
    source = args.base or (args.atlas / 'weights.pt' if args.atlas else args.grid)
    meta = dict(config=cfg, mode=args.mode, source=str(source), sha256=checkpoint.digest(source),
                shape=list(net.shape), trainable=sum(v.numel() for v in params),
                total=sum(v.numel() for v in net.parameters()), surface_mask=data.surface is not None,
                validation_inits=[str(data.time[i]) for i in cases])
    (out / 'run.json').write_text(json.dumps(meta, indent=2))
    best = math.inf
    selected = None
    global_step = 0
    for stage in t['curriculum']:
        n = stage['steps']
        for update in range(1, stage['updates']+1):
            net.train()
            opt.zero_grad(set_to_none=True)
            ids = rng.choice(windows[n], size=t['batch'])
            terms, _ = rollout(net, data, ids, n, cfg, physics)
            torch.nn.utils.clip_grad_norm_(params, t['grad_clip'], error_if_nonfinite=True)
            opt.step()
            global_step += 1
            if update % t['check_every'] and update != stage['updates']:
                continue
            record = dict(update=global_step, horizon_steps=n,
                          batch={k: float(v) for k, v in terms.items()})
            # Never compare a one-step validation score against a longer rollout.
            if n == horizon:
                score, curve = validate(net, data, cases, horizon, cfg)
                record.update(validation_crps=score, crps_per_step=curve)
                if score < best:
                    best, selected = score, record
                    checkpoint.save(out / 'selected.pt', net, cfg, record)
            if update == stage['updates']:
                checkpoint.save(out / 'latest.pt', net, cfg, record)
            with (out / 'history.jsonl').open('a') as log:
                log.write(json.dumps(record, allow_nan=False) + '\n')
            print(record, flush=True)

    if selected is None:
        raise RuntimeError('No finite full-horizon checkpoint')
    # Reuse allocated parameters. Statistics and geometry stay fixed during training.
    state = torch.load(out / 'selected.pt', map_location='cpu', weights_only=True)['state']
    net.load_state_dict(state, strict=True)
    del state, opt, params
    calibrate(net, data, initial, t['noise_frames'], t['noise_shrinkage'])
    checkpoint.save(out / 'model.pt', net, cfg, selected)
    if args.mode == 'lora':
        checkpoint.save(out / 'lora.pt', net, cfg, selected, base_hash=meta['sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/v3.json'))
    parser.add_argument('--out', type=Path, required=True, help='New directory')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--grid', type=Path, help='Start with new weights and this grid.npz')
    source.add_argument('--atlas', type=Path, help='Directory with original Atlas weights.pt and lock.json')
    source.add_argument('--base', type=Path, help='Full V3 model.pt')
    parser.add_argument('--mode', choices=['joint','backbone','transfer','lora'], default='joint')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
