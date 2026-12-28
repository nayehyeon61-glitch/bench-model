"""Explicit training entry point. Importing this file never starts a run."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import cells, checkpoint, concepts, detail, dynamics, flow, local, optim, propagator
from .codec import fit_stats
from .data import Archive, LEVELS, channels, load_grid, load_relief
from .model import SphereForecast
from .objective import channel_weights, lead_weights, rollout, validate
from .physics import Physics
from .temporal import configure, extend, knots_in_steps, longest_rollout


def validate_config(cfg):
    a, t, f, dates = (cfg[k] for k in ('architecture', 'training', 'forecast', 'period'))
    knots_in_steps(a['knot_hours'])
    start, valid, stop = (np.datetime64(dates[k]) for k in ('start', 'validation', 'stop'))
    if not start < valid < stop:
        raise ValueError('Expected start < validation < stop')
    if set(cfg['loss']) != {'pooled','balance','concept','mass','water','energy','hydrostatic'}:
        raise ValueError('Incomplete or unrecognized loss configuration')
    if any(not 0 <= v < math.inf for v in cfg['loss'].values()):
        raise ValueError('Expected finite nonnegative loss weights')
    if not (0 < t['lr'] < math.inf and 0 <= t['weight_decay'] < math.inf
            and 0 < t['grad_clip'] < math.inf and 0 <= t['lr_floor'] <= 1
            and 0 <= t['fairness'] <= 1 and 0 <= t['sharpness'] < math.inf):
        raise ValueError('Invalid optimizer, fairness or sharpness settings')
    named = a['concepts']
    if (type(named) is not list or len(set(named)) != len(named)
            or not set(named) <= set(channels()[0]) or not 0 <= t['concept_teacher'] <= 1):
        raise ValueError('concepts must be distinct channel names and concept_teacher a share in [0,1]')
    for group, key in ((t, 'detach_every'), (t, 'warmup'), (a, 'noise_pairs'), (a, 'propagator_modes'),
                       (a, 'local_components'), (a, 'local_kernel'), (a, 'cell_components'), (a, 'links'),
                       (a, 'places'), (a, 'core_truncation'), (a, 'core_detail'), (a, 'core_flow'), (a, 'signals'), (a, 'eddies'), (a, 'grain'), (a, 'rest'), (a, 'extra'),
                       (a, 'eddy_degree')):
        if type(group[key]) is not int or group[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if any(type(v) is not bool for v in (a['seasonal_routing'], a['sparse'], a['signs'], a['fine'], t['extend_knots'])):
        raise ValueError('seasonal_routing, sparse, signs, fine and extend_knots must be true or false')
    if a['trunk'] not in ('routed', 'dense') or a['precision'] not in ('float32', 'bf16'):
        raise ValueError("trunk must be 'routed' or 'dense' and precision 'float32' or 'bf16'")
    hidden = a['hidden'] if isinstance(a['hidden'], list) else [a['hidden']]
    if any(type(v) is not int or v < 1 for v in hidden) or (
            isinstance(a['hidden'], list) and (len(hidden) != 4 or a['trunk'] != 'dense')):
        raise ValueError("hidden must be a positive integer, or one for every stage of the 'dense' trunk")
    if type(a['loops']) is not int or not 1 <= a['loops'] <= 8:
        raise ValueError('loops must be an integer in 1..8')
    counts = [t[k] for k in ('batch','validation_cases','normalization_frames','propagator_frames',
                             'local_frames','cell_frames','detail_updates','check_every',
                             'validation_members')]
    counts += [a['propagator_degree'], a['local_passes'], a['cell_around'], a['core_step'], a['eddy_steps']]
    counts += [f[k] for k in ('steps','members','member_batch')]
    counts += [v[k] for v in t['curriculum'] for k in ('steps','updates')]
    counts += [v['members'] for v in t['curriculum'] if 'members' in v]
    counts += [a['noise_degree'], *t['pool_factors']]
    if a['core_flow']:
        counts.append(t.get('flow_updates'))
    if any(type(v) is not int or v <= 0 for v in counts):
        raise ValueError('Counts must be positive integers')
    if type(t['members']) is not int or t['members'] < 2 or t['validation_members'] < 2:
        raise ValueError('The ensemble score needs at least two members')
    if any(v < 2 for v in t['pool_factors']) or len(set(t['pool_factors'])) != len(t['pool_factors']):
        raise ValueError('pool_factors must be distinct block sizes above one')
    if not a['noise_lengths_km'] or any(not 0 <= v < math.inf for v in a['noise_lengths_km']):
        raise ValueError('Expected nonnegative noise correlation lengths in km')
    if t['climatology'] not in ('harmonic', 'constant'):
        raise ValueError("training.climatology must be 'harmonic' or 'constant'")
    horizons = [v['steps'] for v in t['curriculum']]
    if not horizons or horizons != sorted(horizons) or horizons[-1] > f['steps']:
        raise ValueError('Curriculum steps must not decrease or exceed the forecast horizon')
    if t['curriculum'][-1].get('members') == 1:
        raise ValueError('The last curriculum stage must train an ensemble')
    peaks = [v['peak'] for v in t['curriculum'] if 'peak' in v]
    if peaks and (len(peaks) < len(horizons) or any(not t['lr_floor'] <= v <= 1 for v in peaks)):
        raise ValueError('Give every curriculum stage a peak between lr_floor and one, or none of them')
    if t['optimizer'] not in ('adamw', 'muon') or not 0 < t['muon_lr'] < math.inf:
        raise ValueError("optimizer must be 'adamw' or 'muon' with a positive muon_lr")
    if f['steps'] > 30:
        raise ValueError('Invalid forecast settings')
    if any(str(h) not in {str(k*12) for k in range(1,31)} for h in t['lead_weights']):
        raise ValueError('Lead weight keys must be multiples of 12 in hours')
    lead_weights(cfg, f['steps'])
    channel_weights(cfg)


def schedule(cfg):
    """Linear warm-up, then a cosine decay to lr_floor over all updates.

    Stages with a `peak` decay one by one instead, each from its own share of
    the learning rate. Otherwise the last stages, whose updates cost the most
    and are therefore few, only see the end of the common decay.
    """
    t = cfg['training']
    stages = [(s['updates'], s['peak']) for s in t['curriculum'] if 'peak' in s]
    stages = stages or [(sum(s['updates'] for s in t['curriculum']), 1.)]

    def factor(update):
        if update < t['warmup']:
            return (update + 1) / t['warmup'] * stages[0][1]
        end = 0
        for updates, peak in stages:
            start, end = end, end + updates
            if update < end:
                break
        start = max(start, t['warmup'])
        progress = (update - start) / max(1, end - start)
        return t['lr_floor'] + (peak - t['lr_floor']) * .5 * (1 + math.cos(math.pi * min(progress, 1.)))
    return factor


def reshuffled(ids, rng):
    """Endless stream of training starts, in a fresh random order for every pass.

    Drawing without replacement within a pass converges faster than independent
    draws once training lasts several passes (Ahn, Yun and Sra, 2020; Cha, Lee
    and Yun, 2023).
    """
    while True:
        yield from rng.permutation(ids)


def told_analyses(net, data, path):
    """The archive of analyses on finer cells that a Generator with fine is told about, or None if it needs none.

    Stored forecasts of the core started from such analyses, and the
    Generator reads what these held inside the cells. Where the core runs
    from the cell means instead, it reads what the flow drew.
    """
    if not net.fine or data.outlook is None:
        return None
    if path is None:
        raise ValueError('fine tells the Generator what the analyses hold inside the cells: '
                         'give their archive on finer cells with --fine')
    return Archive(path)


def update(net, data, ids, steps, cfg, physics, params, opt, seed, members=None, focus=None, finer=None):
    """One optimizer step, sharpness-aware when training.sharpness is positive.

    The sharpness-aware step of Foret et al. (2021) evaluates the gradient at
    the weights moved along the normalized gradient. Both evaluations use the
    same cases and the same noise. `sharpness` is the radius at the peak
    learning rate. It shrinks with the learning rate, because stochastic SAM
    with a constant radius only reaches a neighbourhood of an optimum (Si and
    Yun, 2023).
    """
    t = cfg['training']
    device = net.area.device

    def gradient():
        opt.zero_grad(set_to_none=True)
        rng = torch.Generator(device=device).manual_seed(seed)
        return rollout(net, data, ids, steps, cfg, physics, members, rng, focus, finer)[0]

    terms = gradient()
    if t['sharpness']:
        moved = [p for p in params if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in moved]))
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient before the sharpness step')
        with torch.no_grad():
            radius = t['sharpness'] * opt.param_groups[0]['lr'] / t['lr']
            shifts = [p.grad * (radius / norm.clamp_min(1e-12)) for p in moved]
            for p, shift in zip(moved, shifts):
                p.add_(shift)
        gradient()
        with torch.no_grad():
            for p, shift in zip(moved, shifts):
                p.sub_(shift)
    torch.nn.utils.clip_grad_norm_(params, t['grad_clip'], error_if_nonfinite=True)
    opt.step()
    return terms


def _initialize(args, cfg, data, train_ids):
    """The network, the reports of the parts of its first guess that were fitted here, and its longest rollout so far."""
    arch, t = cfg['architecture'], cfg['training']
    if args.mode == 'lora' and not args.base:
        raise ValueError('LoRA-only training requires a V3 --base model')
    if args.grid and args.mode == 'transfer':
        raise ValueError('Transfer requires --atlas or --base')

    def first_guess(stats):
        return propagator.fit(data, train_ids, stats, arch['propagator_degree'],
                              arch['propagator_modes'], t['propagator_frames'])

    reports = {}
    parent, learned, fitted_already = None, 0, bool(args.base)
    new_detail, new_flow = arch['core_detail'] > 0, arch['core_flow'] > 0
    if args.base:
        net, old = checkpoint.load(args.base)
        checkpoint.same_grid(net, data.lat, data.lon)
        parent, learned = old['period'], longest_rollout(net)
        if old['architecture'] == arch:
            new_detail = new_flow = False
        else:
            if args.mode == 'lora':
                raise ValueError('An adapter keeps the architecture of its base model')
            net = checkpoint.with_core(net, arch, load_relief(args.relief) if args.relief else net.relief)
            if {**old['architecture'], 'core_flow': arch['core_flow']} == arch:
                # Only the flow is new or has another width. The estimate of the fine part stays.
                new_detail = False
            if {**old['architecture'], 'core_detail': arch['core_detail'], 'core_flow': arch['core_flow']} != arch:
                # A new first guess changes what every forecast step has to add. The later knots start over.
                fitted_already, learned = False, 0
                if t['extend_knots']:
                    extend(net, 1)
    elif args.atlas:
        net = checkpoint.from_atlas(args.atlas, arch, data.lat, data.lon)
        source = json.loads((args.atlas / 'lock.json').read_text())['config']
        parent = dict(validation=source['validation_start'], stop=source['test_start'])
        if arch['propagator_modes']:
            # Atlas has no propagator. Fit one around its own normalization.
            fitted, reports['propagator'] = first_guess({k: getattr(net, k) for k in checkpoint.STATS})
            net.install(fitted)
    else:
        static, regions = load_grid(args.grid, data.lat, data.lon)
        stats = fit_stats(data, train_ids, t['normalization_frames'], t['climatology'] == 'harmonic')
        if arch['propagator_modes']:
            fitted, reports['propagator'] = first_guess(stats)
            stats.update(fitted)
        net = SphereForecast(arch, data.lat, data.lon, static, regions, stats, load_relief(args.grid))
    if net.core is not None:
        dynamics.check(net.core, data)
        if not fitted_already:
            net.drift.copy_(dynamics.fit_drift(net, data, train_ids, t['normalization_frames']))
    if arch['local_components'] and not fitted_already:
        fitted, reports['local'] = local.fit(net, data, train_ids, t['local_frames'])
        net.install_local(fitted)
    if arch['cell_components'] and not fitted_already:
        fitted, reports['cells'] = cells.fit(net, data, train_ids, t['cell_frames'])
        net.install_cells(fitted)
    if new_detail:
        # Last, because the regressions are fitted to forecasts from an analysis of the fine part.
        if args.fine is None:
            raise ValueError('core_detail is fitted to analyses on finer cells: give their archive with --fine')
        reports['detail'] = detail.fit(net, data, Archive(args.fine), train_ids, t['detail_updates'], t['seed'])
    if new_flow:
        if args.fine is None:
            raise ValueError('core_flow is fitted to analyses on finer cells: give their archive with --fine')
        reports['flow'] = flow.fit(net, data, Archive(args.fine), train_ids, t['flow_updates'], t['seed'])
    if arch['concepts'] and not fitted_already:
        # A base model brings the spread of its concepts. Here the first guess is new.
        net.concept_scale.copy_(concepts.fit_scale(net, data, train_ids, t['normalization_frames']))
    for key in ('validation','stop'):
        if parent and np.datetime64(parent[key]) > np.datetime64(cfg['period'][key]):
            raise ValueError('Base used data beyond the new training or selection cutoff')
    return net, reports, learned


def load_focus(path, net):
    """Weights [H,W] of the cells in the scores, scaled to a mean of one over the globe."""
    focus = torch.from_numpy(np.load(path, allow_pickle=False)).float()
    if focus.shape != net.shape or not focus.isfinite().all() or (focus <= 0).any():
        raise ValueError('Expected one positive weight per cell')
    area = net.area[0, 0].cpu()
    return focus / ((focus * area).sum() / area.sum())


def prepare(device, tf32=False):
    """Settings of the accelerator. Returns the device.

    tf32 lets an Ampere or newer NVIDIA GPU round float32 products to 10
    mantissa bits, which is faster. The float64 linear algebra of the noise
    memory is not affected.
    """
    device = torch.device(device)
    if device.type == 'mps':
        raise RuntimeError('MPS has no float64, which the coordinates and the noise memory use. Use cpu or cuda')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but this PyTorch build or machine has none')
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
    return device


def run(args):
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if args.fit_only and not args.base:
        raise ValueError('--fit-only gives the network of a --base model another first guess')
    device = prepare(args.device, args.tf32)
    began = time.monotonic()
    t, p = cfg['training'], cfg['period']
    torch.manual_seed(t['seed'])
    rng = np.random.default_rng(t['seed'])
    data = Archive(args.data)
    horizon, final = cfg['forecast']['steps'], t['curriculum'][-1]['steps']
    windows = {s['steps']: data.starts(p['start'], p['validation'], s['steps'])
               for s in t['curriculum']}
    initial = data.starts(p['start'], p['validation'], 1)
    heldout = data.starts(p['validation'], p['stop'], horizon)
    if any(not len(ids) for ids in windows.values()) or not len(heldout):
        raise ValueError('Each split needs both history frames and the full forecast horizon')
    cases = heldout[np.linspace(0, len(heldout)-1, min(len(heldout), t['validation_cases']), dtype=int)]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    net, fits, learned = _initialize(args, cfg, data, initial)
    net = net.to(device)
    finer = told_analyses(net, data, args.fine)
    physics = Physics(LEVELS).to(device)
    focus = load_focus(args.focus, net).to(device) if args.focus else None
    params = configure(net, args.mode)
    opt = optim.build(net, params, t)
    decay = torch.optim.lr_scheduler.LambdaLR(opt, schedule(cfg))
    source = args.base or (args.atlas / 'weights.pt' if args.atlas else args.grid)
    meta = dict(config=cfg, mode=args.mode, source=str(source), sha256=checkpoint.digest(source),
                shape=list(net.shape), trainable=sum(v.numel() for v in params),
                total=sum(v.numel() for v in net.parameters()), surface_mask=data.surface is not None,
                focus=str(args.focus) if args.focus else None,
                propagator=fits.get('propagator'), local=fits.get('local'), cells=fits.get('cells'),
                detail=fits.get('detail'), flow=fits.get('flow'), device=str(device),
                accelerator=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                validation_inits=[str(data.time[i]) for i in cases])
    (out / 'run.json').write_text(json.dumps(meta, indent=2))
    if args.fit_only:
        # The weights have had no other training than that of the base, and the stored settings say so.
        trained = checkpoint.load(args.base)[1]
        checkpoint.save(out / 'model.pt', net, dict(trained, architecture=cfg['architecture'], period=p), fits)
        return
    best = math.inf
    selected = None
    global_step = 0
    for stage in t['curriculum']:
        n = stage['steps']
        order = reshuffled(windows[n], rng)
        for step in range(1, stage['updates']+1):
            net.train()
            ids = np.fromiter(order, np.int64, t['batch'])
            terms = update(net, data, ids, n, cfg, physics, params, opt, t['seed'] + global_step,
                           stage.get('members'), focus, finer)
            decay.step()
            global_step += 1
            if step == stage['updates'] and t['extend_knots'] and n >= learned:
                # The later knots of a base that has seen longer rollouts are trained already.
                extend(net, n)
            if step % t['check_every'] and step != stage['updates']:
                continue
            record = dict(update=global_step, horizon_steps=n, seconds=round(time.monotonic() - began, 1),
                          batch={k: float(v) for k, v in terms.items()})
            if device.type == 'cuda':
                record['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
            # Select on the full forecast horizon, once training has reached its longest rollout.
            if n == final:
                score, curve = validate(net, data, cases, horizon, cfg, finer)
                record.update(validation_crps=score, crps_per_step=curve)
                if score < best:
                    best, selected = score, record
                    checkpoint.save(out / 'selected.pt', net, cfg, record)
            if step == stage['updates']:
                checkpoint.save(out / 'latest.pt', net, cfg, record)
            with (out / 'history.jsonl').open('a') as log:
                log.write(json.dumps(record, allow_nan=False) + '\n')
            print(record, flush=True)

    if selected is None:
        raise RuntimeError('No finite full-horizon checkpoint')
    # The ensemble is produced by the network itself, so the selected weights are final.
    state = torch.load(out / 'selected.pt', map_location='cpu', weights_only=True)['state']
    net.load_state_dict(state, strict=True)
    checkpoint.save(out / 'model.pt', net, cfg, selected)
    if args.mode == 'lora':
        checkpoint.save(out / 'lora.pt', net, cfg, selected, base_hash=meta['sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/v34.json'))
    parser.add_argument('--out', type=Path, required=True, help='New directory')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--grid', type=Path, help='Start with new weights and this grid.npz')
    source.add_argument('--atlas', type=Path, help='Directory with original Atlas weights.pt and lock.json')
    source.add_argument('--base', type=Path, help='Full V3 model.pt')
    parser.add_argument('--relief', type=Path, help='grid.npz with the finer relief, to give a --base model a finer core')
    parser.add_argument('--fine', type=Path, help='ERA5 archive on cells of half the size, to fit core_detail and core_flow '
                                                  'and to tell a Generator with fine the inside of the cells')
    parser.add_argument('--focus', type=Path, help='focus.npy with a weight per cell, as aerofno.v3.controller writes it')
    parser.add_argument('--fit-only', action='store_true',
                        help='Fit the first guess of the configuration to a --base model and stop before the training')
    parser.add_argument('--mode', choices=['joint','backbone','transfer','lora'], default='joint')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--tf32', action='store_true', help='Faster float32 products on recent NVIDIA GPUs')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
