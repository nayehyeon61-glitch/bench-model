"""Explicit training entry point. Importing this file never starts a run."""
import argparse
from contextlib import contextmanager
from functools import partial
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import cells, checkpoint, concepts, detail, dynamics, flow, local, optim, propagator
from .codec import fit_stats
from .data import Archive, LEVELS, READERS, Window, channels, load_grid, load_relief, read_ahead
from .mesh import settings as mesh_settings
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
    mesh_settings(a)
    if not 0 <= t.get('dropout', 0) < 1:
        raise ValueError('dropout must be a share of the hidden units in [0,1)')
    if not 0 <= t.get('average', 0) < 1:
        raise ValueError('average must be zero, or the share of the average weights that an update keeps')
    if type(t.get('monitor_cases', 0)) is not int or t.get('monitor_cases', 0) < 0:
        raise ValueError('monitor_cases must be a nonnegative integer')
    if any(type(v.get('checkpoint', True)) is not bool for v in t['curriculum']):
        raise ValueError('checkpoint of a curriculum stage must be true or false')
    counts = [t[k] for k in ('batch','validation_cases','normalization_frames','propagator_frames',
                             'local_frames','cell_frames','detail_updates','check_every',
                             'validation_members')]
    counts += [a['propagator_degree'], a['local_passes'], a['cell_around'], a['core_step'], a['eddy_steps']]
    counts += [f[k] for k in ('steps','members','member_batch')]
    counts += [v[k] for v in t['curriculum'] for k in ('steps','updates')]
    counts += [v[k] for v in t['curriculum'] for k in ('members', 'batch') if k in v]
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


def further(cfg, number):
    """The settings of the second, third, ... network of an ensemble: the stages with noise again, with other draws.

    The networks share the training without noise, which costs the most. They
    differ by the order of the data and by the noise of the rest, and make
    equal parts of the members (Ruehling Cachay et al., 2026, arXiv 2604.09041).
    """
    t = cfg['training']
    noisy = [s for s in t['curriculum'] if s.get('members', t['members']) > 1]
    if number < 2 or len(noisy) in (0, len(t['curriculum'])):
        raise ValueError('A further network needs a number from 2 and a curriculum that starts without noise')
    return dict(cfg, training=dict(t, curriculum=noisy, seed=t['seed'] + 10**6 * (number - 1)))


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


class Average:
    """The moving average of the trained weights, which the scores and the checkpoints then use.

    An update keeps the share `decay` of it. Young averages keep less, or
    they would remember the random start.
    """

    def __init__(self, params, decay):
        self.params, self.decay, self.count = params, decay, 0
        self.mean = [p.detach().clone() for p in params] if decay else []

    @torch.no_grad()
    def update(self):
        self.count += 1
        keep = min(self.decay, (1 + self.count) / (10 + self.count))
        for mean, p in zip(self.mean, self.params):
            mean.lerp_(p, 1 - keep)

    @torch.no_grad()
    def _swap(self):
        for mean, p in zip(self.mean, self.params):
            trained = p.detach().clone()
            p.copy_(mean)
            mean.copy_(trained)

    @contextmanager
    def used(self):
        """Inside this context the network has the averaged weights."""
        self._swap()
        try:
            yield
        finally:
            self._swap()


def update(net, data, ids, steps, cfg, physics, params, opt, seed, members=None, focus=None, finer=None, window=None):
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
        # The noise has a generator of its own. The other one is that of dropout.
        torch.manual_seed(seed)
        rng = torch.Generator(device=device).manual_seed(seed)
        return rollout(net, data, ids, steps, cfg, physics, members, rng, focus, finer, window)[0]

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
    if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, t['grad_clip'])):
        raise FloatingPointError('Nonfinite gradient')
    opt.step()
    return terms


@dynamics.full_products()
def _initialize(args, cfg, data, train_ids, device='cpu', unfitted=False):
    """The network, the reports of the parts of its first guess that were fitted here, and its longest rollout so far.

    unfitted=True leaves the first guess of a new network at the damped
    persistence, for a rehearsal that measures time and memory only.
    """
    arch, t = cfg['architecture'], cfg['training']
    if args.mode == 'lora' and not args.base:
        raise ValueError('LoRA-only training requires a V3 --base model')
    if args.grid and args.mode == 'transfer':
        raise ValueError('Transfer requires --atlas or --base')

    def first_guess(stats):
        return propagator.fit(data, train_ids, stats, arch['propagator_degree'],
                              arch['propagator_modes'], t['propagator_frames'], device)

    reports = {}
    parent, learned, fitted_already = None, 0, bool(args.base) or unfitted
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
        frames = min(t['normalization_frames'], 64) if unfitted else t['normalization_frames']
        stats = fit_stats(data, train_ids, frames, t['climatology'] == 'harmonic', device)
        if arch['propagator_modes'] and not unfitted:
            fitted, reports['propagator'] = first_guess(stats)
            stats.update(fitted)
        net = SphereForecast(arch, data.lat, data.lon, static, regions, stats, load_relief(args.grid))
        if unfitted:
            new_detail = new_flow = False
    net = net.to(device)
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

    tf32 lets an Ampere or newer NVIDIA GPU round the factors of float32
    products to 10 mantissa bits, which is faster. The first guess, its fits
    and the dynamical core keep all bits (dynamics.full_products), and a trunk
    with bf16 precision has hardly any such products. The float64 linear
    algebra of the noise memory is not affected.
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


def _keep_state(path, net, params, opt, decay, average, **counters):
    """Store what a run needs to go on from here, apart from the first guess, which start.pt holds."""
    trained = {id(p) for p in params}
    state = dict(counters, weights={k: p.detach() for k, p in net.named_parameters() if id(p) in trained},
                 optimizer=opt.state_dict(), schedule=decay.state_dict(), mean=average.mean, count=average.count)
    temp = path.with_suffix('.pt.tmp')
    torch.save(state, temp)
    temp.replace(path)


def _return_to(path, net, opt, decay, average):
    """Put the parts of a run back to where `_keep_state` stored them. Returns the counters."""
    state = torch.load(path, weights_only=True, map_location='cpu')
    named = dict(net.named_parameters())
    with torch.no_grad():
        for name, value in state['weights'].items():
            named[name].copy_(value)
        for mean, value in zip(average.mean, state['mean'], strict=True):
            mean.copy_(value)
    average.count = state['count']
    opt.load_state_dict(state['optimizer'])
    decay.load_state_dict(state['schedule'])
    return state


def _batches(data, windows, stage, cfg, rng, readers, done=0):
    """The windows of the updates of one stage after the first `done`, read in the background.

    Every start that the stage uses is drawn, also for the updates that are
    done, so that the later stages find the generator where they always do.
    """
    n, size = stage['steps'], stage.get('batch', cfg['training']['batch'])
    order = reshuffled(windows[n], rng)
    np.fromiter(order, np.int64, done * size)
    pin = torch.cuda.is_available()
    return read_ahead((partial(Window, data, np.fromiter(order, np.int64, size), n, pin)
                       for _ in range(stage['updates'] - done)), readers)


def rehearse(net, data, windows, cfg, physics, params, opt, readers, focus=None, finer=None, count=5):
    """Time `count` updates of every curriculum stage and print what the whole training would take.

    The first update of a stage is not timed: it also waits for the first
    data, and a GPU prepares its kernels and its memory then.
    """
    cuda = net.area.device.type == 'cuda'
    rng = np.random.default_rng(0)
    total, again, rows = 0., 0., []
    for stage in cfg['training']['curriculum']:
        net.train()
        net.use_checkpoint = stage.get('checkpoint', cfg['architecture']['checkpoint_stages'])
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ticks = []
        for k, window in enumerate(_batches(data, windows, dict(stage, updates=count + 1), cfg, rng, readers)):
            terms = update(net, data, window.ids, stage['steps'], cfg, physics, params, opt, k, stage.get('members'),
                           focus, finer, window)
            float(terms['crps'])  # Wait until the device has finished.
            ticks.append(time.monotonic())
        each = (ticks[-1] - ticks[0]) / count
        total += each * stage['updates'] / 3600
        again += each * stage['updates'] / 3600 * (stage.get('members', cfg['training']['members']) > 1)
        row = dict(steps=stage['steps'], batch=len(window.ids), members=stage.get('members', cfg['training']['members']),
                   seconds_per_update=round(each, 3), updates=stage['updates'],
                   hours=round(each * stage['updates'] / 3600, 2))
        if cuda:
            row['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            row['gpu_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 2**30, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    print(f'All updates: {total:.1f} hours, and {again:.1f} hours for every further network. '
          'The fits, the scores and the checkpoints are not counted', flush=True)
    return rows


def run(args):
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if args.network > 1:
        if not args.base:
            raise ValueError('A further network starts from the pretrained.pt of the first one, given as --base')
        cfg = further(cfg, args.network)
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

    def some(count):
        return heldout[np.linspace(0, len(heldout)-1, min(len(heldout), count), dtype=int)]
    cases, watched = some(t['validation_cases']), some(t.get('monitor_cases', 0))
    out = args.out
    start, kept = out / 'start.pt', out / 'state.pt'
    resumed = args.resume and start.exists()
    if resumed:
        net, stored = checkpoint.load(start)
        checkpoint.same_grid(net, data.lat, data.lon)
        meta = json.loads((out / 'run.json').read_text())
        if stored != cfg or meta['mode'] != args.mode:
            raise ValueError(f'The run in {out} has other settings. Continue it with those, or choose another --out')
        net, learned = net.to(device), longest_rollout(net)
    elif args.rehearse:
        net, fits, learned = _initialize(args, cfg, data, initial, device, unfitted=True)
    else:
        out.mkdir(parents=True, exist_ok=args.resume)
        net, fits, learned = _initialize(args, cfg, data, initial, device)
    finer = told_analyses(net, data, args.fine)
    physics = Physics(LEVELS).to(device)
    focus = load_focus(args.focus, net).to(device) if args.focus else None
    params = configure(net, args.mode)
    net.drop = t.get('dropout', 0.)
    opt = optim.build(net, params, t)
    if args.rehearse:
        return rehearse(net, data, windows, cfg, physics, params, opt, args.readers, focus, finer, args.rehearse)
    decay = torch.optim.lr_scheduler.LambdaLR(opt, schedule(cfg))
    average = Average(params, t.get('average', 0))
    source = args.base or (args.atlas / 'weights.pt' if args.atlas else args.grid)
    if not resumed:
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
    done = 0
    if args.resume and not resumed:
        checkpoint.save(start, net, cfg, fits)
    if resumed:
        if kept.exists():
            state = _return_to(kept, net, opt, decay, average)
            done, best, selected = state['update'], state['best'], state['selected']
            began -= state['seconds']
        # What the interrupted run did after it had stored its state is done again.
        log = out / 'history.jsonl'
        if log.exists():
            lines = [v for v in log.read_text().splitlines() if v.endswith('}') and json.loads(v)['update'] <= done]
            log.write_text(''.join(v + '\n' for v in lines))
        print(f'Continuing after update {done}', flush=True)
    global_step = 0
    for stage in t['curriculum']:
        n = stage['steps']
        before = min(max(done - global_step, 0), stage['updates'])
        batches = _batches(data, windows, stage, cfg, rng, args.readers, before)
        global_step += before
        net.use_checkpoint = stage.get('checkpoint', cfg['architecture']['checkpoint_stages'])
        for step, window in enumerate(batches, before + 1):
            net.train()
            terms = update(net, data, window.ids, n, cfg, physics, params, opt, t['seed'] + global_step,
                           stage.get('members'), focus, finer, window)
            decay.step()
            average.update()
            global_step += 1
            if step == stage['updates'] and t['extend_knots'] and n >= learned:
                # The later knots of a base that has seen longer rollouts are trained already.
                extend(net, n)
                with average.used():
                    extend(net, n)
            if step == stage['updates'] or not step % t['check_every']:
                record = dict(update=global_step, horizon_steps=n, seconds=round(time.monotonic() - began, 1),
                              batch={k: float(v) for k, v in terms.items()})
                if device.type == 'cuda':
                    record['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                with average.used():
                    if len(watched):
                        # As the updates of this stage are scored, so that the two can be compared.
                        silent = 1 if stage.get('members') == 1 else None
                        record['heldout_crps'] = validate(net, data, watched, n, cfg, finer, silent)[0]
                    # Select on the full forecast horizon, once training has reached its longest rollout.
                    if n == final:
                        score, curve = validate(net, data, cases, horizon, cfg, finer)
                        record.update(validation_crps=score, crps_per_step=curve)
                        if score < best:
                            best, selected = score, record
                            checkpoint.save(out / 'selected.pt', net, cfg, record)
                    if step == stage['updates']:
                        checkpoint.save(out / 'latest.pt', net, cfg, record)
                        if stage.get('members') == 1:
                            # Further networks of the same ensemble start here (--network).
                            checkpoint.save(out / 'pretrained.pt', net, cfg, record)
                with (out / 'history.jsonl').open('a') as log:
                    log.write(json.dumps(record, allow_nan=False) + '\n')
                print(record, flush=True)
            if args.resume and (step == stage['updates'] or not global_step % args.save_every):
                _keep_state(kept, net, params, opt, decay, average, update=global_step, best=best, selected=selected,
                            seconds=time.monotonic() - began)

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
    parser.add_argument('--readers', type=int, default=READERS, help='Threads that read the data of the next updates')
    parser.add_argument('--network', type=int, default=1, metavar='N',
                        help='Train the N-th network of an ensemble: from the pretrained.pt of the first one as --base '
                             'through the stages with noise, with another seed')
    parser.add_argument('--resume', action='store_true',
                        help='Store the state of the run in --out, and continue the run that is there already')
    parser.add_argument('--save-every', type=int, default=500, help='With --resume: updates between two stored states')
    parser.add_argument('--rehearse', type=int, metavar='N',
                        help='Only time N updates of every curriculum stage on this machine and measure the memory. '
                             'Fits nothing and writes nothing')
    args = parser.parse_args()
    if min(args.save_every, 1 if args.rehearse is None else args.rehearse) < 1 or args.readers < 0:
        raise ValueError('--save-every and --rehearse need positive numbers')
    run(args)


if __name__ == '__main__':
    main()
