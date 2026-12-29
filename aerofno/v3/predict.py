"""Stream ensemble trajectories and physical-unit ensemble summaries to disk."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from . import checkpoint, dynamics
from .data import Archive, C, DT, LEVELS, channels, clock, validate_coords
from .flow import NUMBERS
from .noise import Stream


def history(path, init=None):
    """The two analyses that start a forecast, the issue time, the grid, and the archive if there is one."""
    if path.is_dir():
        if init is None:
            raise ValueError('--init required with an archive directory')
        data = Archive(path)
        t = np.datetime64(init)
        i = int(data.time.searchsorted(t))
        if not 0 < i < len(data.time) or data.time[i] != t:
            raise ValueError('Missing issue time or previous analysis')
        pair = data.batch([i], 0)[0][0]
        return pair, data.time[i], data.lat, data.lon, data
    if init is not None:
        raise ValueError('A two-frame NPZ already sets the issue time')
    with np.load(path, allow_pickle=False) as z:
        times, lat, lon = validate_coords(z)
        x = z['state']
        if (len(times) != 2 or x.dtype != np.float32 or not np.isfinite(x).all()
                or x.shape != (2, C, len(lat), len(lon))):
            raise ValueError('Expected two consecutive float32 analyses')
        return torch.from_numpy(x), times[1], lat, lon, None


def groups(members, networks):
    """The members of an ensemble in consecutive groups of nearly equal size, one for every network."""
    if members < networks:
        raise ValueError(f'{networks} networks need at least as many members')
    return [range(i * members // networks, (i+1) * members // networks) for i in range(networks)]


@torch.no_grad()
def trajectories(net, pair, issue, settings, intervene=None, ahead=None, inside=None, analysis=None, chosen=None):
    """Yield (zero-based member offset, one-based step, CPU physical forecasts).

    Networks that were trained apart make one ensemble when every one of
    them gives the members of a group of its own: `chosen` is that range of
    member numbers (see `groups`). Without it the network makes all members.

    ahead [1,83,H,W] is the forecast of the dynamical core from the issue
    time, where an archive holds it. Only such a stored forecast can have
    started from analyses on finer cells. inside [1,H,W,N] is what that
    analysis holds inside the cells beyond the estimate, for a network whose
    Generator reads it (SphereForecast.stored_inside). Without `ahead` the
    core starts from the cell means: from the estimate of the fine part, and
    with a flow from a draw of every member.

    analysis [1,83,2H,2W] is the analysis of the issue time on cells of half
    the size. With it and a positive settings['start_draw'], the members of a
    network with a flow do not share the stored forecast at the first step.
    Every member starts the core from the analysis plus that many times a
    draw of its own, so that the flow spreads the members from the issue
    time on and not only from the second step.

    intervene(step, stated) may return (guide, known) for the concepts that
    the members of one batch state at that step. The step is then repeated
    with the same noise and those concepts replaced. See aerofno.v3.concepts.
    """
    if net.training:
        raise ValueError('Use a V3 model.pt in evaluation mode')
    if pair.shape != (2, C, *net.shape) or pair.dtype != torch.float32:
        raise ValueError('Expected float32 [2,83,H,W] history')
    device = net.area.device
    steps = settings['steps']
    members, batch = settings['members'], settings['member_batch']
    if not 1 <= steps <= 30 or min(members, batch) < 1:
        raise ValueError('Expected 1..30 leads and positive member counts')
    issue = np.datetime64(issue)
    phase = clock(issue + np.arange(-1, steps+1)*DT).to(device)
    hour = int(issue.astype('datetime64[h]').astype(np.int64)) % (1 << 64)

    def generator(member):
        seq = np.random.SeedSequence([settings['seed'], hour, member])
        seed = int(seq.generate_state(1, dtype=np.uint64)[0])
        return torch.Generator(device=device).manual_seed(seed)

    first, second = pair.to(device).unbind(0)
    amount = float(settings.get('start_draw') or 0.)
    if amount < 0 or amount and (analysis is None or net.flow is None):
        raise ValueError('start_draw is a positive share of the draw, for a network with a flow and the analysis of the '
                         'issue time on finer cells')
    if amount:
        analysis = analysis.to(device)
        if analysis.shape != (1, C, 2*net.shape[0], 2*net.shape[1]):
            raise ValueError('Expected the analysis [1,83,2H,2W] on cells of half the size')
    elif ahead is not None:
        ahead = ahead.to(device)
    elif net.core is not None and net.flow is None:
        # All members start alike, so the core runs once for the first step. With a flow every member
        # draws a fine part of its own instead, as nothing else is known of the inside of the cells.
        ahead = net.run_core(second[None], phase[1:2])
        if net.fine:
            # The core started from the estimate of the fine part alone.
            inside = second.new_zeros(1, *net.shape, NUMBERS)
    chosen = range(members) if chosen is None else chosen
    for offset in range(chosen.start, chosen.stop, batch):
        n = min(batch, chosen.stop-offset)
        # One generator per member, so a member does not depend on the batch size.
        stream = Stream(net, [generator(i) for i in range(offset, offset+n)], steps)
        old = first.expand(n, -1, -1, -1)
        now = second.expand(n, -1, -1, -1)
        for k in range(1, steps+1):
            calendar = phase[k-1:k+2].expand(n, -1, -1)
            noise = stream.next()
            if k == 1 and amount:
                chance = noise[:, -net.chance:].permute(0, 2, 3, 1)
                core, known = net.started(now, calendar[:, 1], chance, analysis.expand(n, -1, -1, -1), amount)
                if not net.fine:
                    known = None
            else:
                stored = k == 1 and ahead is not None
                core = ahead.expand(n, -1, -1, -1) if stored else None
                known = inside.to(device).expand(n, -1, -1, -1) if stored and inside is not None else None
            sample, _, stated = net(old, now, calendar, k, noise, ahead=core, inside=known)
            if intervene is not None:
                sample = net(old, now, calendar, k, noise, *intervene(k, stated), ahead=core, inside=known)[0]
            pred = net.decode(sample, calendar[:, 2])
            if not torch.isfinite(pred).all():
                raise FloatingPointError(f'Nonfinite ensemble state at {12*k} h')
            old, now = now, pred
            del sample
            yield offset, k, now.cpu().clone() if device.type == 'cpu' else now.cpu()


def _update(folder, offset, x, total, keep):
    """On-disk Welford accumulation. Final spread is population standard deviation."""
    folder.mkdir(exist_ok=True)
    mean, m2 = (np.lib.format.open_memmap(folder / name, dtype=np.float32,
                                          mode='r+' if offset else 'w+', shape=x.shape[1:])
                for name in ('mean.npy', 'spread.npy'))
    for i, value in enumerate(x, offset):
        if keep:
            np.save(folder / f'member_{i:03d}.npy', value, allow_pickle=False)
        if i == 0:
            mean[:] = value
            m2.fill(0)
            continue
        for r in range(0, value.shape[1], 16):
            sl = (slice(None), slice(r, r+16))
            delta = value[sl]-mean[sl]
            mean[sl] += delta/(i+1)
            m2[sl] += delta*(value[sl]-mean[sl])
    if offset+len(x) == total:
        np.maximum(m2, 0, out=m2)
        m2 /= total
        np.sqrt(m2, out=m2)
    mean.flush()
    m2.flush()


def run(args):
    nets, cfg = checkpoint.load_all(args.model, args.adapter)
    pair, issue, lat, lon, data = history(args.input, args.init)
    for net in nets:
        checkpoint.same_grid(net, lat, lon)
    f = dict(cfg['forecast'])
    for key in ('steps', 'members', 'member_batch', 'seed', 'start_draw'):
        value = getattr(args, key)
        if value is not None:
            f[key] = value
    if not 1 <= f['steps'] <= cfg['forecast']['steps'] or min(f['member_batch'], f['members']) < 1:
        raise ValueError('Invalid member count or horizon beyond training configuration')
    shared = groups(f['members'], len(nets))
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    size = C * len(lat) * len(lon) * 4 * f['steps'] * (2 + f['members']*int(args.keep_members))
    if shutil.disk_usage(root).free < size + (1 << 20):
        raise OSError(f'Need at least {size:,} bytes for the requested fields')
    names, units = channels()
    times = issue + np.arange(1, f['steps']+1)*DT
    np.savez(root / 'coords.npz', init=issue, time=times, lat=lat, lon=lon,
             names=names, units=units, levels=LEVELS)
    analysis = None
    finer = Archive(args.fine) if args.fine else None
    if f.get('start_draw'):
        if finer is None:
            raise ValueError('--start-draw needs the analysis of the issue time on finer cells (--fine)')
        analysis = torch.from_numpy(np.array(finer.state[finer.index([issue])]))
    for net, chosen in zip(nets, shared):
        net.to(args.device)
        ahead = inside = None
        if data is not None and net.core is not None:
            dynamics.check(net.core, data)
            ahead = net.stored_outlook(data, data.index([issue]))
            if ahead is not None:
                inside = net.stored_inside(data, finer, data.index([issue]))
        for offset, step, fields in trajectories(net, pair, issue, f, ahead=ahead, inside=inside, analysis=analysis,
                                                 chosen=chosen):
            _update(root / f'{12*step:03d}h', offset, fields.numpy(), f['members'], args.keep_members)
        net.cpu()
    digests = [checkpoint.digest(path) for path in args.model]
    meta = dict(issue=str(issue), forecast=f, model_sha256=digests[0] if len(digests) == 1 else digests,
                adapter_sha256=checkpoint.digest(args.adapter) if args.adapter else None,
                save_members=args.keep_members, spread_ddof=0)
    # Presence of this final file signals that all intermediate M2 files are now spreads.
    (root / 'complete.json').write_text(json.dumps(meta, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, nargs='+', required=True,
                        help='model.pt. Several networks that were trained apart share the members equally')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--input', type=Path, required=True, help='Archive directory or two-frame NPZ')
    parser.add_argument('--init', help='UTC issue time when reading an archive')
    parser.add_argument('--fine', type=Path, help='Archive of the same analyses on cells of half the size, for a model '
                                                  'whose Generator reads the fine part inside the cells, and for '
                                                  '--start-draw')
    parser.add_argument('--start-draw', type=float, help='Every member starts the core at the issue time from the analysis '
                                                         'on finer cells plus this many times a draw of the flow. '
                                                         'Without it all members share the stored forecast of the core')
    parser.add_argument('--out', type=Path, required=True, help='New directory')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    for name in ('steps','members','member-batch','seed'):
        parser.add_argument('--'+name, type=int)
    parser.add_argument('--keep-members', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
