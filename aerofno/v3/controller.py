"""A controller that shares the globe between several networks around one first guess.

It looks at how the errors of the networks are distributed over the globe and
the variables, in a year that trained none of them, and changes the set of
networks in the order of an adaptive finite element method (estimate, mark,
refine, coarsen):

* redistribute: around every cell and for every variable each network gets the
  part of the forecast that makes the blend most accurate there,
* prune: a network without which the blend is hardly worse is dropped,
* clone: the network that carries the largest load is copied twice. The first
  copy goes on training with its weight on the marked cells, which are the
  smallest area that holds half of that load. The second one does so on the
  rest of the globe. Copying trained weights is far cheaper than training new
  ones (Dwivedi et al., 2026),
* create: where two networks err alike, more copies would do the same. The
  controller then trains one with new weights.

With --divide the networks also grow from below: the hidden units of a clone
divide where the loss of its own part of the globe asks for it, before the
clone is trained (aerofno.v3.growth).

The networks differ only in their trained layers. The dynamical core and the
regressions of the first guess run once for all of them, so a further network
adds little to the cost of a forecast.

    python -m aerofno.v3.controller --data data/atlas --base runs/v34/model.pt \\
        --config configs/v34.json --out runs/shared --rounds 1

Networks that were trained by hand around the same first guess can be blended
with --join instead.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import checkpoint, growth
from .data import Archive
from .dynamics import RADIUS
from .objective import channel_weights

SHARED = ('share', 'memory.', 'twins.')  # entries of the state that do not belong to the first guess


def sets(net):
    """The trained layers of every network of a model, as state dictionaries."""
    names, state = net.trained(), net.state_dict()
    own = {k: v for k, v in state.items() if k.split('.')[0] in names}
    twins = [{k: state[f'twins.{i}.{k}'] for k in own} for i in range(len(net.twins))]
    return [own, *twins]


def build(net, chosen, share=None):
    """A model with the first guess of `net` and the given sets of trained layers."""
    made = checkpoint.like(net, dict(net.arch, networks=len(chosen)))
    state = made.state_dict()
    names = net.trained()
    state.update({k: v for k, v in net.state_dict().items()
                  if k in state and k.split('.')[0] not in (*names, 'share', 'twins')})
    for i, layers in enumerate(chosen):
        state.update({(f'twins.{i - 1}.' if i else '') + k: v for k, v in layers.items()})
    if share is not None:
        state['share'] = share
    made.load_state_dict(state, strict=True)
    return made.to(net.area.device).eval()


def matched(nets):
    """All networks of several models one by one, in one shape.

    Idle units make every one as wide as the widest. Those without a
    Generator, its signs, the eddies, the grain, the rest network, the extra
    term or the Generator's knowledge of the fine part of the others get
    such parts, which have no effect yet.
    """
    single = [build(net, [layers]) for net in nets for layers in sets(net)]
    parts = {}
    for name in ('signals', 'signs', 'eddies', 'grain', 'rest', 'extra', 'fine'):
        having = next((net.arch for net in single if net.arch[name]), None)
        if having is not None:
            keys = [k for k in having if k == name or name == 'eddies' and k.startswith('eddy_')]
            parts[name] = {k: having[k] for k in keys}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for i, net in enumerate(single):
            lacking = [v for name, v in parts.items() if not net.arch[name]]
            if lacking:
                single[i] = growth.equip(net, **{k: v for some in lacking for k, v in some.items()})
    sizes = [max(v) for v in zip(*(growth.widths(net) for net in single))]
    return [growth.pad(net, sizes) for net in single]


def join(nets):
    """One model with all networks of several models, in equal parts. They must share the first guess."""
    first = nets[0]
    if any(net.arch[k] != first.arch[k] for net in nets for k in growth.LATER):
        nets = matched(nets)
        first = nets[0]
    names = first.trained()
    guess = {k: v for k, v in first.state_dict().items() if k.split('.')[0] not in names and not k.startswith(SHARED)}
    for other in nets[1:]:
        state = other.state_dict()
        if ({**other.arch, 'networks': 1} != {**first.arch, 'networks': 1}
                or any(not torch.equal(v, state[k]) for k, v in guess.items())):
            raise ValueError('Only networks with the same architecture and the same first guess can be joined')
    return build(first, [layers for net in nets for layers in sets(net)])


def fresh(net, seed):
    """New trained layers around the first guess of `net`."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        made = checkpoint.like(net, dict(net.arch, networks=1))
    return build(net, sets(made))


@torch.no_grad()
def estimate(net, archive, ids, batch=8):
    """Mean products [83,H,W,K,K] of the 12 h errors of the K networks, in units of the spread of persistence."""
    count = net.arch['networks']
    total = torch.zeros(*net.innovation.shape[:1], *net.shape, count, count)
    for i in range(0, len(ids), batch):
        frames, phases, _ = archive.batch(ids[i:i + batch], 1)
        old, now, after = frames.to(net.area.device).unbind(1)
        phases = phases.to(net.area.device)
        made = net.separate(old, now, phases, 1, None, net.stored_outlook(archive, ids[i:i + batch]))
        miss = (made - net.encode(after, phases[:, 2])) / net.innovation
        total += torch.einsum('kbchw,lbchw->chwkl', miss, miss).cpu()
    return total / len(ids)


def smooth(field, lat, km):
    """Mean of [...,H,W] over a neighbourhood of the given width, a Gaussian in both directions."""
    phi = np.deg2rad(np.asarray(lat, dtype=np.float64))
    width = field.shape[-1]
    reach = km * 1e3 / RADIUS
    m = np.arange(width // 2 + 1)
    zonal = np.exp(-.5 * (m * reach / np.cos(phi).clip(.02)[:, None])**2)
    waves = torch.fft.rfft(field.double(), dim=-1) * torch.from_numpy(zonal)
    across = np.exp(-.5 * ((phi[:, None] - phi) / reach)**2) * np.cos(phi).clip(1e-3)
    across = torch.from_numpy(across / across.sum(1, keepdims=True))
    return (across @ torch.fft.irfft(waves, n=width, dim=-1)).to(field)


def shares(products, lat, km, pull):
    """Nonnegative parts [K,83,H,W] of the networks, with sum one, that minimize the square error around every cell.

    `pull` draws them towards equal parts. It is a share of the mean square
    error of the networks.
    """
    count = products.shape[-1]
    near = smooth(products.permute(0, 3, 4, 1, 2), lat, km).permute(0, 3, 4, 1, 2).double()
    size = near.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    eye = torch.eye(count, dtype=torch.float64)
    near = near / size + pull * eye
    active = torch.ones(near.shape[:-1], dtype=torch.bool)
    for _ in range(count):
        both = active[..., None] & active[..., None, :]
        part = torch.linalg.solve(torch.where(both, near, eye), active.double()[..., None])[..., 0]
        part = part / part.sum(-1, keepdim=True)
        worst = part.amin(-1, keepdim=True)
        if (worst >= 0).all():
            break
        # Without the most negative one the others are solved again.
        active &= ~((part == worst) & (worst < 0))
    return part.permute(3, 0, 1, 2).float()


def blended(products, share):
    """Mean square error [83,H,W] of the blend."""
    part = share.permute(1, 2, 3, 0)[..., None]
    return (part.mT @ products @ part)[..., 0, 0]


def total(error, area, channel):
    """One number for a field of square errors [83,H,W]."""
    return float(((error * area).sum((-2, -1)) * channel).sum())


def rebalance(net, products, cfg, settings):
    """Prune and redistribute: the smaller model and what the controller saw and did."""
    lat, area = net.latitude.cpu().numpy(), net.area[0, 0].cpu()
    layers, kept = sets(net), list(range(net.arch['networks']))
    channel = channel_weights(cfg)
    # Every variable counts by its loss weight, whatever its present error.
    alone = products.diagonal(dim1=-2, dim2=-1)
    channel = channel / (alone.mean(-1) * area).sum((-2, -1))

    def solve(rows):
        """The parts of a subset of the networks, and the error of their blend."""
        some = products[..., rows, :][..., rows]
        part = shares(some, lat, settings['km'], settings['pull'])
        return part, total(blended(some, part), area, channel)

    size = [total(alone[..., k], area, channel) for k in kept]
    cross = [[total(products[..., k, l], area, channel) / (size[k] * size[l])**.5 for l in kept] for k in kept]
    part, error = solve(kept)
    report = dict(error_alone=[round(v**.5, 5) for v in size], correlation=np.round(cross, 4).tolist(),
                  blend=round(error**.5, 5), dropped=[])
    while len(kept) > 1:
        without = {k: solve([j for j in kept if j != k]) for k in kept}
        least = min(without, key=lambda k: without[k][1])
        if without[least][1] > error * (1 + settings['tolerance']) and len(kept) <= settings['networks']:
            break
        kept.remove(least)
        report['dropped'].append(least)
        part, error = without[least]
    some = products[..., kept, :][..., kept]
    error = blended(some, part)
    density = (part * error * channel[:, None, None]).sum(1)
    report.update(kept=kept, after=round(total(error, area, channel)**.5, 5),
                  load=[round(float(v), 4) for v in (density * area).sum((-2, -1)) / (density * area).sum()],
                  part=[round(float(v), 4) for v in (part * area).sum((-2, -1)).mean(1)])
    made = build(net, [layers[k] for k in kept], part if len(kept) > 1 else None)
    return made, density, report


def mark(density, area, share=.5):
    """The smallest set of cells [H,W] that holds the given share of a load (Doerfler, 1996)."""
    order = density.flatten().argsort(descending=True)
    held = (density * area).flatten()[order].cumsum(0)
    inside = torch.zeros(density.numel(), dtype=torch.bool)
    inside[order[:int((held < share * held[-1]).sum()) + 1]] = True
    return inside.view_as(density)


def alike(report):
    """The largest error correlation between two of the networks that were kept."""
    kept = report['kept']
    return max((report['correlation'][a][b] for a in kept for b in kept if a < b), default=0.)


def plan(net, density, report, settings, seed):
    """What to train next: [(network to start from, weights of the cells or None)]."""
    if alike(report) >= settings['alike']:
        report['action'] = 'create'
        return [(fresh(net, seed), None)]
    busiest = int(np.argmax(report['load']))
    area = net.area[0, 0].cpu()
    inside = mark(smooth(density[busiest], net.latitude.cpu().numpy(), settings['km']), area)
    report.update(action='clone', parent=busiest, marked_area=round(float((inside * area).sum() / area.sum()), 4))
    parent = build(net, [sets(net)[busiest]])
    if isinstance(net.arch['hidden'], list):
        parent = growth.strip(parent)
    rest = settings['outside']
    return [(parent, torch.where(cells, 1., rest)) for cells in (inside, ~inside)]


def train(jobs, args, cfg, folder):
    """Train the planned networks with aerofno.v3.train, args.jobs of them at a time. Returns their models."""
    files, waiting, running = [], [], []
    for i, (net, focus) in enumerate(jobs):
        start, config = folder / f'start{i}.pt', folder / f'config{i}.json'
        checkpoint.save(start, net, dict(cfg, architecture=net.arch), {})
        # Every network sees the cases in an order of its own.
        seeded = dict(cfg, architecture=net.arch, training=dict(cfg['training'], seed=cfg['training']['seed'] + i))
        config.write_text(json.dumps(seeded, indent=2))
        command = [sys.executable, '-m', 'aerofno.v3.train', '--data', str(args.data), '--base', str(start),
                   '--config', str(config), '--device', args.device, '--out', str(folder / f'network{i}')]
        if focus is not None:
            np.save(folder / f'focus{i}.npy', focus.numpy())
            command += ['--focus', str(folder / f'focus{i}.npy')]
        waiting.append((i, command))
        files.append(folder / f'network{i}' / 'model.pt')
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).parents[2]), *filter(None, [os.environ.get('PYTHONPATH')])]))
    try:
        while waiting or running:
            while waiting and len(running) < args.jobs:
                i, command = waiting.pop(0)
                with (folder / f'network{i}.log').open('w') as log:
                    running.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment))
            if running.pop(0).wait():
                raise RuntimeError(f'A training run failed. See the logs in {folder}')
    finally:
        for process in running:
            process.kill()
    return [checkpoint.load(file)[0] for file in files]


def run(args):
    settings = dict(networks=args.networks, km=args.km, pull=args.pull, tolerance=args.tolerance, alike=args.alike,
                    outside=args.outside)
    if (min(args.networks, args.cases, args.jobs) < 1 or min(args.rounds, args.divide) < 0
            or not 0 < args.outside <= 1 or min(args.km, args.pull) <= 0 or args.tolerance < 0):
        raise ValueError('Expected positive counts, widths and weights')
    loaded = [checkpoint.load(path) for path in (args.base, *args.join)]
    nets, cfg = [net for net, _ in loaded], loaded[0][1]
    if any(net.fine for net in nets):
        raise ValueError('The controller does not read analyses on finer cells, which a Generator with fine is told '
                         'about: let the controller work first, then give the networks that part (aerofno.v3.growth)')
    recipe = json.loads(args.config.read_text()) if args.config else cfg
    free = dict(networks=1, hidden=0)
    if args.rounds and {**recipe['architecture'], **free} != {**cfg['architecture'], **free}:
        raise ValueError('The configuration must have the architecture of the base model')
    data = Archive(args.data)
    checkpoint.same_grid(nets[0], data.lat, data.lon)
    p = cfg['period']
    # Neither this year nor the shares have a part in the training of a network. Test data are never read.
    held = data.starts(p['validation'], p['stop'], 1)
    held = held[np.linspace(0, len(held) - 1, min(len(held), args.cases), dtype=int)]
    args.out.mkdir(parents=True, exist_ok=False)
    history = []

    def settle(net, name):
        """Estimate, prune and redistribute, and keep the result."""
        net = net.to(args.device)
        made, density, report = rebalance(net, estimate(net, data, held), cfg, settings)
        history.append(dict(step=name, networks_seen=net.arch['networks'], **report))
        (args.out / 'controller.json').write_text(json.dumps(dict(settings=settings, history=history), indent=2))
        checkpoint.save(args.out / 'model.pt', made, dict(cfg, architecture=made.arch), dict(controller=history))
        print(json.dumps(history[-1]), flush=True)
        return made, density, history[-1]

    net, density, report = settle(join(nets) if len(nets) > 1 else nets[0], 'start')
    for turn in range(1, args.rounds + 1):
        folder = args.out / f'round{turn}'
        folder.mkdir()
        jobs = plan(net, density, report, settings, recipe['training']['seed'] + 1000 * turn)
        if args.divide and report['action'] == 'clone':
            listened = growth.listeners(data, p, args.cases)
            grown = [growth.cycle(child.to(args.device), data, listened, recipe, args.divide, args.limit,
                                  focus.to(args.device)) for child, focus in jobs]
            report['growth'] = [seen for _, seen in grown]
            jobs = [(child, focus) for (child, _), (_, focus) in zip(grown, jobs)]
        print(json.dumps({k: report[k] for k in ('action', 'parent', 'marked_area', 'growth') if k in report}),
              flush=True)
        added = train(jobs, args, recipe, folder)
        net, density, report = settle(join([net.cpu(), *added]), f'round {turn}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='ERA5 archive')
    parser.add_argument('--base', type=Path, required=True, help='V3 model.pt to start from')
    parser.add_argument('--join', type=Path, nargs='*', default=[], help='Further models around the same first guess')
    parser.add_argument('--config', type=Path, help='How to train a new network. Default: as the base model was trained')
    parser.add_argument('--out', type=Path, required=True, help='New directory')
    parser.add_argument('--rounds', type=int, default=1, help='How often to clone or create. 0 only blends and prunes')
    parser.add_argument('--networks', type=int, default=4, help='The largest number of networks to keep')
    parser.add_argument('--jobs', type=int, default=1, help='Networks to train at the same time')
    parser.add_argument('--cases', type=int, default=120, help='Validation starts to measure the errors on')
    parser.add_argument('--km', type=float, default=1000., help='Width of the neighbourhood that shares its errors')
    parser.add_argument('--pull', type=float, default=.02, help='Pull of the parts towards equal ones')
    parser.add_argument('--tolerance', type=float, default=.002,
                        help='Drop a network if the square error of the blend rises by no more than this share')
    parser.add_argument('--alike', type=float, default=.98, help='Error correlation from which copies are not worth it')
    parser.add_argument('--outside', type=float, default=.25, help='Loss weight of the cells that a clone is not meant for')
    parser.add_argument('--divide', type=int, default=0, help='Hidden units of a clone that may divide before its training')
    parser.add_argument('--limit', type=int, help='Hidden units of a clone above which others die. Default: none dies')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
