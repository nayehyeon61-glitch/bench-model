"""Hidden units that divide and die like cells, so that a network grows where its loss asks for it.

The controller (aerofno.v3.controller) decides from above how many networks
there are and which part of the globe each of them learns. Here a network
grows from below. The hidden units of its four wide layers are the cells.
Each has a genome of its own, its incoming weights, its bias and, if there
is a Generator, its receptors. All follow the same rule, which reads nothing
but the signals that reach the unit itself. That is the principle of neural
developmental programs (Najarro, Sudhakaran and Risi, 2023), whose rule is
learned. The rule here follows from the loss instead:

* divide: a unit that should move two ways at once sits still under gradient
  descent, however long it is trained. Its splitting matrix shows it (Liu,
  Wu and Wang, 2019). Where the lowest eigenvalue is negative, two daughters
  whose genomes step apart along its eigenvector lower the loss.
* inherit: each daughter passes on half of what its mother did, so that a
  division without a step changes no forecast at any lead (Chen, Goodfellow
  and Shlens, 2016).
* share: daughters that part in their receptors are loud where the other one
  is silent. The Generator, a network that makes networks, is then the gate
  between two experts, as in a mixture of experts that grows by splitting
  the expert that gains most from it (Waterhouse and Robinson, 1995).
* die: once the network holds as many units as it may, every division needs
  the place of a unit whose output varies least.

One call is one cycle. Training between two cycles lets the daughters
differentiate:

    python -m aerofno.v3.growth --data data/atlas --base runs/v34/model.pt \\
        --config configs/v34.json --out runs/grown --divide 1024
    python -m aerofno.v3.train --data data/atlas --base runs/grown/model.pt \\
        --config runs/grown/config.json --out runs/grown/trained

The splitting matrices are measured on the forecast without noise, so what a
division gains at once is a gain of that forecast. In a network trained on an
ensemble score it need not reach the members: judge a grown network by its
ensemble, with a fair CRPS.

With --divide the controller lets the units of every clone divide before it
trains the clone, each by the signals from its own part of the globe.

A network can also get parts that it lacks. They stay silent until they are
trained: --signals 32 adds the Generator, --signs lets it read how active the
processes are that make turbulence, and --eddies 48 carries the scales that
live shorter than a day through short steps (aerofno.v3.turbulence). Which
scales these are and how short the steps must be is measured first.

For the ensemble, --grain 4 gives every member four random values per cell.
The Generator reads them, so the members become copies of the network with
weights that chance has transformed cell by cell. --rest 64 adds a small
network of 64 features for the spread that these copies leave unexplained.

--fine tells the Generator the fine part inside the cells of a network with
core_detail, beyond what the cell means let expect. At the issue time that is
what an analysis on finer cells holds, afterwards what the flow of core_flow
drew for the member (aerofno.v3.flow). The network that a member passes
through in a cell is then made for the fine part from which its core started.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint, turbulence
from .data import Archive, LEVELS
from .objective import channel_weights, ensemble_score, rollout
from .physics import Physics

# What may differ between networks around one first guess, and can be given to a trained one.
LATER = ('hidden', 'signals', 'signs', 'eddies', 'eddy_steps', 'eddy_degree', 'grain', 'rest', 'extra', 'fine')
STEPS = (.01, .02, .03, .04, .06, .08)  # of the daughters, in units of the root mean square length of the genomes


def wide(net):
    """The wide layers of the four stages, whose hidden units are the cells."""
    if net.arch['trunk'] != 'dense' or net.twins:
        raise ValueError("Only the units of a single network with the 'dense' trunk can divide")
    return [stage.wide for stage in net.stages]


def widths(net):
    """The number of hidden units in every stage."""
    hidden = net.arch['hidden']
    return list(hidden) if isinstance(hidden, list) else [hidden] * 4


def genome(layer):
    """Incoming weights, bias and receptors [m,g] of the m hidden units of a wide layer."""
    parts = [layer.up.weight, layer.up.bias[:, None]]
    if layer.receptors is not None:
        parts.append(layer.receptors.weight)
    return torch.cat(parts, 1).detach()


def descend(net, families):
    """The network whose units are the descendants of those of `net`.

    families has (parent, part, shift) for every stage: unit k has the genome
    of unit parent[k], moved by shift[k], and passes on the given part of
    what that one did. A unit without descendants dies. The low-rank updates
    for the leads follow the weights.
    """
    state, width = net.state_dict(), net.arch['width']
    for i, (parent, part, shift) in enumerate(families):
        up, down = f'stages.{i}.wide.up.', f'stages.{i}.wide.down.'
        state[up + 'weight'] = state[up + 'weight'][parent] + shift[:, :width]
        state[up + 'bias'] = state[up + 'bias'][parent] + shift[:, width]
        state[up + 'B'] = state[up + 'B'][:, parent]
        for name in ('weight', 'A'):
            state[down + name] = state[down + name][:, parent] * part
        told = f'stages.{i}.wide.receptors.weight'
        if told in state:
            state[told] = state[told][parent] + shift[:, width + 1:]
        if up + 'mask' in state:
            state[up + 'mask'] = state[up + 'mask'][parent]
            state[down + 'mask'] = state[down + 'mask'][:, parent]
    made = checkpoint.like(net, dict(net.arch, hidden=[len(parent) for parent, _, _ in families]))
    made.load_state_dict(state, strict=True)
    return made.to(net.area.device).train(net.training)


def unchanged(layer):
    """The family in which every unit of a wide layer stays as it is."""
    shift = torch.zeros_like(genome(layer))
    return torch.arange(len(shift), device=shift.device), shift.new_ones(len(shift)), shift


def pad(net, sizes):
    """The same network with idle units, which give nothing, up to the given number per stage."""
    if any(size < count for size, count in zip(sizes, widths(net), strict=True)):
        raise ValueError('Padding cannot remove units')
    families = []
    for layer, size in zip(wide(net), sizes):
        parent, part, shift = unchanged(layer)
        idle = size - len(parent)
        families.append((torch.cat((parent, parent.new_zeros(idle))), torch.cat((part, part.new_zeros(idle))),
                         torch.cat((shift, -genome(layer)[:1].expand(idle, -1)))))
    return descend(net, families)


def strip(net):
    """The network without its idle units."""
    used = [(layer.down.weight != 0).any(0) | (layer.down.A != 0).any(0) for layer in wide(net)]
    if all(bool(u.all()) for u in used):
        return net
    return descend(net, [tuple(v[u] for v in unchanged(layer)) for layer, u in zip(wide(net), used)])


def equip(net, **parts):
    """The same network with parts that it lacks. None of them changes its forecast before it is trained.

    signals=K gives it a Generator that sends K signals, signs=True lets the
    Generator read the signs of turbulence, and eddies=C carries the small
    scales in C channels through short steps, whose number and smallest
    scales are eddy_steps and eddy_degree. grain=G gives every member of an
    ensemble G random values per cell, which the Generator reads, and rest=F
    a network of F features for the spread that this leaves unexplained.
    extra=U is one more term of the forecast with U hidden units, whose
    weights aerofno.v3.meta generates. fine=True tells the Generator the
    fine part inside the cells, for a network with core_detail.
    """
    if any(net.arch[k] for k in ('signals', 'signs', 'eddies', 'grain', 'rest', 'extra', 'fine') if k in parts):
        raise ValueError('The network has such a part already')
    if 'signs' in parts and (net.arch['grain'] or net.arch['extra']):
        raise ValueError('The layers that read the grain and an added term are shaped by the signs: '
                         'give the signs before the grain and the extra term, or with them')
    if 'signals' in parts and net.arch['grain']:
        raise ValueError('The Generator reads the grain from its first day: give the signals before the grain, or with it')
    made = checkpoint.like(net, dict(net.arch, **parts))
    keys = made.load_state_dict(net.state_dict(), strict=False)
    # Every further network of the controller has these parts too, under its own name.
    new = [k for k in keys.missing_keys
           if not (re.sub(r'^twins\.\d+\.', '', k).startswith(('generator.', 'eddies.', 'rest.', 'extra.'))
                   or '.wide.receptors.' in k)]
    if new or keys.unexpected_keys:
        raise ValueError('Only a Generator, its signs, the eddies, the grain, the rest network and an extra term can be added')
    return made.to(net.area.device).train(net.training)


def curve(z):
    """The SiLU with its first and second derivative."""
    s = z.sigmoid()
    slope = s * (1 - s)
    return z * s, s + z * slope, slope * (2 + z * (1 - 2 * s))


def bends(z, heard, layer):
    """Second derivatives of the activation (1 + tanh(q)) silu(z) of all units by z, by z and q, and by q.

    q = R s is the answer of the receptors to the signals `heard`, None without a Generator.
    """
    value, slope, bend = curve(z)
    if heard is None:
        return bend, None, None
    gate = (heard @ layer.receptors.weight.T).tanh()
    rise = 1 - gate.square()
    return (1 + gate) * bend, rise * slope, -2 * gate * rise * value


def listen(net, archive, ids, cfg, focus=None, tokens=512, batch=4):
    """What reaches the hidden units while the network forecasts 12 hours from the analyses `ids`.

    Returns for every stage the splitting matrices [2,m,g,g] of its m units
    with genomes of length g, from two halves of the cases, and the mean and
    the variance [m] of their activations. The splitting matrix of a unit is
    the mean over cases of the sum over the globe of dL/dh times the second
    derivative of the activation h by the genome, with L the loss of
    deterministic one-step training. A random share of `tokens` cells per
    case stands for all, because neighbours tell much the same.
    """
    layers, device = wide(net), net.area.device
    size, cells = net.arch['width'] + 1 + net.arch['signals'], math.prod(net.shape)
    curvature = [torch.zeros(2, m, size, size, device=device) for m in widths(net)]
    moments = [torch.zeros(2, m, device=device) for m in widths(net)]
    physics, rng = Physics(LEVELS).to(device), torch.Generator(device=device).manual_seed(0)
    calls, counts, passes = [], [0, 0], [0] * len(layers)

    def enter(layer, given):
        calls.append([layers.index(layer), given[0], given[2]])

    def summed(_, given, out):
        calls[-1].append(out)

    def spoken(_, given):
        given[0].retain_grad()
        calls[-1].append(given[0])

    hooks = [hook for layer in layers for hook in
             (layer.register_forward_pre_hook(enter), layer.up.register_forward_hook(summed),
              layer.down.register_forward_pre_hook(spoken))]
    before = net.training, net.use_checkpoint, [p.requires_grad for p in net.parameters()]
    net.train()
    net.use_checkpoint = False  # it would run every stage, and so the hooks, twice
    net.requires_grad_(False)
    net.lift.weight.requires_grad_(True)  # one early parameter is enough for a gradient at every unit
    try:
        for k in range(0, len(ids), batch):
            some = ids[k:k + batch]
            half = k // batch % 2
            counts[half] += len(some)
            calls.clear()
            rollout(net, archive, some, 1, cfg, physics, 1, focus=focus)
            pick = torch.randperm(len(some) * cells, generator=rng, device=device)[:len(some) * min(tokens, cells)]
            for i, x, signals, z, h in calls:
                x, z, active, pull = (v.detach().flatten(0, -2)[pick].float() for v in (x, z, h, h.grad))
                x = torch.cat((x, x.new_ones(len(x), 1)), 1)
                if signals is not None:
                    signals = signals.detach().flatten(0, -2)[pick].float()
                # The loss is a mean over the batch, the matrices are sums over the cells of a case.
                scale = len(some) * len(some) * cells / len(pick)
                # Units far below their threshold have denormal second derivatives. They add nothing
                # and make a CPU ten times slower.
                by_x, by_both, by_signals = (None if v is None else F.hardshrink(scale * pull * v, 1e-25)
                                             for v in bends(z, signals, layers[i]))
                own = x.shape[1]
                for units in torch.arange(z.shape[1], device=device).split(128):
                    def products(left, weight, right):
                        return (left.T[None] * weight[:, units].T[:, None]) @ right
                    block = torch.zeros(len(units), size, size, device=device)
                    block[:, :own, :own] = products(x, by_x, x)
                    if signals is not None:
                        block[:, own:, :own] = products(signals, by_both, x)
                        block[:, :own, own:] = block[:, own:, :own].mT
                        block[:, own:, own:] = products(signals, by_signals, signals)
                    curvature[i][half, units] += block
                moments[i] += torch.stack((active.sum(0), active.square().sum(0)))
                passes[i] += len(pick)
    finally:
        for hook in hooks:
            hook.remove()
        net.train(before[0])
        net.use_checkpoint = before[1]
        for p, flag in zip(net.parameters(), before[2]):
            p.requires_grad_(flag)
        net.zero_grad(set_to_none=True)
    if not all(counts):
        raise ValueError('Two halves of the cases need at least two batches')
    signals = []
    for matrix, (first, second), seen in zip(curvature, moments, passes):
        mean = first / seen
        matrix /= matrix.new_tensor(counts)[:, None, None, None]
        signals.append((matrix, mean, second / seen - mean.square()))
    return signals


def splitting(curvature):
    """Splitting index of every unit and the direction in which its daughters part.

    The lowest eigenvalue of a matrix from few cases is negative for noise
    alone. So each half of the cases chooses a direction, and the other half
    says what it is worth. The index is the mean of the two.
    """
    index, direction = [], []
    for some in curvature.split(128, 1):  # few units at a time, because all eigenvectors come along
        chosen = torch.linalg.eigh(some)[1][..., 0]
        index.append(torch.einsum('kma,kmab,kmb->m', chosen, some.flip(0), chosen) / 2)
        direction.append(torch.linalg.eigh(some.mean(0))[1][..., 0])
    return torch.cat(index), torch.cat(direction)


def plan(net, signals, divide, limit=None):
    """Which units divide and which die: (index, direction, dividing, dying) for every stage.

    The units of all stages compete for the `divide` divisions, by their
    splitting index, and for their lives, by the variance that they pass on,
    if the network would otherwise exceed `limit` units.
    """
    layers, sizes = wide(net), widths(net)
    found = [splitting(curvature) for curvature, _, _ in signals]
    index = torch.cat([f[0] for f in found])
    order = index.argsort()[:divide]
    dividing = torch.zeros(len(index), dtype=torch.bool, device=index.device)
    dividing[order[index[order] < 0]] = True
    voice = torch.cat([spread * layer.down.weight_at(1).square().sum(0)
                       for layer, (_, _, spread) in zip(layers, signals)])
    stage = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes)).tolist()
    dying, left = torch.zeros_like(dividing), list(sizes)
    excess = 0 if limit is None else len(index) + int(dividing.sum()) - limit
    for unit in voice.argsort().tolist():
        if excess <= 0:
            break
        # A stage keeps as many units as its low-rank updates need.
        if not dividing[unit] and left[stage[unit]] > net.arch['rank']:
            dying[unit] = True
            left[stage[unit]] -= 1
            excess -= 1
    return [(i, d, a, b) for (i, d), a, b in zip(found, dividing.split(sizes), dying.split(sizes))]


@torch.no_grad()
def develop(net, signals, chosen, step):
    """The network after its units have divided and died. step is relative, as in STEPS. Also returns the
    change of the loss that the splitting matrices predict for the divisions."""
    families, predicted, folded = [], 0., []
    for layer, (_, mean, _), (index, direction, dividing, dying) in zip(wide(net), signals, chosen):
        length = step * genome(layer).square().sum(1).mean().sqrt()
        parent, part, shift = unchanged(layer)
        part = torch.where(dividing, .5, part)
        shift = torch.where(dividing[:, None], length * direction, shift)
        stay = ~dying
        families.append((torch.cat((parent[stay], parent[dividing])), torch.cat((part[stay], part[dividing])),
                         torch.cat((shift[stay], -shift[dividing]))))
        predicted += float(.5 * length.square() * index[dividing].sum())
        # What the dead passed on in the mean stays as a bias.
        folded.append(layer.down.weight_at(1)[:, dying] @ mean[dying])
    made = descend(net, families)
    for layer, offset in zip(wide(made), folded):
        layer.down.bias += offset
    return made, predicted


@torch.no_grad()
def loss(net, archive, ids, cfg, focus=None, batch=4):
    """Mean score of the noise-free 12 h forecasts from the analyses `ids`, with the pooled scores, as training counts it."""
    area = net.area if focus is None else net.area * focus
    channel = channel_weights(cfg).to(area.device) / net.innovation.flatten()
    factors, total = cfg['training']['pool_factors'], 0.
    for k in range(0, len(ids), batch):
        some = ids[k:k + batch]
        frames, phases, _ = archive.batch(some, 1)
        old, now, after = frames.to(area.device).unbind(1)
        phases = phases.to(area.device)
        made = net(old, now, phases, 1, ahead=net.stored_outlook(archive, some))[0][None]
        truth = net.encode(after, phases[:, 2])
        fine, *coarse = [float(ensemble_score(made, truth, area, channel, 0., f).sum()) for f in (1, *factors)]
        total += fine + cfg['loss']['pooled'] * sum(coarse) / max(1, len(coarse))
    return total / len(ids)


def listeners(archive, period, cases):
    """Issue times of the training period, evenly spread, whose forecasts the units listen to."""
    ids = archive.starts(period['start'], period['validation'], 1)
    return ids[np.linspace(0, len(ids) - 1, min(len(ids), cases), dtype=int)]


def cycle(net, archive, ids, cfg, divide, limit=None, focus=None, tokens=512):
    """One developmental cycle: listen, divide and die. Returns the grown network and a report.

    A quarter of the cases is not listened to. They choose how far the
    daughters part. If no step lowers the loss there, nothing divides.
    """
    check = np.arange(len(ids)) % 4 == 3
    signals = listen(net, archive, ids[~check], cfg, focus, tokens)
    chosen = plan(net, signals, divide, limit)
    start = loss(net, archive, ids[check], cfg, focus)
    best, made, chosen_step, tried = start, net, 0., []
    for step in STEPS:
        grown, predicted = develop(net, signals, chosen, step)
        value = loss(grown, archive, ids[check], cfg, focus)
        tried.append(dict(step=step, loss=round(value, 6), predicted=round(predicted, 6)))
        if value < best:
            best, made, chosen_step = value, grown, step
    return made, dict(units_before=widths(net), units_after=widths(made),
                      divided=[int(c[2].sum()) for c in chosen], died=[int(c[3].sum()) for c in chosen],
                      negative=[round(float((c[0] < 0).float().mean()), 3) for c in chosen],
                      loss=round(start, 6), step=chosen_step, tried=tried)


def run(args):
    if (min(args.cases, args.tokens) < 1 or min(args.divide, args.signals, args.eddies, args.grain, args.rest) < 0
            or not (args.divide or args.signals or args.signs or args.eddies or args.grain or args.rest or args.fine)
            or (args.limit is not None and args.limit < 1)):
        raise ValueError('Expected positive counts, and something to do')
    net, old = checkpoint.load(args.base)
    if args.divide and (args.fine or net.fine):
        raise ValueError('Units cannot divide here in a network whose Generator reads the fine part inside the '
                         'cells: the signals of division are measured without analyses on finer cells')
    recipe = json.loads(args.config.read_text()) if args.config else old
    free = dict.fromkeys(LATER)
    if {**recipe['architecture'], **free} != {**net.arch, **free}:
        raise ValueError('The configuration must have the architecture of the base model')
    data = Archive(args.data)
    checkpoint.same_grid(net, data.lat, data.lon)
    made, report = net.to(args.device), {}
    ids, parts = listeners(data, old['period'], args.cases), {}
    if args.signals:
        parts['signals'] = args.signals
    if args.signs:
        parts['signs'] = True
    if args.grain:
        parts['grain'] = args.grain
    if args.rest:
        parts['rest'] = args.rest
    if args.fine:
        parts['fine'] = True
    if args.eddies:
        # How long every scale lives decides which of them take short steps, and how short.
        hours = turbulence.lifetimes(made, data, ids)
        parts.update(eddies=args.eddies, **turbulence.division(hours))
        report['lifetimes'] = [round(float(v), 1) for v in hours]
    if parts:
        torch.manual_seed(recipe['training']['seed'])
        made = equip(made, **parts)
        report['parts'] = parts
    if args.divide:
        made, grown = cycle(made, data, ids, recipe, args.divide, args.limit, tokens=args.tokens)
        report.update(grown)
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint.save(args.out / 'model.pt', made, dict(old, architecture=made.arch), dict(growth=report))
    (args.out / 'config.json').write_text(json.dumps(dict(recipe, architecture=made.arch), indent=2))
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='ERA5 archive')
    parser.add_argument('--base', type=Path, required=True, help='V3 model.pt with one network, already trained')
    parser.add_argument('--config', type=Path, help='How to train the grown network. Default: as the base was trained')
    parser.add_argument('--out', type=Path, required=True, help='New directory for model.pt and config.json')
    parser.add_argument('--divide', type=int, default=0, help='The largest number of units that divide')
    parser.add_argument('--signals', type=int, default=0,
                        help='First give the network a Generator with this many signals, 32 for example')
    parser.add_argument('--signs', action='store_true',
                        help='Let the Generator read how active the processes are that make turbulence')
    parser.add_argument('--eddies', type=int, default=0,
                        help='Carry the small scales in this many channels, 48 for example, through short steps')
    parser.add_argument('--grain', type=int, default=0,
                        help='Give every member of an ensemble this many random values per cell, 4 for example')
    parser.add_argument('--rest', type=int, default=0,
                        help='Add a network of this many features, 64 for example, for the spread left unexplained')
    parser.add_argument('--fine', action='store_true',
                        help='Tell the Generator the fine part inside the cells: the analysis on finer cells at the '
                             'issue time, afterwards what the flow drew for the member')
    parser.add_argument('--limit', type=int, help='The number of units above which others die. Default: none dies')
    parser.add_argument('--cases', type=int, default=256, help='Training starts to listen to')
    parser.add_argument('--tokens', type=int, default=512, help='Cells per start that stand for the globe')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
