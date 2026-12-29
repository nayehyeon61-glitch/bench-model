"""A generator of networks that learns from reward which network to add.

A forecast is a sum of terms: the first guess and what the trunk adds to it.
They leave an error, and one more term is worth having only if it explains
part of that error on days that trained nothing. This module finds such a
term the way CEM-RL finds a policy (Pourchot and Sigaud, 2019):

* the generator, a normal distribution over all weights of a small network,
  draws a population of candidate terms,
* half of them take some gradient steps on the error that is left on days of
  the training period,
* every candidate gets its reward, the share of the error that it explains on
  days of a year that trained nothing,
* and the better half of the population gives the generator its new mean and
  its new variances, as in the cross-entropy method.

A candidate that the gradient improved pulls the generator along. One that
the gradient spoiled is dropped, so the reward decides what is added and the
fit only proposes. A policy has to learn a critic to get a gradient of its
reward. Here the error has one, so the candidates follow it directly.

Half of the reward days are kept back. They score the result once, next to
a term that took the same number of gradient steps alone, the state of that
term which the reward liked best (early stopping) and, with --compare, a term
that the cross-entropy method found without any gradient.

The error that the reward counts is that of the forecast without noise. A
network trained on an ensemble score forecasts less well without noise than
the mean of its members does, and a term found here closes that gap before it
explains anything new. So judge the model with the term by its members, with
a fair CRPS, before keeping it, or train the ensemble on with the term in
place.

The variances of the generator must be small against the gain that is there
to find. Those of the paper, 1e-3 fading to 1e-5, suit a policy that takes
thousands of gradient steps per generation. Here they make candidates differ
more by chance than by what they learned, so the defaults are 1e-5 and 1e-7.

    python -m aerofno.v3.meta --data data/atlas --base runs/v34/model.pt --out runs/added --units 64

The term reads the latent field before the readout, the inputs of the trunk
and the signs of turbulence (aerofno.v3.experts.Addition). The base model
must have one network. Models with such terms can be joined afterwards
(aerofno.v3.controller --join), and training goes on with the term in place.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint, growth
from .data import Archive, C
from .objective import channel_weights


class MetaGenerator:
    """A normal distribution over the weights of a candidate term, with a variance of its own for every weight.

    `variance` is that of the first population. What is added to the variances
    of later ones fades from it towards `last` at the rate `fade`.
    """

    def __init__(self, mean, variance=1e-3, last=1e-5, fade=.95):
        if not 0 < last <= variance < math.inf or not 0 <= fade < 1:
            raise ValueError('Expected variances with 0 < last <= variance and a fade in [0,1)')
        self.mean, self.variance = mean.detach().clone(), torch.full_like(mean, variance)
        self.added, self.last, self.fade = variance, last, fade

    def draw(self, count, generator=None):
        noise = torch.randn(count, len(self.mean), generator=generator, device=self.mean.device)
        return self.mean + self.variance.sqrt() * noise

    def learn(self, population, rewards):
        """The better half of the population gives the new mean and variances (equations 1 and 3 of the paper)."""
        keep = len(population) // 2
        if keep < 1 or len(rewards) != len(population):
            raise ValueError('Expected a reward for each of at least two candidates')
        elite = population[rewards.argsort(descending=True)[:keep]]
        # The best candidates count most, as in CMA-ES.
        share = math.log(1 + keep) / torch.arange(1, keep + 1, device=elite.device, dtype=elite.dtype)
        share = share / share.sum()
        self.added = self.fade * self.added + (1 - self.fade) * self.last
        # Around the mean that drew this population, not around the new one.
        self.variance = share @ (elite - self.mean).square() + self.added
        self.mean = share @ elite


def sizes(inputs, units):
    """Shapes of the weights of a term, in the order of its genome."""
    return (units, inputs), (units,), (C, units), (C,)


def unpack(genome, shapes):
    return [part.view(shape) for part, shape in zip(genome.split([math.prod(s) for s in shapes]), shapes)]


def term(genome, shapes, seen):
    """What the term with these weights adds at the cells `seen` [n,F]: [n,C] in units of the prior spread."""
    expand, shift, amount, base = unpack(genome, shapes)
    return F.silu(seen @ expand.T + shift) @ amount.T + base


def explained(genome, shapes, seen, left, weight):
    """Share of the weighted squared error `left` that the term takes away. This is the reward."""
    rest = left - term(genome, shapes, seen)
    return 1 - float((weight * rest.square()).sum() / (weight * left.square()).sum())


def _steps(theta, opt, shapes, seen, left, weight, steps, batch, generator):
    for _ in range(steps):
        pick = torch.randint(len(seen), (batch,), generator=generator, device=seen.device)
        rest = left[pick] - term(theta, shapes, seen[pick])
        loss = (weight[pick] * rest.square()).sum() / (weight[pick] * left[pick].square()).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def descend(genome, shapes, seen, left, weight, steps, batch, rate, generator=None):
    """Gradient steps of a candidate on the error left on the days of the fit."""
    theta = genome.clone().requires_grad_()
    _steps(theta, torch.optim.Adam([theta], lr=rate), shapes, seen, left, weight, steps, batch, generator)
    return theta.detach()


def stopped(start, shapes, fit, reward, checks, steps, batch=2048, rate=1e-3, generator=None):
    """One term that takes `checks` times `steps` gradient steps without a generator, for comparison.

    Returns where it ends, and the state that the reward liked best among
    those after every `steps` steps: early stopping by the same reward.
    """
    theta = start.clone().requires_grad_()
    opt = torch.optim.Adam([theta], lr=rate)
    best, kept = explained(start, shapes, *reward), start.clone()
    for _ in range(checks):
        _steps(theta, opt, shapes, *fit, steps, batch, generator)
        value = explained(theta.detach(), shapes, *reward)
        if value > best:
            best, kept = value, theta.detach().clone()
    return theta.detach(), kept


def search(start, shapes, fit, reward, generations, population=10, steps=40, batch=2048, rate=1e-3,
           generator=None, **spread):
    """Generate, let half of the candidates learn, reward all and update the generator, `generations` times.

    fit and reward are (seen, left, weight) of different days. Returns the
    mean of the generator with the best reward, and the rewards of every
    generation: of the mean, the best candidate, and how many of the better
    half had learned by gradient. steps=0 is the cross-entropy method alone.
    """
    if population < 2 or generations < 1 or steps < 0:
        raise ValueError('Expected at least two candidates, one generation and no negative number of steps')
    source = MetaGenerator(start, **spread)
    best, kept, history = explained(start, shapes, *reward), start.clone(), []
    learners = population // 2 if steps else 0
    for _ in range(generations):
        candidates = source.draw(population, generator)
        for i in range(learners):
            candidates[i] = descend(candidates[i], shapes, *fit, steps, batch, rate, generator)
        rewards = torch.tensor([explained(c, shapes, *reward) for c in candidates])
        elite = rewards.argsort(descending=True)[:population // 2]
        source.learn(candidates, rewards.to(candidates))
        value = explained(source.mean, shapes, *reward)
        history.append(dict(mean=round(value, 5), best=round(float(rewards.max()), 5),
                            learned_in_elite=int((elite < learners).sum())))
        if value > best:
            best, kept = value, source.mean.clone()
    return kept, history


@torch.no_grad()
def collect(net, archive, ids, weights, tokens, generator=None, batch=4):
    """What an extra term sees at `tokens` cells of every start, the error left there, and its weight in the loss.

    Cells are drawn in proportion to their area. The error is in units of the
    prior spread, as the terms of the forecast are, and the weights make its
    weighted square the loss-weighted squared error.
    """
    if net.extra is None or len(net.twins):
        raise ValueError('Expected one network with an extra term')
    if not 1 <= tokens <= math.prod(net.shape):
        raise ValueError('tokens must be between one and the number of cells')
    held = []
    hook = net.extra.register_forward_hook(lambda module, args, out: held.append(args[0]))
    device = net.area.device
    area = net.area.flatten()
    count = (weights.to(device)[:, None] * (net.prior / net.innovation).square().expand(C, *net.shape).flatten(1)).T
    seen, left, weight = [], [], []
    was_training = net.training
    net.eval()
    try:
        for first in range(0, len(ids), batch):
            chunk = np.asarray(ids[first:first + batch])
            frames, phases, _ = archive.batch(chunk, 1)
            old, now, after = frames.to(device).unbind(1)
            phases = phases.to(device)
            sample = net(old, now, phases, 1, ahead=net.stored_outlook(archive, chunk))[0]
            error = ((net.encode(after, phases[:, 2]) - sample) / net.prior).flatten(2).transpose(1, 2)
            pick = torch.multinomial(area.expand(len(chunk), -1), tokens, generator=generator)
            inputs = held.pop().flatten(1, 2)
            seen.append(inputs.gather(1, pick[..., None].expand(-1, -1, inputs.shape[-1])).flatten(0, 1))
            left.append(error.gather(1, pick[..., None].expand(-1, -1, C)).flatten(0, 1))
            weight.append(count[pick].flatten(0, 1))
    finally:
        hook.remove()
        net.train(was_training)
    return torch.cat(seen), torch.cat(left), torch.cat(weight)


def genome_of(extra):
    """The weights of a term as one vector."""
    return torch.cat([p.detach().flatten() for p in (extra.expand.weight, extra.expand.bias,
                                                     extra.amount.weight, extra.amount.bias)])


@torch.no_grad()
def install(net, genome):
    """Give the extra term of the network these weights."""
    extra = net.extra
    targets = (extra.expand.weight, extra.expand.bias, extra.amount.weight, extra.amount.bias)
    for target, part in zip(targets, unpack(genome, [tuple(t.shape) for t in targets])):
        target.copy_(part)
    return net


def days(archive, period, cases):
    """Starts of the year that trained nothing, in two halves by alternating months: for the reward and kept back."""
    ids = archive.starts(period['validation'], period['stop'], 1)
    first = archive.time[ids].astype('datetime64[M]').astype(int) % 2 == 0
    halves = []
    for half in (ids[first], ids[~first]):
        if not len(half):
            raise ValueError('The year of the reward needs days in two different months')
        halves.append(half[np.linspace(0, len(half) - 1, min(len(half), cases), dtype=int)])
    return halves


def run(args):
    if min(args.units, args.cases, args.days, args.tokens, args.generations, args.steps) < 1 or args.population < 2:
        raise ValueError('Expected positive counts and at least two candidates')
    net, old = checkpoint.load(args.base)
    if net.fine:
        raise ValueError('The term is fitted without analyses on finer cells, which a Generator with fine is told about')
    data = Archive(args.data)
    checkpoint.same_grid(net, data.lat, data.lon)
    torch.manual_seed(old['training']['seed'])
    parts = dict(extra=args.units, **(dict(signs=True) if args.signs else {}))
    made = growth.equip(net, **parts).to(args.device).eval()
    rng = torch.Generator(device=args.device).manual_seed(old['training']['seed'])
    weights = channel_weights(old)
    rewarded, back = days(data, old['period'], args.days)
    fit = collect(made, data, growth.listeners(data, old['period'], args.cases), weights, args.tokens, rng)
    reward = collect(made, data, rewarded, weights, args.tokens, rng)
    kept_back = collect(made, data, back, weights, args.tokens, rng)
    start = genome_of(made.extra)
    shapes = sizes(fit[0].shape[1], args.units)
    how = dict(population=args.population, steps=args.steps, batch=args.batch, rate=args.rate, generator=rng,
               variance=args.variance, last=args.last)
    found, history = search(start, shapes, fit, reward, args.generations, **how)
    checks = args.generations * (args.population // 2)
    alone, early = stopped(start, shapes, fit, reward, checks, args.steps, args.batch, args.rate, rng)
    report = dict(units=args.units, inputs=shapes[0][1], samples=[len(v[0]) for v in (fit, reward, kept_back)],
                  gradient_steps=checks * args.steps, history=history,
                  explained_on_reward_days=round(explained(found, shapes, *reward), 5),
                  explained_on_days_kept_back=dict(
                      generated=round(explained(found, shapes, *kept_back), 5),
                      gradient_alone=round(explained(alone, shapes, *kept_back), 5),
                      gradient_stopped_by_reward=round(explained(early, shapes, *kept_back), 5)))
    if args.compare:
        blind, _ = search(start, shapes, fit, reward, args.generations, **dict(how, steps=0))
        report['explained_on_days_kept_back']['cross_entropy_alone'] = round(explained(blind, shapes, *kept_back), 5)
    install(made, found)
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint.save(args.out / 'model.pt', made, dict(old, architecture=made.arch), dict(meta=report))
    (args.out / 'config.json').write_text(json.dumps(dict(old, architecture=made.arch), indent=2))
    (args.out / 'meta.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'history'}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='ERA5 archive')
    parser.add_argument('--base', type=Path, required=True, help='V3 model.pt with one network, already trained')
    parser.add_argument('--out', type=Path, required=True, help='New directory for model.pt, config.json and meta.json')
    parser.add_argument('--units', type=int, default=64, help='Hidden units of the term to add')
    parser.add_argument('--population', type=int, default=10, help='Candidates per generation. Half of them learn')
    parser.add_argument('--generations', type=int, default=60)
    parser.add_argument('--steps', type=int, default=40, help='Gradient steps of a learning candidate per generation')
    parser.add_argument('--batch', type=int, default=2048, help='Cells per gradient step')
    parser.add_argument('--rate', type=float, default=1e-3, help='Learning rate of the gradient steps')
    parser.add_argument('--variance', type=float, default=1e-5,
                        help='Variance of every weight in the first population')
    parser.add_argument('--last', type=float, default=1e-7,
                        help='What the variance added to later populations fades to')
    parser.add_argument('--cases', type=int, default=320, help='Starts of the training period for the gradient steps')
    parser.add_argument('--days', type=int, default=90, help='Starts for the reward, and as many kept back')
    parser.add_argument('--tokens', type=int, default=512, help='Cells per start that stand for the globe')
    parser.add_argument('--signs', action='store_true',
                        help='Let the term read the signs of turbulence, in a network that does not compute them yet')
    parser.add_argument('--compare', action='store_true', help='Also search without gradient steps, for comparison')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
