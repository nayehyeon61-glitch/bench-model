"""Concepts that the network states in its middle, and interventions on them.

A concept is the mean of one variable of the next state over one of the 12
regions, in encoded units. Its true value follows exactly from the analysis
at the valid time, so the labels carry no annotation noise.

Run as a program, this file measures what an intervention is worth: at every
forecast step a share of the concepts is replaced by its true value before
the later stages are told. That uses analyses from the future of the
forecast, so its scores describe the concept layer and are not forecast skill.
It also reports how well the concepts of the first step are known at three
places of the network, next to the scorecard as a .json file.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import checkpoint
from .data import Archive, clock
from .noise import Stream
from .scores import crps


@torch.no_grad()
def fit_scale(net, archive, ids, count):
    """Root mean square of each concept around the first guess, from training starts only: [12,n].

    A concept that never departs from the first guess, such as one of a region
    that the grid lacks, gets the scale one.
    """
    ids = np.asarray(ids)
    ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), count), dtype=int)]
    device = net.area.device
    total = torch.zeros_like(net.concept_scale, dtype=torch.float64)
    batch = max(1, min(64, 4_000_000 // (net.shape[0] * net.shape[1])))
    for start in range(0, len(ids), batch):
        part = ids[start:start + batch]
        frames, phases, _ = archive.batch(part, 1)
        before, now, after = (net.encode(frames[:, j].to(device), phases[:, j].to(device)) for j in range(3))
        departure = net.regional(after - net.first_guess(now, now - before)[0])
        total += departure.double().square().sum(0)
    rms = (total / len(ids)).sqrt().float()
    return torch.where(rms > 0, rms, torch.ones_like(rms))


@torch.no_grad()
def accuracy(net, data, issues, members, seed=0):
    """How well the concepts of the first forecast step are known at three places, in units of their scale.

    `first_guess` is what the first guess implies, `stated` what the concept
    layer states and `output` the regional means of the finished step. Each
    place gets the root mean square `error` of its ensemble mean, the root
    mean square `spread` of its members and their fair `crps`, over the issue
    times, the regions and the concepts. The first guess is one value: it has
    no spread and its CRPS is its mean absolute error.

    Compare errors with errors. An ensemble has a lower CRPS than one value
    with the same error only because it has a spread. The mean of M members
    also carries their sampling noise: its squared error exceeds that of the
    mean of infinitely many members by spread**2 / M, and a calibrated
    ensemble has error**2 = spread**2 * (1 + 1 / M).
    """
    if not net.named:
        raise ValueError("This model has no concepts")
    if members < 2 or not len(issues):
        raise ValueError("The accuracy needs at least two members and one issue time")
    device = net.area.device
    generator = torch.Generator(device=device).manual_seed(seed)
    total = {place: dict(error=0., spread=0., crps=0.) for place in ("first_guess", "stated", "output")}
    scale = net.concept_scale
    for issue in issues:
        frames, phases, _ = data.batch([int(issue)], 1)
        frames, phases = frames.to(device), phases.to(device)
        before, now, after = (net.encode(frames[:, j], phases[:, j]) for j in range(3))
        truth = net.regional(after)[0]
        guess = net.regional(net.first_guess(now, now - before)[0])
        old, present = (frames[:, j].expand(members, -1, -1, -1) for j in (0, 1))
        sample, _, stated = net(old, present, phases.expand(members, -1, -1), 1,
                                Stream(net, members, 1, generator).next())
        for place, values in (("first_guess", guess), ("stated", stated), ("output", net.regional(sample))):
            alone = len(values) == 1
            total[place]["error"] += float(((values.mean(0) - truth) / scale).square().mean())
            total[place]["spread"] += 0. if alone else float((values.var(0) / scale.square()).mean())
            total[place]["crps"] += float((crps(values, truth, 0. if alone else 1.) / scale).mean())
    count = len(issues)
    return {place: dict(error=(scores["error"] / count) ** .5, spread=(scores["spread"] / count) ** .5,
                        crps=scores["crps"] / count) for place, scores in total.items()}


def choose(stated, scale, share, order, generator=None):
    """Which concepts to replace: boolean [12,n] with round(share * 12 * n) true entries.

    `spread` takes the concepts on which the members [M,12,n] disagree most,
    in units of the scale of each concept. That is the uncertainty-guided
    order of Park et al. (2025) with the ensemble spread as the uncertainty.
    `random` takes a random set of the same size.
    """
    if not 0 <= share <= 1:
        raise ValueError("share must lie in [0,1]")
    size = stated[0].numel()
    count = round(share * size)
    if order == "spread":
        if len(stated) < 2:
            raise ValueError("The spread needs at least two members in one batch")
        rank = (stated.std(0) / scale).flatten().argsort(descending=True)
    elif order == "random":
        rank = torch.randperm(size, generator=generator, device=generator.device if generator else None)
    else:
        raise ValueError("order must be 'spread' or 'random'")
    known = torch.zeros(size, dtype=torch.bool, device=stated.device)
    known[rank[:count].to(stated.device)] = True
    return known.view_as(stated[0])


def oracle(net, data, issue, steps, share, order, seed=0):
    """Intervention for predict.trajectories that tells true concepts. For diagnosis only."""
    if not net.named:
        raise ValueError("This model has no concepts")
    device = net.area.device
    valid = np.arange(issue + 1, issue + steps + 1)
    truth = torch.from_numpy(np.array(data.state[valid])).to(device)
    target = net.regional(net.encode(truth, clock(data.time[valid]).to(device)))
    rng = torch.Generator().manual_seed(seed + int(issue))

    def intervene(step, stated):
        known = choose(stated, net.concept_scale, share, order, rng)
        return target[step - 1].expand_as(stated), known.expand_as(stated)
    return intervene


def run(args):
    from .evaluate import score
    from .reference import cases

    net, cfg = checkpoint.load(args.model)
    data = Archive(args.data)
    checkpoint.same_grid(net, data.lat, data.lon)
    f = dict(cfg["forecast"], members=args.members, member_batch=args.members)
    issues = cases(data.time, args.start, args.stop, args.stride, args.block)
    issues = issues[issues >= 1]
    net.to(args.device)
    steps = max(args.leads) // 12

    def told(issue):
        return oracle(net, data, int(issue), steps, args.share, args.order)

    label = f"{args.model}, true values told for {args.share:.0%} of the concepts by {args.order}"
    card = score(net, data, issues, args.leads, f, label, told if args.share else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    card.save(args.out)
    known = accuracy(net, data, issues, args.members)
    print("First-step concepts in units of their scale:", known)
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        share=args.share, order=args.order, members=args.members, cases=len(issues), concepts=known), indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Archive directory with the analyses")
    parser.add_argument("--out", type=Path, required=True, help="Scorecard .npz")
    parser.add_argument("--share", type=float, required=True, help="Share of the concepts told at every step")
    parser.add_argument("--order", choices=["spread", "random"], default="spread")
    parser.add_argument("--start", required=True, help="First issue time")
    parser.add_argument("--stop", required=True, help="Exclusive")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--leads", type=int, nargs="+", required=True, help="Hours")
    parser.add_argument("--members", type=int, default=8, help="All members run in one batch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
