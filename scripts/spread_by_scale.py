"""Spread/error ratio of an ensemble at several spatial scales.

    python scripts/spread_by_scale.py --model runs/bench/model.pt --data data/atlas \
        --targets reference/gencast_2020_64x32.npz \
        --start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --leads 12 24 48 120

Forecasts and analyses are averaged over blocks of grid cells with area
weights before they are compared. The ratio is the spread/skill ratio of the
GenCast paper (equation E6): one is a calibrated ensemble, above one the
members differ too much at that scale, below one too little. The table has a
row for single cells, one per block size and one for the global mean. Each
value is the mean over the headline variables, or over those of them that the
--targets scorecard scores. With --out, the ratio and the fair CRPS of the
block means are also written for every variable, to compare two models.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerofno.v3 import checkpoint  # noqa: E402
from aerofno.v3.data import Archive, C, channels  # noqa: E402
from aerofno.v3.objective import pool  # noqa: E402
from aerofno.v3.predict import trajectories  # noqa: E402
from aerofno.v3.reference import cases  # noqa: E402
from aerofno.v3.scores import Scorecard, crps, headline  # noqa: E402


def moments(members, truth, area, block):
    """Per channel, for block means: squared error of the ensemble mean, unbiased ensemble variance, fair CRPS.

    members [M,C,H,W], truth [C,H,W], area [1,1,H,W] summing to one.
    Block 1 is the grid itself and block 0 the global mean.
    """
    if block == 0:
        members, truth = (members * area).sum((-2, -1)), (truth * area[0]).sum((-2, -1))
        return (members.mean(0) - truth).square(), members.var(0, unbiased=True), crps(members, truth, 1.)
    weight = area
    if block > 1:
        members, weight = pool(members, area, block)
        truth = pool(truth[None], area, block)[0][0]
    weight = weight[0] / weight.sum()

    def mean(field):
        return (field * weight).sum((-2, -1))

    return mean((members.mean(0) - truth).square()), mean(members.var(0, unbiased=True)), mean(crps(members, truth, 1.))


@torch.no_grad()
def scores(net, data, issues, leads, settings, blocks):
    """Spread/error ratio and mean fair CRPS of block means, each [len(blocks),len(leads),C].

    One ensemble is run per issue index.
    """
    steps = [hours // 12 for hours in leads]
    settings = dict(settings, steps=max(steps))
    members = settings["members"]
    area = net.area.cpu().double()
    error, spread, score = (torch.zeros(len(blocks), len(leads), C, dtype=torch.float64) for _ in range(3))
    for i in issues:
        kept = {k: [] for k in steps}
        pair, ahead = data.batch([i], 0)[0][0], net.stored_outlook(data, [i])
        if net.fine and ahead is not None:
            raise ValueError("This script does not read analyses on finer cells, which the Generator of this model needs")
        for _, k, fields in trajectories(net, pair, data.time[i], settings, ahead=ahead):
            if k in kept:
                kept[k].append(fields)
        for j, k in enumerate(steps):
            forecast = torch.cat(kept.pop(k)).double()
            truth = torch.from_numpy(np.array(data.state[i + k])).double()
            for b, block in enumerate(blocks):
                for total, part in zip((error, spread, score), moments(forecast, truth, area, block)):
                    total[b, j] += part
        print(f"{data.time[i]} done", file=sys.stderr, flush=True)
    return ((members + 1) / members * spread / error).sqrt(), score / len(issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Archive directory with the analyses")
    parser.add_argument("--targets", type=Path, help="Scorecard whose scored variables are averaged")
    parser.add_argument("--start", required=True, help="First issue time")
    parser.add_argument("--stop", required=True, help="Exclusive")
    parser.add_argument("--stride", type=int, default=1, help="Period of the case pattern in issue times")
    parser.add_argument("--block", type=int, default=1, help="Consecutive issue times used per period")
    parser.add_argument("--leads", type=int, nargs="+", required=True, help="Hours")
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--member-batch", type=int)
    parser.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 8, 16], help="Block sizes in grid cells")
    parser.add_argument("--out", type=Path, help="Also write the ratio and the fair CRPS of every variable as .json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(hours < 12 or hours % 12 for hours in args.leads) or len(set(args.leads)) != len(args.leads):
        raise ValueError("Leads must be distinct positive multiples of 12 h")
    if args.members < 2 or any(block < 2 for block in args.blocks) or len(set(args.blocks)) != len(args.blocks):
        raise ValueError("Expected at least two members and distinct block sizes above one")
    net, cfg = checkpoint.load(args.model)
    data = Archive(args.data)
    checkpoint.same_grid(net, data.lat, data.lon)
    if max(args.leads) > 12 * cfg["forecast"]["steps"]:
        raise ValueError("Requested a lead beyond the configured forecast horizon")
    issues = cases(data.time, args.start, args.stop, args.stride, args.block)
    issues = issues[issues >= 1]
    if not len(issues) or issues.max() + max(args.leads) // 12 >= len(data.time):
        raise ValueError("Each case needs both history states and every verification time")
    names = np.asarray(channels()[0])
    keep = headline(names)
    if args.targets:
        scored = Scorecard.load(args.targets)
        keep &= np.isfinite(scored.crps).any((0, 1))
    if not keep.any():
        raise ValueError("No variable to average")
    blocks = [1, *sorted(args.blocks), 0]
    settings = dict(cfg["forecast"], members=args.members, member_batch=args.member_batch or args.members)
    ratio, score = scores(net.to(args.device), data, issues, args.leads, settings, blocks)
    title = {1: "격자 칸", 0: "전 지구 평균"}
    print(f"퍼짐/오차 비. 사례 {len(issues)}개, 멤버 {args.members}개, 변수 {int(keep.sum())}개의 평균\n")
    print("| 평균하는 구역 | " + " | ".join(f"{hours} h" for hours in args.leads) + " |")
    print("|---|" + "---|" * len(args.leads))
    for b, block in enumerate(blocks):
        cells = ratio[b][:, torch.from_numpy(keep)].mean(-1).tolist()
        print(f"| {title.get(block, f'{block}×{block}칸')} | " + " | ".join(f"{v:.2f}" for v in cells) + " |")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            model=str(args.model), cases=len(issues), members=args.members, lead_hours=args.leads, blocks=blocks,
            names=names[keep].tolist(), ratio=ratio[:, :, torch.from_numpy(keep)].tolist(),
            fair_crps=score[:, :, torch.from_numpy(keep)].tolist()), indent=1) + "\n")


if __name__ == "__main__":
    main()
