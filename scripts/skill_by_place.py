"""Forecast error by kind of place: oceans, lowland, coasts and high terrain such as the Tibetan Plateau.

    python scripts/skill_by_place.py --model runs/a/model.pt runs/b/model.pt --data data/atlas \
        --start 2019-01-01T00 --stop 2020-01-01T00 --stride 15 --leads 12 24

The first table gives, for every model, the error of the ensemble mean over
the spread of the analyses around the climatology of the same place: one is
no better than climatology. The second gives the fair CRPS of every later
model relative to the first one. Values are means over all 83 channels, or
over one channel with --channel.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerofno.v3 import checkpoint  # noqa: E402
from aerofno.v3.data import Archive, C, DT, channels, clock  # noqa: E402
from aerofno.v3.predict import trajectories  # noqa: E402
from aerofno.v3.reference import cases  # noqa: E402
from aerofno.v3.scores import crps  # noqa: E402

# South, north, west, east in degrees and the lowest height in metres.
MOUNTAINS = {"티베트 고원": (26, 42, 72, 106, 2500), "로키·멕시코 고원": (15, 60, 235, 262, 1500),
             "안데스": (-50, 12, 280, 300, 1000), "그린란드": (60, 85, 300, 340, 1000),
             "남극 고원": (-90, -60, 0, 360, 1500)}


def places(lat, lon, land, height):
    """Boolean masks [H,W] of kinds of places. Land fraction and height in metres are cell means."""
    y, x = np.meshgrid(lat, lon, indexing="ij")
    named = {name: (y > south) & (y < north) & (x >= west) & (x < east) & (height > lowest)
             for name, (south, north, west, east, lowest) in MOUNTAINS.items()}
    high = np.any(list(named.values()), 0)
    return {"전 지구": np.ones_like(high), "바다": land < .05, "해안": (land >= .05) & (land < .5) & ~high,
            "낮은 육지": (land >= .5) & (height < 800) & ~high,
            "그 밖의 높은 육지": (land >= .5) & (height >= 800) & ~high, **named}


@torch.no_grad()
def errors(net, data, issues, leads, settings, known=None):
    """Squared error of the mean, fair CRPS and squared anomaly of the analyses, each [leads,83,H,W], case means.

    known [H,W] in 0..1 scales the anomalies of the two analyses that start a
    forecast. Where it is 0 the forecast starts from the climatology. The
    archive holds no forecast of the dynamical core from such a start.
    """
    steps = [hours // 12 for hours in leads]
    settings = dict(settings, steps=max(steps))
    error, score, spread = (torch.zeros(len(steps), C, *net.shape) for _ in range(3))
    for i in issues:
        kept = {k: [] for k in steps}
        pair, ahead = data.batch([i], 0)[0][0], None
        if known is None:
            ahead = net.stored_outlook(data, [i])
            if net.fine and ahead is not None:
                raise ValueError("This script does not read analyses on finer cells, which the Generator of this model needs")
        else:
            phase = clock(data.time[i] + np.arange(-1, 1) * DT).to(net.area)
            pair = net.decode(net.encode(pair.to(net.area), phase) * known.to(net.area), phase).float()
        for _, k, fields in trajectories(net, pair, data.time[i], settings, ahead=ahead):
            if k in kept:
                kept[k].append(fields)
        for j, k in enumerate(steps):
            phase = clock(data.time[i + k])[None].to(net.area)
            members = net.encode(torch.cat(kept.pop(k)).to(net.area), phase).cpu()
            truth = net.encode(torch.from_numpy(np.array(data.state[i + k]))[None].to(net.area), phase)[0].cpu()
            error[j] += (members.mean(0) - truth).square() / len(issues)
            score[j] += crps(members, truth, 1.) / len(issues)
            spread[j] += truth.square() / len(issues)
    return error, score, spread


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True, help="Archive directory with the analyses")
    parser.add_argument("--start", required=True, help="First issue time")
    parser.add_argument("--stop", required=True, help="Exclusive")
    parser.add_argument("--stride", type=int, default=1, help="Period of the case pattern in issue times")
    parser.add_argument("--leads", type=int, nargs="+", default=[12, 24], help="Hours")
    parser.add_argument("--members", type=int, default=4)
    parser.add_argument("--channel", help="One of the 83 channel names")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(hours < 12 or hours > 360 or hours % 12 for hours in args.leads):
        raise ValueError("Leads must be multiples of 12 h up to 360 h")
    if args.members < 2:
        raise ValueError("Expected at least two members")
    names = channels()[0]
    keep = [names.index(args.channel)] if args.channel else list(range(C))
    data = Archive(args.data)
    issues = cases(data.time, args.start, args.stop, args.stride)
    issues = issues[issues >= 1]
    if not len(issues) or issues.max() + max(args.leads) // 12 >= len(data.time):
        raise ValueError("Each case needs both history states and every verification time")
    results = []
    for path in args.model:
        net, cfg = checkpoint.load(path)
        checkpoint.same_grid(net, data.lat, data.lon)
        settings = dict(cfg["forecast"], members=args.members, member_batch=args.members)
        results.append(errors(net.to(args.device), data, issues, args.leads, settings))
        print(f"{path} done", file=sys.stderr, flush=True)
    masks = places(data.lat, data.lon, net.static[4].cpu().numpy(), net.static[5].cpu().numpy() * 1800)
    area = net.area.cpu().expand(1, 1, *net.shape)[0, 0]

    def mean(field, mask):
        weight = area * torch.from_numpy(mask)
        return (field[:, keep] * weight).sum((-2, -1)) / weight.sum()

    head = "| 지역 (칸 수) | " + " | ".join(f"{path.parent.name} {hours} h" for path in args.model for hours in args.leads) + " |"
    line = "|---|" + "---|" * (len(args.model) * len(args.leads))
    print(f"앙상블 평균의 오차 ÷ 그 지역의 평년 편차. 사례 {len(issues)}개, 멤버 {args.members}개, 변수 {len(keep)}개의 평균\n")
    print(head + "\n" + line)
    present = {name: mask for name, mask in masks.items() if mask.any()}
    for name, mask in present.items():
        cells = [v for error, _, spread in results
                 for v in (mean(error, mask) / mean(spread, mask)).sqrt().mean(-1).tolist()]
        print(f"| {name} ({int(mask.sum())}) | " + " | ".join(f"{v:.3f}" for v in cells) + " |")
    if len(results) > 1:
        print(f"\n{args.model[0].parent.name} 대비 fair CRPS 변화\n\n" + head + "\n" + line)
        for name, mask in present.items():
            base = mean(results[0][1], mask)
            cells = [v for _, score, _ in results for v in (mean(score, mask) / base - 1).mean(-1).tolist()]
            print(f"| {name} ({int(mask.sum())}) | " + " | ".join(f"{100 * v:+.1f}%" for v in cells) + " |")


if __name__ == "__main__":
    main()
