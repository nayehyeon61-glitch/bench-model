"""How far away does the forecast of a place get its information from?

    python scripts/reach.py --model runs/a/model.pt --data data/atlas --place "티베트 고원" \
        --start 2019-01-01T00 --stop 2020-01-01T00 --stride 29 --leads 12 24 72 120 --known 1500 3000 6000 10000

The forecasts start from the analyses within --known km of the place and from
the climatology of the date elsewhere, with a transition of 1000 km. The table
gives the error of the ensemble mean over the place divided by the spread of
the analyses around the climatology there, as in skill_by_place.py, and in
brackets its change against the forecasts that know the whole globe. A
dynamical core finer than the grid starts from the cells of the archive in all
of them.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aerofno.v3 import checkpoint  # noqa: E402
from aerofno.v3.data import Archive  # noqa: E402
from aerofno.v3.reference import cases  # noqa: E402
from skill_by_place import MOUNTAINS, errors, places  # noqa: E402

FADE = 1000.  # km


def distance(lat, lon, mask):
    """Great-circle distance [H,W] in km from every cell to the nearest cell of the mask."""
    phi, lam = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    point = np.stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)), -1)
    return 6371. * np.arccos((point @ point[mask].T).max(-1).clip(-1, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Archive directory with the analyses")
    parser.add_argument("--place", choices=list(MOUNTAINS), default="티베트 고원")
    parser.add_argument("--known", type=float, nargs="+", default=[1500, 3000, 6000, 10000], help="Radii in km")
    parser.add_argument("--start", required=True, help="First issue time")
    parser.add_argument("--stop", required=True, help="Exclusive")
    parser.add_argument("--stride", type=int, default=1, help="Period of the case pattern in issue times")
    parser.add_argument("--leads", type=int, nargs="+", default=[12, 24, 72, 120], help="Hours")
    parser.add_argument("--members", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(hours < 12 or hours > 360 or hours % 12 for hours in args.leads):
        raise ValueError("Leads must be multiples of 12 h up to 360 h")
    if args.members < 2:
        raise ValueError("Expected at least two members")
    data = Archive(args.data)
    issues = cases(data.time, args.start, args.stop, args.stride)
    issues = issues[issues >= 1]
    if not len(issues) or issues.max() + max(args.leads) // 12 >= len(data.time):
        raise ValueError("Each case needs both history states and every verification time")
    net, cfg = checkpoint.load(args.model)
    checkpoint.same_grid(net, data.lat, data.lon)
    place = places(data.lat, data.lon, net.static[4].numpy(), net.static[5].numpy() * 1800)[args.place]
    if not place.any():
        raise ValueError("The grid has no cell of this place")
    far = distance(data.lat, data.lon, place)
    area = net.area.expand(1, 1, *net.shape)[0, 0].clone()
    weight = area * torch.from_numpy(place)
    settings = dict(cfg["forecast"], members=args.members, member_batch=args.members)
    net.to(args.device)
    print(f"{args.place}: 앙상블 평균의 오차 ÷ 평년 편차. 사례 {len(issues)}개, 멤버 {args.members}개\n")
    print("| 분석장을 아는 범위 | 지구 면적 | " + " | ".join(f"{hours} h" for hours in args.leads) + " |")
    print("|---|" + "---|" * (1 + len(args.leads)))
    whole = None
    for radius in [np.inf, *sorted(args.known, reverse=True)]:
        known = torch.from_numpy(np.cos(np.pi / 2 * ((far - radius) / FADE).clip(0, 1)) ** 2).float()
        error, _, spread = errors(net, data, issues, args.leads, settings, known)
        ratio = ((error * weight).sum((-2, -1)) / (spread * weight).sum((-2, -1))).sqrt().mean(-1)
        whole = ratio if whole is None else whole
        name = "전 지구" if radius == np.inf else f"{radius:,.0f} km 안"
        cells = [f"{v:.3f}" + ("" if radius == np.inf else f" ({100 * (v / w - 1):+.0f}%)")
                 for v, w in zip(ratio.tolist(), whole.tolist())]
        print(f"| {name} | {100 * (area * known).sum() / area.sum():.0f}% | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
