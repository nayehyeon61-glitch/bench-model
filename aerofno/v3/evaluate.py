"""Score ensemble forecasts of a V3 model with the GenCast verification metrics.

The scorecard holds one CRPS, ensemble-mean error and spread per issue time,
lead and channel. Compare it with a reference from aerofno.v3.reference:

    python -m aerofno.v3.scores runs/v3/scorecard.npz reference/gencast.npz
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, dynamics
from .data import Archive, C
from .predict import groups, trajectories
from .reference import cases
from .scores import Scorecard, verify


@torch.no_grad()
def score(net, data, issues, leads, settings, label="", told=None, finer=None):
    """Run one ensemble per issue index and verify it at the requested leads (hours).

    net may be a list of networks that were trained apart. They share the
    members of every ensemble equally.

    told(issue index) may give an intervention on the concepts for that case.
    Only aerofno.v3.concepts uses it, for diagnosis. finer is an archive of
    the same analyses on cells of half the size, for a network whose
    Generator reads the fine part, or whose members start from draws around
    the analysis (settings['start_draw']).
    """
    leads = np.asarray(leads, dtype=np.int64)
    if not len(leads) or (leads % 12).any() or leads.min() < 12 or len(set(leads.tolist())) != len(leads):
        raise ValueError("Leads must be distinct positive multiples of 12 h")
    steps = leads // 12
    settings = dict(settings, steps=int(steps.max()))
    issues = np.asarray(issues, dtype=np.int64)
    if issues.min() < 1 or issues.max() + steps.max() >= len(data.time):
        raise ValueError("Each case needs both history states and every verification time")
    members = settings["members"]
    nets = list(net) if isinstance(net, (list, tuple)) else [net]
    shared = groups(members, len(nets))
    card = Scorecard(data.time[issues], leads, members, label)
    # Verified where the network is. At 1.5 degrees a processor would need longer for the scores of 50
    # members than a GPU for their forecast.
    device, area = nets[0].area.device, nets[0].area
    rng = torch.Generator(device=device).manual_seed(0)
    drawing = bool(settings.get('start_draw'))
    if drawing and finer is None:
        raise ValueError('Members that start from draws around the analysis need the analyses on finer cells (--fine)')
    for row, i in enumerate(issues):
        pair = data.batch([i], 0)[0][0]
        kept = {int(k): [] for k in steps}
        analysis = torch.from_numpy(np.array(finer.state[finer.index(data.time[[i]])])) if drawing else None
        for one, chosen in zip(nets, shared):
            ahead = one.stored_outlook(data, [i])
            inside = None if ahead is None else one.stored_inside(data, finer, [i])
            for _, k, fields in trajectories(one, pair, data.time[i], settings, told(i) if told else None, ahead, inside,
                                             analysis, chosen):
                if k in kept:
                    kept[k].append(fields)
        for j, k in enumerate(steps):
            truth = torch.from_numpy(np.array(data.state[i + k])).to(device)
            card.put(row, j, verify(torch.cat(kept.pop(int(k))).to(device), truth, area, rng))
        print(f"{data.time[i]} done", flush=True)
    return card


def run(args):
    nets, cfg = checkpoint.load_all(args.model, args.adapter)
    data = Archive(args.data)
    for net in nets:
        checkpoint.same_grid(net, data.lat, data.lon)
    f = dict(cfg["forecast"])
    for key in ("members", "member_batch", "seed", "start_draw"):
        value = getattr(args, key)
        if value is not None:
            f[key] = value
    leads = args.leads or [12 * k for k in range(1, cfg["forecast"]["steps"] + 1)]
    if max(leads) > 12 * cfg["forecast"]["steps"]:
        raise ValueError("Requested a lead beyond the configured forecast horizon")
    held = 4 * C * len(data.lat) * len(data.lon) * f["members"] * len(leads)
    if held > args.max_bytes:
        raise MemoryError(f"Verification would hold {held:,} bytes of members in memory. "
                          "Use fewer leads or members, or raise --max-bytes")
    issues = cases(data.time, args.start, args.stop, args.stride, args.block)
    issues = issues[issues >= 1]
    for net in nets:
        net.to(args.device)
        if net.core is not None:
            dynamics.check(net.core, data)
    card = score(nets, data, issues, leads, f, args.label or " + ".join(map(str, args.model)),
                 finer=Archive(args.fine) if args.fine else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    card.save(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, nargs="+", required=True,
                        help="model.pt. Several networks that were trained apart share the members equally")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="Archive directory with the analyses")
    parser.add_argument("--fine", type=Path, help="Archive of the same analyses on cells of half the size, for a model "
                                                  "whose Generator reads the fine part inside the cells, and for "
                                                  "--start-draw")
    parser.add_argument("--start-draw", type=float, help="Every member starts the core at the issue time from the analysis "
                                                         "on finer cells plus this many times a draw of the flow. "
                                                         "Without it all members share the stored forecast of the core")
    parser.add_argument("--out", type=Path, required=True, help="Scorecard .npz")
    parser.add_argument("--start", required=True, help="First issue time")
    parser.add_argument("--stop", required=True, help="Exclusive")
    parser.add_argument("--stride", type=int, default=1, help="Period of the case pattern in issue times")
    parser.add_argument("--block", type=int, default=1, help="Consecutive issue times used per period")
    parser.add_argument("--leads", type=int, nargs="*", help="Hours. All 12 h steps when omitted")
    parser.add_argument("--label")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-bytes", type=int, default=8 << 30)
    for name in ("members", "member-batch", "seed"):
        parser.add_argument("--" + name, type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
