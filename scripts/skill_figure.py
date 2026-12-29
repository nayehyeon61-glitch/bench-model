"""Draw the fair CRPS of several scorecards relative to a no-skill scorecard, lead by lead.

    python scripts/skill_figure.py --baseline reference/climatology_2020_64x32.npz \
        --targets reference/gencast_2020_64x32.npz --out docs/skill.png \
        --runs "GenCast=reference/gencast_2020_64x32.npz" "V3.2=results/cpu_bench/v32_default/scorecard.npz"

Each point is the mean over the variables that the --targets scorecard scores,
on the issue times that all scorecards share. Up to four runs fit the palette.
Needs matplotlib, which the model itself does not use.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerofno.v3.scores import Scorecard, headline  # noqa: E402

# Categorical slots in a fixed order that keeps neighbours apart for colour-blind readers.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"


def relative(card, baseline, shared, variables):
    """Mean over variables of (CRPS - baseline CRPS) / baseline CRPS at each lead of `baseline`."""
    out = []
    for hours in baseline.lead_hours:
        mine = card.fair[np.isin(card.init, shared)][:, card.lead_hours == hours][:, 0, variables].mean(0)
        base = baseline.fair[np.isin(baseline.init, shared)][:, baseline.lead_hours == hours][:, 0, variables].mean(0)
        out.append(float(np.mean(mine / base - 1)))
    return np.array(out)


def spread(ends, gap):
    """Move label heights apart to at least `gap`, keeping their order and their mean."""
    order = np.argsort(ends)
    placed = np.array(ends, dtype=float)[order]
    for _ in range(100):
        for i in range(1, len(placed)):
            short = gap - (placed[i] - placed[i - 1])
            if short > 0:
                placed[i - 1] -= short / 2
                placed[i] += short / 2
    out = np.empty(len(ends))
    out[order] = placed
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True, help="Scorecard of the no-skill reference")
    parser.add_argument("--targets", type=Path, required=True, help="Scorecard whose scored variables to use")
    parser.add_argument("--runs", nargs="+", required=True, metavar="NAME=SCORECARD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Fair CRPS relative to a climatological ensemble")
    parser.add_argument("--note", default="Below 0% is better than climatology")
    parser.add_argument("--xlabel", default="Lead time (days)")
    parser.add_argument("--baseline-label", default="Climatological ensemble")
    parser.add_argument("--font", type=Path, nargs="+", help="TrueType files of one family for the labels")
    args = parser.parse_args()
    if len(args.runs) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} runs fit the palette")

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    if args.font:
        for path in args.font:
            font_manager.fontManager.addfont(str(path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(args.font[0])).get_name()
    baseline, targets = Scorecard.load(args.baseline), Scorecard.load(args.targets)
    cards = {}
    for item in args.runs:
        name, _, path = item.partition("=")
        cards[name] = Scorecard.load(path)
    shared = baseline.init
    for card in (targets, *cards.values()):
        shared = np.intersect1d(shared, card.init)
    variables = np.isfinite(targets.fair).any((0, 1)) & headline(targets.names)
    if not len(shared) or not variables.any():
        raise ValueError("The scorecards share no issue time or no variable")
    days = baseline.lead_hours / 24
    curves = {name: 100 * relative(card, baseline, shared, variables) for name, card in cards.items()}

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    edge = days[-1]
    zero, = ax.plot([0, edge], [0, 0], color=MUTED, linewidth=1.1, zorder=1.5)
    zero.set_dashes([4.3, 2.9])
    for (name, curve), color in zip(curves.items(), SERIES):
        ax.plot(days, curve, color=color, linewidth=1.5, solid_capstyle="round", solid_joinstyle="round",
                marker="o", markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3)
    low = min(c.min() for c in curves.values())
    high = max(c.max() for c in curves.values())
    ax.set_ylim(25 * np.floor(min(low, -1) / 25) - 5, 25 * np.ceil(max(high, 1) / 25) + 5)
    # Names at the line ends. Close ends are moved apart and tied to their line by a thin leader.
    ends = np.array([c[-1] for c in curves.values()] + [0.])
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    heights = spread(ends, .062 * span)
    labels = [f"{name} {c[-1]:+.0f}%".replace("-", "−") for name, c in curves.items()] + [f"{args.baseline_label} 0%"]
    for end, height, text in zip(ends, heights, labels):
        ax.plot([edge + .25, edge + .7], [end, height], color=MUTED, linewidth=.6, zorder=2, clip_on=False)
        ax.text(edge + .85, height, text, color=INK, fontsize=9, va="center", ha="left")
    ax.set_xlim(0, edge + 5.2)
    ax.set_xticks([t for t in (1, 3, 5, 7, 10, 15) if t <= edge])
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(25))
    ax.yaxis.set_major_formatter(lambda v, _: "0%" if v == 0 else f"{v:+.0f}%".replace("-", "−"))
    # Gridlines stop where the data stop, so that the names at the line ends stand on a clear surface.
    ticks = [t for t in ax.get_yticks() if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
    ax.hlines(ticks, 0, edge, color=GRID, linewidth=.7, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_bounds(0, edge)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_xlabel(args.xlabel, color=MUTED, fontsize=9, loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.0), frameon=False, fontsize=9, labelcolor=INK,
              ncols=len(curves), handlelength=1.6, columnspacing=1.4, borderaxespad=0)
    fig.suptitle(args.title, x=.065, y=.975, ha="left", color=INK, fontsize=11.5, fontweight="bold")
    fig.text(.065, .895, args.note, color=MUTED, fontsize=9, ha="left")
    fig.subplots_adjust(left=.085, right=.985, top=.8, bottom=.115)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=SURFACE)
    for name, curve in curves.items():
        print(name, " ".join(f"{v:+.1f}" for v in curve))


if __name__ == "__main__":
    main()
