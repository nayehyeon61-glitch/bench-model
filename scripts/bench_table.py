"""Markdown tables of several scorecards against one reference scorecard.

    python scripts/bench_table.py --reference reference/gencast_2020_64x32.npz \
        --runs V3=results/cpu_bench/v3/scorecard.npz V3.2=results/cpu_bench/v32/scorecard.npz \
        --baseline V3 --fair

Every number is a mean over the issue times that the two compared scorecards
share. All comparisons, also those between two runs, use the targets that the
reference scores. The paired test is the one of aerofno.v3.scores.compare.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerofno.v3.scores import Scorecard, compare, digest, headline  # noqa: E402

SHOWN = ("geopotential_500", "temperature_850", "specific_humidity_700", "u_component_of_wind_850",
         "2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind")


def _rows(cards, reference):
    """For every system, the rows of the issue times that all of them share."""
    systems = [reference, *cards.values()]
    shared = systems[0].init
    for card in systems[1:]:
        shared = np.intersect1d(shared, card.init)
    if not len(shared):
        raise ValueError("The scorecards share no issue time")
    return [np.searchsorted(card.init, shared) for card in systems]


def summary(cards, reference, field, leads):
    """One line per system: how its CRPS compares with the reference over all shared targets."""
    lines = ["| 모형 | 사례 수 | 멤버 | 기준 대비 CRPS 평균 차이 | 더 좋은 표적 | 유의하게 더 좋은 표적 | 유의하게 더 나쁜 표적 |",
             "|---|---|---|---|---|---|---|"]
    for name, card in cards.items():
        rows = [r for r in compare(card, reference, field=field) if r["lead_hours"] in leads]
        d = digest(rows)
        lines.append(f"| {name} | {rows[0]['cases']} | {card.members} | {100*d['mean_relative']:+.0f}% | "
                     f"{100*d['better']:.0f}% | {100*d['significantly_better']:.0f}% | "
                     f"{100*d['significantly_worse']:.0f}% |")
    return "\n".join(lines)


def pairs(cards, baseline, field, leads, targets):
    """Each system against one of the others, on the variables in `targets`."""
    lines = [f"| 모형 | {baseline} 대비 CRPS 평균 차이 | 더 좋은 표적 | 유의하게 더 좋은 표적 | 유의하게 더 나쁜 표적 |",
             "|---|---|---|---|---|"]
    for name, card in cards.items():
        if name == baseline:
            continue
        rows = [r for r in compare(card, cards[baseline], field=field)
                if r["lead_hours"] in leads and r["name"] in targets]
        d = digest(rows)
        lines.append(f"| {name} | {100*d['mean_relative']:+.1f}% | {100*d['better']:.0f}% | "
                     f"{100*d['significantly_better']:.0f}% | {100*d['significantly_worse']:.0f}% |")
    return "\n".join(lines)


def by_lead(cards, other, title, field, leads, targets):
    """Mean relative CRPS difference from `other` at each lead, over the variables in `targets`."""
    lines = [f"| 모형 ({title} 대비) | " + " | ".join(f"{h} h" for h in leads) + " |", "|---|" + "---|" * len(leads)]
    for name, card in cards.items():
        if card is other:
            continue
        rows = [r for r in compare(card, other, field=field) if r["name"] in targets]
        cells = [np.mean([r["relative"] for r in rows if r["lead_hours"] == h]) for h in leads]
        lines.append(f"| {name} | " + " | ".join(f"{100*v:+.1f}%" for v in cells) + " |")
    return "\n".join(lines)


def values(cards, reference, field, leads, names, label):
    """Mean CRPS per variable and lead, on the issue times that all scorecards share."""
    systems = {label: reference, **cards}
    rows = _rows(cards, reference)
    lines = ["| 변수 | 예보 시간 | " + " | ".join(systems) + " |", "|---|---|" + "---|" * len(systems)]
    for name in names:
        for hours in leads:
            cells = []
            for card, keep in zip(systems.values(), rows):
                c = int(np.flatnonzero(card.names == name)[0])
                k = int(np.flatnonzero(card.lead_hours == hours)[0])
                cells.append(f"{np.nanmean(getattr(card, field)[keep, k, c]):.4g}")
            lines.append(f"| {name} | {hours} h | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def calibration(cards, reference, leads, names, label):
    """Spread/skill ratio (GenCast equation E6). One is ideal, below one is underdispersed."""
    systems = {label: reference, **cards}
    rows = _rows(cards, reference)
    lines = ["| 변수 | 예보 시간 | " + " | ".join(systems) + " |", "|---|---|" + "---|" * len(systems)]
    for name in names:
        for hours in leads:
            cells = []
            for card, keep in zip(systems.values(), rows):
                c = int(np.flatnonzero(card.names == name)[0])
                k = int(np.flatnonzero(card.lead_hours == hours)[0])
                ratio = np.sqrt((card.members + 1) / card.members * np.nanmean(card.var[keep, k, c])
                                / np.nanmean(card.mse[keep, k, c]))
                cells.append(f"{ratio:.2f}")
            lines.append(f"| {name} | {hours} h | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True, metavar="NAME=SCORECARD")
    parser.add_argument("--baseline", help="Also compare every other run with this one")
    parser.add_argument("--fair", action="store_true", help="Use the fair CRPS, for ensembles of different sizes")
    parser.add_argument("--leads", type=int, nargs="*", help="Hours. All shared leads when omitted")
    parser.add_argument("--all-variables", action="store_true", help="List every GenCast scorecard variable")
    args = parser.parse_args()
    reference = Scorecard.load(args.reference)
    cards = {}
    for item in args.runs:
        name, _, path = item.partition("=")
        cards[name] = Scorecard.load(path)
    field = "fair" if args.fair else "crps"
    leads = args.leads or reference.lead_hours.tolist()
    for card in cards.values():
        leads = [h for h in leads if h in card.lead_hours]
    scored = np.isfinite(reference.crps).any((0, 1)) & headline(reference.names)
    names = reference.names[scored] if args.all_variables else [n for n in SHOWN if scored[reference.names == n].all()]
    print(summary(cards, reference, field, leads), end="\n\n")
    targets = set(reference.names[scored].tolist())
    print(by_lead(cards, reference, reference.label, field, leads, targets), end="\n\n")
    if args.baseline:
        print(pairs(cards, args.baseline, field, leads, targets), end="\n\n")
        print(by_lead(cards, cards[args.baseline], args.baseline, field, leads, targets), end="\n\n")
    print(values(cards, reference, field, leads, names, reference.label), end="\n\n")
    print(calibration(cards, reference, leads, names, reference.label))


if __name__ == "__main__":
    main()
