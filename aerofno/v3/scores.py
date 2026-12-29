"""Ensemble verification scores, following GenCast (Price et al., 2024), section E.2.

Every score is an area-weighted global mean in physical units. A scorecard keeps
one value per issue time, lead and channel, so that two forecast systems can be
compared on exactly the same cases with a paired test.
"""
import math
import warnings

import numpy as np
import torch

from .data import channels

# Variables and levels of the GenCast scorecard that exist in the 83-field state.
HEADLINE_LEVELS = (50, 100, 200, 300, 500, 700, 850, 1000)
HEADLINE = ("2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind",
            "10m_v_component_of_wind", "temperature", "specific_humidity",
            "u_component_of_wind", "v_component_of_wind", "geopotential")


def pair_sum(x, dim=0):
    """Sum over all ordered pairs |x_j - x_k| along one dimension, in O(M log M)."""
    m = x.shape[dim]
    ordered = x.sort(dim=dim).values
    shape = [1] * x.ndim
    shape[dim] = m
    rank = torch.arange(1, m + 1, device=x.device, dtype=x.dtype).view(shape)
    return 2 * ((2 * rank - m - 1) * ordered).sum(dim)


def crps(members, truth, fair=0.):
    """Elementwise ensemble CRPS for members [M,...] and truth [...].

    fair=0 is the estimator of GenCast equation E1, which scores the empirical
    distribution of exactly M members. fair=1 is the unbiased estimator of
    the infinite-ensemble CRPS. Values in between give the almost fair CRPS
    of Lang et al. (2024), which is the training objective.
    """
    m = len(members)
    if m < 2 and fair:
        raise ValueError("A fair score needs at least two members")
    if not 0 <= fair <= 1:
        raise ValueError("fair must lie in [0,1]")
    error = (members - truth).abs().mean(0)
    if m == 1:
        return error
    # 1/(2 M^2) for fair=0, 1/(2 M (M-1)) for fair=1.
    weight = (1 - (1 - fair) / m) / (2 * m * (m - 1))
    return error - weight * pair_sum(members)


@torch.no_grad()
def verify(members, truth, area, generator=None):
    """Return per-channel scores for members [M,C,H,W] against truth [C,H,W].

    area [1,1,H,W] sums to one. The result holds crps and fair crps, the
    squared error of the ensemble mean, the unbiased ensemble variance, and
    the area-weighted rank histogram [C,M+1] with ties broken at random.
    """
    if members.ndim != 4 or truth.shape != members.shape[1:] or area.shape != (1, 1, *truth.shape[1:]):
        raise ValueError("Expected members [M,C,H,W], truth [C,H,W] and area [1,1,H,W]")
    m = len(members)
    if m < 2:
        raise ValueError("Verification needs at least two members")
    w = area[0].double()
    x, y = members.double(), truth.double()

    def mean(field):
        return (field * w).sum((-2, -1))

    mean_x = x.mean(0)
    out = dict(crps=mean(crps(x, y)), fair=mean(crps(x, y, 1.)),
               mse=mean((mean_x - y).square()), var=mean(x.var(0, unbiased=True)))
    below = (x < y).sum(0)
    ties = (x == y).sum(0)
    # A truth that ties with k members takes each of the k+1 ranks equally often.
    draw = torch.rand(ties.shape, generator=generator, dtype=torch.float64, device=ties.device)
    rank = below + (draw * (ties + 1)).floor().long().clamp_max(ties)
    hist = x.new_zeros(x.shape[1], m + 1)
    hist.scatter_add_(1, rank.flatten(1), w.expand_as(rank).flatten(1))
    out["rank"] = hist
    return out


class Scorecard:
    """Scores for K issue times, L leads and the 83 channels. Missing entries are NaN."""
    FIELDS = ("crps", "fair", "mse", "var")

    def __init__(self, init, lead_hours, members, label=""):
        self.init = np.asarray(init, dtype="datetime64[h]")
        self.lead_hours = np.asarray(lead_hours, dtype=np.int64)
        self.members, self.label = int(members), str(label)
        self.names = np.asarray(channels()[0])
        shape = (len(self.init), len(self.lead_hours), len(self.names))
        for key in self.FIELDS:
            setattr(self, key, np.full(shape, np.nan))
        self.rank = np.zeros((shape[1], shape[2], self.members + 1))

    def put(self, case, lead, scores, select=None):
        """Store the output of verify. select lists the channels that it covers."""
        select = slice(None) if select is None else np.asarray(select)
        for key in self.FIELDS:
            getattr(self, key)[case, lead, select] = scores[key].cpu().numpy()
        self.rank[lead, select] += scores["rank"].cpu().numpy()

    def save(self, path):
        with open(path, "wb") as f:
            np.savez_compressed(f, init=self.init, lead_hours=self.lead_hours, names=self.names,
                                members=self.members, label=self.label, rank=self.rank,
                                **{key: getattr(self, key) for key in self.FIELDS})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            card = cls(z["init"], z["lead_hours"], int(z["members"]), str(z["label"]))
            if not np.array_equal(z["names"], card.names):
                raise ValueError("Scorecard uses a different channel order")
            for key in cls.FIELDS + ("rank",):
                setattr(card, key, z[key])
        return card

    def summary(self):
        """Average over issue times: CRPS, ensemble-mean RMSE, spread and spread/skill."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # Channels without any case stay NaN.
            mean = {key: np.nanmean(getattr(self, key), axis=0) for key in self.FIELDS}
            rmse, spread = np.sqrt(mean["mse"]), np.sqrt(mean["var"])
            ratio = math.sqrt((self.members + 1) / self.members) * spread / rmse
        return dict(crps=mean["crps"], fair=mean["fair"], rmse=rmse, spread=spread, spread_skill=ratio)


def headline(names):
    """Boolean mask of the channels that GenCast scores against ENS."""
    keep = np.zeros(len(names), dtype=bool)
    for i, name in enumerate(names):
        stem, _, level = name.rpartition("_")
        if name in HEADLINE:
            keep[i] = True
        elif stem in HEADLINE and level.isdigit() and int(level) in HEADLINE_LEVELS:
            keep[i] = True
    return keep


def _normal_p(t):
    return math.erfc(abs(t) / math.sqrt(2))


def compare(ours, reference, only_headline=True, field="crps"):
    """Paired comparison of mean CRPS on the cases that both scorecards contain.

    Returns one row per (lead, channel) target with both means, the relative
    difference and a two-sided p-value. The test is a paired t-test on the
    per-issue-time differences. The variance is inflated by the lag-one
    autocorrelation of the differences, and the p-value uses the normal
    approximation, so it is only indicative for fewer than about 30 cases.

    field="crps" is the GenCast estimator, which depends on the ensemble
    size. Use field="fair" when the two ensembles differ in size.
    """
    if field not in ("crps", "fair"):
        raise ValueError("field must be 'crps' or 'fair'")
    if not np.array_equal(ours.names, reference.names):
        raise ValueError("Scorecards use different channels")
    _, ia, ib = np.intersect1d(ours.init, reference.init, return_indices=True)
    _, la, lb = np.intersect1d(ours.lead_hours, reference.lead_hours, return_indices=True)
    if not len(ia) or not len(la):
        raise ValueError("The scorecards share no issue time or no lead")
    a = getattr(ours, field)[np.ix_(ia, la)]
    b = getattr(reference, field)[np.ix_(ib, lb)]
    keep = headline(ours.names) if only_headline else np.ones(len(ours.names), dtype=bool)
    rows = []
    for j, hours in enumerate(ours.lead_hours[la]):
        for c in np.flatnonzero(keep):
            x, y = a[:, j, c], b[:, j, c]
            both = np.isfinite(x) & np.isfinite(y)
            if both.sum() < 2:
                continue
            d = x[both] - y[both]
            n = len(d)
            centered = d - d.mean()
            variance = centered.var(ddof=1)
            r1 = 0.
            if n > 2 and variance > 0:
                r1 = float(np.clip((centered[1:] * centered[:-1]).sum() / (centered ** 2).sum(), 0, .99))
            n_eff = max(n * (1 - r1) / (1 + r1), 2.)
            if variance > 0:
                t = d.mean() / math.sqrt(variance / n_eff)
            else:
                # The same difference in every case. Zero is no difference, anything else is certain.
                t = math.copysign(math.inf, d.mean()) if d.mean() else 0.
            rows.append(dict(lead_hours=int(hours), name=str(ours.names[c]), cases=int(n),
                             ours=float(x[both].mean()), reference=float(y[both].mean()),
                             relative=float(d.mean() / y[both].mean()),
                             p=_normal_p(t) if math.isfinite(t) else 0.))
    return rows


def digest(rows, alpha=.05):
    """Share of targets on which the first system is better, and significantly so."""
    if not rows:
        raise ValueError("No common target")
    better = [r for r in rows if r["relative"] < 0]
    return dict(targets=len(rows), better=len(better) / len(rows),
                significantly_better=sum(r["p"] < alpha for r in better) / len(rows),
                significantly_worse=sum(r["p"] < alpha and r["relative"] > 0 for r in rows) / len(rows),
                mean_relative=float(np.mean([r["relative"] for r in rows])))


def report(rows, leads=None):
    """Plain-text table of mean CRPS per target, one line per channel and lead."""
    leads = sorted({r["lead_hours"] for r in rows}) if leads is None else leads
    lines = [f"{'variable':30s} {'lead':>5s} {'ours':>11s} {'reference':>11s} {'change':>8s} {'p':>6s}"]
    for r in sorted(rows, key=lambda r: (r["name"], r["lead_hours"])):
        if r["lead_hours"] in leads:
            lines.append(f"{r['name']:30s} {r['lead_hours']:4d}h {r['ours']:11.4g} {r['reference']:11.4g} "
                         f"{100*r['relative']:+7.1f}% {r['p']:6.3f}")
    return "\n".join(lines)


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Compare the CRPS of two scorecards on their common cases")
    parser.add_argument("ours", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--all", action="store_true", help="Include channels outside the GenCast scorecard")
    parser.add_argument("--fair", action="store_true",
                        help="Compare the fair CRPS, which does not depend on the ensemble size")
    parser.add_argument("--json", type=Path, help="Also write the rows and the digest here")
    args = parser.parse_args()
    a, b = Scorecard.load(args.ours), Scorecard.load(args.reference)
    if a.members != b.members and not args.fair:
        print(f"Note: {a.members} and {b.members} members. This CRPS estimator depends on the "
              "ensemble size. Pass --fair to compare ensembles of different sizes.")
    rows = compare(a, b, not args.all, "fair" if args.fair else "crps")
    summary = digest(rows)
    print(report(rows))
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(dict(ours=a.label, reference=b.label, digest=summary, rows=rows), indent=2))


if __name__ == "__main__":
    main()
