"""Score a climatological ensemble on the issue times and leads of a scorecard.

The members for a valid time are the analyses of earlier years at the same
hour of the day, within a few days of the same calendar date. Such an ensemble
knows the seasonal and the daily cycle and nothing about the current weather,
so a forecast system has skill at a lead only where it scores better.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .codec import area_weights
from .data import Archive
from .scores import Scorecard, verify


def pool(valid, years, window):
    """Times in each of `years` at the hour and date of `valid`, shifted by -window..window days.

    29 February is taken as 28 February.
    """
    if window < 0 or not len(years):
        raise ValueError("Expected at least one year and a nonnegative window")
    valid = np.datetime64(valid, "h")
    day = valid.astype("datetime64[D]")
    date = str(day)[5:].replace("02-29", "02-28")
    offsets = np.arange(-window, window + 1) * np.timedelta64(1, "D")
    return np.concatenate([np.datetime64(f"{int(year):04d}-{date}") + offsets + (valid - day) for year in years])


def run(args):
    data = Archive(args.data)
    like = Scorecard.load(args.like)
    years = np.arange(args.first_year, args.last_year + 1)
    card = Scorecard(like.init, like.lead_hours, len(years) * (2 * args.window + 1), args.label)
    area = area_weights(data.lat, len(data.lon))
    rng = torch.Generator().manual_seed(0)
    for row, init in enumerate(like.init):
        for j, hours in enumerate(like.lead_hours):
            valid = init + np.timedelta64(int(hours), "h")
            times = pool(valid, years, args.window)
            if (times >= init).any():
                raise ValueError("Every pooled analysis must precede the issue time")
            index = data.index(np.append(times, valid))
            members = torch.from_numpy(np.stack([np.array(data.state[i]) for i in index[:-1]]))
            truth = torch.from_numpy(np.array(data.state[index[-1]]))
            card.put(row, j, verify(members, truth, area, rng))
        print(f"{init} done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    card.save(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="ERA5 archive that holds the pooled years")
    parser.add_argument("--like", type=Path, required=True, help="Scorecard whose issue times and leads to use")
    parser.add_argument("--out", type=Path, required=True, help="Scorecard .npz")
    parser.add_argument("--first-year", type=int, required=True)
    parser.add_argument("--last-year", type=int, required=True, help="Inclusive")
    parser.add_argument("--window", type=int, default=2, help="Days on either side of the calendar date")
    parser.add_argument("--label", default="Climatological ensemble")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
