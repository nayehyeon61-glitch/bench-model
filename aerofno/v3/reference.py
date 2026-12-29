"""Score a published WeatherBench 2 ensemble forecast against the local ERA5 archive.

The forecast is read chunk by chunk from the public bucket and only its scores
are kept. The result uses the same scorecard as aerofno.v3.evaluate, so that
GenCast, IFS ENS or FGN can be compared with a QuarterFNO run on identical
issue times, leads, members and grid.
"""
import argparse
from functools import partial
from http.client import IncompleteRead
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numcodecs
import numpy as np
import torch

from .codec import area_weights
from .data import Archive, LEVELS, read_ahead
from .scores import Scorecard, verify

ROOT = "https://storage.googleapis.com/weatherbench2/datasets"
SURFACE = {"2m_temperature": 0, "mean_sea_level_pressure": 1, "10m_u_component_of_wind": 2,
           "10m_v_component_of_wind": 3, "total_precipitation_12hr": 4}
UPPER = {"temperature": 5, "specific_humidity": 18, "u_component_of_wind": 31,
         "v_component_of_wind": 44, "geopotential": 57, "vertical_velocity": 70}


def fetch(url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=120) as response:
                data = response.read()
                if response.status == 200 and len(data) == int(response.headers.get("Content-Length", len(data))):
                    return data
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)
    raise IOError(f"Incomplete object {url}")


def cases(times, start, stop, stride=1, block=1):
    """Indices of issue times in [start,stop): `block` consecutive ones out of every `stride`."""
    if stride < 1 or not 1 <= block <= stride:
        raise ValueError("Expected 1 <= block <= stride")
    a, b = np.datetime64(start), np.datetime64(stop)
    left, right = np.searchsorted(times, [a, b])
    index = np.arange(left, right)
    return index[(index - left) % stride < block]


class Forecast:
    """A Zarr v2 ensemble with dimensions time, member, lead, [level], longitude, latitude."""

    def __init__(self, dataset):
        self.url = f"{ROOT}/{dataset.strip('/')}"
        self.meta = json.loads(fetch(f"{self.url}/.zmetadata"))["metadata"]
        unit = self.meta["time/.zattrs"]["units"]
        if not unit.startswith("hours since "):
            raise ValueError(f"Unexpected time encoding {unit!r}")
        origin = np.datetime64(unit[len("hours since "):].strip().replace(" ", "T"), "h")
        self.time = origin + self.coordinate("time").astype("timedelta64[h]")
        if self.meta["prediction_timedelta/.zattrs"].get("units") != "hours":
            raise ValueError("Expected leads in hours")
        self.lead_hours = self.coordinate("prediction_timedelta").astype(np.int64)
        self.levels = self.coordinate("level").astype(np.int64)
        self.lat, self.lon = self.coordinate("latitude"), self.coordinate("longitude")
        self.variables = {}
        for name, first in (SURFACE | UPPER).items():
            if name + "/.zarray" not in self.meta:
                continue
            dims = self.meta[name + "/.zattrs"]["_ARRAY_DIMENSIONS"]
            upper = name in UPPER
            expected = ["time", dims[1], "prediction_timedelta"] + (["level"] if upper else []) + ["longitude", "latitude"]
            z = self.meta[name + "/.zarray"]
            if (dims != expected or dims[1] not in ("sample", "number", "realization")
                    or z["dtype"] != "<f4" or z["chunks"][1:2] != z["shape"][1:2]
                    or z["chunks"][-2:] != z["shape"][-2:]):
                raise ValueError(f"Unsupported layout for {name}")
            channel = [first + LEVELS.index(int(p)) for p in self.levels] if upper else [first]
            self.variables[name] = np.asarray(channel)
        if not self.variables:
            raise ValueError("The dataset holds none of the 83 state variables")
        self.members = self.meta[next(iter(self.variables)) + "/.zarray"]["shape"][1]

    def chunk(self, name, *index):
        z = self.meta[name + "/.zarray"]
        if z["zarr_format"] != 2 or z["filters"] or z["order"] != "C" or z["compressor"]["id"] != "blosc":
            raise ValueError(f"Unsupported Zarr encoding for {name}")
        key = ".".join(str(i) for i in index) + ".0" * (len(z["chunks"]) - len(index))
        try:
            raw = fetch(f"{self.url}/{name}/{key}")
        except HTTPError as exc:
            if exc.code != 404 or z["fill_value"] != "NaN":
                raise
            # Zarr leaves out a chunk without data. The 2020 forecasts of GenCast at 1.5 degrees lack one.
            print(f"{name}/{key} is not in the archive. Its scores stay empty", flush=True)
            return np.full(z["chunks"], np.nan, dtype=z["dtype"])
        return np.frombuffer(numcodecs.Blosc().decode(raw), dtype=z["dtype"]).reshape(z["chunks"])

    def coordinate(self, name):
        z = self.meta[name + "/.zarray"]
        n, step = z["shape"][0], z["chunks"][0]
        return np.concatenate([self.chunk(name, j) for j in range((n + step - 1) // step)])[:n]

    def pieces(self, group, leads, workers):
        """Yield (channels, leads, [time, M, leads, channels, lat, lon]) of one time chunk, one stored chunk after another.

        `leads` are places on the lead axis. Those that share a stored chunk come together.
        """
        def read(name, block, level):
            inside = [k - block * self.width(name) for k in leads if k // self.width(name) == block]
            if name in SURFACE:
                x = self.chunk(name, group, 0, block)[:, :, inside, None]
            else:
                # The last chunk is filled up beyond the last level.
                x = self.chunk(name, group, 0, block, level)[:, :, inside][:, :, :, :len(self.parts(name)[level])]
            return self.parts(name)[level], [k for k in leads if k // self.width(name) == block], x.swapaxes(-1, -2)
        jobs = [partial(read, name, block, level) for name in self.variables
                for block in sorted({k // self.width(name) for k in leads}) for level in range(len(self.parts(name)))]
        yield from read_ahead(jobs, workers)

    def width(self, name):
        """Number of leads in one stored chunk."""
        return self.meta[name + "/.zarray"]["chunks"][2]

    def parts(self, name):
        """The channels of a variable, chunk by chunk of its levels."""
        channels = self.variables[name]
        size = self.meta[name + "/.zarray"]["chunks"][3] if name in UPPER else 1
        return [channels[k:k + size] for k in range(0, len(channels), size)]


def run(args):
    forecast = Forecast(args.dataset)
    data = Archive(args.data)
    if not (np.allclose(forecast.lat, data.lat, rtol=0, atol=2e-5)
            and np.allclose(forecast.lon, data.lon, rtol=0, atol=2e-5)):
        raise ValueError("The forecast and the ERA5 archive must share one ascending grid")
    members = args.members or forecast.members
    if not 2 <= members <= forecast.members:
        raise ValueError(f"The dataset has {forecast.members} members")
    leads = np.asarray(args.leads or forecast.lead_hours.tolist())
    position = np.searchsorted(forecast.lead_hours, leads)
    if (position >= len(forecast.lead_hours)).any() or not np.array_equal(forecast.lead_hours[position], leads):
        raise ValueError("Requested a lead that the dataset does not contain")
    if (leads % 12).any():
        raise ValueError("The archive verifies leads that are multiples of 12 h")
    chosen = cases(forecast.time, args.start, args.stop, args.stride, args.block)
    valid = data.index(forecast.time[chosen][:, None] + leads * np.timedelta64(1, "h"))
    step = forecast.meta[next(iter(forecast.variables)) + "/.zarray"]["chunks"][0]
    card = Scorecard(forecast.time[chosen], leads, members, args.label or args.dataset)
    area = area_weights(data.lat, len(data.lon))
    rng = torch.Generator().manual_seed(0)
    column = {int(k): j for j, k in enumerate(position)}
    for group in np.unique(chosen // step):
        rows = np.flatnonzero(chosen // step == group)
        for select, places, fields in forecast.pieces(int(group), list(column), args.workers):
            for row in rows:
                for x, j in zip(fields[chosen[row] - group * step, :members].swapaxes(0, 1), map(column.get, places)):
                    if not np.isfinite(x).all():
                        continue  # Leave missing forecasts as NaN in the scorecard.
                    truth = torch.from_numpy(np.array(data.state[valid[row, j]][select]))
                    card.put(row, j, verify(torch.from_numpy(x.copy()), truth, area, rng), select)
        print(f"{forecast.time[chosen[rows[-1]]]} done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    card.save(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        help="Path below weatherbench2/datasets, e.g. gencast/2020-64x32_equiangular_conservative.zarr")
    parser.add_argument("--data", type=Path, required=True, help="Local ERA5 archive on the same grid")
    parser.add_argument("--out", type=Path, required=True, help="Scorecard .npz")
    parser.add_argument("--start", required=True)
    parser.add_argument("--stop", required=True, help="Exclusive")
    parser.add_argument("--stride", type=int, default=1, help="Period of the case pattern in issue times")
    parser.add_argument("--block", type=int, default=1, help="Consecutive issue times used per period")
    parser.add_argument("--leads", type=int, nargs="*", help="Hours. All leads when omitted")
    parser.add_argument("--members", type=int, help="Use the first N members")
    parser.add_argument("--label")
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
