"""Subset WeatherBench 2 ERA5, transferring one Zarr v2 chunk at a time per worker."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numcodecs
import numpy as np

URL = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
       "1959-2022-6h-64x32_equiangular_conservative.zarr")
CHANNELS = [
    ("2m_temperature", None),
    ("mean_sea_level_pressure", None),
    ("10m_u_component_of_wind", None),
    ("10m_v_component_of_wind", None),
    ("geopotential", 500),
    ("temperature", 850),
]


def fetch(key, mirror, url=URL):
    """Read an optional local mirror first. Missing chunks are fatal after retries."""
    if mirror is not None and (mirror / key).is_file():
        return (mirror / key).read_bytes()
    for attempt in range(5):
        try:
            with urlopen(f"{url}/{key}", timeout=60) as resp:
                data = resp.read()
                if resp.status == 200 and len(data) == int(resp.headers.get("Content-Length", len(data))):
                    return data
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in {408, 429}:
                raise
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)
    raise IOError(f"Incomplete object {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("weather.npz"))
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--stop", default="2021-01-16", help="Exclusive stop date")
    parser.add_argument("--hour", type=int, default=0, choices=(0, 6))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mirror", type=Path, help="Optional partial Zarr v2 mirror")
    args = parser.parse_args()

    meta = json.loads(fetch(".zmetadata", args.mirror))["metadata"]

    def read(name, number):
        z = meta[f"{name}/.zarray"]
        if (z["zarr_format"] != 2 or z["filters"] or z["shape"][1:] != z["chunks"][1:]
                or z["compressor"]["id"] != "blosc" or z["dtype"] not in ("<f4", "<f8", "<i8")):
            raise ValueError(f"Unexpected Zarr layout for {name}")
        key = f"{name}/{number}" + ".0" * (len(z["chunks"]) - 1)
        raw = numcodecs.Blosc().decode(fetch(key, args.mirror))
        return np.frombuffer(raw, dtype=z["dtype"]).reshape(z["chunks"], order=z["order"])

    def coordinate(name):
        z = meta[f"{name}/.zarray"]
        length, block = z["shape"][0], z["chunks"][0]
        return np.concatenate([read(name, i) for i in range((length + block - 1) // block)])[:length]

    lat, lon, level = [coordinate(name) for name in ("latitude", "longitude", "level")]
    if not (np.allclose(lat, np.arange(32) * 5.625 - 87.1875, rtol=0, atol=1e-9)
            and np.allclose(lon, np.arange(64) * 5.625, rtol=0, atol=1e-9)):
        raise ValueError("Unexpected grid")
    if meta["time/.zattrs"]["units"] != "hours since 1959-01-01":
        raise ValueError("Unexpected time encoding")
    source = np.datetime64("1959-01-01T00") + coordinate("time").astype("timedelta64[h]")
    dates = np.arange(np.datetime64(args.start, "D"), np.datetime64(args.stop, "D"),
                      np.timedelta64(12, "h")) + np.timedelta64(args.hour, "h")
    index = np.searchsorted(source, dates)
    if (not len(dates) or index[-1] >= len(source) or not np.array_equal(source[index], dates)
            or not np.all(np.diff(index) == 2)):
        raise ValueError("Dates outside available ERA5 archive or missing time steps")

    fields = np.full((len(index), len(CHANNELS), len(lat), len(lon)), np.nan, np.float32)
    names, units = [], []
    for c, (variable, pressure) in enumerate(CHANNELS):
        z = meta[f"{variable}/.zarray"]
        attrs = meta[f"{variable}/.zattrs"]
        dims = ["time"] + (["level"] if pressure else []) + ["longitude", "latitude"]
        if attrs["_ARRAY_DIMENSIONS"] != dims or z["shape"][0] != len(source):
            raise ValueError(f"Unexpected dimensions for {variable}")
        names.append(f"{variable}_{pressure}" if pressure else variable)
        units.append(attrs["units"])
        layer = level.tolist().index(pressure) if pressure else None
        n = z["chunks"][0]

        def extract(chunk):
            first = n * chunk
            i, j = np.searchsorted(index, [first, first + n])
            data = read(variable, chunk)
            if layer is not None:
                data = data[:, layer]
            fields[i:j, c] = data[index[i:j] - first].transpose(0, 2, 1)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(extract, np.unique(index // n)))
        x = fields[:, c]
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite values in {names[-1]}")
        print(f"{names[-1]} [{units[-1]}]: {x.min():.4g} to {x.max():.4g}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".partial")
    with temp.open("wb") as output:
        np.savez(output, fields=fields, lat=lat, lon=lon, time=dates,
                 names=np.array(names), units=np.array(units))
    temp.replace(args.out)
    print(f"Wrote {fields.shape}, {dates[0]} to {dates[-1]} UTC, {args.out}")


if __name__ == "__main__":
    main()
