"""Build native WeatherBench 2 ERA5 states for 00/12 UTC forecasts, on 64x32 cells or on 128x64.

The fifth channel is the sum of two trailing six-hour accumulations, in metres.
The output is a NumPy memory-mappable [time,channel,latitude,longitude] array.
The finer cells are only read by a dynamical core that starts from them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from numcodecs import Blosc
import numpy as np

if __package__:
    from .fetch_era5 import URL, fetch
else:
    from fetch_era5 import URL, fetch

SURFACE = {"2m_temperature": "K", "mean_sea_level_pressure": "Pa",
           "10m_u_component_of_wind": "m s**-1", "10m_v_component_of_wind": "m s**-1"}
RAIN = "total_precipitation_6hr"
UPPER = {"temperature": "K", "specific_humidity": "kg kg**-1",
         "u_component_of_wind": "m s**-1", "v_component_of_wind": "m s**-1",
         "geopotential": "m**2 s**-2", "vertical_velocity": "Pa s**-1"}
VARIABLES = SURFACE | {RAIN: "m"} | UPPER
LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)


def times(start, stop):
    """Half-open interval with 12 h cadence and endpoints on the same grid."""
    a, b = np.datetime64(start), np.datetime64(stop)
    for t in (a, b):
        if np.isnat(t) or t.astype("datetime64[h]") != t or t.astype("datetime64[h]").astype(int) % 12:
            raise ValueError("start and stop must be at 00 or 12 UTC")
    if b <= a:
        raise ValueError("stop must be later than start")
    return np.arange(a, b, np.timedelta64(12, "h"), dtype="datetime64[h]")


def channels():
    names = [*SURFACE, "total_precipitation_12hr"]
    units = [*SURFACE.values(), "m"]
    for variable, unit in UPPER.items():
        names.extend(f"{variable}_{p}" for p in LEVELS)
        units.extend([unit] * len(LEVELS))
    return names, units


class Archive:
    def __init__(self, columns=64):
        rows = columns // 2
        self.url = URL.replace("64x32", f"{columns}x{rows}")
        self.meta = json.loads(fetch(".zmetadata", None, self.url))["metadata"]
        self.lat = self.coordinate("latitude")
        self.lon = self.coordinate("longitude")
        self.levels = self.coordinate("level")
        size = 360 / columns
        np.testing.assert_allclose(self.lat, (np.arange(rows)+.5)*size-90, rtol=0, atol=1e-9)
        np.testing.assert_allclose(self.lon, np.arange(columns)*size, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(self.levels, LEVELS)
        if self.meta["time/.zattrs"]["units"] != "hours since 1959-01-01":
            raise ValueError("Unexpected time encoding")
        hours = self.coordinate("time")
        np.testing.assert_array_equal(hours, np.arange(len(hours))*6)
        self.dates = np.datetime64("1959-01-01T00") + hours.astype("timedelta64[h]")
        for key, unit in VARIABLES.items():
            desc, attrs = self.meta[key+"/.zarray"], self.meta[key+"/.zattrs"]
            dims = ["time"] + (["level"] if key in UPPER else []) + ["longitude", "latitude"]
            shape = [len(hours)] + ([len(LEVELS)] if key in UPPER else []) + [columns, rows]
            if (attrs["_ARRAY_DIMENSIONS"] != dims or attrs["units"] != unit
                    or desc["shape"] != shape or desc["dtype"] != "<f4"):
                raise ValueError(f"Unexpected dimensions or units for {key}")

    def coordinate(self, name):
        z = self.meta[name+"/.zarray"]
        n, step = z["shape"][0], z["chunks"][0]
        return np.concatenate([self.read(name, j) for j in range((n+step-1)//step)])[:n]

    def read(self, name, number):
        z = self.meta[name+"/.zarray"]
        if (z["zarr_format"] != 2 or z["filters"] or z["order"] != "C"
                or z["dtype"] not in ("<f4", "<f8", "<i8") or z["compressor"]["id"] != "blosc"
                or z["chunks"][1:] != z["shape"][1:]):
            raise ValueError(f"Unsupported Zarr encoding for {name}")
        key = f"{name}/{number}" + ".0" * (len(z["chunks"])-1)
        block = Blosc().decode(fetch(key, None, self.url))
        return np.frombuffer(block, dtype=z["dtype"]).reshape(z["chunks"])


def populate(src, dates, state, workers):
    idx = np.searchsorted(src.dates, dates)
    if (idx[0] == 0 or idx[-1] >= len(src.dates) or not np.array_equal(src.dates[idx], dates)
            or not np.all(np.diff(idx) == 2)):
        raise ValueError("ERA5 coverage including the preceding 6 h is required")
    # Rain must be loaded at 6 h granularity. At an exact chunk boundary its
    # first summand is the last frame of the preceding chunk, including at t0.
    rain_idx = np.arange(idx[0]-1, idx[-1]+1)
    rain = np.empty((len(rain_idx), len(src.lat), len(src.lon)), dtype=np.float32)
    tasks = []
    channel = 0
    for key in VARIABLES:
        n = src.meta[key+"/.zarray"]["chunks"][0]
        selected = rain_idx if key == RAIN else idx
        for j in range(selected[0]//n, selected[-1]//n+1):
            first = j*n
            start, stop = np.searchsorted(selected, [first, first+n])
            tasks.append((key, channel, j, slice(start, stop), selected[start:stop]-first))
        channel += len(LEVELS) if key in UPPER else 1

    def fill(job):
        key, c, j, target, source = job
        values = src.read(key, j)[source].swapaxes(-1, -2)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite ERA5 data in {key} chunk {j}")
        if key == RAIN:
            rain[target] = values
        elif key in UPPER:
            state[target, c:c+len(LEVELS)] = values
        else:
            state[target, c] = values

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(fill, tasks), 1):
            if i % 50 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} chunks", flush=True)
    np.add(rain[::2], rain[1::2], out=state[:, 4])


def load_ram(start="2018-01-01", stop="2021-01-01", workers=8):
    """Return (state, coords) entirely in memory using the same archive decoder."""
    dates = times(start, stop)
    names, units = channels()
    src = Archive()
    state = np.empty((len(dates), len(names), 32, 64), dtype=np.float32)
    populate(src, dates, state, workers)
    coords = dict(time=dates, lat=src.lat, lon=src.lon, levels=src.levels,
                  names=np.asarray(names), units=np.asarray(units))
    return state, coords


def build(out, start="2018-01-01", stop="2021-01-01", workers=8, columns=64):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dates = times(start, stop)
    names, units = channels()
    shape = (len(dates), len(names), columns // 2, columns)
    required = 4*int(np.prod(shape)) + dates.nbytes + 65536
    if shutil.disk_usage(out).free < required:
        raise OSError(f"Need at least {required} free bytes in {out} for {shape}")
    src = Archive(columns)
    tmp = out / "state.npy.partial"
    state = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
    populate(src, dates, state, workers)
    state.flush()
    del state
    metadata = out / "coords.npz.partial"
    with metadata.open("wb") as stream:
        np.savez(stream, time=dates, lat=src.lat, lon=src.lon, levels=src.levels, names=names, units=units)
    tmp.replace(out / "state.npy")
    metadata.replace(out / "coords.npz")
    print(out, shape, dates[0], dates[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", default="2018-01-01", help="Inclusive UTC date/time")
    p.add_argument("--stop", default="2021-01-01", help="Exclusive UTC date/time")
    p.add_argument("--columns", type=int, choices=(64, 128), default=64, help="Cells per latitude row")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    build(args.out, args.start, args.stop, args.workers, args.columns)
