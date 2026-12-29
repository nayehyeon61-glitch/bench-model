"""Build native WeatherBench 2 ERA5 states for 00/12 UTC forecasts, on 64x32, 128x64 or 240x121 cells.

The fifth channel is the sum of two trailing six-hour accumulations, in metres.
The output is a NumPy memory-mappable [time,channel,latitude,longitude] array.
The 128x64 cells are only read by a dynamical core that starts from them. The
240x121 cells (1.5 degrees) include both poles.

An interrupted run continues where it stopped when it is started again with
the same arguments. On 1.5 degrees a year takes 7 GB on disk and a transfer
of about 11 GB.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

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
GRIDS = {64: "64x32_equiangular_conservative", 128: "128x64_equiangular_conservative",
         240: "240x121_equiangular_with_poles_conservative"}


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


def rows_of(columns):
    """Latitude rows of a grid. That of 1.5 degrees has one on each pole."""
    return columns // 2 + (columns == 240)


class Archive:
    def __init__(self, columns=64):
        rows = rows_of(columns)
        self.url = URL.replace(GRIDS[64], GRIDS[columns])
        self.meta = json.loads(fetch(".zmetadata", None, self.url))["metadata"]
        self.lat = self.coordinate("latitude")
        self.lon = self.coordinate("longitude")
        self.levels = self.coordinate("level")
        size = 360 / columns
        lat = np.arange(rows)*size-90 if rows % 2 else (np.arange(rows)+.5)*size-90
        np.testing.assert_allclose(self.lat, lat, rtol=0, atol=1e-9)
        np.testing.assert_allclose(self.lon, np.arange(columns)*size, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(self.levels, LEVELS)
        if self.meta["time/.zattrs"]["units"] != "hours since 1959-01-01":
            raise ValueError("Unexpected time encoding")
        hours = self.coordinate("time")
        # The archive of 1.5 degrees begins a day later than the others.
        np.testing.assert_array_equal(np.diff(hours), 6)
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


def populate(src, dates, state, workers, done=(), note=None):
    """Fill state [T,83,H,W]. Chunks named in `done` are there already. note(names) hears of finished ones."""
    idx = np.searchsorted(src.dates, dates)
    if (idx[0] == 0 or idx[-1] >= len(src.dates) or not np.array_equal(src.dates[idx], dates)
            or not np.all(np.diff(idx) == 2)):
        raise ValueError("ERA5 coverage including the preceding 6 h is required")
    tasks = []
    channel = 0
    for key in VARIABLES:
        n = src.meta[key+"/.zarray"]["chunks"][0]
        for j in range(idx[0]//n, idx[-1]//n+1):
            start, stop = np.searchsorted(idx, [j*n, (j+1)*n])
            if stop > start and f"{key} {j}" not in done:
                tasks.append((key, channel, j, slice(start, stop), idx[start:stop]-j*n))
        channel += len(LEVELS) if key in UPPER else 1

    def fill(job):
        key, c, j, target, source = job
        chunk = src.read(key, j)
        values = chunk[source]
        if key == RAIN:
            # Two sums over 6 h make one over 12 h. The first of them may be the last frame of the chunk before.
            before = chunk[source-1]
            if source[0] == 0:
                before[0] = src.read(key, j-1)[-1]
            values = before + values
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite ERA5 data in {key} chunk {j}")
        values = values.swapaxes(-1, -2)
        if key in UPPER:
            state[target, c:c+len(LEVELS)] = values
        else:
            state[target, c] = values
        return f"{key} {j}"

    began, fresh = time.monotonic(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, name in enumerate(pool.map(fill, tasks), 1):
            fresh.append(name)
            if i % 200 == 0 or i == len(tasks):
                if note is not None:
                    note(fresh)
                fresh = []
                left = (time.monotonic()-began)/i*(len(tasks)-i)/60
                print(f"{i}/{len(tasks)} chunks, about {left:.0f} min left", flush=True)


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
    shape = (len(dates), len(names), rows_of(columns), columns)
    if (out / "state.npy").exists() and (out / "coords.npz").exists():
        with np.load(out / "coords.npz", allow_pickle=False) as c:
            if np.array_equal(c["time"], dates) and len(c["lon"]) == columns:
                print(f"{out} is complete", flush=True)
                return
    tmp, journal = out / "state.npy.partial", out / "state.done"
    # The journal names the chunks that are safely in the partial file, below a line that says what the file is.
    title, done = f"{dates[0]} {dates[-1]} {columns}", set()
    if tmp.exists() and journal.exists():
        first, *lines = journal.read_text().splitlines()
        if first != title:
            raise ValueError(f"{tmp} belongs to another period or grid ({first}). Remove it to start over")
        done = set(lines)
    held = tmp.stat().st_blocks*512 if done else 0
    required = 4*int(np.prod(shape)) + dates.nbytes + 65536 - held
    if shutil.disk_usage(out).free < required:
        raise OSError(f"Need at least {required} free bytes in {out} for {shape}")
    src = Archive(columns)
    state = np.lib.format.open_memmap(tmp, mode="r+" if done else "w+", dtype=np.float32, shape=shape)
    if not done:
        journal.write_text(title + "\n")

    def note(finished):
        state.flush()
        with journal.open("a") as f:
            f.write("".join(name + "\n" for name in finished))

    populate(src, dates, state, workers, done, note)
    state.flush()
    del state
    metadata = out / "coords.npz.partial"
    with metadata.open("wb") as stream:
        np.savez(stream, time=dates, lat=src.lat, lon=src.lon, levels=src.levels, names=names, units=units)
    tmp.replace(out / "state.npy")
    metadata.replace(out / "coords.npz")
    journal.unlink()
    print(out, shape, dates[0], dates[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", default="2018-01-01", help="Inclusive UTC date/time")
    p.add_argument("--stop", default="2021-01-01", help="Exclusive UTC date/time")
    p.add_argument("--columns", type=int, choices=tuple(GRIDS), default=64, help="Cells per latitude row")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    build(args.out, args.start, args.stop, args.workers, args.columns)
