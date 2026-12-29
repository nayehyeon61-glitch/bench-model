"""Native 12-hour ERA5 archives and static geography for the V3 global model.

Only the geography builder pools cells. No atmospheric field is resampled.
state.npy uses [time, channel, latitude, longitude], float32 and SI units.
The rain channel is accumulation in metres during the preceding 12 hours.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch


LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
C = 5 + 6 * len(LEVELS)
REGIONS = ("Asia", "Europe", "Africa", "North America", "South America", "Oceania",
           "Antarctica", "Pacific", "Atlantic", "Indian", "Arctic", "Southern")
DT = np.timedelta64(12, "h")
RELIEF = 1800  # m, the unit of the surface height in the last field of the static geography
READERS = 4  # threads that read analyses for the fits while the numbers before them are worked on


def channels():
    names = ["2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind",
             "10m_v_component_of_wind", "total_precipitation_12hr"]
    units = ["K", "Pa", "m s**-1", "m s**-1", "m"]
    for var, unit in (("temperature", "K"), ("specific_humidity", "kg kg**-1"),
                      ("u_component_of_wind", "m s**-1"), ("v_component_of_wind", "m s**-1"),
                      ("geopotential", "m**2 s**-2"), ("vertical_velocity", "Pa s**-1")):
        names.extend(f"{var}_{level}" for level in LEVELS)
        units.extend([unit] * len(LEVELS))
    return names, units


def clock(times):
    """Eight known calendar terms, including leap years and the 00/12 UTC cycle."""
    raw = np.atleast_1d(np.asarray(times))
    if raw.dtype.kind != 'M':
        raw = raw.astype('datetime64[ns]')
    t = raw.astype("datetime64[h]")
    if (t.ndim != 1 or np.isnat(t).any() or not np.array_equal(raw, t)
            or (t.astype(np.int64) % 12).any()):
        raise ValueError("Expected 00/12 UTC times")
    y = t.astype("datetime64[Y]")
    angle = 2 * np.pi * ((t - y) / ((y + 1).astype("datetime64[h]") - y))
    sign = np.where(t.astype(np.int64) % 24 == 0, 1., -1.)
    s, c = np.sin(angle), np.cos(angle)
    features = np.stack((np.ones_like(s), s, c, np.sin(2 * angle), np.cos(2 * angle),
                         sign, s * sign, c * sign), axis=-1)
    return torch.from_numpy(features.astype(np.float32))


def _axes(lat, lon):
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if lat.ndim != 1 or lon.ndim != 1 or lat.size < 3 or lon.size < 4 or lon.size % 2:
        raise ValueError("Global grid requires 1-D latitude and even longitude count")
    centered = (np.arange(lat.size) + .5) * 180 / lat.size - 90
    poles = np.linspace(-90, 90, lat.size)
    same = lambda a, b: np.allclose(a, b, rtol=0, atol=2e-5)
    if not (same(lat, centered) or same(lat, poles)) or lat[0] < -90 or lat[-1] > 90:
        raise ValueError("Latitude must ascend south to north, centered or including both poles")
    if not same(lon, np.arange(lon.size) * 360 / lon.size):
        raise ValueError("Expected regularly spaced longitudes beginning at 0, excluding 360")
    return lat, lon


def validate_coords(coords):
    """Validate metadata for either a history pair or an entire training archive."""
    lat, lon = _axes(coords["lat"], coords["lon"])
    names, units = channels()
    for key, expected in (("levels", LEVELS), ("names", names), ("units", units)):
        if not np.array_equal(coords[key], expected):
            raise ValueError(f"Incorrect {key} or channel order")
    time = np.asarray(coords["time"])
    if (time.ndim != 1 or time.size < 2 or time.dtype != np.dtype("datetime64[h]")
            or np.isnat(time).any() or int(time[0].astype(np.int64)) % 12
            or not np.all(np.diff(time) == DT)):
        raise ValueError("Need consecutive datetime64[h] analyses at 00/12 UTC")
    return time, lat, lon


def _steps(n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 0 <= n <= 30:
        raise ValueError("Expected an integer number of steps from 0 to 30")
    return int(n)


class Archive:
    def __init__(self, root):
        root = Path(root)
        with np.load(root / "coords.npz", allow_pickle=False) as coords:
            self.time, self.lat, self.lon = validate_coords(coords)
        nt, h, w = len(self.time), len(self.lat), len(self.lon)
        self.state = np.load(root / "state.npy", mmap_mode="r", allow_pickle=False)
        if self.state.shape != (nt, C, h, w) or self.state.dtype != np.float32:
            raise ValueError("Expected float32 state.npy [T,83,H,W]")
        path = root / "surface_pressure.npy"
        self.surface = None
        if path.exists():
            self.surface = np.load(path, mmap_mode="r", allow_pickle=False)
            if self.surface.shape != (nt, h, w) or self.surface.dtype != np.float32:
                raise ValueError("Expected float32 surface_pressure.npy [T,H,W] in Pa")
        path = root / "outlook.npy"
        self.outlook = self.outlook_settings = None
        if path.exists():
            self.outlook = np.load(path, mmap_mode="r", allow_pickle=False)
            self.outlook_settings = json.loads((root / "outlook.json").read_text())
            if self.outlook.shape != self.state.shape or self.outlook.dtype != np.float32:
                raise ValueError("Expected float32 outlook.npy [T,83,H,W]")

    def starts(self, start, stop, steps):
        """Issue indices such that *all* history and targets lie in [start,stop)."""
        n = _steps(steps)
        a, b = np.datetime64(start), np.datetime64(stop)
        if np.isnat(a) or np.isnat(b) or b <= a:
            raise ValueError("Expected a nonempty half-open time interval")
        if a < self.time[0] or b > self.time[-1] + DT:
            raise ValueError("Requested split extends outside the supplied archive")
        left, right = self.time.searchsorted([a, b])
        return np.arange(left + 1, right - n, dtype=np.int64)

    def index(self, wanted):
        """Positions of the analyses at the times `wanted`. The archive must hold every one of them."""
        at = np.searchsorted(self.time, wanted)
        if (at >= len(self.time)).any() or not np.array_equal(self.time[at], wanted):
            raise ValueError("The archive lacks an analysis at a requested time")
        return at

    def stored_outlook(self, ids):
        """Forecasts of the dynamical core from the analyses `ids`, or None without them.

        aerofno.v3.dynamics writes them, so that the fits and the first step
        of a rollout need not run the core on the same analyses many times.
        """
        if self.outlook is None:
            return None
        x = self.outlook[np.atleast_1d(ids)]
        # A complete state has no channel of zeros: frames that nobody computed do.
        if not np.isfinite(x).all() or not x[:, 1].all():
            return None
        return torch.from_numpy(x)

    def batch(self, ids, steps):
        """Return physical states, calendar terms and optional target-only pressure.

        steps=0 reads only the two history states. Callers should stream long
        high-resolution windows by time slice when they exceed host memory.
        """
        n = _steps(steps)
        ids = np.atleast_1d(np.asarray(ids))
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or ids.min() < 1 or ids.max() >= len(self.time) - n):
            raise ValueError("Each index needs both history states and all requested targets")
        ix = ids.astype(np.int64)[:, None] + np.arange(-1, n + 1)
        x = self.state[ix]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite analysis or target")
        phases = clock(self.time[ix].ravel()).reshape(len(ids), n + 2, 8)
        pressure = None
        if n and self.surface is not None:
            ps = self.surface[ix[:, 2:]]
            if not np.isfinite(ps).all() or np.any(ps < 10000) or np.any(ps > 120000):
                raise ValueError("Target surface pressure must be in Pa")
            pressure = torch.from_numpy(ps).unsqueeze(2)
        return torch.from_numpy(x), phases, pressure


    def targets(self, ids):
        """The states [B,83,H,W] that verify a forecast, and their surface pressure [B,1,H,W] or None."""
        # Integer-array indexing makes a writable copy of just this valid time.
        x = self.state[ids]
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite target in archive')
        ps = None
        if self.surface is not None:
            p = self.surface[ids]
            if not np.isfinite(p).all() or p.min() < 10000 or p.max() > 120000:
                raise ValueError('Expected surface pressure in Pa')
            ps = torch.from_numpy(p).unsqueeze(1)
        return torch.from_numpy(x), ps


class Window:
    """All that one batch of rollouts reads: the two analyses of every start, its targets and the stored core forecast.

    With pin=True the tensors lie in page-locked memory. A GPU copies them
    from there while the processor goes on.
    """

    def __init__(self, archive, ids, steps, pin=False):
        self.ids = np.atleast_1d(np.asarray(ids))
        put = (lambda x: x if x is None else x.pin_memory()) if pin else (lambda x: x)
        self.pair = put(archive.batch(self.ids, 0)[0])
        self.outlook = put(archive.stored_outlook(self.ids))
        self.targets = [tuple(map(put, archive.targets(self.ids + k))) for k in range(1, _steps(steps) + 1)]


def read_ahead(jobs, count):
    """Yield the result of every callable in `jobs`, in order. Threads work on the next `count` of them meanwhile."""
    if count < 1:
        yield from (job() for job in jobs)
        return
    with ThreadPoolExecutor(count) as pool:
        waiting = deque()
        try:
            for job in jobs:
                waiting.append(pool.submit(job))
                if len(waiting) > count:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            for task in waiting:
                task.cancel()


def _geometry(static, regions, lat, lon):
    h, w = len(lat), len(lon)
    if static.shape != (6, h, w) or regions.shape != (h, w, 12):
        raise ValueError("Expected static[6,H,W] and regions[H,W,12]")
    if not np.isfinite(static).all() or not np.isfinite(regions).all():
        raise ValueError("Invalid geography")
    if (np.any(regions < 0) or not np.allclose(regions.sum(-1), 1., atol=1e-6)
            or not np.allclose(regions[..., :7].sum(-1), static[4], atol=1e-6)):
        raise ValueError("Regional fractions must sum to one and match the land fraction")


def load_grid(path, lat, lon):
    lat, lon = _axes(lat, lon)
    with np.load(path, allow_pickle=False) as z:
        if not (np.array_equal(z["lat"], lat) and np.array_equal(z["lon"], lon)):
            raise ValueError("Static geography and state coordinates must match exactly")
        if "region_names" in z and not np.array_equal(z["region_names"], REGIONS):
            raise ValueError("Unexpected continent/ocean order")
        static, regions = z["static"].astype(np.float32), z["regions"].astype(np.float32)
    _geometry(static, regions, lat, lon)
    return torch.from_numpy(static), torch.from_numpy(regions)


def load_relief(path):
    """Mean height of the surface in metres on cells of 1.4 degrees, or None if the file holds none."""
    with np.load(path, allow_pickle=False) as z:
        if "relief" not in z:
            return None
        relief = z["relief"].astype(np.float32)
    if relief.ndim != 2 or relief.shape[1] != 2 * relief.shape[0] or not np.isfinite(relief).all():
        raise ValueError("Expected finite relief[H,2H]")
    return torch.from_numpy(relief)


def _aggregate(x, src, dst, axis, periodic=False):
    """Area-average piecewise constant cells, including partial overlap at the seam."""
    if np.array_equal(src, dst):
        return x
    if len(dst) > len(src):
        raise ValueError("Supply geography at least as fine as the state grid")

    def edges(points):
        if periodic:
            return (np.arange(len(points) + 1) - .5) * (360 / len(points))
        return np.sin(np.deg2rad(np.r_[-90., (points[:-1] + points[1:]) * .5, 90.]))

    source, target = edges(src), edges(dst)
    data = np.moveaxis(x, axis, 0)
    pooled = np.empty((len(dst), *data.shape[1:]), dtype=np.float64)
    for j, (lo, hi) in enumerate(zip(target[:-1], target[1:])):
        weight = np.zeros(len(src))
        for shift in ((-360, 0, 360) if periodic else (0,)):
            width = np.minimum(hi, source[1:] + shift) - np.maximum(lo, source[:-1] + shift)
            weight += np.maximum(width, 0.)
        used = np.flatnonzero(weight)
        pooled[j] = np.einsum("i,i...->...", weight[used] / (hi - lo), data[used])
    return np.moveaxis(pooled, 0, axis)


def make_relief(source, rows=128):
    """Mean height of the surface in metres on a grid of `rows` equal rows, for a dynamical core that is finer than the state."""
    with np.load(Path(source) / "static.npz", allow_pickle=False) as z:
        height, sy, sx = z["geopotential"] / 9.80665, *_axes(z["lat"], z["lon"])
    size = 180 / rows
    height = _aggregate(height, sy, (np.arange(rows) + .5) * size - 90, 0)
    return _aggregate(height, sx, np.arange(2 * rows) * size, 1, periodic=True).astype(np.float32)


def make_grid(source, lat, lon):
    """Use the existing QuarterFNO land fraction, relief and regional indices."""
    lat, lon = _axes(lat, lon)
    source = Path(source)
    with np.load(source / "static.npz", allow_pickle=False) as z:
        sy, sx = _axes(z["lat"], z["lon"])
        dry, height = z["land"], z["geopotential"] / 9.80665
    with np.load(source / "regions.npz", allow_pickle=False) as z:
        if not (np.array_equal(sy, z["lat"]) and np.array_equal(sx, z["lon"])
                and np.array_equal(REGIONS, z["names"])):
            raise ValueError("QuarterFNO geography coordinates or region order differ")
        land, sea = z["land_id"], z["sea_id"]
    if any(x.shape != (len(sy), len(sx)) for x in (dry, height, land, sea)):
        raise ValueError("Source geography dimensions do not match")
    if (land.dtype.kind not in "iu" or sea.dtype.kind not in "iu"
            or land.min() < 0 or land.max() >= 7 or sea.min() < 7 or sea.max() >= 12):
        raise ValueError("Invalid source regional indices")
    if dry.min() < -1e-5 or dry.max() > 1 + 1e-5:
        raise ValueError("Invalid source land fraction")
    dry = dry.clip(0, 1)
    local = np.zeros((*dry.shape, 13), np.float32)
    np.put_along_axis(local, land[..., None], dry[..., None], axis=-1)
    np.put_along_axis(local, sea[..., None], 1 - dry[..., None], axis=-1)
    local[..., 12] = height / RELIEF
    local = _aggregate(local, sy, lat, 0)
    local = _aggregate(local, sx, lon, 1, periodic=True)
    regions = np.ascontiguousarray(local[..., :12], dtype=np.float32)
    y, x = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    static = np.stack((np.sin(y), np.cos(y), np.cos(x), np.sin(x),
                       regions[..., :7].sum(-1), local[..., 12])).astype(np.float32)
    _geometry(static, regions, lat, lon)
    return static, regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing coords.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("examples/quarter"))
    args = parser.parse_args()
    with np.load(args.data / "coords.npz", allow_pickle=False) as coords:
        _, lat, lon = validate_coords(coords)
    static, regions = make_grid(args.source, lat, lon)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, static=static, regions=regions, region_names=REGIONS, lat=lat, lon=lon,
                            relief=make_relief(args.source))


if __name__ == "__main__":
    main()
