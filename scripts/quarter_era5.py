"""Global ERA5 at 0.25 degrees. Assemble two analyses and a 12 h T2m label."""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numcodecs
import numpy as np

SOURCE = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
          "1959-2022-6h-1440x721.zarr")
TEMP = "2m_temperature"
FIELDS = {TEMP: "K", "10m_u_component_of_wind": "m s**-1",
          "10m_v_component_of_wind": "m s**-1", "mean_sea_level_pressure": "Pa"}


def inits():
    for year in (2020, 2019, 2017, 2018):
        months = (1, 4, 7, 10) if year >= 2019 else range(1, 13)
        for month in months:
            hour = 0 if month % 2 else 12
            yield np.datetime64(f"{year}-{month:02d}-06T{hour:02d}", "h")


def fetch(key):
    for attempt in range(5):
        try:
            with urlopen(f"{SOURCE}/{key}", timeout=60) as response:
                data = response.read()
                if response.status == 200 and len(data) == int(response.headers.get("Content-Length", len(data))):
                    return data
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt == 4:
                raise
        time.sleep(2**attempt)
    raise IOError(f"Incomplete response for {key}")


def main(out, workers):
    meta = json.loads(fetch(".zmetadata"))["metadata"]

    def read(name, index=0):
        z = meta[f"{name}/.zarray"]
        if (z["zarr_format"] != 2 or z["filters"] or z["order"] != "C"
                or z["compressor"]["id"] != "blosc" or z["dtype"] not in ("<i8", "<f4")):
            raise ValueError(f"Unexpected Zarr encoding for {name}")
        key = f"{name}/{index}" + ".0" * (len(z["chunks"]) - 1)
        block = numcodecs.Blosc().decode(fetch(key))
        return np.frombuffer(block, dtype=z["dtype"]).reshape(z["chunks"])

    for coord, unit in (("latitude", "degrees_north"), ("longitude", "degrees_east"),
                        ("time", "hours since 1959-01-01")):
        if meta[f"{coord}/.zattrs"]["units"] != unit:
            raise ValueError(f"Invalid {coord} units")
    lat, lon = read("latitude")[::-1], read("longitude")
    np.testing.assert_array_equal(lat, np.arange(721) * 0.25 - 90)
    np.testing.assert_array_equal(lon, np.arange(1440) * 0.25)
    z = meta["time/.zarray"]
    n, block = z["shape"][0], z["chunks"][0]
    hours = np.concatenate([read("time", i) for i in range((n+block-1)//block)])[:n]
    np.testing.assert_array_equal(hours, np.arange(n)*6)
    dates = np.datetime64("1959-01-01T00") + hours.astype("timedelta64[h]")
    for name, unit in FIELDS.items():
        attrs, z = meta[f"{name}/.zattrs"], meta[f"{name}/.zarray"]
        if (attrs["units"] != unit or attrs["_ARRAY_DIMENSIONS"] != ["time", "latitude", "longitude"]
                or z["dtype"] != "<f4" or z["chunks"] != [1, 721, 1440]
                or z["shape"] != [n, 721, 1440]):
            raise ValueError(f"Unexpected dimensions or units for {name}")

    def assemble(init):
        i = np.searchsorted(dates, init)
        expected = init + np.arange(-1, 2)*np.timedelta64(12, "h")
        np.testing.assert_array_equal(dates[i-2:i+3:2], expected)
        x = np.stack([read(TEMP, i-2)[0, ::-1], *[read(k, i)[0, ::-1] for k in FIELDS]])
        y = read(TEMP, i+2)[0, ::-1]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Missing values at {init}")
        buffer = io.BytesIO()
        np.savez_compressed(buffer, x=x, y=y, lat=lat, lon=lon, init=init)
        return buffer

    out.mkdir(parents=True, exist_ok=True)
    schedule = list(inits())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for init, buffer in zip(schedule, pool.map(assemble, schedule)):
            path = out / (str(init).replace("-", "") + ".npz")
            temp = path.with_suffix(".npz.partial")
            temp.write_bytes(buffer.getbuffer())
            temp.replace(path)
            print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/quarter/era"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    main(args.out, args.workers)
