"""Extract two ERA5 static fields on the native global 0.25 degree grid."""
import argparse
import json
from pathlib import Path

import numcodecs
import numpy as np

from quarter_era5 import fetch


def main(out):
    meta = json.loads(fetch(".zmetadata"))["metadata"]

    def read(key, units, dims):
        desc, attrs = meta[f"{key}/.zarray"], meta[f"{key}/.zattrs"]
        if (desc["zarr_format"] != 2 or desc["filters"] or desc["order"] != "C"
                or desc["shape"] != desc["chunks"] or desc["dtype"] != "<f4"
                or desc["compressor"]["id"] != "blosc" or attrs["units"] != units
                or attrs["_ARRAY_DIMENSIONS"] != dims):
            raise ValueError(f"Unexpected metadata for {key}")
        raw = fetch(f"{key}/" + ".".join("0" for _ in dims))
        array = np.frombuffer(numcodecs.Blosc().decode(raw), dtype="<f4").reshape(desc["shape"])
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {key}")
        return array

    lat = read("latitude", "degrees_north", ["latitude"])[::-1]
    lon = read("longitude", "degrees_east", ["longitude"])
    np.testing.assert_array_equal(lat, np.arange(721) * .25 - 90)
    np.testing.assert_array_equal(lon, np.arange(1440) * .25)
    dims = ["latitude", "longitude"]
    land = read("land_sea_mask", "(0 - 1)", dims)[::-1]
    geopotential = read("geopotential_at_surface", "m**2 s**-2", dims)[::-1]
    if not (land.shape == geopotential.shape == (len(lat), len(lon))):
        raise ValueError("Inconsistent ERA5 static field grid")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "static.npz.partial"
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, land=land, geopotential=geopotential, lat=lat, lon=lon)
    tmp.replace(out / "static.npz")
    print("land", land.min(), land.max(), "geopotential", geopotential.min(), geopotential.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/quarter/era"))
    main(parser.parse_args().out)
