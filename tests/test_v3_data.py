"""Offline tests to run when the V3 model is ready for execution."""
import numpy as np
import pytest
import torch

from aerofno.v3.data import (Archive, LEVELS, REGIONS, channels, clock, load_grid,
                              make_grid, validate_coords)


def coords(h=4, w=8, poles=False):
    names, units = channels()
    return dict(time=np.datetime64("2020-02-28T00", "h") + np.arange(10)*np.timedelta64(12, "h"),
                lat=np.linspace(-90., 90., h) if poles else (np.arange(h) + .5) * 180 / h - 90,
                lon=np.arange(w) * 360. / w, levels=LEVELS, names=names, units=units)


@pytest.mark.parametrize("h,w,poles", [(32, 64, False), (128, 256, False), (721, 1440, True)])
def test_native_geometry_and_calendar(h, w, poles):
    info = coords(h, w, poles)
    time, lat, lon = validate_coords(info)
    assert (len(lat), len(lon)) == (h, w)
    phase = clock(time)
    assert phase.shape == (10, 8) and phase.dtype == torch.float32
    assert phase[:, 5].tolist() == [1., -1.] * 5
    np.testing.assert_allclose(phase[2, 1].item(), np.sin(2*np.pi*59/366), atol=1e-6)


def test_schema_and_cadence_are_strict():
    info = coords()
    for field in ("names", "units", "levels", "lat", "lon", "time"):
        wrong = dict(info)
        wrong[field] = info[field][::-1]
        with pytest.raises(ValueError):
            validate_coords(wrong)
    with pytest.raises(ValueError):
        validate_coords(dict(info, lon=np.linspace(0., 360., 8)))


def test_every_frame_of_window_stays_in_split_and_pressure_is_target_only(tmp_path):
    info = coords()
    np.savez(tmp_path / "coords.npz", **info)
    x = np.arange(10, dtype=np.float32)[:, None, None, None]
    np.save(tmp_path / "state.npy", np.broadcast_to(x, (10, 83, 4, 8)))
    np.save(tmp_path / "surface_pressure.npy", np.broadcast_to(x[:, 0] + 93000, (10, 4, 8)))
    archive = Archive(tmp_path)
    assert isinstance(archive.state, np.memmap)
    issues = archive.starts("2020-02-29", "2020-03-03", 2)
    np.testing.assert_array_equal(issues, [3, 4, 5])
    states, phases, pressure = archive.batch(issues[[0, -1]], 2)
    assert states.shape == (2, 4, 83, 4, 8) and phases.shape == (2, 4, 8)
    assert states[:, :, 0, 0, 0].tolist() == [[2., 3., 4., 5.], [4., 5., 6., 7.]]
    assert pressure.shape == (2, 2, 1, 4, 8)
    assert pressure[:, :, 0, 0, 0].tolist() == [[93004., 93005.], [93006., 93007.]]
    assert archive.batch([9], 0)[2] is None
    for invalid in ([0], [7, 8], [-1], [], [2.5]):
        with pytest.raises(ValueError):
            archive.batch(invalid, 2)


def test_quarter_aggregation_covers_seam_and_preserves_spherical_land_integral(tmp_path):
    src = coords(9, 16, True)
    dst = coords(4, 8)
    y, x = src["lat"], src["lon"]
    fraction = np.zeros((9, 16), dtype=np.float32)
    fraction[:3, -1] = 1
    np.savez(tmp_path / "static.npz", lat=y, lon=x, land=fraction,
             geopotential=np.full_like(fraction, 9.80665 * 1800))
    np.savez(tmp_path / "regions.npz", lat=y, lon=x, names=REGIONS,
             land_id=np.zeros_like(fraction, dtype=int), sea_id=np.full_like(fraction, 7, dtype=int))
    static, regions = make_grid(tmp_path, dst["lat"], dst["lon"])
    assert static.shape == (6, 4, 8)
    assert regions.shape == (4, 8, 12)
    assert static[4, 0, 0] > 0 and static[4, 0, -1] > 0
    np.testing.assert_allclose(static[5], 1., atol=1e-6)

    def integral(field, lat):
        edges = np.r_[-90., (lat[1:] + lat[:-1]) * .5, 90.]
        return field.mean(1) @ np.diff(np.sin(np.deg2rad(edges)))

    np.testing.assert_allclose(integral(static[4], dst["lat"]), integral(fraction, y), atol=1e-7)
    path = tmp_path / "grid.npz"
    np.savez(path, lat=dst["lat"], lon=dst["lon"], static=static, regions=regions)
    loaded, routing = load_grid(path, dst["lat"], dst["lon"])
    assert torch.equal(loaded, torch.tensor(static)) and torch.equal(routing, torch.tensor(regions))
    with pytest.raises(ValueError):
        load_grid(path, y, x)
