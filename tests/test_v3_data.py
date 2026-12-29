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


def test_archive_index_needs_every_requested_time(tmp_path):
    info = coords()
    np.savez(tmp_path / "coords.npz", **info)
    np.save(tmp_path / "state.npy", np.zeros((10, 83, 4, 8), dtype=np.float32))
    archive = Archive(tmp_path)
    wanted = np.array([["2020-02-28T00", "2020-03-03T12"], ["2020-02-29T12", "2020-02-29T12"]], dtype="datetime64[h]")
    np.testing.assert_array_equal(archive.index(wanted), [[0, 9], [3, 3]])
    np.testing.assert_array_equal(archive.index(wanted.astype("datetime64[ns]")), [[0, 9], [3, 3]])
    # A time before the archive, after it or between two analyses has no analysis to verify against.
    for missing in ("2020-02-27T12", "2020-03-04T00", "2020-02-29T06"):
        with pytest.raises(ValueError, match="lacks"):
            archive.index(np.array([info["time"][2], np.datetime64(missing, "h")]))
    with pytest.raises(ValueError, match="lacks"):
        archive.index(np.array(["2020-02-29T00:30"], dtype="datetime64[m]"))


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


def test_harmonic_climatology_recovers_cycles_scale_and_lag(tmp_path):
    from aerofno.v3.codec import fit_stats, transform

    rng = np.random.default_rng(4)
    info = coords()
    n = 1461  # Two years of 00/12 UTC analyses.
    info["time"] = np.datetime64("2018-01-01T00", "h") + np.arange(n) * np.timedelta64(12, "h")
    np.savez(tmp_path / "coords.npz", **info)
    terms = clock(info["time"]).double().numpy()
    beta = rng.normal(size=(8, 83, 4, 8)) * .3
    beta[0] += 8.  # Keeps the square-root channels positive.
    scale = rng.uniform(.2, .6, size=(83, 1, 1))
    rho = rng.uniform(.3, .95, size=(83, 1, 1))
    noise = np.empty((n, 83, 4, 8))
    noise[0] = rng.normal(size=(83, 4, 8))
    for t in range(1, n):
        noise[t] = rho * noise[t-1] + np.sqrt(1 - rho**2) * rng.normal(size=(83, 4, 8))
    encoded = np.einsum("tf,fchw->tchw", terms, beta) + scale * noise
    state = encoded.copy()
    for block in (slice(4, 5), slice(18, 31)):
        state[:, block] = encoded[:, block] ** 2 / 1000
    np.save(tmp_path / "state.npy", state.astype(np.float32))
    archive = Archive(tmp_path)
    ids = archive.starts("2018-01-01", "2020-01-01", 1)

    stats = fit_stats(archive, ids, 700, harmonic=True)
    assert stats["background"].shape == (8, 83 * 4 * 8)
    assert stats["scale"].shape == stats["rho"].shape == (83, 1, 1)
    error = stats["background"].double().reshape(8, 83, 4, 8).numpy() - beta
    # Errors are sampling noise: largest for the most persistent channels.
    relative = error / scale
    assert np.sqrt(np.mean(relative ** 2)) < .12 and np.abs(relative).max() < 1.
    assert np.sqrt(np.mean(relative[:, rho[:, 0, 0] < .6] ** 2)) < .07
    np.testing.assert_allclose(stats["scale"].numpy(), scale, rtol=.1)
    np.testing.assert_allclose(stats["rho"].numpy(), rho, atol=.05)
    # The fitted background removes the cycles from the anomalies of a frame outside the sample.
    x = transform(torch.from_numpy(state[1000:1001]).float())
    anomaly = (x - (clock(info["time"][1000:1001]) @ stats["background"]).reshape(1, 83, 4, 8)) / stats["scale"]
    assert anomaly.abs().mean() < 1.1 and abs(anomaly.mean().item()) < .15

    flat = fit_stats(archive, ids, 700)
    assert flat["background"].shape == (83, 1, 1)
    assert (flat["scale"] > stats["scale"]).all()
    with pytest.raises(ValueError, match="full year"):
        fit_stats(archive, ids[:20], 20, harmonic=True)
