"""Offline contracts for the fitted linear first guess."""
import math

import numpy as np
import pytest
import torch

from aerofno.v3.codec import area_weights
from aerofno.v3.data import Archive, C, LEVELS, channels
from aerofno.v3.propagator import Propagator, canonical, fit


def test_features_invert_inside_the_truncation_and_measure_the_sphere():
    lat = (np.arange(32) + .5) * 180 / 32 - 90
    tool = Propagator(lat, 64, 6, 3)
    features = torch.randn(2, C * 49, generator=torch.Generator().manual_seed(0))
    fields = tool.fields(features)
    assert fields.shape == (2, C, 32, 64)
    torch.testing.assert_close(tool.features(fields), features, rtol=1e-4, atol=1e-4)
    # Parseval: the squared features of one variable integrate its squared field.
    integral = 4 * math.pi * (fields.square() * area_weights(lat, 64)).sum((-2, -1))
    torch.testing.assert_close(features.unflatten(1, (C, 49)).square().sum(-1), integral, rtol=2e-2, atol=0)
    with pytest.raises(ValueError):
        Propagator(lat, 64, 32, 3)
    with pytest.raises(ValueError):
        Propagator(lat, 64, 6, 0)


def test_operator_replaces_damped_persistence_inside_the_span_only():
    lat = (np.arange(16) + .5) * 180 / 16 - 90
    tool = Propagator(lat, 32, 3, 4)
    rng = torch.Generator().manual_seed(1)
    rho = torch.rand(C, 1, 1, generator=rng) * .8 + .1
    zero = torch.zeros(1, C, 16, 32)
    state = tool.fields(torch.randn(1, C * 16, generator=rng))
    # A new module is the zero operator with no modes: nothing changes.
    assert not tool(state, zero, rho).any()
    basis = torch.linalg.qr(torch.randn(C * 16, 4, generator=rng))[0]
    scale = torch.rand(4, generator=rng) + .5
    operator = torch.randn(8, 4, generator=rng) * .4
    for name, value in (("modes", basis), ("feature_scale", scale), ("operator", operator)):
        getattr(tool, name).copy_(value)
    old = tool.fields(torch.randn(1, C * 16, generator=rng))
    damping = rho.flatten().repeat_interleave(16)

    def forecast(now):
        inputs = torch.cat((tool.features(now) @ basis, tool.features(old) @ basis), 1) / scale.repeat(2)
        return (inputs @ operator) * scale

    # A state inside the span: the first guess is the operator's forecast and nothing else.
    inside = tool.fields((torch.randn(1, 4, generator=rng) @ basis.T))
    guess = rho * inside + tool(inside, old, rho)
    torch.testing.assert_close(tool.features(guess), forecast(inside) @ basis.T, rtol=1e-3, atol=1e-4)
    # Any state: its part outside the span is still damped by rho, variable by variable.
    coefficients = tool.features(state)
    outside = coefficients - (coefficients @ basis) @ basis.T
    guess = rho * state + tool(state, old, rho)
    torch.testing.assert_close(tool.features(guess), forecast(state) @ basis.T + damping * outside,
                               rtol=1e-3, atol=1e-4)
    assert (damping * outside).abs().max() > .1
    # The earlier state enters only through the operator.
    shifted = tool(state, old + tool.fields(basis[:, :1].T), rho) - tool(state, old, rho)
    torch.testing.assert_close(tool.features(shifted) @ basis, operator[4:5] / scale[0] * scale,
                               rtol=1e-3, atol=1e-4)


def test_canonical_fit_is_least_squares_at_full_rank_and_shrinks_otherwise():
    rng = torch.Generator().manual_seed(2)
    inputs = torch.randn(400, 6, generator=rng, dtype=torch.float64)
    truth = torch.randn(6, 3, generator=rng, dtype=torch.float64)
    targets = inputs @ truth + .1 * torch.randn(400, 3, generator=rng, dtype=torch.float64)
    left, values, right = canonical(inputs, targets, 0.)
    torch.testing.assert_close((left * values) @ right, torch.linalg.lstsq(inputs, targets).solution)
    assert (values[:-1] >= values[1:]).all() and values[0] <= 1 + 1e-9
    full = lambda parts: (parts[0] * parts[1]) @ parts[2]
    assert torch.linalg.matrix_norm(full(canonical(inputs, targets, 1.))) < torch.linalg.matrix_norm(full((left, values, right)))
    one = (left[:, :1] * values[:1]) @ right[:1]
    assert torch.linalg.matrix_rank(one) == 1
    with pytest.raises(ValueError, match="Singular"):
        canonical(torch.cat((inputs, inputs), 1), targets, 0.)


def test_fit_finds_rotating_modes_and_reads_its_spread_out_of_sample(tmp_path):
    """Three damped rotations hidden in 83 fields: persistence fails, the fit reaches the noise floor."""
    rng = np.random.default_rng(7)
    h, w, n, degree = 8, 16, 1500, 3
    lat = (np.arange(h) + .5) * 180 / h - 90
    lon = np.arange(w) * 360 / w
    time = np.datetime64("2018-01-01T00", "h") + np.arange(n) * np.timedelta64(12, "h")
    names, units = channels()
    np.savez(tmp_path / "coords.npz", time=time, names=names, units=units, levels=LEVELS, lat=lat, lon=lon)
    tool = Propagator(lat, w, degree, 10)
    patterns = tool.fields(torch.from_numpy(rng.normal(size=(6, C * 16))).float()).double().numpy()
    damping, innovation, grain = .97, .25, .02
    step = np.zeros((6, 6))
    for j, angle in enumerate((.5, .8, 1.1)):
        c, s = damping * np.cos(angle), damping * np.sin(angle)
        step[2*j:2*j+2, 2*j:2*j+2] = [[c, -s], [s, c]]
    latent = np.zeros((n, 6))
    latent[0] = rng.normal(size=6) * innovation / np.sqrt(1 - damping**2)
    for t in range(1, n):
        latent[t] = step @ latent[t-1] + innovation * rng.normal(size=6)
    anomaly = np.einsum("tj,jchw->tchw", latent, patterns) + grain * rng.normal(size=(n, C, h, w))
    encoded = 8. + .3 * anomaly  # Keeps the square-root channels positive.
    state = encoded.copy()
    for block in (slice(4, 5), slice(18, 31)):
        state[:, block] = encoded[:, block] ** 2 / 1000
    np.save(tmp_path / "state.npy", state.astype(np.float32))
    archive = Archive(tmp_path)
    ids = archive.starts(time[0], time[-1] + np.timedelta64(12, "h"), 1)
    area = area_weights(lat, w)[0, 0].double().numpy()
    lagged = (anomaly[1:] * anomaly[:-1] * area).sum((-2, -1)).mean(0)
    rho = lagged / (anomaly ** 2 * area).sum((-2, -1)).mean(0)
    stats = dict(background=torch.full((C, 1, 1), 8.), scale=torch.full((C, 1, 1), .3),
                 rho=torch.from_numpy(rho).float()[:, None, None])
    fitted, report = fit(archive, ids, stats, degree, 10, 5000)
    assert fitted["modes"].shape == (C * 16, 10) and fitted["operator"].shape == (20, 10)
    assert fitted["spread"].shape == (C, 1, 1)
    assert report["rank"] >= 6 and report["radius"] < 1
    assert report["fitted_starts"] + report["selection_starts"] <= len(ids) - 28 + 1
    assert report["heldout_feature_error"] < .2 * report["heldout_error_without_operator"]
    # What no forecast can know: the innovation of the six modes and the white grain,
    # which the damped persistence outside the modes carries over once more.
    floor = np.sqrt(innovation**2 * (patterns**2 * area).sum((-2, -1)).sum(0) + grain**2 * (1 + rho**2))
    spread = fitted["spread"].flatten().numpy()
    np.testing.assert_allclose(spread, floor, rtol=.12)
    ratio = np.asarray(report["spread_over_damped_persistence"])
    assert ratio.shape == (C,) and ratio.max() < .75
    with pytest.raises(ValueError, match="Too few"):
        fit(archive, ids[:200], stats, degree, 400, 5000)
