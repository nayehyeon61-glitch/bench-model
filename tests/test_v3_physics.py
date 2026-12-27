"""Analytic checks for the supervised pressure-column penalties."""
import pytest
import torch

from aerofno.v3.physics import Physics


LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)


def fields():
    state = torch.zeros(2, 83, 2, 3, dtype=torch.float64)
    state[:, 1] = 100_000
    state[:, 4] = 0.002
    state[:, 5:18] = 270
    state[:, 18:31] = 0.002
    area = state.new_tensor([1, 2]).view(1, 1, 2, 1).expand(1, 1, 2, 3) / 9
    return state, area


def test_open_column_matches_changes_without_penalizing_reference_sources():
    ref, area = fields()
    previous = ref.clone()
    previous[:, 1] -= 500
    previous[:, 5:18] += 1
    previous[:, 18:31] *= 0.5
    losses = Physics(LEVELS)(previous, ref, ref, area)
    assert set(losses) == {"mass", "water", "energy", "hydrostatic"}
    assert all(value.item() == 0 for value in losses.values())


def test_pressure_area_integrated_before_squaring_each_member():
    ref, area = fields()
    pred = ref.clone()
    pred[0, 1, 1] += 150
    pred[1, 1, 1] -= 150
    assert Physics(LEVELS)(ref, pred, ref, area)["mass"].item() == pytest.approx(1)


def test_water_rain_units_and_sign():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 18:31] += 1e-4
    water = (1000 - 50) * 100 / 9.80665 * 1e-4
    fn = Physics(LEVELS)
    assert fn(ref, pred, ref, area)["water"].item() == pytest.approx((water / 10)**2)
    pred[:, 4] -= water / 1000
    assert fn(ref, pred, ref, area)["water"].item() < 1e-20


def test_constant_virtual_temperature_increment_hypsometric_thickness():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 5:18] += 1
    fn = Physics(LEVELS)
    assert fn(ref, pred, ref, area)["hydrostatic"].item() > 0
    p = ref.new_tensor(LEVELS)
    pred[:, 57:70] += (287.05 * (1 + 0.608 * 0.002) * (1000 / p).log())[:, None, None]
    assert fn(ref, pred, ref, area)["hydrostatic"].item() < 1e-20


def test_surface_mask_excludes_every_layer_touching_a_buried_level():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 17] += 3
    pred[:, 30] += 0.001
    pred[:, 43] += 6
    fn = Physics(LEVELS)
    ps = ref.new_full((2, 1, 2, 3), 98_000)
    assert all(v.item() == 0 for v in fn(ref, pred, ref, area, ps).values())
    assert fn(ref, pred, ref, area)["energy"].item() > 0
    with pytest.raises(ValueError):
        fn(ref, pred, ref, area, ps / 100)


def test_finite_prediction_gradient_and_detached_labels():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 31:44] = 5
    pred.requires_grad_()
    ref.requires_grad_()
    losses = Physics(LEVELS)(ref, pred, ref, area)
    sum(losses.values()).backward()
    assert pred.grad.isfinite().all() and pred.grad[:, 31:44].abs().sum() > 0
    assert ref.grad is None
