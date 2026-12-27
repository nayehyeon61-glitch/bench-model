"""Analytic checks for the scored pressure-column diagnostics."""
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


def one(state):
    """A single-member ensemble [B,1,83,H,W]."""
    return state[:, None]


def test_exact_forecast_scores_zero_whatever_the_reference_state():
    ref, area = fields()
    losses = Physics(LEVELS)(one(ref), ref, area)
    assert set(losses) == {"mass", "water", "energy", "hydrostatic"}
    assert all(value.item() == 0 for value in losses.values())


def test_pressure_is_area_integrated_before_scoring_each_case():
    ref, area = fields()
    pred = ref.clone()
    pred[0, 1, 1] += 150
    pred[1, 1, 1] -= 150
    # Two thirds of the area moves by 150 Pa, so each global mean moves by 100 Pa.
    assert Physics(LEVELS)(one(pred), ref, area)["mass"].item() == pytest.approx(1)


def test_water_rain_units_and_sign():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 18:31] += 1e-4
    water = (1000 - 50) * 100 / 9.80665 * 1e-4
    fn = Physics(LEVELS)
    assert fn(one(pred), ref, area)["water"].item() == pytest.approx(water / 10)
    pred[:, 4] -= water / 1000
    assert fn(one(pred), ref, area)["water"].item() < 1e-10


def test_constant_virtual_temperature_increment_hypsometric_thickness():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 5:18] += 1
    fn = Physics(LEVELS)
    assert fn(one(pred), ref, area)["hydrostatic"].item() > 0
    p = ref.new_tensor(LEVELS)
    pred[:, 57:70] += (287.05 * (1 + 0.608 * 0.002) * (1000 / p).log())[:, None, None]
    assert fn(one(pred), ref, area)["hydrostatic"].item() < 1e-10


def test_surface_mask_excludes_every_layer_touching_a_buried_level():
    ref, area = fields()
    pred = ref.clone()
    pred[:, 17] += 3
    pred[:, 30] += 0.001
    pred[:, 43] += 6
    fn = Physics(LEVELS)
    ps = ref.new_full((2, 1, 2, 3), 98_000)
    assert all(v.item() == 0 for v in fn(one(pred), ref, area, ps).values())
    assert fn(one(pred), ref, area)["energy"].item() > 0
    with pytest.raises(ValueError):
        fn(one(pred), ref, area, ps / 100)


def test_spread_is_not_penalized_when_the_truth_is_one_of_the_draws():
    ref, area = fields()
    torch.manual_seed(3)
    fn = Physics(LEVELS)
    # Members and truth share one distribution of column water. The fair score
    # of such an ensemble equals that of any other exchangeable draw, while
    # a collapsed ensemble at the wrong value scores worse.
    shift = torch.randn(400, 9, dtype=torch.float64) * 1e-4
    states = ref[:1].expand(400, -1, -1, -1).clone()
    truth = states.clone()
    truth[:, 18:31] += shift[:, :1, None, None]
    members = states[:, None].expand(-1, 8, -1, -1, -1).clone()
    members[:, :, 18:31] += shift[:, 1:, None, None, None]
    calibrated = fn(members, truth, area)["water"]
    collapsed = fn(members.mean(1, keepdim=True).expand_as(members), truth, area)["water"]
    scale = (1000 - 50) * 100 / 9.80665 * 1e-4 / 10
    # E|X-Y| - E|X-X'|/2 for unit normals is 1/sqrt(pi), and E|Y - mean| is about sqrt(2/pi).
    assert calibrated.item() == pytest.approx(scale / torch.pi ** .5, rel=.1)
    assert collapsed.item() > 1.25 * calibrated.item()


def test_finite_prediction_gradient_and_detached_labels():
    ref, area = fields()
    pred = ref[:, None].repeat(1, 2, 1, 1, 1)
    pred[:, :, 31:44] = 5
    pred[:, 1, 5:18] += 1
    pred.requires_grad_()
    ref.requires_grad_()
    losses = Physics(LEVELS)(pred, ref, area)
    sum(losses.values()).backward()
    assert pred.grad.isfinite().all() and pred.grad[:, :, 31:44].abs().sum() > 0
    assert ref.grad is None
    with pytest.raises(ValueError):
        Physics(LEVELS)(pred[:, 0], ref, area)
