"""Verification scores against explicit sums, and scorecard comparison."""
import math

import numpy as np
import pytest
import torch

from aerofno.v3.data import C, channels
from aerofno.v3.reference import cases
from aerofno.v3.scores import Scorecard, compare, crps, digest, headline, pair_sum, verify


def test_crps_estimators_match_explicit_pair_sums():
    torch.manual_seed(0)
    x = torch.randn(7, 3, 4, 5, dtype=torch.float64)
    y = torch.randn(3, 4, 5, dtype=torch.float64)
    pairs = (x[:, None] - x[None]).abs().sum((0, 1))
    torch.testing.assert_close(pair_sum(x), pairs)
    error = (x - y).abs().mean(0)
    torch.testing.assert_close(crps(x, y), error - pairs / (2 * 7 * 7))
    torch.testing.assert_close(crps(x, y, 1.), error - pairs / (2 * 7 * 6))
    almost = error - (1 - .05 / 7) * pairs / (2 * 7 * 6)
    torch.testing.assert_close(crps(x, y, .95), almost)
    torch.testing.assert_close(crps(x[:1], y), (x[0] - y).abs())
    with pytest.raises(ValueError):
        crps(x[:1], y, 1.)
    with pytest.raises(ValueError):
        crps(x, y, 1.5)


def test_fair_crps_of_a_calibrated_normal_ensemble_is_unbiased_for_any_size():
    torch.manual_seed(1)
    draws = torch.randn(9, 200_000, dtype=torch.float64)
    expected = 1 / math.sqrt(math.pi)
    for m in (2, 8):
        assert crps(draws[:m], draws[8], 1.).mean().item() == pytest.approx(expected, rel=.02)
    # The size-M score of GenCast equation E1 is larger by E|X-X'| / 2M.
    assert crps(draws[:2], draws[8]).mean().item() == pytest.approx(expected * 1.5, rel=.02)


def test_verify_returns_area_means_spread_and_a_flat_rank_histogram():
    torch.manual_seed(2)
    area = torch.tensor([1., 3.]).view(1, 1, 2, 1).expand(1, 1, 2, 500) / 2000
    x = torch.randn(9, 2, 2, 500)
    x[:, 1] *= 3
    truth = torch.randn(2, 2, 500)
    truth[1] *= 3
    out = verify(x, truth, area, torch.Generator().manual_seed(0))
    w = area[0].double()
    mean = x.double().mean(0)
    torch.testing.assert_close(out["mse"], ((mean - truth) ** 2 * w).sum((-2, -1)))
    torch.testing.assert_close(out["var"], (x.double().var(0) * w).sum((-2, -1)))
    torch.testing.assert_close(out["crps"], (crps(x.double(), truth.double()) * w).sum((-2, -1)))
    assert out["var"][1].item() == pytest.approx(9., rel=.1)
    assert out["rank"].shape == (2, 10)
    torch.testing.assert_close(out["rank"].sum(1), torch.ones(2, dtype=torch.float64))
    assert (out["rank"] - .1).abs().max() < .06
    # Ties, as for dry cells, spread over the tied ranks instead of piling up at one end.
    tied = verify(torch.zeros(4, 1, 2, 500), torch.zeros(1, 2, 500), area, torch.Generator().manual_seed(0))
    assert (tied["rank"] - .2).abs().max() < .06 and tied["crps"].item() == 0
    with pytest.raises(ValueError):
        verify(x[:1], truth, area)


def card(values, start="2020-01-01T00", label=""):
    init = np.datetime64(start, "h") + np.arange(values.shape[0]) * np.timedelta64(12, "h")
    out = Scorecard(init, [12, 24], 5, label)
    out.crps[:] = values
    out.mse[:] = values ** 2
    out.var[:] = values ** 2
    return out


def test_scorecard_round_trip_summary_and_paired_comparison(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 2, size=(40, 2, C))
    ours, ref = card(base * .9, label="a"), card(base[5:], "2020-01-03T12", "b")
    ours.crps[0, 0, 0] = np.nan
    ours.save(tmp_path / "a.npz")
    loaded = Scorecard.load(tmp_path / "a.npz")
    np.testing.assert_array_equal(loaded.crps, ours.crps)
    assert loaded.label == "a" and loaded.members == 5 and loaded.init.dtype == np.dtype("datetime64[h]")
    summary = loaded.summary()
    assert summary["crps"].shape == (2, C)
    np.testing.assert_allclose(summary["spread_skill"], math.sqrt(6 / 5))
    np.testing.assert_allclose(summary["crps"][0, 0], np.nanmean(ours.crps[:, 0, 0]))

    names = np.asarray(channels()[0])
    mask = headline(names)
    # 4 surface fields and 5 variables on 8 levels, as in the GenCast scorecard.
    assert mask.sum() == 4 + 5 * 8
    assert not mask[names == "total_precipitation_12hr"].any() and not mask[names == "vertical_velocity_500"].any()
    assert mask[names == "geopotential_500"].all() and not mask[names == "geopotential_400"].any()

    rows = compare(ours, ref)
    assert len(rows) == 2 * mask.sum() and {r["cases"] for r in rows} == {35}
    assert all(r["relative"] == pytest.approx(-.1) and r["p"] < 1e-6 for r in rows)
    result = digest(rows)
    assert result["better"] == 1 and result["significantly_better"] == 1 and result["significantly_worse"] == 0
    assert result["mean_relative"] == pytest.approx(-.1)
    assert len(compare(ours, ref, only_headline=False)) == 2 * C
    ours.fair[:] = 2 * ours.crps
    ref.fair[:] = ref.crps
    assert all(r["relative"] == pytest.approx(.8) for r in compare(ours, ref, field="fair"))
    with pytest.raises(ValueError):
        compare(ours, ref, field="mse")
    # Identical scores are no difference at all. The same nonzero difference in every case is certain.
    same = compare(ref, ref)
    assert all(r["relative"] == 0 and r["p"] == 1 for r in same)
    assert digest(same)["significantly_better"] == 0 and digest(same)["significantly_worse"] == 0
    shifted = card(np.full_like(base, 3.)), card(np.full_like(base, 2.))
    assert all(r["relative"] == .5 and r["p"] == 0 for r in compare(*shifted))
    # Noise without a mean difference is not significant on most targets.
    noisy = card(base * rng.uniform(.8, 1.2, size=base.shape))
    assert digest(compare(noisy, card(base)))["significantly_better"] < .15
    with pytest.raises(ValueError):
        compare(ours, card(base, "2021-01-01T00"))


def test_case_pattern_takes_blocks_of_consecutive_issue_times():
    times = np.datetime64("2020-01-01T00", "h") + np.arange(40) * np.timedelta64(12, "h")
    np.testing.assert_array_equal(cases(times, "2020-01-02T00", "2020-01-12T00", 8, 2), [2, 3, 10, 11, 18, 19])
    np.testing.assert_array_equal(cases(times, "2020-01-01T00", "2020-01-03T00"), [0, 1, 2, 3])
    with pytest.raises(ValueError):
        cases(times, "2020-01-01T00", "2020-01-03T00", 2, 3)


def test_climatological_ensemble_pools_the_same_dates_of_earlier_years(tmp_path):
    from types import SimpleNamespace

    from aerofno.v3 import climatology
    from aerofno.v3.data import LEVELS

    times = climatology.pool(np.datetime64("2020-02-29T12"), [2011, 2012], 1)
    assert [str(t) for t in times] == ["2011-02-27T12", "2011-02-28T12", "2011-03-01T12",
                                       "2012-02-27T12", "2012-02-28T12", "2012-02-29T12"]
    with pytest.raises(ValueError):
        climatology.pool(np.datetime64("2020-02-29T12"), [], 1)

    # Every state is a constant field that holds its own index, so the scores reveal which states were used.
    names, units = channels()
    time = np.datetime64("2018-12-28T00", "h") + np.arange(770) * np.timedelta64(12, "h")
    np.savez(tmp_path / "coords.npz", time=time, lat=(np.arange(4) + .5) * 45 - 90, lon=np.arange(8) * 45.,
             levels=LEVELS, names=names, units=units)
    state = np.lib.format.open_memmap(tmp_path / "state.npy", mode="w+", dtype=np.float32, shape=(770, C, 4, 8))
    state[:] = np.arange(770, dtype=np.float32)[:, None, None, None]
    state.flush()
    like = Scorecard(np.array(["2020-01-05T00", "2020-01-08T12"], dtype="datetime64[h]"), [12, 48], 3)
    like.save(tmp_path / "like.npz")
    args = SimpleNamespace(data=tmp_path, like=tmp_path / "like.npz", out=tmp_path / "out" / "card.npz",
                           first_year=2019, last_year=2019, window=1, label="climate")
    climatology.run(args)
    card_ = Scorecard.load(args.out)
    assert card_.members == 3 and card_.label == "climate" and np.array_equal(card_.init, like.init)
    for row, init in enumerate(like.init):
        for j, hours in enumerate((12, 48)):
            valid = init + np.timedelta64(hours, "h")
            truth = np.searchsorted(time, valid)
            # Same date and hour one year earlier is 730 states back, and a day is two states.
            pooled = truth - 730 + np.array([-2, 0, 2])
            np.testing.assert_allclose(card_.mse[row, j], (pooled.mean() - truth) ** 2)
            np.testing.assert_allclose(card_.var[row, j], pooled.var(ddof=1))
            np.testing.assert_allclose(card_.crps[row, j], np.abs(pooled - truth).mean()
                                       - np.abs(pooled[:, None] - pooled).sum() / (2 * 9))
    # A pool that reaches the issue time would use information that a forecaster does not have.
    args.first_year = args.last_year = 2020
    with pytest.raises(ValueError, match="precede"):
        climatology.run(args)
    args.first_year = args.last_year = 2017
    with pytest.raises(ValueError, match="lacks"):
        climatology.run(args)
