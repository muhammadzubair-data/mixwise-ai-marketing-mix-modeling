import numpy as np
import pandas as pd
import pytest

from mixwise.data import CHANNELS, TRUTH, adstock, generate, hill, holiday_flags, true_contributions
from mixwise.model import (_fit_coef, compare_plans, contribution_table, fit_mmm, marginal_response,
                           optimize_budget, plan_interval, plan_revenue, response)

CH = {k: f"spend_{k}" for k in CHANNELS}


@pytest.fixture(scope="module")
def demo():
    return generate()


@pytest.fixture(scope="module")
def model(demo):
    return fit_mmm(demo, CH, control_cols=["promo", "holiday"], n_boot=60)


# ---------------------------------------------------------------- transforms
def test_adstock_matches_recursion():
    x = np.array([100.0, 0, 0, 50, 0])
    assert np.allclose(adstock(x, 0.5), [100, 50, 25, 62.5, 31.25])
    assert np.allclose(adstock(x, 0.0), x)


def test_hill_half_saturation_and_bounds():
    assert hill(np.array([10.0]), 10.0)[0] == pytest.approx(0.5)
    v = hill(np.array([0.0, 1.0, 1e9]), 5.0)
    assert v[0] == 0 and 0 < v[1] < v[2] < 1


def test_holiday_flags_cover_black_friday_to_christmas():
    weeks = pd.date_range("2024-11-18", periods=7, freq="W-MON")
    flags = dict(zip(weeks.strftime("%m-%d"), holiday_flags(weeks)))
    assert flags["11-18"] == 0          # week before Black Friday (29 Nov 2024)
    assert flags["11-25"] == 1 and flags["12-23"] == 1
    assert flags["12-30"] == 0


def test_generator_is_reproducible_and_valid(demo):
    again = generate()
    pd.testing.assert_frame_equal(demo, again)
    assert len(demo) == 156 and demo["week"].diff().dt.days.dropna().eq(7).all()
    assert (demo.filter(like="spend_") >= 0).all().all()
    assert (demo["spend_video"] == 0).any(), "video is flighted, so it has dark weeks"


# ---------------------------------------------------------------- fitting
def test_constrained_fit_keeps_media_non_negative_and_matches_ols_when_unbound():
    rng = np.random.default_rng(0)
    n = 80
    C = np.column_stack([np.ones(n), rng.normal(size=n)])
    M = rng.random((n, 2))
    y = 3 + 2 * C[:, 1] + 5 * M[:, 0] - 4 * M[:, 1] + rng.normal(0, 0.01, n)
    coef = _fit_coef(np.hstack([C, M]), y, 2)
    assert coef[-1] == pytest.approx(0, abs=1e-9)          # negative effect clipped at 0
    y2 = 3 + 2 * C[:, 1] + 5 * M[:, 0] + 1 * M[:, 1]
    coef2 = _fit_coef(np.hstack([C, M]), y2, 2)
    ols, *_ = np.linalg.lstsq(np.hstack([C, M]), y2, rcond=None)
    assert np.allclose(coef2, ols, atol=1e-6)


def test_fit_decomposition_adds_up(model):
    total = model.base + model.media.sum(axis=1).to_numpy()
    assert np.allclose(total, model.fitted)
    assert (model.media.to_numpy() >= -1e-9).all()


def test_fit_quality_and_holdout_beats_baseline(model):
    assert model.metrics["r2"] > 0.9
    assert model.holdout["weeks"] == 26
    assert model.holdout["mape"] < model.holdout["baseline_mape"]


def test_recovers_decay_of_large_channels(model):
    for k in ("search", "video"):
        assert abs(model.params[k].decay - TRUTH.channels[k].decay) <= 0.1 + 1e-9


def test_true_roas_inside_interval_for_main_channels(demo, model):
    tc = true_contributions(demo)
    t = contribution_table(model).set_index("key")
    for k in ("search", "social", "video"):
        true_roas = tc[k] / t.loc[k, "spend"]
        assert t.loc[k, "roas_low"] <= true_roas <= t.loc[k, "roas_high"], k


def test_contribution_table_columns_and_intervals(model):
    t = contribution_table(model, dict(CHANNELS))
    assert list(t["channel"]) == list(CHANNELS.values())
    assert (t["roas_low"] <= t["roas"] + 1e-9).all() and (t["roas"] <= t["roas_high"] + 1e-9).all()
    assert t["share_of_revenue"].sum() < 1


def test_needs_enough_weeks(demo):
    with pytest.raises(ValueError, match="at least 40"):
        fit_mmm(demo.head(30), CH, n_boot=0)


def test_no_holdout_and_no_bootstrap(demo):
    m = fit_mmm(demo, CH, holdout_weeks=0, n_boot=0)
    assert m.holdout == {"weeks": 0}
    assert m.boot_params.shape == (0, len(CH), 3)
    lo, hi = plan_interval(m, m.reference_spend)
    assert lo == hi == pytest.approx(plan_revenue(m, m.reference_spend))


def test_channel_with_no_signal_gets_zero(demo):
    rng = np.random.default_rng(5)
    df = demo.copy()
    df["spend_noise"] = rng.uniform(1_000, 5_000, len(df))
    m = fit_mmm(df, CH | {"noise": "spend_noise"}, control_cols=["promo", "holiday"], n_boot=0)
    t = contribution_table(m).set_index("key")
    assert t.loc["noise", "contribution"] < 0.25 * t.loc["search", "contribution"]


# ---------------------------------------------------------------- planning
def test_response_is_concave_and_marginal_matches_derivative(model):
    k = "search"
    xs = np.linspace(0.0, 30_000, 7)
    r = response(model, k, xs)
    assert r[0] == 0 and np.all(np.diff(r) > 0) and np.all(np.diff(np.diff(r)) < 0)
    s, h = 12_000.0, 1.0
    numeric = (response(model, k, s + h) - response(model, k, s - h)) / (2 * h)
    assert marginal_response(model, k, s) == pytest.approx(float(numeric), rel=1e-4)


def test_optimizer_respects_budget_and_bounds_and_does_not_lose(model):
    cur = model.reference_spend
    total = sum(cur.values())
    bounds = {k: (0.5 * v, 1.5 * v) for k, v in cur.items()}
    plan = optimize_budget(model, total, bounds)
    assert sum(plan.values()) == pytest.approx(total, rel=1e-6)
    for k, (lo, hi) in bounds.items():
        assert lo - 1e-6 <= plan[k] <= hi + 1e-6
    assert plan_revenue(model, plan) >= plan_revenue(model, cur) - 1e-6


def test_optimizer_equalises_marginal_returns_for_interior_channels(model):
    cur = model.reference_spend
    total = sum(cur.values())
    bounds = {k: (0.0, 10 * total) for k in cur}
    plan = optimize_budget(model, total, bounds)
    interior = [k for k in plan if plan[k] > 1.0]
    mr = [marginal_response(model, k, plan[k]) for k in interior]
    assert max(mr) - min(mr) < 0.02 * max(mr)


def test_optimizer_rejects_impossible_budget(model):
    bounds = {k: (100.0, 200.0) for k in model.channels}
    with pytest.raises(ValueError, match="outside"):
        optimize_budget(model, 10.0, bounds)
    with pytest.raises(ValueError, match="min <= max"):
        optimize_budget(model, 500.0, {k: (5.0, 1.0) for k in model.channels})


def test_compare_plans_interval_brackets_point(model):
    cur = model.reference_spend
    plan = optimize_budget(model, sum(cur.values()), {k: (0.5 * v, 1.5 * v) for k, v in cur.items()})
    c = compare_plans(model, cur, plan)
    assert c["uplift_low"] <= c["uplift"] <= c["uplift_high"]
    assert c["current_spend"] == pytest.approx(c["proposed_spend"])
