"""Model utilities are checked on simulated data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from flutarget import model


def simulate(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < p).astype(float)
    w = rng.uniform(0.5, 2.0, n)
    return y, p, w


def test_performance_of_perfectly_calibrated_predictions():
    y, p, w = simulate()
    perf = model.performance(y, p, w)
    assert perf["calibration_slope"] == pytest.approx(1.0, abs=0.05)
    assert perf["calibration_in_the_large"] == pytest.approx(0.0, abs=0.05)
    assert perf["oe_ratio"] == pytest.approx(1.0, abs=0.02)
    assert perf["ici"] < 0.015
    assert 0.80 < perf["c_statistic"] < 0.88        # theory for uniform risks: 5/6


def test_performance_detects_overconfident_predictions():
    y, p, w = simulate()
    logit = np.log(p / (1 - p))
    extreme = 1 / (1 + np.exp(-2 * logit))           # twice as extreme as the truth
    perf = model.performance(y, extreme, w)
    assert perf["calibration_slope"] == pytest.approx(0.5, abs=0.03)
    assert perf["ici"] > 0.05


def test_weighted_logistic_agrees_with_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 2))
    y = (rng.random(3000) < 1 / (1 + np.exp(-(0.3 + x @ [0.8, -0.5])))).astype(float)
    w = rng.uniform(0.5, 2.0, 3000)
    design = np.column_stack([np.ones(3000), x])
    mine = model._weighted_logistic(design, y, w)
    ref = sm.GLM(y, design, family=sm.families.Binomial(), freq_weights=w).fit().params
    assert np.allclose(mine, ref, atol=1e-6)


def test_recalibration_recovers_a_known_distortion():
    y, p, w = simulate(40000, seed=3)
    logit = np.log(p / (1 - p))
    distorted = 1 / (1 + np.exp(-(0.7 + 1.6 * logit)))
    fixed = model.recalibrate(y, distorted, w)(distorted)
    perf = model.performance(y, fixed, w)
    assert perf["calibration_slope"] == pytest.approx(1.0, abs=0.02)
    assert abs(perf["observed"] - perf["expected"]) < 0.005


def test_weighted_quantile():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert model.weighted_quantile(values, np.ones(4), [1.0])[0] == 4.0
    heavy = model.weighted_quantile(values, np.array([1, 1, 1, 97.0]), [0.5])[0]
    assert heavy > 3.0


def toy_frame(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({name: 0 for name in set(sum(model.CATEGORICAL.values(), []) + sum(model.BINARY.values(), []))},
                     index=range(n))
    f["age5"] = rng.integers(0, 13, n)
    f["age_band"] = np.select([f["age5"] <= 5, f["age5"] <= 8, f["age5"] <= 10], [0, 1, 2], 3)
    f["female"] = rng.integers(0, 2, n)
    f["checkup"] = rng.integers(0, 5, n)
    f["insurance"] = rng.integers(0, 7, n)
    f["state"] = rng.integers(1, 6, n)
    f["wt"] = rng.uniform(0.5, 2.0, n)
    logit = 1.2 - 0.15 * f["age5"] + 0.5 * (f["checkup"] >= 3) + 0.3 * f["state"].eq(5)
    f["unvax"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return f


def test_design_matrix_is_stable_and_full_rank():
    f = toy_frame()
    for tier in model.TIERS:
        x, names = model.design_matrix(f, tier)
        assert x.shape == (len(f), len(names)) and len(set(names)) == len(names)
    x, names = model.design_matrix(f, "health_plan")
    varying = x[:, x.std(axis=0) > 0]
    assert np.linalg.matrix_rank(np.column_stack([np.ones(len(f)), varying])) == varying.shape[1] + 1
    assert "age5=12" in names and "age5=0" not in names          # first level is the reference


def test_leave_one_state_out_never_trains_on_the_scored_state():
    f = toy_frame()
    x = np.zeros((len(f), 1), dtype=np.float32)                   # no predictors: the model can only learn a mean
    p = model.leave_one_state_out(f, x)
    w = f["wt"] / f["wt"].mean()
    for s in f["state"].unique():
        others = f["state"] != s
        expected = np.average(f.loc[others, "unvax"], weights=w[others])
        assert p[(f["state"] == s).to_numpy()] == pytest.approx(expected, abs=2e-3)


def test_models_learn_the_signal():
    f = toy_frame(6000)
    x, _ = model.design_matrix(f, "health_plan")
    y, w = f["unvax"].to_numpy().astype(int), (f["wt"] / f["wt"].mean()).to_numpy()
    for fit in (model.fit_logistic, model.fit_boosting, model.fit_logistic_tuned):
        p = fit(x, y, w).predict_proba(x)[:, 1]
        assert model.performance(y, p, w)["c_statistic"] > 0.62


def test_random_effects_with_equal_variances_has_a_closed_form():
    y = np.array([0.10, 0.25, 0.05, 0.40, 0.30, 0.18, 0.22, 0.02])
    se = np.full(len(y), 0.05)
    out = model.random_effects(y, se)
    assert out["pooled"] == pytest.approx(y.mean())
    assert out["tau"] ** 2 == pytest.approx(max(0.0, y.var(ddof=1) - 0.05 ** 2), abs=1e-6)
    assert out["se"] == pytest.approx(y.std(ddof=1) / np.sqrt(len(y)), rel=1e-6)
    assert out["pi_lo"] < out["lo"] < out["pooled"] < out["hi"] < out["pi_hi"]


def test_random_effects_finds_no_heterogeneity_when_there_is_none():
    rng = np.random.default_rng(6)
    se = np.full(40, 0.2)
    out = model.random_effects(rng.normal(1.0, 0.2, 40) * 0 + 1.0 + rng.normal(0, 0.05, 40), se)
    assert out["tau"] == pytest.approx(0.0, abs=1e-4)
    assert out["i2"] == 0.0
