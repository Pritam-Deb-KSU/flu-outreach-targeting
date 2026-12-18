"""The survey estimator is checked against hand formulas, an independent loop implementation
and (when installed) the samplics package. All data here are made up for the tests."""

import numpy as np
import pandas as pd
import pytest

from flutarget.survey import Design, by_group


def make(n=900, strata=7, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"strata": rng.integers(0, strata, n), "wt": rng.uniform(0.5, 3.0, n)})
    f["psu"] = np.arange(n)
    f["y"] = (rng.random(n) < 0.3 + 0.05 * f["strata"]).astype(float)
    f["g"] = rng.integers(0, 3, n)
    return f


def loop_se(f, y, mask):
    """Linearized standard error of a domain mean, written the slow obvious way."""
    w = np.where(mask, f["wt"], 0.0)
    mean = np.sum(w * y) / w.sum()
    z = w * (y - mean) / w.sum()
    var = 0.0
    for _, idx in f.groupby("strata").indices.items():
        zh = z[idx]
        if len(zh) > 1:
            var += len(zh) / (len(zh) - 1) * np.sum((zh - zh.mean()) ** 2)
    return mean, np.sqrt(var)


def test_mean_is_the_weighted_mean():
    f = make()
    est = Design(f).mean(f["y"].to_numpy())
    assert est.value == pytest.approx(np.average(f["y"], weights=f["wt"]))
    assert est.n == len(f)


def test_one_stratum_equal_weights_gives_the_textbook_standard_error():
    rng = np.random.default_rng(1)
    y = rng.normal(size=500)
    f = pd.DataFrame({"strata": 1, "psu": np.arange(500), "wt": 2.0})
    est = Design(f).mean(y)
    assert est.se == pytest.approx(y.std(ddof=1) / np.sqrt(500))
    assert est.df == 499


def test_domain_estimate_matches_the_loop_implementation():
    f = make()
    y = f["y"].to_numpy()
    mask = (f["g"] == 1).to_numpy()
    est = Design(f).mean(y, mask, proportion=True)
    mean, se = loop_se(f, y, mask)
    assert est.value == pytest.approx(mean)
    assert est.se == pytest.approx(se)
    assert 0 < est.lo < est.value < est.hi < 1


def test_missing_outcomes_leave_the_domain():
    f = make()
    y = f["y"].to_numpy().copy()
    y[::5] = np.nan
    est = Design(f).mean(y)
    keep = ~np.isnan(y)
    assert est.value == pytest.approx(np.average(y[keep], weights=f["wt"][keep]))
    assert est.n == keep.sum()


def test_total_and_by_group():
    f = make()
    design = Design(f)
    total = design.total(f["y"].to_numpy())
    assert total.value == pytest.approx(np.sum(f["wt"] * f["y"]))
    table = by_group(design, f, "y", "g")
    assert len(table) == 3
    assert table["weighted_adults"].sum() == pytest.approx(f["wt"].sum())
    for _, row in table.iterrows():
        sub = f[f["g"] == row["level"]]
        assert row["estimate"] == pytest.approx(np.average(sub["y"], weights=sub["wt"]))


def test_a_stratum_with_one_unit_does_not_break_the_variance():
    f = make(60, 3)
    f.loc[0, "strata"] = 99
    est = Design(f).mean(f["y"].to_numpy())
    assert np.isfinite(est.se) and est.se > 0


def test_bootstrap_weights_keep_stratum_totals_when_weights_are_equal():
    f = make(400, 4)
    f["wt"] = 2.5
    design = Design(f)
    boot = design.bootstrap_weights(20, seed=3)
    assert boot.shape == (20, 400)
    for b in boot:
        got = pd.Series(b).groupby(f["strata"].to_numpy()).sum()
        want = f.groupby("strata")["wt"].sum()
        assert np.allclose(got.to_numpy(), want.to_numpy(), rtol=1e-5)


def test_bootstrap_standard_error_agrees_with_linearization():
    f = make(3000, 10, seed=5)
    design = Design(f)
    y = f["y"].to_numpy()
    boot = design.bootstrap_weights(600, seed=11).astype(float)
    means = (boot * y).sum(axis=1) / boot.sum(axis=1)
    assert means.std(ddof=1) == pytest.approx(design.mean(y).se, rel=0.10)
    assert means.mean() == pytest.approx(design.mean(y).value, abs=0.002)


def test_agrees_with_samplics():
    pytest.importorskip("samplics")
    from samplics.estimation import TaylorEstimator
    from samplics.utils.types import PopParam

    f = make(1200, 8, seed=9)
    est = Design(f).mean(f["y"].to_numpy())
    other = TaylorEstimator(PopParam.mean)
    other.estimate(y=f["y"], samp_weight=f["wt"], stratum=f["strata"], psu=f["psu"], remove_nan=True)
    assert est.value == pytest.approx(float(other.point_est))
    assert est.se == pytest.approx(float(other.stderror), rel=1e-6)
