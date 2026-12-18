"""The committed result tables must be consistent with each other and with CDC's published
figures. These tests read results/tables only; they do not need the BRFSS file."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
pytestmark = pytest.mark.skipif(not (TABLES / "policy_summary.csv").exists(), reason="run the pipeline first")


def read(name):
    return pd.read_csv(TABLES / name)


def test_file_reproduces_cdc_published_state_figures():
    check = read("validation_cdc_published.csv")
    reference = pd.read_csv(ROOT / "data" / "validation" / "cdc_brfss_2025_flu_shot_65plus.csv")
    assert len(check) == len(reference) == 50
    assert check["counts_match"].all()
    assert check["difference_points"].abs().max() <= 0.01
    assert (check["half_width"] - check["half_width_cdc"]).abs().max() <= 0.15
    assert np.allclose(reference["pct_yes"] + reference["pct_no"], 100, atol=0.011)


def test_sample_flow():
    flow = read("sample_flow.csv")
    assert flow["records"].is_monotonic_decreasing
    assert flow["weighted_adults"].iloc[1] == pytest.approx(flow["weighted_adults"].iloc[2])   # reweighting keeps the total


def test_risk_layer_matches_cdc_rates():
    age = read("age_summary.csv")
    assert np.allclose(age["cdc_hosp_rate_per_100k"], age["model_hosp_rate_per_100k"], rtol=1e-9)
    assert age["share_unvaccinated"].is_monotonic_decreasing
    assert age["hosp_prevented_per_100k_vaccinations"].is_monotonic_increasing


def test_rules_table_is_coherent():
    s = read("policy_summary.csv")
    base = s[s["policy"] == "untargeted"]
    assert np.allclose(base["relative_to_untargeted"], 1.0)
    for _, grp in s.groupby(["region", "budget_share", "outreach"]):
        g = grp.set_index("policy")["hosp_averted_per_100k_contacts"]
        assert g["registry"] >= g.max() - 1e-9
        assert g["least_vaccinated"] < g["untargeted"] < g["age65_first"] < g["highest_risk"]
        assert np.isclose(grp["budget_contacts"].nunique(), 1)
    text = s[s["outreach"] == "text_reminder"].set_index(["region", "budget_share", "policy"])
    trial = s[s["outreach"] == "reminder_trials"].set_index(["region", "budget_share", "policy"])
    ratio = trial["hosp_averted_per_100k_contacts"] / text["hosp_averted_per_100k_contacts"]
    assert np.allclose(ratio, ratio.iloc[0])            # the outreach effect scales every rule equally
    unv = s[(s["policy"] == "registry")]["unvaccinated_share_of_contacts"]
    assert np.allclose(unv, 1.0)


def test_uncertainty_intervals_bracket_the_base_case():
    s = read("policy_summary.csv").set_index(["region", "budget_share", "policy", "outreach"])
    u = read("uncertainty_summary.csv").set_index(["region", "budget_share", "policy", "outreach"])
    joined = u.join(s[["hosp_averted_per_100k_contacts", "relative_to_untargeted"]])
    assert (joined["hosp_per_100k_lo"] <= joined["hosp_averted_per_100k_contacts"]).all()
    assert (joined["hosp_averted_per_100k_contacts"] <= joined["hosp_per_100k_hi"]).all()
    rel = joined[joined.index.get_level_values("policy") != "untargeted"]
    assert (rel["relative_to_untargeted_lo"] <= rel["relative_to_untargeted"]).all()
    assert (rel["relative_to_untargeted"] <= rel["relative_to_untargeted_hi"]).all()
    assert (u["hosp_per_100k_sampling_hi"] - u["hosp_per_100k_sampling_lo"]
            <= u["hosp_per_100k_hi"] - u["hosp_per_100k_lo"]).all()
    best = read("uncertainty_best_rule.csv").groupby(["region", "budget_share"])["probability_best"].sum()
    assert np.allclose(best, 1.0)


def test_state_validation_tables():
    by_state = read("model_by_state.csv")
    assert by_state.groupby("model")["state"].nunique().eq(48).all()
    assert by_state["c_statistic"].between(0.55, 0.85).all()
    meta = read("model_meta.csv")
    assert (meta["prediction_lo"] <= meta["ci_lo"]).all() and (meta["ci_hi"] <= meta["prediction_hi"]).all()
    comparison = read("model_comparison.csv").set_index("model")["c_statistic"]
    assert comparison["mailing_list"] < comparison["health_plan"] < comparison["full_survey"]


def test_distribution_shares_add_up():
    dist = read("distribution.csv")
    for column in ["share_of_adults", "share_of_contacts", "share_of_hosp_averted", "share_of_preventable_hosp"]:
        totals = dist.groupby(["region", "policy", "group"])[column].sum()
        assert np.allclose(totals, 1.0), column
    parity = read("parity.csv")
    # Floors are applied to the predicted ranking but scored on what actually happened, so a floor
    # can move the realized result up by a hair; it must never produce a real gain.
    assert (parity["relative_to_no_floor"] <= 1.005).all()
    assert np.allclose(parity[parity["floor_strength"] == 0]["relative_to_no_floor"], 1.0)


def test_what_if_claims_in_the_report_hold():
    s = read("scenarios.csv").pivot(index="scenario", columns="policy", values="relative_to_untargeted")
    assert (s["least_vaccinated"] < 1).all()                      # worse than random in every what-if
    assert (s["highest_risk"] >= 0.98 * s["age65_first"]).all()    # risk rule never meaningfully behind the age rule
    assert (s["registry"] >= s[["highest_risk", "expected_benefit"]].max(axis=1)).all()
    half = s.loc["half_condition_gradient"]
    assert half["highest_risk"] > 1.3 * half["age65_first"]        # "well ahead" with half the gradient
    th = read("thresholds.csv").set_index(["policy", "compared_with"])["relative_effect_at_65plus_where_they_tie"]
    assert 0 < th[("age65_first", "untargeted")] < 0.5
