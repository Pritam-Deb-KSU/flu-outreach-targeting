"""Step 7. Draw the figures from the result tables. Titles are computed from the numbers."""

from __future__ import annotations

import json

import pandas as pd

from flutarget import config, plots, prep


def main() -> None:
    cfg = config.load()
    t, out = cfg["paths"]["tables"], cfg["paths"]["figures"]
    read = lambda name: pd.read_csv(t / name)
    summary, unc = read("policy_summary.csv"), read("uncertainty_summary.csv")
    head = float(cfg["decision"]["headline_budget"])
    state_name = prep.STATE_NAME[int(cfg["featured_state"])]
    abbr = prep.STATE_ABBR[int(cfg["featured_state"])]
    us = [r for r in summary["region"].unique() if r != state_name][0]
    n = json.loads((t / "data_provenance.json").read_text())["records_in_analysis"]
    src = f"Source: author's analysis of CDC BRFSS 2025 ({us}; {n:,} adults) and published CDC and trial evidence."

    pick = lambda frame, region, share: frame[(frame["region"] == region) & ((frame["budget_share"] - share).abs() < 1e-9)]
    b = pick(summary, us, head).query("outreach == 'text_reminder'")
    u = pick(unc, us, head).query("outreach == 'text_reminder'")
    rel = b.set_index("policy")["relative_to_untargeted"]
    least = "about half" if 0.45 <= rel["least_vaccinated"] <= 0.55 else f"{rel['least_vaccinated']:.1f} times"
    plots.fig_rules(
        b, u,
        f"Targeting by risk prevents about {rel['highest_risk']:.0f} times as many hospital stays as no targeting.\n"
        f"Targeting the least-vaccinated adults prevents {least} as many.",
        f"Flu hospital stays prevented when a program can contact {head:.0%} of adults with a text reminder, {us}.\n"
        "Bars: base case. Black lines: 95% uncertainty interval (season, vaccine match, risk gradient, sampling).",
        src, out / "fig1_rules_compared.png")

    age = read("age_summary.csv")
    ratio = age["hosp_prevented_per_100k_vaccinations"].iloc[-1] / age["hosp_prevented_per_100k_vaccinations"].iloc[0]
    plots.fig_why(
        age,
        f"Adults 75 and older are the most vaccinated, yet one more vaccination there prevents\n"
        f"{ratio:.0f} times as many hospital stays as one more among adults 18 to 49.",
        "Average flu season. 'Contacted' assumes a text reminder leads 2.8% of unvaccinated adults to vaccinate.",
        src, out / "fig2_why_risk_beats_coverage.png")

    real = b[b["policy"] != "registry"].set_index("policy")
    assert real["new_vaccinations_per_100k_contacts"].idxmax() == real["hosp_averted_per_100k_contacts"].idxmin() == "least_vaccinated"
    plots.fig_tradeoff(
        b, "Reminding the least-vaccinated adults first adds many more vaccinations than\n"
        "no targeting, but prevents the fewest hospital stays.",
        f"Each point is one targeting rule. A program contacts {head:.0%} of adults with a text reminder, {us}.",
        src, out / "fig3_coverage_versus_prevention.png")

    curves = read("policy_curves.csv")
    c = curves[curves["region"] == us]
    wide = c.pivot(index="share_contacted", columns="policy", values="hosp_averted_per_100k_adults_text")
    rivals = wide[["untargeted", "least_vaccinated", "age65_first", "priority_groups"]].max(axis=1)
    assert (wide["highest_risk"].iloc[1:] > rivals.iloc[1:]).all()
    plots.fig_curves(
        c, "Risk-based targeting stays ahead at every budget, from 1% to 50% of adults.",
        "Flu hospital stays prevented per 100,000 adults as outreach expands (text reminder, average season).\n"
        "'Risk x predicted unvaccinated' is not drawn because it lies on top of 'Highest risk first'.",
        src, out / "fig4_budget_curves.png")

    main_model = cfg["model"]["main"]
    by_state, meta = read("model_by_state.csv"), read("model_meta.csv")
    by_state, meta = by_state[by_state["model"] == main_model], meta[meta["model"] == main_model]
    m = meta.set_index("measure")
    plots.fig_states(
        by_state, meta, abbr,
        "A model trained on other states ranks adults about as well in nearly every state,\n"
        "but its average level is off in many of them.",
        f"Each state is scored by a model fitted without it. Lines: 95% intervals. Shaded: where a new state is expected to fall\n"
        f"(C-statistic {m.loc['c_statistic', 'prediction_lo']:.2f} to {m.loc['c_statistic', 'prediction_hi']:.2f}; "
        f"observed/predicted {m.loc['oe_ratio', 'prediction_lo']:.2f} to {m.loc['oe_ratio', 'prediction_hi']:.2f}). "
        f"Solid line: average across states. {state_name} in orange.",
        src, out / "fig5_state_by_state.png")

    learn = read("state_learning_curve.csv")
    cal = read("state_calibration.csv")
    ga = by_state[by_state["abbr"] == abbr].iloc[0]
    last = learn[learn["local_interviews"] == learn["local_interviews"].max()].set_index("model")["log_loss_mean"]
    verdict = ("is still behind the national model\nat" if last["local"] > last["national"] else
               "matches or beats the national model\nby")
    plots.fig_featured_state(
        cal, read("state_calibration_curve.csv"), learn,
        f"In {state_name}, a {state_name}-only model {verdict} {learn['local_interviews'].max():,} local interviews.",
        f"Left: the national model predicts {ga['expected']:.0%} unvaccinated; {state_name} is at {ga['observed']:.0%}. "
        f"Right: error on held-out {state_name} adults for\nthe national model, the same model with its level and slope "
        "refitted on local interviews, and a local-only model.",
        src, out / "fig6_featured_state_model.png")

    contacts = cfg["decision"]["georgia_contacts"][1]
    sb = summary[(summary["region"] == state_name) & ((summary["budget_contacts"] - contacts).abs() < 1)]
    su = unc[(unc["region"] == state_name) & ((unc["budget_contacts"] - contacts).abs() < 1)]
    tb = sb.query("outreach == 'text_reminder'").set_index("policy")["hosp_averted"]
    plots.fig_state_budget(
        sb, su,
        [("text_reminder", "Text reminder\n(+2.0 points; 2022 megastudy)"),
         ("reminder_trials", "Average of reminder trials\n(+9 points; Cochrane review)")],
        f"In {state_name}, {contacts:,} reminders prevent about {tb['highest_risk']:.0f} hospital stays if they go to "
        f"the\nhighest-risk adults, and about {tb['untargeted']:.0f} if they go out at random.",
        "Base case (average season) with 95% uncertainty intervals. The two panels use two published\n"
        "estimates of how well reminders work.",
        src, out / "fig7_featured_state_budget.png")

    dist = read("distribution.csv")
    d = dist[(dist["region"] == us) & (dist["policy"] == "highest_risk")].set_index(["group", "level"])
    more = lambda g, lvl: d.loc[(g, lvl), "share_of_contacts"] > d.loc[(g, lvl), "share_of_adults"]
    assert more("income3", 1) and more("urban", 2) and not more("raceeth", 5) and not more("raceeth", 3)
    plots.fig_reach(
        dist, [us, state_name],
        "Risk-based targeting reaches more low-income and rural adults than their\n"
        "share of the population, and fewer Hispanic and Asian adults.",
        f"It follows age and chronic illness. Share of contacts going to each group when {head:.0%} of adults are contacted.",
        src, out / "fig8_who_is_reached.png")

    scen = read("scenarios.csv")
    seasons = scen[scen["scenario"].str.startswith("season_")].pivot(index="scenario", columns="policy",
                                                                     values="relative_to_untargeted")
    assert ((seasons["least_vaccinated"] < 1) & (seasons["age65_first"] > 1)
            & (seasons["highest_risk"] > seasons["age65_first"]) & (seasons["registry"] > seasons["highest_risk"])).all()
    plots.fig_seasons(
        scen, f"The ordering of the rules is the same in all {len(seasons)} past seasons tested.",
        f"Each row applies one season's CDC hospitalization rates by age. {head:.0%} of adults contacted, {us}.",
        src, out / "fig9_season_by_season.png")
    print("figures written to", out)


if __name__ == "__main__":
    main()
