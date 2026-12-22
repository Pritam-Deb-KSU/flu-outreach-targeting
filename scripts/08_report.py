"""Step 8. Write RESULTS.md (plain language, every number read from results/tables) and refresh
the headline block in README.md."""

from __future__ import annotations

import json
import re

import pandas as pd

from flutarget import config, decision, prep

RULE = {
    "untargeted": "No targeting (random)",
    "least_vaccinated": "Least likely to be vaccinated first (prediction model)",
    "age65_first": "Age 65 and older first",
    "priority_groups": "Age 65+ or a chronic condition first",
    "highest_risk": "Highest hospitalization risk first (age and number of conditions)",
    "expected_benefit": "Risk x predicted chance of being unvaccinated (adds the model)",
    "registry": "Risk x known vaccination status (needs complete records)",
}


def table(frame: pd.DataFrame, columns: dict) -> str:
    """Markdown table. `columns` maps a column name to (header, format function)."""
    head = "| " + " | ".join(h for h, _ in columns.values()) + " |"
    rule = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(columns))) + "|"
    body = ["| " + " | ".join(fmt(row[c]) for c, (_, fmt) in columns.items()) + " |" for _, row in frame.iterrows()]
    return "\n".join([head, rule] + body)


text = str
one = lambda v: f"{v:,.1f}"
two = lambda v: f"{v:.2f}"
whole = lambda v: f"{v:,.0f}"
pct = lambda v: f"{100 * v:.1f}%"
pct0 = lambda v: f"{100 * v:.0f}%"
times = lambda v: f"{v:.1f}x"
money = lambda v: f"${v:,.2f}"


def main() -> None:
    cfg = config.load()
    t = cfg["paths"]["tables"]
    read = lambda name: pd.read_csv(t / name)
    prov = json.loads((t / "data_provenance.json").read_text())
    summary, unc = read("policy_summary.csv"), read("uncertainty_summary.csv")
    comp, info = read("uncertainty_comparisons.csv"), read("information_value.csv")
    head = float(cfg["decision"]["headline_budget"])
    state = prep.STATE_NAME[int(cfg["featured_state"])]
    abbr = prep.STATE_ABBR[int(cfg["featured_state"])]
    us = [r for r in summary["region"].unique() if r != state][0]
    main_model = cfg["model"]["main"]
    book = decision.load_evidence(cfg["paths"]["external"])
    d_text, d_trial = book.delta["text_reminder"], book.delta["reminder_trials"]

    def pick(frame, region, share, outreach="text_reminder"):
        out = frame[(frame["region"] == region) & ((frame["budget_share"] - share).abs() < 1e-9)]
        return out[out["outreach"] == outreach] if "outreach" in out else out

    b = pick(summary, us, head).set_index("policy")
    u = pick(unc, us, head).set_index("policy")
    c = pick(comp, us, head).set_index(["policy", "compared_with"])
    rel = b["relative_to_untargeted"]
    hosp = b["hosp_averted_per_100k_contacts"]
    shots = b["new_vaccinations_per_100k_contacts"]
    more_shots = shots["least_vaccinated"] / shots["untargeted"] - 1
    L = []
    add = L.append

    add("# Results\n")
    add(f"*Written by `scripts/08_report.py` from the tables in `results/tables/`. Numbers are for the {us} in "
        f"BRFSS 2025 unless a line says {state}. \"UI\" is a 95% uncertainty interval.*\n")

    # ------------------------------------------------------------------ short version
    add("## The short version\n")
    add("**Question.** A health department can afford to contact only some adults about the flu vaccine. "
        "Who should it contact first to prevent the most hospital stays?\n")
    lv, hr, eb, a65 = (c.loc[("least_vaccinated", "untargeted")], c.loc[("expected_benefit", "highest_risk")],
                       c.loc[("registry", "expected_benefit")], c.loc[("age65_first", "untargeted")])
    add(f"1. **Contacting the adults least likely to be vaccinated backfires.** It is the obvious use of a "
        f"prediction model, and it brings in {more_shots:.0%} more new vaccinations than contacting adults at random. "
        f"But it prevents only {rel['least_vaccinated']:.2f} "
        f"times as many hospital stays as contacting adults at random (UI {lv['ratio_lo']:.2f} to {lv['ratio_hi']:.2f}), "
        f"and it was worse than random in {1 - lv['probability_better']:.0%} of {cfg['decision']['draws']:,} "
        "uncertainty draws. The least-vaccinated adults are young, and young adults are rarely hospitalized for flu.")
    add(f"2. **Contacting the highest-risk adults first works.** Ranking adults by age and number of chronic "
        f"conditions prevents {rel['highest_risk']:.1f} times as many hospital stays as no targeting "
        f"(UI {u.loc['highest_risk', 'relative_to_untargeted_lo']:.1f} to {u.loc['highest_risk', 'relative_to_untargeted_hi']:.1f}). "
        f"An age-65 cut-off alone gets {rel['age65_first']:.1f} times (UI {a65['ratio_lo']:.1f} to {a65['ratio_hi']:.1f}).")
    add(f"3. **The prediction model adds almost nothing to the risk ranking.** Multiplying risk by the model's predicted "
        f"chance of being unvaccinated changes the result by {rel['expected_benefit'] / rel['highest_risk'] - 1:+.1%} "
        f"(ratio UI {hr['ratio_lo']:.2f} to {hr['ratio_hi']:.2f}). A model with every survey question adds "
        f"{info[(info.region == us) & ((info.budget_share - head).abs() < 1e-9) & (info.information == 'full_survey')]['relative_to_risk_only'].iloc[0] - 1:+.1%}.")
    add(f"4. **Vaccination records would add far more.** Knowing who is actually unvaccinated raises the result a further "
        f"{eb['ratio_median'] - 1:.0%} (UI {eb['ratio_lo'] - 1:.0%} to {eb['ratio_hi'] - 1:.0%}). For this decision, complete "
        "vaccination records are worth much more than a better prediction model.")
    add(f"5. **A reminder is a small intervention, so targeting decides whether it is worth sending.** With a text "
        f"reminder of the kind tested on 690,000 pharmacy customers (it raised vaccination by 2.0 points), "
        f"{hosp['highest_risk']:.1f} hospital stays are prevented per 100,000 adults contacted under risk "
        f"targeting, against {hosp['untargeted']:.1f} at random: one stay per about "
        f"{round(b.loc['highest_risk', 'contacts_per_hosp_averted'], -2):,.0f} contacts instead of one per about "
        f"{round(b.loc['untargeted', 'contacts_per_hosp_averted'], -2):,.0f}. Counting hospital costs only, and leaving out "
        f"the price of the dose, outreach breaks even if a contact costs less than "
        f"{money(b.loc['highest_risk', 'breakeven_price_per_contact'])} (risk targeting) or "
        f"{money(b.loc['untargeted', 'breakeven_price_per_contact'])} (random).")
    sb = summary[(summary.region == state) & (summary.outreach == "text_reminder")]
    contacts = cfg["decision"]["georgia_contacts"][1]
    g = sb[(sb.budget_contacts - contacts).abs() < 1].set_index("policy")
    gu = unc[(unc.region == state) & (unc.outreach == "text_reminder") & ((unc.budget_contacts - contacts).abs() < 1)].set_index("policy")
    by_state = read("model_by_state.csv")
    ga = by_state[(by_state.model == main_model) & (by_state.abbr == abbr)].iloc[0]
    lc0 = read("state_learning_curve.csv")
    at = int(min(1000, lc0.local_interviews.max()))
    dec = lc0[lc0.local_interviews == at].set_index("model")["hosp_averted_per_100k_contacts_mean"]
    spread = (dec.max() - dec.min()) / dec.max()
    matter = ("it makes no practical difference to who should be contacted" if spread <= 0.05 else
              f"the choice of model changes the hospital stays prevented by up to {spread:.0%}")
    pooled_c = read("model_meta.csv").query("model == @main_model and measure == 'c_statistic'")["pooled"].iloc[0]
    add(f"6. **{state}.** A model trained on the other states ranks {state} adults with a C-statistic of "
        f"{ga['c_statistic']:.2f} ({pooled_c:.2f} on average across states) and predicts {ga['expected']:.1%} unvaccinated "
        f"where {state} is at {ga['observed']:.1%}. That gap in level can be corrected with local data, and {matter}. With "
        f"{contacts:,} text reminders, risk targeting prevents about "
        f"{g.loc['highest_risk', 'hosp_averted']:.0f} hospital stays (UI {gu.loc['highest_risk', 'hosp_averted_lo']:.0f} to "
        f"{gu.loc['highest_risk', 'hosp_averted_hi']:.0f}) and random contact about {g.loc['untargeted', 'hosp_averted']:.0f} "
        f"(UI {gu.loc['untargeted', 'hosp_averted_lo']:.0f} to {gu.loc['untargeted', 'hosp_averted_hi']:.0f}).\n")
    add("![Rules compared](results/figures/fig1_rules_compared.png)\n")

    # ------------------------------------------------------------------ data
    add("## 1. The data, and a check against CDC's own numbers\n")
    flow = read("sample_flow.csv")
    add(table(flow, {"step": ("Step", text), "records": ("Respondents", whole), "weighted_adults": ("Adults represented", whole)}))
    v = read("validation_cdc_published.csv")
    add(f"\nCDC publishes, for every state, the share of adults 65 and older vaccinated against flu in the past year "
        f"from this same file. Recomputing it here reproduces CDC's respondent counts in {int(v['counts_match'].sum())} of "
        f"{len(v)} jurisdictions and CDC's percentages to within {v['difference_points'].abs().max():.3f} points "
        f"(CDC rounds to 0.01). The confidence-interval half-widths agree to within "
        f"{(v['half_width'] - v['half_width_cdc']).abs().max():.2f} points. "
        f"For {state}: CDC {v.set_index('abbr').loc[abbr, 'pct_yes_cdc']:.2f}%, this analysis "
        f"{v.set_index('abbr').loc[abbr, 'pct_yes']:.2f}%.\n")

    # ------------------------------------------------------------------ who is unvaccinated
    add("## 2. Who has not had a flu vaccine\n")
    cov = read("coverage_by_group.csv")
    wide = cov[cov["group"].isin(["all", "age_band", "conditions"])].copy()
    wide["ci"] = wide.apply(lambda r: f"{100 * r['estimate']:.1f}% ({100 * r['lo']:.1f} to {100 * r['hi']:.1f})", axis=1)
    piv = wide.pivot(index="label", columns="region", values="ci").reindex(wide[wide.region == us]["label"]).reset_index()
    add(table(piv, {"label": ("Group", text), us: (f"Not vaccinated, {us}", text), state: (f"Not vaccinated, {state}", text)}))
    add("\nShare of adults with no flu vaccine in the 12 months before the interview (95% confidence interval).\n")

    # ------------------------------------------------------------------ risk layer
    add("## 3. Why risk beats coverage\n")
    age = read("age_summary.csv")
    add(table(age, {"age_band": ("Age", text), "share_unvaccinated": ("Not vaccinated", pct0),
                    "cdc_hosp_rate_per_100k": ("Flu hospital stays per 100,000 (CDC, average season)", whole),
                    "hosp_prevented_per_100k_vaccinations": ("Stays prevented per 100,000 newly vaccinated", whole),
                    "new_vaccinations_per_100k_contacts_text": ("New vaccinations per 100,000 contacted", whole),
                    "hosp_prevented_per_100k_contacts_text": ("Stays prevented per 100,000 contacted", one)}))
    ratio = age["hosp_prevented_per_100k_vaccinations"].iloc[-1] / age["hosp_prevented_per_100k_vaccinations"].iloc[0]
    add(f"\nContacting 100,000 adults aged 18 to 49 produces the most new vaccinations, because most of them are "
        f"unvaccinated. But one more vaccination at 75 and older prevents {ratio:.0f} times as many hospital stays, so the "
        "same 100,000 contacts prevent far more there. Chronic conditions widen the gap further "
        "(`results/tables/risk_cells.csv`).\n")
    pc = read("plausibility_check.csv")
    within = bool((pc["model_share_of_stays_with_a_condition"] <= pc["flusurvnet_share_with_any_underlying_condition"]).all())
    seen = pc.drop_duplicates("flusurvnet_share_with_any_underlying_condition")["flusurvnet_share_with_any_underlying_condition"]
    add("A check on the borrowed risk gradient: the model puts "
        + ", ".join(f"{r['model_share_of_stays_with_a_condition']:.0%} (ages {r['age_band']})" for _, r in pc.iterrows())
        + " of flu hospital stays among adults with at least one of the six conditions. CDC's surveillance network "
        "reports that " + ", ".join(f"{v:.0%}" for v in seen) + " of hospitalized adults aged 18 to 49, 50 to 64 and 65 and "
        "older had at least one underlying condition, using a longer list of conditions. "
        + ("The model's concentration of risk is therefore not more extreme than what surveillance sees.\n" if within else
           "In at least one age group the model concentrates risk more than surveillance does.\n"))
    add("![Why risk beats coverage](results/figures/fig2_why_risk_beats_coverage.png)\n")
    add("![Coverage versus prevention](results/figures/fig3_coverage_versus_prevention.png)\n")

    # ------------------------------------------------------------------ rules
    add("## 4. The rules compared on equal budgets\n")
    rows = []
    for share in cfg["decision"]["budgets"]:
        bb, uu = pick(summary, us, share).set_index("policy"), pick(unc, us, share).set_index("policy")
        for p in decision.POLICIES:
            rows.append({"budget": f"{share:.0%} of adults", "rule": RULE[p],
                         "hosp": f"{bb.loc[p, 'hosp_averted_per_100k_contacts']:.1f} ({uu.loc[p, 'hosp_per_100k_lo']:.1f} to {uu.loc[p, 'hosp_per_100k_hi']:.1f})",
                         "rel": "1.0x" if p == "untargeted" else f"{bb.loc[p, 'relative_to_untargeted']:.1f}x ({uu.loc[p, 'relative_to_untargeted_lo']:.1f} to {uu.loc[p, 'relative_to_untargeted_hi']:.1f})",
                         "vacc": bb.loc[p, "new_vaccinations_per_100k_contacts"],
                         "nnc": bb.loc[p, "contacts_per_hosp_averted"], "price": bb.loc[p, "breakeven_price_per_contact"]})
    add(table(pd.DataFrame(rows), {"budget": ("Budget", text), "rule": ("Rule", text),
                                   "hosp": ("Hospital stays prevented per 100,000 contacts (UI)", text),
                                   "rel": ("Relative to no targeting (UI)", text),
                                   "vacc": ("New vaccinations per 100,000 contacts", whole),
                                   "nnc": ("Contacts per stay prevented", whole),
                                   "price": ("Break-even price per contact", money)}))
    add(f"\nText-reminder effect ({d_text:.1%} of otherwise-unvaccinated adults vaccinate). With the average effect in "
        f"reminder trials ({d_trial:.1%}), every count is {d_trial / d_text:.1f} times larger and the relative columns do "
        "not change, because the outreach effect scales every rule equally. The base case is an average season with "
        "published point estimates; intervals come from 3,000 draws that vary the season, vaccine effectiveness, the "
        "risk gradient, hospital cost and survey sampling. \"Break-even price\" is the cost per contact at which outreach "
        "spending equals the hospital costs it avoids; it leaves out the price of the vaccine dose and everything a "
        "prevented illness is worth beyond the hospital bill.\n")
    add("![Budget curves](results/figures/fig4_budget_curves.png)\n")

    # ------------------------------------------------------------------ information value
    add("## 5. What is it worth to know who is vaccinated?\n")
    iv = info[(info.region == us) & ((info.budget_share - head).abs() < 1e-9)]
    add(table(iv, {"label": ("Information used on top of the risk ranking", text),
                   "hosp_averted_per_100k_contacts": ("Hospital stays prevented per 100,000 contacts", two),
                   "unvaccinated_share_of_contacts": ("Share of contacts who were unvaccinated", pct0),
                   "relative_to_risk_only": ("Relative to risk only", lambda x: f"{x:.3f}"),
                   "share_of_registry_gain_captured": ("Share of the registry's gain captured", pct0)}))
    mc = read("model_comparison.csv").set_index("model")
    hi_risk = read("model_within_high_risk.csv").iloc[0]
    add(f"\nThe models are not bad models: out of state, the main one has a C-statistic of "
        f"{mc.loc[main_model, 'c_statistic']:.3f} and a calibration slope of {mc.loc[main_model, 'calibration_slope']:.2f}; "
        f"boosted trees on the same predictors reach {mc.loc['health_plan_boosted_trees', 'c_statistic']:.3f}. They add "
        f"little for two reasons. First, risk varies far more than vaccination does: across adults, hospital stays "
        f"prevented per vaccination differ {hi_risk['risk_p90_over_p10_all_adults']:.0f}-fold between the 10th and 90th "
        f"percentile, while the predicted chance of being unvaccinated differs {hi_risk['predicted_p90_over_p10_all_adults']:.1f}-fold. "
        f"Second, inside the highest-risk tenth of adults the model has little to work with: {hi_risk['insured']:.0%} are "
        f"insured, {hi_risk['has_personal_provider']:.0%} have a personal provider and {hi_risk['checkup_within_1_year']:.0%} "
        f"had a checkup in the past year, and the C-statistic within that group falls to "
        f"{hi_risk['c_statistic_within_group']:.2f}.\n")

    # ------------------------------------------------------------------ transport
    add("## 6. Does a national model hold up in a state it never saw?\n")
    meta = read("model_meta.csv").query("model == @main_model").set_index("measure")
    names = {"c_statistic": "C-statistic (ranking)", "oe_ratio": "Observed / predicted share unvaccinated",
             "calibration_slope": "Calibration slope"}
    mrows = [{"m": names[k], "pooled": f"{meta.loc[k, 'pooled']:.2f} ({meta.loc[k, 'ci_lo']:.2f} to {meta.loc[k, 'ci_hi']:.2f})",
              "pi": f"{meta.loc[k, 'prediction_lo']:.2f} to {meta.loc[k, 'prediction_hi']:.2f}",
              "ga": f"{ga[k]:.2f} ({ga[{'c_statistic': 'c_lo', 'oe_ratio': 'oe_lo', 'calibration_slope': 'slope_lo'}[k]]:.2f} to "
                    f"{ga[{'c_statistic': 'c_hi', 'oe_ratio': 'oe_hi', 'calibration_slope': 'slope_hi'}[k]]:.2f})"} for k in names]
    add(table(pd.DataFrame(mrows), {"m": ("Measure", text), "pooled": (f"Average across {int(meta['states'].iloc[0])} states (95% CI)", text),
                                    "pi": ("Where a new state is expected to fall (95%)", text), "ga": (f"{state} (95% CI)", text)}))
    add(f"\nEvery state was scored by a model fitted without it. Ranking carries over. The average level does not: in a "
        f"new state the observed share can be {1 - meta.loc['oe_ratio', 'prediction_lo']:.0%} below to "
        f"{meta.loc['oe_ratio', 'prediction_hi'] - 1:.0%} above the prediction. This is the number to quote for "
        "California, Mississippi and Nevada, which have no 2025 data.\n")
    add("![State by state](results/figures/fig5_state_by_state.png)\n")
    lc = read("state_learning_curve.csv")
    wins = read("state_local_vs_national.csv").set_index("local_interviews")
    top = int(lc.local_interviews.max())
    mid = int(min(1000, top))
    big, small = lc[lc.local_interviews == top].set_index("model"), lc[lc.local_interviews == mid].set_index("model")
    means = lc.pivot(index="local_interviews", columns="model", values="log_loss_mean")
    ahead = [int(n) for n in means.index if means.loc[n, "local"] < means.loc[n, "national"]]
    tested = f"up to {top:,} of {state}'s {int(ga['n']):,} interviews, keeping the rest to test on"
    verdict = (f"Not at any sample size that could be tested ({tested})." if not ahead else
               f"Yes, from about {min(ahead):,} local interviews (sizes {tested}).")
    recal = ("gives the lowest error of the three" if big["log_loss_mean"].idxmin() == "recalibrated" else
             "does not give the lowest error here")
    val = small["hosp_averted_per_100k_contacts_mean"]
    gap = (val.max() - val.min()) / val.max()
    close = "the three are close" if gap <= 0.05 else f"the three differ by up to {gap:.0%}"
    add(f"**Would a {state}-only model do better?** {verdict} On held-out {state} adults, a model built from {top:,} "
        f"local interviews has a log loss of {big.loc['local', 'log_loss_mean']:.4f} against "
        f"{big.loc['national', 'log_loss_mean']:.4f} for the national model, and wins in "
        f"{wins.loc[top, 'local_beats_national_share']:.0%} of 30 random splits; with {mid:,} interviews it wins in "
        f"{wins.loc[mid, 'local_beats_national_share']:.0%}. Keeping the national model and refitting only its level and "
        f"slope on local interviews {recal} ({big.loc['recalibrated', 'log_loss_mean']:.4f}) and beats the unadjusted "
        f"national model in {wins.loc[mid, 'recalibrated_beats_national_share']:.0%} of splits at {mid:,} interviews. For the "
        f"decision {close}: hospital stays prevented per 100,000 contacts are {val['national']:.1f}, {val['recalibrated']:.1f} "
        f"and {val['local']:.1f} for the national, recalibrated and local models at {mid:,} interviews.\n")
    add("![Featured state model](results/figures/fig6_featured_state_model.png)\n")

    # ------------------------------------------------------------------ state budget
    add(f"## 7. {state}: what a fixed number of reminders buys\n")
    rows = []
    for k in cfg["decision"]["georgia_contacts"]:
        for outreach, label in (("text_reminder", "Text reminder"), ("reminder_trials", "Reminder-trial average")):
            sbk = summary[(summary.region == state) & (summary.outreach == outreach) & ((summary.budget_contacts - k).abs() < 1)].set_index("policy")
            suk = unc[(unc.region == state) & (unc.outreach == outreach) & ((unc.budget_contacts - k).abs() < 1)].set_index("policy")
            row = {"contacts": f"{k:,}", "outreach": label}
            for p in ("untargeted", "age65_first", "highest_risk", "registry"):
                row[p] = f"{sbk.loc[p, 'hosp_averted']:.0f} ({suk.loc[p, 'hosp_averted_lo']:.0f} to {suk.loc[p, 'hosp_averted_hi']:.0f})"
            rows.append(row)
    add(table(pd.DataFrame(rows), {"contacts": ("Contacts", text), "outreach": ("Outreach effect", text),
                                   "untargeted": ("No targeting", text), "age65_first": ("Age 65+ first", text),
                                   "highest_risk": ("Highest risk first", text), "registry": ("Risk x known status", text)}))
    sc = read("scale_context.csv").set_index("region").loc[state]
    add(f"\nHospital stays prevented in one average season (UI). For scale: {state} has about {sc['adults'] / 1e6:.1f} million "
        f"adults, {sc['unvaccinated_adults'] / 1e6:.1f} million of them unvaccinated. The model puts adult flu hospital stays in "
        f"{state} at about {round(sc['modeled_flu_hospital_stays_average_season'], -2):,.0f} in an average season, of which about "
        f"{round(sc['prevented_if_every_unvaccinated_adult_vaccinated'], -2):,.0f} would be prevented if every unvaccinated adult were "
        f"vaccinated. A text reminder to every adult would prevent about "
        f"{sc['prevented_if_every_adult_gets_a_text_reminder']:,.0f}, and the {contacts:,} highest-risk adults "
        f"({contacts / sc['adults']:.0%} of adults) account for {g.loc['highest_risk', 'hosp_averted'] / sc['prevented_if_every_adult_gets_a_text_reminder']:.0%} "
        "of that. Reminders move few people, so where they go matters.\n")
    add("![Featured state budget](results/figures/fig7_featured_state_budget.png)\n")

    # ------------------------------------------------------------------ distribution
    add("## 8. Who gets reached\n")
    dist = read("distribution.csv")
    keep = [("age_band", [2, 3], "Age 65 and older"), ("income3", [1], "Income under $35,000"), ("urban", [2], "Rural county"),
            ("insurance", [6], "Uninsured"), ("raceeth", [2], "Black, non-Hispanic"), ("raceeth", [5], "Hispanic"),
            ("raceeth", [3], "Asian, non-Hispanic"), ("raceeth", [4], "American Indian or Alaska Native")]
    rows = []
    for group, levels, label in keep:
        row = {"label": label}
        for region in (us, state):
            dd = dist[(dist.region == region) & (dist.group == group) & dist.level.isin(levels)]
            row[f"{region}_adults"] = dd[dd.policy == "untargeted"]["share_of_adults"].sum()
            row[f"{region}_risk"] = dd[dd.policy == "highest_risk"]["share_of_contacts"].sum()
            row[f"{region}_least"] = dd[dd.policy == "least_vaccinated"]["share_of_contacts"].sum()
        rows.append(row)
    cols = {"label": ("Group", text)}
    for region in (us, state):
        cols[f"{region}_adults"] = (f"{region}: share of adults", pct0)
        cols[f"{region}_risk"] = ("contacts, highest risk first", pct0)
        cols[f"{region}_least"] = ("contacts, least-vaccinated first", pct0)
    add(table(pd.DataFrame(rows), cols))
    par = read("parity.csv")
    pr = par[(par.floor_strength == 1.0) & (par.truth == "base")].set_index(["region", "group"])["relative_to_no_floor"]
    add(f"\nRisk targeting follows age and chronic illness, so it reaches low-income and rural adults more than their "
        f"share of the population and Hispanic and Asian adults, who are younger on average, less. Requiring every "
        f"racial and ethnic group to receive at least its population share of contacts would cost "
        f"{1 - pr[(us, 'raceeth')]:.1%} of the hospital stays prevented ({1 - pr[(state, 'raceeth')]:.1%} in {state}); the same "
        f"requirement by income would cost {1 - pr[(us, 'income3')]:.1%} ({1 - pr[(state, 'income3')]:.1%}). Race and ethnicity are "
        "not inputs to the risk ranking or to the main model; they are used here only to audit the result.\n")
    sub = read("model_subgroups.csv").query("model == @main_model and group == 'raceeth'")
    add("Calibration of the main model by race and ethnicity (it does not use them): "
        + "; ".join(f"{r['label']} {100 * r['observed_minus_predicted']:+.1f} points" for _, r in sub.iterrows())
        + " (observed minus predicted share unvaccinated).\n")
    add("![Who is reached](results/figures/fig8_who_is_reached.png)\n")

    # ------------------------------------------------------------------ robustness
    add("## 9. What would change the answer\n")
    scen = read("scenarios.csv")
    w = scen.pivot(index="label", columns="policy", values="relative_to_untargeted")
    order = scen.drop_duplicates("label")["label"]
    w = w.reindex(order).reset_index()
    add(table(w, {"label": ("If the truth were...", text), "least_vaccinated": ("Least-vaccinated first", times),
                  "age65_first": ("Age 65+ first", times), "highest_risk": ("Highest risk first", times),
                  "expected_benefit": ("Risk x predicted", times), "registry": ("Risk x known status", times)}))
    th = read("thresholds.csv").set_index(["policy", "compared_with"])["relative_effect_at_65plus_where_they_tie"]
    k_age, k_risk = th[("age65_first", "untargeted")], th[("highest_risk", "untargeted")]
    assert bool((w["least_vaccinated"] < 1).all()), "the least-vaccinated rule is no longer below 1 in every what-if"
    ratio = w["highest_risk"] / w["age65_first"]
    risk_line = ("the risk rule is ahead of the age rule" if ratio.min() >= 1 else
                 f"the risk rule is ahead of the age rule except in \"{w.loc[ratio.idxmin(), 'label']}\", where the two are "
                 f"within {1 - ratio.min():.0%} of each other")
    add(f"\nHospital stays prevented relative to no targeting, {head:.0%} of adults contacted. The rules stay as designed "
        f"under the base case; only the truth changes. In every row the least-vaccinated rule is below 1, and {risk_line}.\n")
    risk_part = ("For the risk rule no such value exists: it beats random contact even if reminders did nothing at 65 and older."
                 if k_risk <= 0 else f"For the risk rule the figure is {k_risk:.2f}.")
    add(f"The comparison assumes a reminder works equally well at every age (the megastudy found no significant difference "
        f"between adults under and over 65). The age-65 rule would lose to random contact only if reminders were less than "
        f"{k_age:.2f} times as effective at 65 and older. {risk_part}\n")
    add("![Season by season](results/figures/fig9_season_by_season.png)\n")

    # ------------------------------------------------------------------ limits
    add("## 10. What this analysis cannot tell you\n")
    add("- **It is a model, not a trial.** Hospital stays prevented are calculated from published rates and effects, not observed.\n"
        "- **No vaccination history.** BRFSS does not record last season's vaccination. A health system that does "
        "could predict this season much better than the models here; the \"known vaccination status\" rule shows the "
        "most such records could add.\n"
        "- **Vaccination is self-reported** for the past 12 months, which is not the same as one flu season, and BRFSS "
        "2025 was fielded late (February 2025 to March 2026).\n"
        "- **No spread between people.** Vaccinating a young adult may protect the people around them; that indirect "
        "benefit is not counted, and counting it would favor younger adults.\n"
        "- **Hospital stays only.** Deaths are reported in the tables, but milder illness, lost work and long-term harm are not valued.\n"
        "- **The risk gradient is borrowed.** Rate ratios by number of conditions come from two insured health systems "
        "and are applied to six self-reported conditions. Halving the gradient still leaves risk targeting well ahead of the other rules (section 9).\n"
        "- **Adults in nursing homes are not in BRFSS**, and they are at the highest risk.\n"
        f"- **{state} uses national rates.** Hospitalization rates, vaccine effectiveness and outreach effects are not {state}-specific.\n"
        "- **California, Mississippi and Nevada are missing** from BRFSS 2025.\n")

    (config.ROOT / "RESULTS.md").write_text("\n".join(L))

    # ------------------------------------------------------------------ README block
    block = (
        f"- Contacting the adults **least likely to be vaccinated** first prevents **{rel['least_vaccinated']:.2f} times** as many "
        f"hospital stays as contacting adults at random (95% UI {lv['ratio_lo']:.2f} to {lv['ratio_hi']:.2f}): worse than no targeting.\n"
        f"- Contacting the **highest-risk** adults first (age and number of chronic conditions) prevents **{rel['highest_risk']:.1f} times** "
        f"as many (UI {u.loc['highest_risk', 'relative_to_untargeted_lo']:.1f} to {u.loc['highest_risk', 'relative_to_untargeted_hi']:.1f}).\n"
        f"- Adding a prediction model of who is unvaccinated changes that by **{rel['expected_benefit'] / rel['highest_risk'] - 1:+.1%}**. "
        f"Knowing actual vaccination status would add **{eb['ratio_median'] - 1:.0%}**.\n"
        f"- A model trained on other states keeps its ranking ability across states (C-statistic {meta.loc['c_statistic', 'pooled']:.2f}; "
        f"a new state: {meta.loc['c_statistic', 'prediction_lo']:.2f} to {meta.loc['c_statistic', 'prediction_hi']:.2f}) but not its level "
        f"(observed/predicted in a new state: {meta.loc['oe_ratio', 'prediction_lo']:.2f} to {meta.loc['oe_ratio', 'prediction_hi']:.2f}).\n"
        f"- In {state}, {contacts:,} text reminders prevent about **{g.loc['highest_risk', 'hosp_averted']:.0f}** hospital stays under "
        f"risk targeting (UI {gu.loc['highest_risk', 'hosp_averted_lo']:.0f} to {gu.loc['highest_risk', 'hosp_averted_hi']:.0f}) and about "
        f"**{g.loc['untargeted', 'hosp_averted']:.0f}** at random.\n"
        f"- The file reproduces CDC's published state figures: {int(v['counts_match'].sum())} of {len(v)} jurisdictions match on "
        f"respondent counts and all percentages agree within {v['difference_points'].abs().max():.3f} points.\n")
    readme = config.ROOT / "README.md"
    if readme.exists():
        body = readme.read_text()
        new = re.sub(r"(<!-- results:start -->\n).*?(<!-- results:end -->)", lambda mm: mm.group(1) + block + mm.group(2),
                     body, flags=re.S)
        readme.write_text(new)
    print(f"RESULTS.md written ({prov['records_in_analysis']:,} respondents)")
    print(block)


if __name__ == "__main__":
    main()
