"""Step 4. The decision analysis: what each targeting rule prevents on an equal budget.

Base case (average season, published point estimates). Uncertainty is step 6.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import roc_auc_score

from flutarget import analysis, config, decision, model, prep

GROUPS = {
    "age_band": dict(enumerate(prep.AGE_BAND_LABELS)),
    "female": {0: "Men", 1: "Women"},
    "raceeth": prep.LABELS["raceeth"],
    "urban": prep.LABELS["urban"],
    "income3": {0: "Income unknown", 1: "Under $35,000", 2: "$35,000-99,999", 3: "$100,000 or more"},
    "insurance": prep.LABELS["insurance"],
    "educ": prep.LABELS["educ"],
}


def race_multiplier(S: analysis.Setup) -> np.ndarray:
    """Scale each person's risk by the FluSurv-NET rate ratio for their race or ethnicity,
    renormalized so every age band still reproduces CDC's published rate."""
    ratio = S.frame["raceeth"].map(S.book.race_ratio).to_numpy(float)
    band = S.frame["age_band"].to_numpy()
    r0 = decision.unvaccinated_risk(S.pop, S.cov, S.ev).reshape(-1)[S.cells]
    risk = r0 * (1 - S.ev.ve[band] * (1 - S.u))
    norm = np.bincount(band, weights=S.w * risk * ratio) / np.bincount(band, weights=S.w * risk)
    return ratio / norm[band]


def main() -> None:
    cfg = config.load()
    tables = cfg["paths"]["tables"]
    S = analysis.load(cfg)
    deltas = S.book.delta
    headline = float(cfg["decision"]["headline_budget"])
    f = S.frame
    f["income3"] = f["income"].map({0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3}).astype(int)

    # ---- 1. The risk layer: what one vaccination prevents, by age and number of conditions
    r0 = decision.unvaccinated_risk(S.pop, S.cov, S.ev)
    rates = decision.age_rates(S.pop, S.ev)
    rows = []
    for region, idx in S.regions.items():
        pop_r, cov_r = decision.cell_tables(S.cells[idx], S.w[idx], S.u[idx])
        for a in range(decision.AGE_BANDS):
            for k in range(decision.CONDITION_LEVELS):
                rows.append({
                    "region": S.region_names[region], "age_band": prep.AGE_BAND_LABELS[a],
                    "conditions": "4 or more" if k == 4 else str(k), "adults": pop_r[a, k],
                    "share_unvaccinated": 1 - cov_r[a, k],
                    "hosp_risk_if_unvaccinated_per_100k": 1e5 * r0[a, k],
                    "hosp_prevented_per_100k_vaccinations": 1e5 * S.gain[a, k],
                    "hosp_prevented_per_100k_contacts_text": 1e5 * deltas["text_reminder"] * (1 - cov_r[a, k]) * S.gain[a, k],
                })
    pd.DataFrame(rows).to_csv(tables / "risk_cells.csv", index=False)

    age_rows = []
    modeled = np.sum(S.pop * r0 * (1 - S.ev.ve[:, None] * S.cov), axis=1) / S.pop.sum(axis=1)
    for a in range(decision.AGE_BANDS):
        unv = 1 - np.sum(S.pop[a] * S.cov[a]) / S.pop[a].sum()
        age_rows.append({
            "age_band": prep.AGE_BAND_LABELS[a], "adults": S.pop[a].sum(), "share_unvaccinated": unv,
            "cdc_hosp_rate_per_100k": 1e5 * rates[a], "model_hosp_rate_per_100k": 1e5 * modeled[a],
            "hosp_prevented_per_100k_vaccinations": 1e5 * np.sum(S.pop[a] * (1 - S.cov[a]) * S.gain[a]) / np.sum(S.pop[a] * (1 - S.cov[a])),
            "hosp_prevented_per_100k_contacts_text": 1e5 * deltas["text_reminder"] * np.sum(S.pop[a] * (1 - S.cov[a]) * S.gain[a]) / S.pop[a].sum(),
            "new_vaccinations_per_100k_contacts_text": 1e5 * deltas["text_reminder"] * unv,
        })
    pd.DataFrame(age_rows).to_csv(tables / "age_summary.csv", index=False)

    # Plausibility of the risk layer: the share of modeled hospital stays that fall on adults
    # with at least one of the six conditions, beside what surveillance reports (broader list).
    seen = yaml.safe_load((cfg["paths"]["external"] / "evidence.yaml").read_text())
    seen = seen["hospitalized_adults_with_an_underlying_condition"]["values"]
    surveillance = {"18-49": seen["18-49"], "50-64": seen["50-64"], "65-74": seen["65+"], "75+": seen["65+"]}
    stays = S.pop * r0 * (1 - S.ev.ve[:, None] * S.cov)
    pd.DataFrame([{"age_band": prep.AGE_BAND_LABELS[a],
                   "adults_with_a_condition": S.pop[a, 1:].sum() / S.pop[a].sum(),
                   "model_share_of_stays_with_a_condition": stays[a, 1:].sum() / stays[a].sum(),
                   "flusurvnet_share_with_any_underlying_condition": surveillance[prep.AGE_BAND_LABELS[a]]}
                  for a in range(decision.AGE_BANDS)]).to_csv(tables / "plausibility_check.csv", index=False)

    # Scale: modeled flu hospital stays in an average season, and how many vaccination could prevent.
    context = []
    r0_person = r0.reshape(-1)[S.cells]
    ve_person = S.ev.ve[f["age_band"].to_numpy()]
    for region, idx in S.regions.items():
        w_r, u_r = S.w[idx], S.u[idx]
        expected = float(np.sum(w_r * r0_person[idx] * (1 - ve_person[idx] * (1 - u_r))))
        preventable = float(np.sum(w_r * u_r * r0_person[idx] * ve_person[idx]))
        context.append({"region": S.region_names[region], "adults": float(w_r.sum()),
                        "unvaccinated_adults": float(np.sum(w_r * u_r)),
                        "modeled_flu_hospital_stays_average_season": expected,
                        "prevented_if_every_unvaccinated_adult_vaccinated": preventable,
                        "prevented_if_every_adult_gets_a_text_reminder": deltas["text_reminder"] * preventable})
    pd.DataFrame(context).to_csv(tables / "scale_context.csv", index=False)

    # ---- 2. Targeting rules on equal budgets
    summary, curves = [], []
    grid = np.linspace(0, 0.5, 101)
    for region, idx in S.regions.items():
        adults = S.w[idx].sum()
        for share in S.shares[region]:
            base = None
            for policy in decision.POLICIES:
                member = S.member(region, policy, share)
                for scenario, delta in deltas.items():
                    out = S.evaluate(region, member, delta)
                    if policy == "untargeted":
                        base = {**(base or {}), scenario: out["hosp_averted_per_100k_contacts"]}
                    summary.append({"region": S.region_names[region], "budget_share": share,
                                    "budget_contacts": share * adults, "policy": policy,
                                    "label": decision.POLICY_LABELS[policy], "outreach": scenario,
                                    "outreach_effect": delta, **out,
                                    "hosp_averted": out["hosp_averted_per_100k_contacts"] * share * adults / 1e5,
                                    "relative_to_untargeted": out["hosp_averted_per_100k_contacts"] / base[scenario]})
        gain_i = S.u[idx] * S.gain.reshape(-1)[S.cells[idx]]
        for policy in decision.POLICIES:
            hosp = decision.benefit_curve(S.scores[policy][idx], S.w[idx], gain_i, grid)
            vacc = decision.benefit_curve(S.scores[policy][idx], S.w[idx], S.u[idx], grid)
            for g, h, v in zip(grid, hosp, vacc):
                curves.append({"region": S.region_names[region], "policy": policy, "share_contacted": g,
                               "hosp_averted_per_100k_adults_text": 1e5 * deltas["text_reminder"] * h / adults,
                               "new_vaccinations_per_100k_adults_text": 1e5 * deltas["text_reminder"] * v / adults})
    summary = pd.DataFrame(summary)
    summary.to_csv(tables / "policy_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(tables / "policy_curves.csv", index=False)

    # ---- 3. What information about vaccination status is worth
    info = []
    gain_cell = S.gain.reshape(-1)[S.cells]
    sources = [("none", "Risk only (no information on who is vaccinated)", None),
               ("mailing_list", "Model: age, sex, metro area", "p_mailing_list"),
               ("health_plan", "Model: plus diagnoses, insurance, checkups", "p_health_plan"),
               ("health_plan_boosted_trees", "Same predictors, boosted trees", "p_health_plan_boosted_trees"),
               ("full_survey", "Model: every survey question", "p_full_survey"),
               ("registry", "Known vaccination status (complete registry)", None)]
    for region, idx in S.regions.items():
        for share in cfg["decision"]["budgets"]:
            block = []
            for key, label, column in sources:
                if key == "none":
                    score = gain_cell
                elif key == "registry":
                    score = S.u * gain_cell
                else:
                    score = S.preds[column].to_numpy() * gain_cell
                member = decision.membership(score[idx], S.w[idx], share)
                out = S.evaluate(region, member, deltas["text_reminder"])
                block.append({"region": S.region_names[region], "budget_share": share, "information": key,
                              "label": label, "hosp_averted_per_100k_contacts": out["hosp_averted_per_100k_contacts"],
                              "unvaccinated_share_of_contacts": out["unvaccinated_share_of_contacts"]})
            top, floor = block[-1]["hosp_averted_per_100k_contacts"], block[0]["hosp_averted_per_100k_contacts"]
            for row in block:
                row["relative_to_risk_only"] = row["hosp_averted_per_100k_contacts"] / floor
                row["share_of_registry_gain_captured"] = (row["hosp_averted_per_100k_contacts"] - floor) / (top - floor)
            info += block
    pd.DataFrame(info).to_csv(tables / "information_value.csv", index=False)

    # Why a model adds little: inside the high-risk group it has little to work with.
    p_main = S.preds[f"p_{cfg['model']['main']}"].to_numpy()
    spread = lambda v: float(np.divide(*model.weighted_quantile(v, S.w, [0.9, 0.1])))
    inside = []
    for label, mask in (("Top 10% of adults by risk", S.member("us", "highest_risk", headline) > 0.5),
                        ("All adults", np.ones(len(f), bool))):
        share = lambda cond: float(np.sum(S.w[mask & cond]) / np.sum(S.w[mask]))
        lo, hi = model.weighted_quantile(p_main[mask], S.w[mask], [0.1, 0.9])
        inside.append({"group": label, "respondents": int(mask.sum()),
                       "checkup_within_1_year": share((f["checkup"] == 1).to_numpy()),
                       "has_personal_provider": share((f["hasdoc"] == 1).to_numpy()),
                       "insured": 1 - share((f["insurance"] == 6).to_numpy()),
                       "share_unvaccinated": float(np.sum(S.w[mask] * S.u[mask]) / S.w[mask].sum()),
                       "predicted_p10": lo, "predicted_p90": hi,
                       "c_statistic_within_group": roc_auc_score(S.u[mask], p_main[mask], sample_weight=S.w[mask]),
                       "risk_p90_over_p10_all_adults": spread(gain_cell),
                       "predicted_p90_over_p10_all_adults": spread(p_main)})
    pd.DataFrame(inside).to_csv(tables / "model_within_high_risk.csv", index=False)

    # ---- 4. What if the evidence is wrong? Rules stay as designed; the truth changes.
    members = {p: S.member("us", p, headline) for p in decision.POLICIES}
    band = f["age_band"].to_numpy()
    older = np.where(band >= 2, 0.5, 1.0)
    no_checkup = np.where(f["checkup"].isin([3, 4]).to_numpy(), 0.5, 1.0)
    low_ve = np.array([S.book.ve_young[0]] * 2 + [S.book.ve_old[0]] * 2)
    high_ve = np.array([S.book.ve_young[2]] * 2 + [S.book.ve_old[2]] * 2)
    rr_lo = np.concatenate([[1.0], S.book.rr[:, 1]])
    rr_hi = np.concatenate([[1.0], S.book.rr[:, 2]])
    what_ifs = [
        ("base", "Base case", S.ev, None),
        ("no_condition_gradient", "Chronic conditions do not raise risk at all", replace(S.ev, rr=np.ones(5)), None),
        ("half_condition_gradient", "Chronic conditions raise risk half as much (log scale)", replace(S.ev, rr=np.sqrt(S.ev.rr)), None),
        ("rr_lower_bounds", "Condition rate ratios at their lower 95% limits", replace(S.ev, rr=rr_lo), None),
        ("rr_upper_bounds", "Condition rate ratios at their upper 95% limits", replace(S.ev, rr=rr_hi), None),
        ("low_ve", "Poorly matched vaccine (lowest published effectiveness)", replace(S.ev, ve=low_ve), None),
        ("high_ve", "Well matched vaccine (highest published effectiveness)", replace(S.ev, ve=high_ve), None),
        ("no_age_split_65", "Same risk at 65-74 and 75+", replace(S.ev, ratio75=1.0), None),
        ("outreach_half_65plus", "Outreach works half as well at 65 and older", S.ev, older),
        ("outreach_half_no_checkup", "Outreach works half as well with no checkup in 2 years", S.ev, no_checkup),
        ("race_ethnicity_rates", "Hospitalization rates differ by race and ethnicity as in FluSurv-NET", S.ev, race_multiplier(S)),
    ]
    for season in S.book.seasons.index:
        what_ifs.append((f"season_{season}", f"A season like {season}", decision.season_case(S.book, season, S.ev), None))
    scen = []
    for key, label, ev, mult in what_ifs:
        ref = S.evaluate("us", members["untargeted"], deltas["text_reminder"], ev, mult)
        for policy in decision.POLICIES:
            out = S.evaluate("us", members[policy], deltas["text_reminder"], ev, mult)
            scen.append({"scenario": key, "label": label, "policy": policy,
                         "hosp_averted_per_100k_contacts": out["hosp_averted_per_100k_contacts"],
                         "deaths_averted_per_100k_contacts": out["deaths_averted_per_100k_contacts"],
                         "relative_to_untargeted": out["hosp_averted_per_100k_contacts"] / ref["hosp_averted_per_100k_contacts"]})
    pd.DataFrame(scen).to_csv(tables / "scenarios.csv", index=False)

    # ---- 5. How wrong would the equal-effect assumption have to be?
    # If outreach is k times as effective at 65+ as below 65, a rule's benefit is young + k x old.
    thresholds = []
    comp = {}
    for policy, member in members.items():
        reached = member * S.w * S.u * gain_cell
        comp[policy] = (reached[band < 2].sum() / np.sum(member * S.w), reached[band >= 2].sum() / np.sum(member * S.w))
    for policy in ("age65_first", "priority_groups", "highest_risk", "expected_benefit"):
        for rival in ("untargeted", "least_vaccinated"):
            (y1, o1), (y0, o0) = comp[policy], comp[rival]
            k = (y0 - y1) / (o1 - o0) if o1 != o0 else np.nan
            thresholds.append({"policy": policy, "compared_with": rival,
                               "relative_effect_at_65plus_where_they_tie": k,
                               "reading": f"{policy} beats {rival} unless outreach is less than {k:.2f} times as effective at 65+"})
    pd.DataFrame(thresholds).to_csv(tables / "thresholds.csv", index=False)

    # ---- 6. Who gets reached
    dist = []
    preventable = S.w * S.u * gain_cell
    for region, idx in S.regions.items():
        for group, labels in GROUPS.items():
            codes = f[group].to_numpy()[idx]
            for policy in decision.POLICIES:
                member = S.member(region, policy, headline)
                contacts = member * S.w[idx]
                averted = contacts * S.u[idx] * gain_cell[idx]
                for level in np.sort(np.unique(codes)):
                    m = codes == level
                    dist.append({"region": S.region_names[region], "policy": policy, "group": group,
                                 "level": int(level), "label": labels.get(int(level), str(level)),
                                 "share_of_adults": S.w[idx][m].sum() / S.w[idx].sum(),
                                 "share_of_preventable_hosp": preventable[idx][m].sum() / preventable[idx].sum(),
                                 "share_of_contacts": contacts[m].sum() / contacts.sum(),
                                 "share_of_hosp_averted": averted[m].sum() / averted.sum(),
                                 "contacted_share_of_group": contacts[m].sum() / S.w[idx][m].sum()})
    pd.DataFrame(dist).to_csv(tables / "distribution.csv", index=False)

    # ---- 7. What a proportional-reach requirement would cost
    parity = []
    mult_race = race_multiplier(S)
    for region, idx in S.regions.items():
        for group in ("raceeth", "urban", "income3"):
            codes = f[group].to_numpy()[idx]
            ref = {}
            for strength in (0.0, 0.5, 0.8, 1.0):
                member = decision.floor_membership(S.scores["expected_benefit"][idx], S.w[idx], headline, codes, strength)
                for truth, mult in (("base", None), ("race_ethnicity_rates", mult_race)):
                    out = S.evaluate(region, member, deltas["text_reminder"], None, mult)
                    ref.setdefault(truth, out["hosp_averted_per_100k_contacts"])
                    parity.append({"region": S.region_names[region], "group": group, "floor_strength": strength,
                                   "truth": truth, "hosp_averted_per_100k_contacts": out["hosp_averted_per_100k_contacts"],
                                   "relative_to_no_floor": out["hosp_averted_per_100k_contacts"] / ref[truth]})
    pd.DataFrame(parity).to_csv(tables / "parity.csv", index=False)

    show = summary[(summary.outreach == "text_reminder") & (summary.budget_share == headline)]
    print(show[["region", "policy", "unvaccinated_share_of_contacts", "new_vaccinations_per_100k_contacts",
                "hosp_averted_per_100k_contacts", "relative_to_untargeted", "contacts_per_hosp_averted",
                "breakeven_price_per_contact"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
