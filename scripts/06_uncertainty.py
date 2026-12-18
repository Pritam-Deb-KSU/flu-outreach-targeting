"""Step 6. Uncertainty. Each draw pairs one survey bootstrap replicate (sampling error) with one
random set of outside evidence (a past season, the condition gradient, vaccine effectiveness,
hospital cost). Targeting rules stay as designed in the base case; only their payoff varies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flutarget import analysis, config, decision, survey

IMPLEMENTABLE = [p for p in decision.POLICIES if p != "registry"]
PAIRS = [("expected_benefit", "untargeted"), ("expected_benefit", "least_vaccinated"),
         ("expected_benefit", "age65_first"), ("expected_benefit", "highest_risk"),
         ("age65_first", "untargeted"), ("least_vaccinated", "untargeted"),
         ("registry", "expected_benefit")]


def pct(values, q):
    return float(np.percentile(values, q))


def main() -> None:
    cfg = config.load()
    tables = cfg["paths"]["tables"]
    S = analysis.load(cfg)
    reps, draws = int(cfg["decision"]["bootstrap"]), int(cfg["decision"]["draws"])
    rng = np.random.default_rng(cfg["seed"] + 6)
    boot = survey.Design(S.frame).bootstrap_weights(reps, cfg["seed"] + 60)

    units = [(region, share, policy) for region in S.regions for share in S.shares[region]
             for policy in decision.POLICIES]
    members = [S.member(region, policy, share).astype(np.float32) for region, share, policy in units]
    contacts = np.empty((reps, len(units)))
    reached = np.empty((reps, len(units), decision.N_CELLS))
    pops = np.empty((reps, decision.AGE_BANDS, decision.CONDITION_LEVELS))
    covs = np.empty_like(pops)
    for b in range(reps):
        wb = boot[b].astype(float)
        pops[b], covs[b] = decision.cell_tables(S.cells, wb, S.u)
        for k, (region, _, _) in enumerate(units):
            idx = S.regions[region]
            mw = members[k] * wb[idx]
            contacts[b, k] = mw.sum()
            reached[b, k] = np.bincount(S.cells[idx], weights=mw * S.u[idx], minlength=decision.N_CELLS)

    band_of_cell = np.arange(decision.N_CELLS) // decision.CONDITION_LEVELS
    hosp = np.empty((draws, len(units)))      # per 100,000 contacts, before the outreach effect
    deaths = np.empty_like(hosp)
    cost = np.empty(draws)
    for i in range(draws):
        ev = decision.draw_evidence(S.book, rng)
        b = i % reps
        gain = decision.gain_per_vaccination(pops[b], covs[b], ev).reshape(-1)
        hosp[i] = 1e5 * reached[b] @ gain / contacts[b]
        deaths[i] = 1e5 * reached[b] @ (gain * decision.deaths_per_hosp(ev)[band_of_cell]) / contacts[b]
        cost[i] = ev.cost
    # Sampling error alone: evidence fixed at the base case.
    sampling = np.empty((reps, len(units)))
    for b in range(reps):
        gain = decision.gain_per_vaccination(pops[b], covs[b], S.ev).reshape(-1)
        sampling[b] = 1e5 * reached[b] @ gain / contacts[b]

    key = {u: k for k, u in enumerate(units)}
    rows, compare, best = [], [], []
    for region in S.regions:
        adults = S.w[S.regions[region]].sum()
        for share in S.shares[region]:
            ref = hosp[:, key[(region, share, "untargeted")]]
            ks = [key[(region, share, p)] for p in IMPLEMENTABLE]
            winner = np.argmax(hosp[:, ks], axis=1)
            for j, policy in enumerate(IMPLEMENTABLE):
                best.append({"region": S.region_names[region], "budget_share": share, "policy": policy,
                             "probability_best": float(np.mean(winner == j))})
            for a, b_ in PAIRS:
                ratio = hosp[:, key[(region, share, a)]] / hosp[:, key[(region, share, b_)]]
                compare.append({"region": S.region_names[region], "budget_share": share, "policy": a,
                                "compared_with": b_, "ratio_median": pct(ratio, 50), "ratio_lo": pct(ratio, 2.5),
                                "ratio_hi": pct(ratio, 97.5), "probability_better": float(np.mean(ratio > 1))})
            for policy in decision.POLICIES:
                k = key[(region, share, policy)]
                for scenario, delta in S.book.delta.items():
                    h, d = delta * hosp[:, k], delta * deaths[:, k]
                    price = cost * h / 1e5
                    total = share * adults
                    rows.append({
                        "region": S.region_names[region], "budget_share": share, "budget_contacts": total,
                        "policy": policy, "label": decision.POLICY_LABELS[policy], "outreach": scenario,
                        "hosp_per_100k_mean": float(np.mean(h)),
                        "hosp_per_100k_median": pct(h, 50), "hosp_per_100k_lo": pct(h, 2.5), "hosp_per_100k_hi": pct(h, 97.5),
                        "hosp_per_100k_sampling_lo": delta * pct(sampling[:, k], 2.5),
                        "hosp_per_100k_sampling_hi": delta * pct(sampling[:, k], 97.5),
                        "deaths_per_100k_median": pct(d, 50), "deaths_per_100k_lo": pct(d, 2.5), "deaths_per_100k_hi": pct(d, 97.5),
                        "contacts_per_hosp_median": pct(1e5 / h, 50), "contacts_per_hosp_lo": pct(1e5 / h, 2.5),
                        "contacts_per_hosp_hi": pct(1e5 / h, 97.5),
                        "breakeven_price_median": pct(price, 50), "breakeven_price_lo": pct(price, 2.5),
                        "breakeven_price_hi": pct(price, 97.5),
                        "hosp_averted_median": pct(h, 50) * total / 1e5, "hosp_averted_lo": pct(h, 2.5) * total / 1e5,
                        "hosp_averted_hi": pct(h, 97.5) * total / 1e5,
                        "deaths_averted_median": pct(d, 50) * total / 1e5,
                        "relative_to_untargeted_median": pct(hosp[:, k] / ref, 50),
                        "relative_to_untargeted_lo": pct(hosp[:, k] / ref, 2.5),
                        "relative_to_untargeted_hi": pct(hosp[:, k] / ref, 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(tables / "uncertainty_summary.csv", index=False)
    pd.DataFrame(compare).to_csv(tables / "uncertainty_comparisons.csv", index=False)
    pd.DataFrame(best).to_csv(tables / "uncertainty_best_rule.csv", index=False)
    head = float(cfg["decision"]["headline_budget"])
    show = out[(out.budget_share == head) & (out.outreach == "text_reminder")]
    print(show[["region", "policy", "hosp_per_100k_median", "hosp_per_100k_lo", "hosp_per_100k_hi",
                "relative_to_untargeted_median", "relative_to_untargeted_lo", "relative_to_untargeted_hi"]]
          .round(2).to_string(index=False))
    print(pd.DataFrame(compare).query("budget_share == @head").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
