"""The decision model: what one outreach contact is expected to prevent, and how targeting
rules compare when a program can only contact a fixed number of adults.

For a contacted adult i

    hospitalizations prevented = delta x unvaccinated_i x r0(cell_i) x VE(age_i)

    delta   share of otherwise-unvaccinated adults who vaccinate because they were contacted
    r0      seasonal risk of a flu hospitalization if unvaccinated, by age band and number of
            chronic conditions
    VE      vaccine effectiveness against hospitalization

r0 is not observed. It is solved so that, given who is vaccinated in each cell (from BRFSS),
the model reproduces CDC's published hospitalization rate for each age group exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

AGE_BANDS = 4       # 18-49, 50-64, 65-74, 75+
CONDITION_LEVELS = 5  # 0, 1, 2, 3, 4 or more of the six conditions below
SIX_CONDITIONS = ["asthma_now", "copd", "heart", "stroke", "diabetes", "ckd"]
N_CELLS = AGE_BANDS * CONDITION_LEVELS

POLICY_LABELS = {
    "untargeted": "No targeting (adults picked at random)",
    "least_vaccinated": "Least likely to be vaccinated first (prediction model)",
    "age65_first": "Age 65 and older first",
    "priority_groups": "Age 65+ or a chronic condition first",
    "highest_risk": "Highest hospitalization risk first",
    "expected_benefit": "Largest expected benefit first (risk x predicted unvaccinated)",
    "registry": "Known vaccination status (complete registry) x risk",
}
POLICIES = list(POLICY_LABELS)


def condition_count(frame: pd.DataFrame) -> np.ndarray:
    return np.minimum(frame[SIX_CONDITIONS].to_numpy().sum(axis=1), CONDITION_LEVELS - 1).astype(int)


def cell_index(frame: pd.DataFrame) -> np.ndarray:
    return frame["age_band"].to_numpy().astype(int) * CONDITION_LEVELS + condition_count(frame)


# ------------------------------------------------------------------ outside evidence

@dataclass(frozen=True)
class Evidence:
    """One coherent set of outside numbers (a base case, a scenario, or one random draw)."""
    rate3: np.ndarray            # hospitalizations per person-season: 18-49, 50-64, 65+
    ratio75: float               # rate at 75+ divided by rate at 65-74
    deaths_per_hosp3: np.ndarray  # flu deaths per flu hospitalization: 18-49, 50-64, 65+
    rr: np.ndarray               # rate ratio by number of conditions (length 5, first is 1)
    ve: np.ndarray               # vaccine effectiveness by age band (length 4)
    cost: float                  # hospital cost per stay, dollars


@dataclass(frozen=True)
class EvidenceBook:
    seasons: pd.DataFrame        # one row per season: r18, r50, r65, ratio75, d18, d50, d65
    rr: np.ndarray               # (4, 3): estimate, lower, upper for 1, 2, 3, 4+ conditions
    ve_young: tuple[float, float, float]   # low, base, high
    ve_old: tuple[float, float, float]
    cost: tuple[float, float, float]
    delta: dict[str, float]      # outreach effect by scenario
    delta_range: dict[str, tuple[float, float]]
    race_ratio: dict[int, float]  # BRFSS race/ethnicity code -> median rate ratio vs White


def load_evidence(folder: str | Path) -> EvidenceBook:
    folder = Path(folder)
    spec = yaml.safe_load((folder / "evidence.yaml").read_text())
    burden = pd.read_csv(folder / spec["hospitalization_rates"]["file"])
    lab = pd.read_csv(folder / spec["age_split_within_65_plus"]["file"]).set_index("season")
    rows = []
    for season, grp in burden.groupby("season", sort=True):
        g = grp.set_index("age_group")
        rows.append({
            "season": season,
            "r18": g.loc["18-49", "hosp_rate_per_100k"] / 1e5,
            "r50": g.loc["50-64", "hosp_rate_per_100k"] / 1e5,
            "r65": g.loc["65+", "hosp_rate_per_100k"] / 1e5,
            "ratio75": lab.loc[season, "age_75_plus"] / lab.loc[season, "age_65_74"],
            "d18": g.loc["18-49", "deaths"] / g.loc["18-49", "hospitalizations"],
            "d50": g.loc["50-64", "deaths"] / g.loc["50-64", "hospitalizations"],
            "d65": g.loc["65+", "deaths"] / g.loc["65+", "hospitalizations"],
        })
    rr = np.array([spec["rate_ratio_by_number_of_conditions"]["values"][k] for k in (1, 2, 3, 4)], float)
    ve = spec["vaccine_effectiveness_against_hospitalization"]
    out = spec["outreach_effect"]
    text, trials = out["text_reminder"], out["reminder_trials"]
    comparison = trials["risk_difference"] / (trials["risk_ratio"][0] - 1)   # implied comparison rate
    to_delta = lambda ratio: (ratio - 1) * comparison / (1 - comparison)
    delta = {"text_reminder": text["gain_points"] / (1 - text["comparison_vaccinated"]),
             "reminder_trials": trials["risk_difference"] / (1 - comparison)}
    delta_range = {"reminder_trials": (to_delta(trials["risk_ratio"][1]), to_delta(trials["risk_ratio"][2]))}
    race = pd.read_csv(folder / spec["race_ethnicity_rates"]["file"]).set_index("season")
    ratio = race.div(race["white"], axis=0).median()
    race_ratio = {1: 1.0, 2: float(ratio["black"]), 3: float(ratio["asian_pacific_islander"]),
                  4: float(ratio["american_indian_alaska_native"]), 5: float(ratio["hispanic"]), 6: 1.0}
    cost = spec["hospital_cost_per_stay"]
    return EvidenceBook(
        seasons=pd.DataFrame(rows).set_index("season"), rr=rr,
        ve_young=(ve["ages_18_64"]["low"], ve["ages_18_64"]["base"], ve["ages_18_64"]["high"]),
        ve_old=(ve["ages_65_plus"]["low"], ve["ages_65_plus"]["base"], ve["ages_65_plus"]["high"]),
        cost=(cost["low"], cost["base"], cost["high"]), delta=delta, delta_range=delta_range,
        race_ratio=race_ratio)


def base_case(book: EvidenceBook) -> Evidence:
    """Average season, published point estimates."""
    s = book.seasons.mean()
    return Evidence(rate3=np.array([s["r18"], s["r50"], s["r65"]]), ratio75=float(s["ratio75"]),
                    deaths_per_hosp3=np.array([s["d18"], s["d50"], s["d65"]]),
                    rr=np.concatenate([[1.0], book.rr[:, 0]]),
                    ve=np.array([book.ve_young[1]] * 2 + [book.ve_old[1]] * 2), cost=book.cost[1])


def season_case(book: EvidenceBook, season: str, base: Evidence | None = None) -> Evidence:
    s = book.seasons.loc[season]
    return replace(base or base_case(book), rate3=np.array([s["r18"], s["r50"], s["r65"]]),
                   ratio75=float(s["ratio75"]), deaths_per_hosp3=np.array([s["d18"], s["d50"], s["d65"]]))


def _pert(low, mode, high, q, shape=4.0):
    """Quantile of a PERT (scaled beta) distribution with the given minimum, mode and maximum."""
    alpha = 1 + shape * (mode - low) / (high - low)
    beta = 1 + shape * (high - mode) / (high - low)
    return low + (high - low) * stats.beta.ppf(q, alpha, beta)


def draw_evidence(book: EvidenceBook, rng: np.random.Generator) -> Evidence:
    """One random draw: a whole past season, and one shock each for the condition gradient,
    vaccine effectiveness (shared across ages, because a poorly matched vaccine is poor for
    everyone) and hospital cost."""
    s = book.seasons.iloc[rng.integers(len(book.seasons))]
    se = (np.log(book.rr[:, 2]) - np.log(book.rr[:, 1])) / (2 * 1.959964)
    rr = np.exp(np.log(book.rr[:, 0]) + rng.standard_normal() * se)
    q = rng.random()
    ve_y, ve_o = _pert(*book.ve_young, q), _pert(*book.ve_old, q)
    return Evidence(rate3=np.array([s["r18"], s["r50"], s["r65"]]), ratio75=float(s["ratio75"]),
                    deaths_per_hosp3=np.array([s["d18"], s["d50"], s["d65"]]),
                    rr=np.concatenate([[1.0], rr]), ve=np.array([ve_y, ve_y, ve_o, ve_o]),
                    cost=float(rng.uniform(book.cost[0], book.cost[2])))


# ------------------------------------------------------------------ risk layer

def cell_tables(cells: np.ndarray, weights: np.ndarray, unvax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted adults and weighted share vaccinated in each age x condition cell (4 x 5)."""
    pop = np.bincount(cells, weights=weights, minlength=N_CELLS)
    vaccinated = np.bincount(cells, weights=weights * (1 - unvax), minlength=N_CELLS)
    with np.errstate(invalid="ignore", divide="ignore"):
        coverage = np.where(pop > 0, vaccinated / pop, 0.0)
    return pop.reshape(AGE_BANDS, CONDITION_LEVELS), coverage.reshape(AGE_BANDS, CONDITION_LEVELS)


def age_rates(pop: np.ndarray, ev: Evidence) -> np.ndarray:
    """Population hospitalization rate for the four age bands. CDC publishes one rate for 65+;
    it is split so that 75+ is `ratio75` times 65-74 and the two average back to CDC's figure."""
    n65, n75 = pop[2].sum(), pop[3].sum()
    r6574 = ev.rate3[2] * (n65 + n75) / (n65 + ev.ratio75 * n75)
    return np.array([ev.rate3[0], ev.rate3[1], r6574, ev.ratio75 * r6574])


def unvaccinated_risk(pop: np.ndarray, coverage: np.ndarray, ev: Evidence) -> np.ndarray:
    """r0[age, conditions]: seasonal hospitalization risk of an unvaccinated adult.

    Within an age band the observed rate is the population average of r0 x RR_k over condition
    levels k, reduced by VE for the vaccinated share c_k:
        rate_a = sum_k share_k x r0_a x RR_k x (1 - VE_a x c_k)
    which is solved for r0_a."""
    rates = age_rates(pop, ev)
    share = pop / pop.sum(axis=1, keepdims=True)
    denom = np.sum(share * ev.rr[None, :] * (1 - ev.ve[:, None] * coverage), axis=1)
    return (rates / denom)[:, None] * ev.rr[None, :]


def gain_per_vaccination(pop: np.ndarray, coverage: np.ndarray, ev: Evidence) -> np.ndarray:
    """Hospitalizations prevented per newly vaccinated adult, by cell (4 x 5)."""
    return unvaccinated_risk(pop, coverage, ev) * ev.ve[:, None]


def deaths_per_hosp(ev: Evidence) -> np.ndarray:
    d = ev.deaths_per_hosp3
    return np.array([d[0], d[1], d[2], d[2]])


# ------------------------------------------------------------------ targeting rules

def policy_scores(frame: pd.DataFrame, p_unvax: np.ndarray, gain_cell: np.ndarray) -> dict[str, np.ndarray]:
    """Priority score for every adult under each rule (higher = contacted earlier).
    `gain_cell` is the base-case gain per vaccination of each person's cell."""
    old = frame["age_band"].to_numpy() >= 2
    conditions = condition_count(frame) > 0
    unvax = frame["unvax"].to_numpy()
    return {
        "untargeted": np.zeros(len(frame)),
        "least_vaccinated": p_unvax,
        "age65_first": old.astype(float),
        "priority_groups": (old | conditions).astype(float),
        "highest_risk": gain_cell,
        "expected_benefit": p_unvax * gain_cell,
        "registry": unvax * gain_cell,
    }


def membership(score: np.ndarray, weights: np.ndarray, share: float) -> np.ndarray:
    """Probability each adult is contacted when a program works down the ranking until it has
    contacted `share` of all adults. Adults with the same score split the last places equally."""
    _, block = np.unique(-score, return_inverse=True)
    block_weight = np.bincount(block, weights=weights)
    before = np.cumsum(block_weight) - block_weight
    room = share * weights.sum() - before
    fraction = np.divide(room, block_weight, out=np.zeros_like(room), where=block_weight > 0)
    return np.clip(fraction, 0.0, 1.0)[block]


def benefit_curve(score: np.ndarray, weights: np.ndarray, gain: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Cumulative weighted gain when the top `grid` share of adults is contacted."""
    _, block = np.unique(-score, return_inverse=True)
    block_weight = np.bincount(block, weights=weights)
    block_gain = np.bincount(block, weights=weights * gain)
    x = np.concatenate([[0.0], np.cumsum(block_weight)]) / block_weight.sum()
    y = np.concatenate([[0.0], np.cumsum(block_gain)])
    return np.interp(grid, x, y)


def floor_membership(score: np.ndarray, weights: np.ndarray, share: float, groups: np.ndarray,
                     strength: float) -> np.ndarray:
    """Membership when every group must receive at least `strength` x its population share of
    the contacts. Optimal for an additive objective: fill each group's floor with its own
    top-ranked adults, then spend what is left on the best remaining adults overall."""
    total = weights.sum()
    budget = share * total
    member = np.zeros(len(score))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        group_share = weights[idx].sum() / total
        quota = strength * budget * group_share
        member[idx] = membership(score[idx], weights[idx], quota / weights[idx].sum())
    remaining = budget - np.sum(member * weights)
    if remaining > 1e-9:
        free = weights * (1 - member)
        extra = membership(score, free, remaining / free.sum())
        member = member + (1 - member) * extra
    return member


# ------------------------------------------------------------------ outcomes

def outcomes(member: np.ndarray, weights: np.ndarray, unvax: np.ndarray, cells: np.ndarray,
             gain: np.ndarray, deaths_ratio: np.ndarray, delta: float, cost: float,
             multiplier: np.ndarray | None = None) -> dict:
    """Results of contacting adults with the given membership probabilities.
    `multiplier` scales each person's benefit (used by the what-if scenarios)."""
    mult = 1.0 if multiplier is None else multiplier
    contacts = float(np.sum(member * weights))
    reached = member * weights * unvax
    per_person = gain.reshape(-1)[cells] * mult
    averted = delta * float(np.sum(reached * per_person))
    deaths = delta * float(np.sum(reached * per_person * deaths_ratio[cells // CONDITION_LEVELS]))
    return {
        "contacts": contacts,
        "unvaccinated_share_of_contacts": float(np.sum(reached)) / contacts,
        "new_vaccinations_per_100k_contacts": 1e5 * delta * float(np.sum(reached)) / contacts,
        "hosp_averted_per_100k_contacts": 1e5 * averted / contacts,
        "deaths_averted_per_100k_contacts": 1e5 * deaths / contacts,
        "contacts_per_hosp_averted": contacts / averted if averted > 0 else np.inf,
        "breakeven_price_per_contact": cost * averted / contacts,
    }
