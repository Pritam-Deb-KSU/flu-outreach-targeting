"""The decision model: identities that must hold exactly, and hand-worked examples."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flutarget import decision as d

EXTERNAL = Path(__file__).resolve().parents[1] / "data" / "external"


def people(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({name: (rng.random(n) < 0.15).astype(int) for name in d.SIX_CONDITIONS})
    f["age_band"] = rng.integers(0, 4, n)
    f["unvax"] = (rng.random(n) < 0.75 - 0.1 * f["age_band"]).astype(float)
    f["wt"] = rng.uniform(0.5, 2.0, n)
    return f


@pytest.fixture(scope="module")
def book():
    return d.load_evidence(EXTERNAL)


def test_evidence_files_are_internally_consistent(book):
    burden = pd.read_csv(EXTERNAL / "cdc_flu_burden_by_season.csv")
    implied = burden["hospitalizations"] / (burden["hosp_rate_per_100k"] / 1e5)   # population behind each rate
    for group, lo, hi in [("18-49", 130e6, 145e6), ("50-64", 57e6, 65e6), ("65+", 39e6, 61e6)]:
        assert implied[burden["age_group"] == group].between(lo, hi).all(), group
    assert (burden["hosp_rate_lo"] <= burden["hosp_rate_per_100k"]).all()
    assert (burden["hosp_rate_per_100k"] <= burden["hosp_rate_hi"]).all()
    assert len(book.seasons) == 12 and (book.seasons["ratio75"] > 1).all()
    assert np.all(np.diff(book.rr[:, 0]) > 0) and np.all(book.rr[:, 1] < book.rr[:, 0]) and np.all(book.rr[:, 0] < book.rr[:, 2])


def test_outreach_effects_are_derived_as_documented(book):
    assert book.delta["text_reminder"] == pytest.approx(0.020 / (1 - 0.294))
    comparison = 0.09 / 0.29                       # vaccination in the comparison groups implied by RR and RD
    assert book.delta["reminder_trials"] == pytest.approx(0.09 / (1 - comparison))
    lo, hi = book.delta_range["reminder_trials"]
    assert lo < book.delta["reminder_trials"] < hi
    assert book.race_ratio[1] == 1.0 and book.race_ratio[2] > 1.5 and book.race_ratio[3] < 1.0


def test_risk_layer_reproduces_the_published_rates_exactly(book):
    f = people()
    cells = d.cell_index(f)
    pop, cov = d.cell_tables(cells, f["wt"].to_numpy(), f["unvax"].to_numpy())
    for ev in [d.base_case(book)] + [d.draw_evidence(book, np.random.default_rng(s)) for s in range(5)]:
        r0 = d.unvaccinated_risk(pop, cov, ev)
        modeled = np.sum(pop * r0 * (1 - ev.ve[:, None] * cov), axis=1) / pop.sum(axis=1)
        rates = d.age_rates(pop, ev)
        assert np.allclose(modeled, rates, rtol=1e-12)
        older = (rates[2] * pop[2].sum() + rates[3] * pop[3].sum()) / (pop[2].sum() + pop[3].sum())
        assert older == pytest.approx(ev.rate3[2])           # the split averages back to CDC's 65+ rate
        assert rates[3] / rates[2] == pytest.approx(ev.ratio75)
        assert np.allclose(r0[:, 1:] / r0[:, :1], ev.rr[None, 1:])
        assert np.allclose(d.gain_per_vaccination(pop, cov, ev), r0 * ev.ve[:, None])


def test_condition_count_is_capped():
    f = pd.DataFrame({name: [1, 0] for name in d.SIX_CONDITIONS})
    assert d.condition_count(f).tolist() == [4, 0]
    f["age_band"] = [3, 0]
    assert d.cell_index(f).tolist() == [19, 0]


def test_membership_spends_exactly_the_budget_and_shares_ties():
    score = np.array([3.0, 2.0, 2.0, 2.0, 1.0])
    w = np.array([10.0, 10.0, 20.0, 10.0, 50.0])
    m = d.membership(score, w, 0.30)                          # 30 of 100: the top person, then half of the tie
    assert np.sum(m * w) == pytest.approx(30.0)
    assert m.tolist() == pytest.approx([1.0, 0.5, 0.5, 0.5, 0.0])
    assert d.membership(score, w, 1.0).tolist() == [1.0] * 5
    assert d.membership(np.zeros(5), w, 0.2).tolist() == pytest.approx([0.2] * 5)   # no ranking = equal chance


def test_benefit_curve_matches_membership():
    rng = np.random.default_rng(1)
    score, w, gain = rng.integers(0, 6, 400).astype(float), rng.uniform(1, 2, 400), rng.random(400)
    grid = np.array([0.0, 0.1, 0.33, 0.7, 1.0])
    curve = d.benefit_curve(score, w, gain, grid)
    direct = [np.sum(d.membership(score, w, g) * w * gain) for g in grid]
    assert np.allclose(curve, direct)
    assert curve[0] == 0 and curve[-1] == pytest.approx(np.sum(w * gain))


def test_outcomes_hand_example():
    gain = np.zeros((d.AGE_BANDS, d.CONDITION_LEVELS))
    gain[0, 0], gain[3, 2] = 0.001, 0.010
    cells = np.array([0, 17])                                 # young with no condition; 75+ with two
    out = d.outcomes(member=np.array([1.0, 1.0]), weights=np.array([100.0, 100.0]), unvax=np.array([1.0, 1.0]),
                     cells=cells, gain=gain, deaths_ratio=np.array([0.0, 0.0, 0.1, 0.1]), delta=0.1, cost=10_000.0)
    assert out["contacts"] == 200
    assert out["new_vaccinations_per_100k_contacts"] == pytest.approx(10_000)
    assert out["hosp_averted_per_100k_contacts"] == pytest.approx(1e5 * 0.1 * (0.1 + 1.0) / 200)
    assert out["deaths_averted_per_100k_contacts"] == pytest.approx(1e5 * 0.1 * 1.0 * 0.1 / 200)
    assert out["contacts_per_hosp_averted"] == pytest.approx(200 / 0.11)
    assert out["breakeven_price_per_contact"] == pytest.approx(10_000 * 0.11 / 200)


def test_knowing_vaccination_status_is_never_worse_than_any_other_rule(book):
    f = people(8000, seed=3)
    w, u, cells = f["wt"].to_numpy(), f["unvax"].to_numpy(), d.cell_index(f)
    pop, cov = d.cell_tables(cells, w, u)
    gain = d.gain_per_vaccination(pop, cov, d.base_case(book))
    p_hat = np.random.default_rng(4).random(len(f))
    scores = d.policy_scores(f, p_hat, gain.reshape(-1)[cells])
    assert set(scores) == set(d.POLICIES)
    for share in (0.05, 0.2, 0.6):
        value = {k: d.outcomes(d.membership(s, w, share), w, u, cells, gain, np.zeros(4), 0.05, 1.0)
                 ["hosp_averted_per_100k_contacts"] for k, s in scores.items()}
        assert value["registry"] >= max(value.values()) - 1e-9
        assert value["highest_risk"] > value["untargeted"]


def test_floor_membership_meets_floors_and_budget():
    rng = np.random.default_rng(5)
    n = 3000
    score, w, groups = rng.random(n), rng.uniform(1, 2, n), rng.integers(0, 3, n)
    score[groups == 2] *= 0.2                                 # group 2 ranks low, so a floor must bind
    free = d.membership(score, w, 0.1)
    assert np.allclose(d.floor_membership(score, w, 0.1, groups, 0.0), free)
    for strength in (0.5, 1.0):
        m = d.floor_membership(score, w, 0.1, groups, strength)
        assert np.sum(m * w) == pytest.approx(0.1 * w.sum())
        assert m.min() >= 0 and m.max() <= 1 + 1e-12
        for g in range(3):
            got = np.sum(m[groups == g] * w[groups == g]) / np.sum(m * w)
            assert got >= strength * w[groups == g].sum() / w.sum() - 1e-9
        assert np.sum(m * w * score) <= np.sum(free * w * score) + 1e-9      # a constraint cannot help


def test_draws_are_reproducible_and_inside_published_bounds(book):
    a = d.draw_evidence(book, np.random.default_rng(7))
    b = d.draw_evidence(book, np.random.default_rng(7))
    assert np.array_equal(a.rr, b.rr) and a.cost == b.cost
    rng = np.random.default_rng(8)
    draws = [d.draw_evidence(book, rng) for _ in range(2000)]
    ve_young = np.array([e.ve[0] for e in draws])
    ve_old = np.array([e.ve[3] for e in draws])
    assert book.ve_young[0] <= ve_young.min() and ve_young.max() <= book.ve_young[2]
    assert book.ve_old[0] <= ve_old.min() and ve_old.max() <= book.ve_old[2]
    low, mode, high = book.ve_old
    assert ve_old.mean() == pytest.approx((low + 4 * mode + high) / 6, abs=0.01)   # PERT mean
    assert np.corrcoef(ve_young, ve_old)[0, 1] > 0.95         # one vaccine-match shock for all ages
    cost = np.array([e.cost for e in draws])
    assert book.cost[0] <= cost.min() and cost.max() <= book.cost[2]
    assert all(e.rr[0] == 1 and np.all(np.diff(e.rr) > 0) for e in draws)
