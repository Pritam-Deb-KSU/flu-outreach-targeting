"""Step 5. Does a national model hold up in the featured state, and would a state-only model
do better?

Three ways to score the state's adults are compared on held-out respondents from that state:
  national       trained on every other state (never saw this one)
  recalibrated   the national model with its intercept and slope refitted on local interviews
  local          trained only on local interviews (ridge penalty chosen by cross-validation)
for local samples of increasing size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flutarget import analysis, config, decision, model

SIZES = [250, 500, 1000, 2000, 3000, 4000]
REPEATS = 30


def main() -> None:
    cfg = config.load()
    tables = cfg["paths"]["tables"]
    S = analysis.load(cfg)
    idx = S.regions["state"]
    name = S.region_names["state"]
    main_model = cfg["model"]["main"]
    x_all, _ = model.design_matrix(S.frame, main_model)
    x, y, w = x_all[idx], S.u[idx], S.w[idx]
    p_national = S.preds[f"p_{main_model}"].to_numpy()[idx]
    cells = S.cells[idx]
    gain_person = S.gain.reshape(-1)[cells]
    delta = S.book.delta["text_reminder"]
    share = float(cfg["decision"]["headline_budget"])
    deaths = decision.deaths_per_hosp(S.ev)
    rng = np.random.default_rng(cfg["seed"] + 5)

    # Calibration of the national model in the state: tenths of predicted risk
    edges = model.weighted_quantile(p_national, w, np.linspace(0, 1, 11))
    tenth = np.clip(np.searchsorted(edges, p_national, side="right") - 1, 0, 9)
    cal = []
    for t in range(10):
        m = tenth == t
        obs = np.sum(w[m] * y[m]) / w[m].sum()
        eff = w[m].sum() ** 2 / np.sum(w[m] ** 2)          # effective sample size
        half = 1.96 * np.sqrt(obs * (1 - obs) / eff)
        cal.append({"state": name, "tenth": t + 1, "n": int(m.sum()),
                    "predicted": np.sum(w[m] * p_national[m]) / w[m].sum(), "observed": obs,
                    "lo": obs - half, "hi": obs + half})
    pd.DataFrame(cal).to_csv(tables / "state_calibration.csv", index=False)
    grid = np.linspace(np.quantile(p_national, 0.01), np.quantile(p_national, 0.99), 60)
    pd.DataFrame({"state": name, "predicted": grid,
                  "observed_smooth": model.calibration_curve(y, p_national, w, grid)}
                 ).to_csv(tables / "state_calibration_curve.csv", index=False)

    # Learning curve: train on a random subset of local interviews, test on the rest
    rows = []
    n_state = len(idx)
    for size in [s for s in SIZES if s <= n_state - 1000]:
        for r in range(REPEATS):
            train = np.zeros(n_state, bool)
            train[rng.choice(n_state, size, replace=False)] = True
            test = ~train
            wt = w[train] / w[train].mean()
            candidates = {"national": p_national[test],
                          "recalibrated": model.recalibrate(y[train], p_national[train], w[train])(p_national[test])}
            if y[train].min() != y[train].max():
                local = model.fit_logistic_tuned(x[train], y[train].astype(int), wt, seed=r)
                candidates["local"] = local.predict_proba(x[test])[:, 1]
            for label, p in candidates.items():
                perf = model.performance(y[test], p, w[test])
                member = decision.membership(p * gain_person[test], w[test], share)
                out = decision.outcomes(member, w[test], y[test], cells[test], S.gain, deaths, delta, S.ev.cost)
                rows.append({"state": name, "local_interviews": size, "repeat": r, "model": label,
                             "log_loss": perf["log_loss"], "brier": perf["brier"],
                             "c_statistic": perf["c_statistic"], "calibration_slope": perf["calibration_slope"],
                             "abs_observed_minus_expected": abs(perf["observed"] - perf["expected"]),
                             "ici": perf["ici"],
                             "hosp_averted_per_100k_contacts": out["hosp_averted_per_100k_contacts"]})
    runs = pd.DataFrame(rows)
    metrics = ["log_loss", "brier", "c_statistic", "calibration_slope", "abs_observed_minus_expected", "ici",
               "hosp_averted_per_100k_contacts"]
    summary = (runs.groupby(["state", "local_interviews", "model"])[metrics]
               .agg(["mean", lambda v: np.percentile(v, 2.5), lambda v: np.percentile(v, 97.5)]))
    summary.columns = [f"{m}_{s}" for m, s in zip(summary.columns.get_level_values(0),
                                                    ["mean", "lo", "hi"] * len(metrics))]
    summary = summary.reset_index()
    summary.to_csv(tables / "state_learning_curve.csv", index=False)

    # Paired difference: how often does the local model beat the national one on log loss?
    wide = runs.pivot_table(index=["local_interviews", "repeat"], columns="model", values="log_loss")
    wins = [{"state": name, "local_interviews": size,
             "local_beats_national_share": float((grp["local"] < grp["national"]).mean()),
             "recalibrated_beats_national_share": float((grp["recalibrated"] < grp["national"]).mean()),
             "mean_log_loss_local_minus_national": float((grp["local"] - grp["national"]).mean())}
            for size, grp in wide.groupby(level=0)]
    pd.DataFrame(wins).to_csv(tables / "state_local_vs_national.csv", index=False)
    print(summary[["local_interviews", "model", "log_loss_mean", "c_statistic_mean", "calibration_slope_mean",
                   "hosp_averted_per_100k_contacts_mean"]].round(4).to_string(index=False))
    print(pd.DataFrame(wins).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
