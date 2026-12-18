"""Step 3. Predict who is unvaccinated and test the prediction state by state.

Every respondent is scored by a model that never saw their state (leave one state out).
Outputs: out-of-state predictions (person level, kept out of the repository) and tables of
discrimination and calibration, overall, by state and by population group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from flutarget import config, model, prep, survey

SPECS = [  # name, predictor set, fitter, age interactions
    ("mailing_list", "mailing_list", model.fit_logistic, False),
    ("health_plan", "health_plan", model.fit_logistic, False),
    ("full_survey", "full_survey", model.fit_logistic, False),
    ("health_plan_age_interactions", "health_plan", model.fit_logistic, True),
    ("health_plan_boosted_trees", "health_plan", model.fit_boosting, False),
]
SUBGROUPS = ["age_band", "female", "raceeth", "urban", "insurance", "educ", "income", "checkup"]


def quick(y, p, w):
    """C-statistic, log(observed/expected) and calibration slope for one bootstrap replicate."""
    z = model._logit(p)
    slope = model._weighted_logistic(np.column_stack([np.ones_like(z), z]), y, w)[1]
    return roc_auc_score(y, p, sample_weight=w), np.log(np.sum(w * y) / np.sum(w * p)), slope


def main() -> None:
    cfg = config.load()
    tables, interim = cfg["paths"]["tables"], cfg["paths"]["interim"]
    a = pd.read_parquet(interim / "analysis.parquet")
    y = a["unvax"].to_numpy(float)
    w = a["wt"].to_numpy(float)

    predictions = a[["state", "strata", "psu", "wt", "unvax"]].copy()
    rows = []
    for name, tier, fitter, interactions in SPECS:
        x, columns = model.design_matrix(a, tier, interactions)
        p = model.leave_one_state_out(a, x, fitter)
        predictions[f"p_{name}"] = p
        rows.append({"model": name, "predictors": len(columns), **model.performance(y, p, w)})
        print(f"{name}: C = {rows[-1]['c_statistic']:.4f}", flush=True)
    predictions.to_parquet(interim / "predictions.parquet", index=False)
    pd.DataFrame(rows).to_csv(tables / "model_comparison.csv", index=False)

    main_name = cfg["model"]["main"]
    reps = cfg["model"]["bootstrap_per_state"]
    by_state = []
    for name in (main_name, "full_survey"):
        p = predictions[f"p_{name}"].to_numpy()
        for s in np.sort(a["state"].unique()):
            idx = np.flatnonzero((a["state"] == s).to_numpy())
            perf = model.performance(y[idx], p[idx], w[idx])
            boot = survey.Design(a.iloc[idx]).bootstrap_weights(reps, cfg["seed"] + int(s))
            draws = np.array([quick(y[idx], p[idx], bw) for bw in boot.astype(float)])
            c = perf["c_statistic"]
            by_state.append({
                "model": name, "state": int(s), "abbr": prep.STATE_ABBR[int(s)],
                "name": prep.STATE_NAME[int(s)], **perf,
                "se_logit_c": float(np.std(model._logit(draws[:, 0]), ddof=1)),
                "se_log_oe": float(np.std(draws[:, 1], ddof=1)),
                "se_slope": float(np.std(draws[:, 2], ddof=1)),
                "c_lo": float(np.percentile(draws[:, 0], 2.5)), "c_hi": float(np.percentile(draws[:, 0], 97.5)),
                "oe_lo": float(np.exp(np.percentile(draws[:, 1], 2.5))),
                "oe_hi": float(np.exp(np.percentile(draws[:, 1], 97.5))),
                "slope_lo": float(np.percentile(draws[:, 2], 2.5)),
                "slope_hi": float(np.percentile(draws[:, 2], 97.5)),
                "logit_c": float(model._logit(np.array([c]))[0]), "log_oe": float(np.log(perf["oe_ratio"])),
            })
    by_state = pd.DataFrame(by_state)
    by_state.to_csv(tables / "model_by_state.csv", index=False)

    expit = lambda v: 1 / (1 + np.exp(-v))
    meta = []
    for name, grp in by_state.groupby("model"):
        for measure, est, se, back in [("c_statistic", "logit_c", "se_logit_c", expit),
                                       ("oe_ratio", "log_oe", "se_log_oe", np.exp),
                                       ("calibration_slope", "calibration_slope", "se_slope", lambda v: v)]:
            pooled = model.random_effects(grp[est], grp[se])
            meta.append({"model": name, "measure": measure, "states": pooled["k"],
                         "pooled": back(pooled["pooled"]), "ci_lo": back(pooled["lo"]),
                         "ci_hi": back(pooled["hi"]), "prediction_lo": back(pooled["pi_lo"]),
                         "prediction_hi": back(pooled["pi_hi"]), "tau": pooled["tau"], "i2": pooled["i2"]})
    pd.DataFrame(meta).to_csv(tables / "model_meta.csv", index=False)

    # Calibration within population groups: observed minus predicted share unvaccinated.
    design = survey.Design(a)
    labels = {"age_band": dict(enumerate(prep.AGE_BAND_LABELS)), "female": {0: "Men", 1: "Women"},
              **prep.LABELS}
    sub = []
    for name in (main_name, "full_survey"):
        gap = y - predictions[f"p_{name}"].to_numpy()
        for group in SUBGROUPS:
            codes = a[group].to_numpy()
            for level in np.sort(pd.unique(codes)):
                mask = codes == level
                est = design.mean(gap, mask)
                sub.append({"model": name, "group": group, "level": int(level),
                            "label": labels[group].get(int(level), str(level)), "n": est.n,
                            "observed": float(np.sum(w[mask] * y[mask]) / w[mask].sum()),
                            "predicted": float(np.sum(w[mask] * (y - gap)[mask]) / w[mask].sum()),
                            "observed_minus_predicted": est.value, "lo": est.lo, "hi": est.hi})
    pd.DataFrame(sub).to_csv(tables / "model_subgroups.csv", index=False)

    # The main model fitted to every state, for readers who want to see what drives it.
    x, columns = model.design_matrix(a, main_name)
    fitted = model.fit_logistic(x, y.astype(int), w / w.mean())
    coef = pd.DataFrame({"term": columns, "log_odds": fitted.coef_[0]})
    coef["odds_ratio"] = np.exp(coef["log_odds"])
    coef.loc[len(coef)] = ["(intercept)", float(fitted.intercept_[0]), np.nan]
    coef.to_csv(tables / "model_coefficients.csv", index=False)
    print(pd.DataFrame(rows)[["model", "predictors", "c_statistic", "calibration_slope", "ici", "log_loss"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
