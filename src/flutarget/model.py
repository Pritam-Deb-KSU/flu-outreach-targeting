"""Predicting who has not had a flu vaccine, and measuring how well the prediction travels.

Three sets of predictors mirror what different organizations actually know about a person:
  mailing_list  age, sex, metropolitan or not
  health_plan   adds diagnoses, insurance type, usual provider, time since last checkup,
                body size and smoking (what a clinic or insurer has on file)
  full_survey   adds education, income, work, family, race and ethnicity, self-rated health
                and disability (what only a survey knows)

Validation is "leave one state out": the model that scores a state never saw that state.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

CATEGORICAL = {
    "mailing_list": ["age5", "metro"],
    "health_plan": ["age5", "metro", "insurance", "hasdoc", "checkup", "bmi", "smoker"],
    "full_survey": ["age5", "metro", "insurance", "hasdoc", "checkup", "bmi", "smoker", "raceeth",
                    "educ", "income", "employ", "marital", "home", "kids", "genhlth", "phys14",
                    "ment14", "active"],
}
BINARY = {
    "mailing_list": ["female"],
    "health_plan": ["female", "costbar", "heart", "stroke", "asthma_now", "copd", "diabetes", "ckd",
                    "bmi40", "pregnant", "hypertension", "depression", "arthritis", "cancer",
                    "skin_cancer"],
    "full_survey": ["female", "costbar", "heart", "stroke", "asthma_now", "copd", "diabetes", "ckd",
                    "bmi40", "pregnant", "hypertension", "depression", "arthritis", "cancer",
                    "skin_cancer", "veteran", "deaf", "blind", "decide", "diffwalk", "diffdress",
                    "diffalone"],
}
# Interactions with broad age group, used by the logistic model only (trees find their own).
AGE_INTERACTIONS = {
    "mailing_list": ["female"],
    "health_plan": ["female", "insurance", "hasdoc", "checkup", "any_condition"],
    "full_survey": ["female", "insurance", "hasdoc", "checkup", "any_condition", "raceeth", "educ"],
}
TIERS = list(CATEGORICAL)


def design_matrix(frame: pd.DataFrame, tier: str, interactions: bool = False) -> tuple[np.ndarray, list[str]]:
    """Indicator columns for every level of every predictor (first level dropped), plus
    age-group interactions. Levels come from the whole file so every state gets the same columns."""
    blocks, names = [], []
    age4 = frame["age_band"].to_numpy()

    def add(values: np.ndarray, label: str):
        blocks.append(values.astype(np.float32)[:, None])
        names.append(label)

    indicator = {}
    for column in CATEGORICAL[tier]:
        codes = frame[column].to_numpy()
        levels = np.sort(pd.unique(codes))
        indicator[column] = [(lvl, codes == lvl) for lvl in levels[1:]]
        for lvl, mask in indicator[column]:
            add(mask, f"{column}={lvl}")
    for column in BINARY[tier]:
        add(frame[column].to_numpy() == 1, column)
    if interactions:
        any_condition = frame[["heart", "stroke", "asthma_now", "copd", "diabetes", "ckd"]].to_numpy().any(axis=1)
        for column in AGE_INTERACTIONS[tier]:
            if column == "any_condition":
                terms = [("1", any_condition)]
            elif column in indicator:
                terms = indicator[column]
            else:
                terms = [("1", frame[column].to_numpy() == 1)]
            for band in (1, 2, 3):
                for lvl, mask in terms:
                    add(mask & (age4 == band), f"age_band={band}:{column}={lvl}")
    return np.hstack(blocks), names


# scikit-learn 1.10 renamed the penalty argument: alpha = 1 / C gives the same fit.
_PENALTY_IS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def fit_logistic(x, y, w, c: float = 100.0):
    """Weighted logistic regression with a ridge penalty of 1/c. The default is too weak to
    matter with hundreds of thousands of respondents; a smaller `c` shrinks coefficients for
    small local samples."""
    penalty = {"alpha": 1.0 / c} if _PENALTY_IS_ALPHA else {"C": c}
    model = LogisticRegression(solver="newton-cholesky", max_iter=200, **penalty)
    model.fit(x, y, sample_weight=w)
    return model


def fit_boosting(x, y, w, seed=0):
    model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                           min_samples_leaf=200, l2_regularization=1.0,
                                           early_stopping=False, random_state=seed)
    model.fit(x, y, sample_weight=w)
    return model


def leave_one_state_out(frame: pd.DataFrame, x: np.ndarray, fit=fit_logistic) -> np.ndarray:
    """Out-of-state predicted probability of being unvaccinated for every respondent."""
    y = frame["unvax"].to_numpy().astype(int)
    w = (frame["wt"] / frame["wt"].mean()).to_numpy()
    states = frame["state"].to_numpy()
    out = np.full(len(frame), np.nan)
    for s in np.sort(pd.unique(states)):
        test = states == s
        model = fit(x[~test], y[~test], w[~test])
        out[test] = model.predict_proba(x[test])[:, 1]
    return out


# ---------------------------------------------------------------- performance measures

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _weighted_logistic(design, y, w, offset=None, iters=50):
    """Newton-Raphson for a small weighted logistic regression. Returns the coefficients."""
    beta = np.zeros(design.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(iters):
        eta = np.clip(design @ beta + off, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        grad = design.T @ (w * (y - mu))
        hess = (design * (w * mu * (1 - mu))[:, None]).T @ design
        step = np.linalg.solve(hess + 1e-10 * np.eye(len(beta)), grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta


def _spline_basis(z, knots):
    """Restricted cubic spline basis (linear beyond the outer knots)."""
    k = np.asarray(knots, float)
    cols = [np.ones_like(z), z]
    scale = (k[-1] - k[0]) ** 2
    for j in range(len(k) - 2):
        term = (np.maximum(z - k[j], 0) ** 3
                - np.maximum(z - k[-2], 0) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
                + np.maximum(z - k[-1], 0) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2]))
        cols.append(term / scale)
    return np.column_stack(cols)


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return np.interp(np.asarray(q) * cum[-1], cum, values[order])


def calibration_curve(y, p, w, grid=None):
    """Smooth calibration curve: observed share as a flexible function of the predicted one."""
    z = _logit(p)
    knots = weighted_quantile(z, w, [0.05, 0.35, 0.65, 0.95])
    if np.min(np.diff(knots)) <= 1e-8:
        knots = np.linspace(z.min(), z.max() + 1e-6, 4)
    beta = _weighted_logistic(_spline_basis(z, knots), y, w)
    def curve(points):
        eta = _spline_basis(_logit(np.asarray(points, float)), knots) @ beta
        return 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
    return curve if grid is None else curve(grid)


def performance(y, p, w) -> dict:
    """Weighted discrimination and calibration of predictions p for outcomes y."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    w = np.asarray(w, float)
    z = _logit(p)
    ones = np.ones_like(z)
    slope_fit = _weighted_logistic(np.column_stack([ones, z]), y, w)
    citl = _weighted_logistic(ones[:, None], y, w, offset=z)[0]
    observed, expected = np.sum(w * y) / w.sum(), np.sum(w * p) / w.sum()
    smooth = calibration_curve(y, p, w)(p)
    return {
        "n": int(len(y)),
        "observed": observed,
        "expected": expected,
        "c_statistic": roc_auc_score(y, p, sample_weight=w),
        "oe_ratio": observed / expected,
        "calibration_in_the_large": citl,
        "calibration_slope": slope_fit[1],
        "ici": float(np.sum(w * np.abs(smooth - p)) / w.sum()),
        "brier": float(np.sum(w * (y - p) ** 2) / w.sum()),
        "log_loss": float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum()),
    }


def recalibrate(y, p, w):
    """Logistic recalibration (intercept and slope) fitted on one sample; returns a function."""
    a, b = _weighted_logistic(np.column_stack([np.ones(len(p)), _logit(p)]), np.asarray(y, float),
                              np.asarray(w, float))
    return lambda q: 1 / (1 + np.exp(-(a + b * _logit(q))))


# ---------------------------------------------------------------- pooling across states

def random_effects(estimates, ses, level: float = 0.95) -> dict:
    """Random-effects meta-analysis (REML) with a Hartung-Knapp confidence interval and a
    prediction interval for a new state (Higgins, Thompson and Spiegelhalter 2009)."""
    y = np.asarray(estimates, float)
    v = np.asarray(ses, float) ** 2
    k = len(y)

    def neg_restricted_loglik(tau2):
        wi = 1 / (v + tau2)
        mu = np.sum(wi * y) / np.sum(wi)
        return 0.5 * (np.sum(np.log(v + tau2)) + np.log(np.sum(wi)) + np.sum(wi * (y - mu) ** 2))

    upper = max(10 * np.var(y, ddof=1), 1e-8)
    tau2 = float(optimize.minimize_scalar(neg_restricted_loglik, bounds=(0, upper), method="bounded",
                                          options={"xatol": 1e-12}).x)
    if neg_restricted_loglik(0.0) <= neg_restricted_loglik(tau2):
        tau2 = 0.0
    wi = 1 / (v + tau2)
    mu = float(np.sum(wi * y) / np.sum(wi))
    se_hk = float(np.sqrt(np.sum(wi * (y - mu) ** 2) / ((k - 1) * np.sum(wi))))
    t_ci = stats.t.ppf(0.5 + level / 2, k - 1)
    t_pi = stats.t.ppf(0.5 + level / 2, k - 2)
    half_pi = t_pi * np.sqrt(tau2 + se_hk ** 2)
    q = float(np.sum((y - np.sum(y / v) / np.sum(1 / v)) ** 2 / v))
    return {"k": k, "pooled": mu, "se": se_hk, "lo": mu - t_ci * se_hk, "hi": mu + t_ci * se_hk,
            "tau": float(np.sqrt(tau2)), "pi_lo": mu - half_pi, "pi_hi": mu + half_pi,
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}


def fit_logistic_tuned(x, y, w, grid=(0.01, 0.05, 0.2, 1.0, 5.0), folds: int = 5, seed: int = 0):
    """Ridge logistic regression with the penalty chosen by weighted cross-validated log loss.
    This is what a careful analyst would do with a small local sample."""
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % folds
    loss = np.zeros(len(grid))
    for j, c in enumerate(grid):
        for k in range(folds):
            tr, te = fold != k, fold == k
            if y[tr].min() == y[tr].max():
                loss[j] = np.inf
                continue
            p = np.clip(fit_logistic(x[tr], y[tr], w[tr], c).predict_proba(x[te])[:, 1], 1e-6, 1 - 1e-6)
            loss[j] -= np.sum(w[te] * (y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)))
    return fit_logistic(x, y, w, grid[int(np.argmin(loss))])
