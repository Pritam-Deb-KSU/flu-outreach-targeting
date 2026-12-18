"""Design-based estimation for BRFSS: weighted means with Taylor-linearized standard errors,
and Rao-Wu bootstrap weights for quantities that have no simple variance formula.

BRFSS is a stratified sample (strata `_STSTR`, sampling units `_PSU`, final weight `_LLCPWT`).
Estimates for a subgroup keep every respondent in the variance calculation (domain estimation),
which is what `svyby` in R or `subpop` in Stata do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Estimate:
    value: float
    se: float
    lo: float
    hi: float
    n: int
    df: int


class Design:
    """Holds the strata, sampling units and weights of one data frame."""

    def __init__(self, frame: pd.DataFrame, strata: str = "strata", psu: str = "psu", weight: str = "wt"):
        self.n = len(frame)
        self.w = frame[weight].to_numpy(float)
        # One integer id per sampling unit and per stratum, in row order.
        unit = pd.MultiIndex.from_arrays([frame[strata].to_numpy(), frame[psu].to_numpy()])
        self.unit_id, units = pd.factorize(unit)
        self.n_units = len(units)
        unit_stratum = pd.factorize(units.get_level_values(0))[0]
        self.unit_stratum = unit_stratum
        self.n_strata = int(unit_stratum.max()) + 1
        self.units_per_stratum = np.bincount(unit_stratum, minlength=self.n_strata)
        self.df = self.n_units - self.n_strata

    def _variance_of_total(self, z: np.ndarray) -> float:
        """Variance of sum(z) under with-replacement sampling of units within strata.
        Strata with a single unit are centered on the overall mean (a conservative choice)."""
        totals = np.bincount(self.unit_id, weights=z, minlength=self.n_units)
        nh = self.units_per_stratum
        sums = np.bincount(self.unit_stratum, weights=totals, minlength=self.n_strata)
        means = sums / nh
        centre = np.where(nh[self.unit_stratum] > 1, means[self.unit_stratum], totals.mean())
        dev2 = (totals - centre) ** 2
        factor = np.where(nh > 1, nh / np.maximum(nh - 1, 1), 1.0)
        return float(np.sum(factor[self.unit_stratum] * dev2))

    def mean(self, y: np.ndarray, domain: np.ndarray | None = None, proportion: bool = False,
             level: float = 0.95) -> Estimate:
        """Weighted mean of y within a domain (boolean mask). Rows with missing y leave the domain."""
        y = np.asarray(y, float)
        inside = ~np.isnan(y) if domain is None else (np.asarray(domain, bool) & ~np.isnan(y))
        wd = np.where(inside, self.w, 0.0)
        denom = wd.sum()
        if denom == 0:
            return Estimate(np.nan, np.nan, np.nan, np.nan, 0, self.df)
        yy = np.where(inside, y, 0.0)
        value = float(np.sum(wd * yy) / denom)
        se = float(np.sqrt(self._variance_of_total(wd * (yy - value) / denom)))
        t = stats.t.ppf(0.5 + level / 2, max(self.df, 1))
        if proportion and 0 < value < 1 and se > 0:
            # Confidence interval on the logit scale keeps the limits inside 0-1.
            scale = se / (value * (1 - value))
            logit = np.log(value / (1 - value))
            lo, hi = (1 / (1 + np.exp(-(logit - t * scale))), 1 / (1 + np.exp(-(logit + t * scale))))
        else:
            lo, hi = value - t * se, value + t * se
        return Estimate(value, se, float(lo), float(hi), int(inside.sum()), self.df)

    def total(self, y: np.ndarray, domain: np.ndarray | None = None, level: float = 0.95) -> Estimate:
        y = np.asarray(y, float)
        inside = ~np.isnan(y) if domain is None else (np.asarray(domain, bool) & ~np.isnan(y))
        z = np.where(inside, self.w * np.where(inside, y, 0.0), 0.0)
        value = float(z.sum())
        se = float(np.sqrt(self._variance_of_total(z)))
        t = stats.t.ppf(0.5 + level / 2, max(self.df, 1))
        return Estimate(value, se, value - t * se, value + t * se, int(inside.sum()), self.df)

    def bootstrap_weights(self, replicates: int, seed: int) -> np.ndarray:
        """Rao-Wu rescaled bootstrap: in each stratum with n units, draw n-1 units with
        replacement and multiply each weight by (times drawn) x n/(n-1). Returns an array of
        shape (replicates, rows). Strata with one unit keep their weight."""
        rng = np.random.default_rng(seed)
        nh = self.units_per_stratum
        order = np.argsort(self.unit_stratum, kind="stable")
        start = np.concatenate([[0], np.cumsum(nh)[:-1]])
        multi = nh > 1
        draws_per = np.where(multi, nh - 1, 0)
        stratum_of_draw = np.repeat(np.arange(self.n_strata), draws_per)
        out = np.empty((replicates, self.n), dtype=np.float32)
        scale = np.where(multi, nh / np.maximum(nh - 1, 1), 1.0)[self.unit_stratum]
        for b in range(replicates):
            pick = start[stratum_of_draw] + rng.integers(0, nh[stratum_of_draw])
            counts = np.bincount(order[pick], minlength=self.n_units).astype(float)
            counts[~multi[self.unit_stratum]] = 1.0
            out[b] = (self.w * (counts * scale)[self.unit_id]).astype(np.float32)
        return out


def by_group(design: Design, frame: pd.DataFrame, y: str, group: str, labels: dict | None = None,
             domain: np.ndarray | None = None, proportion: bool = True) -> pd.DataFrame:
    """One weighted estimate of `y` per level of `group`, as a tidy table."""
    rows = []
    values = frame[y].to_numpy(float)
    codes = frame[group].to_numpy()
    for level in np.sort(pd.unique(codes)):
        mask = codes == level
        if domain is not None:
            mask &= domain
        est = design.mean(values, mask, proportion=proportion)
        weighted_n = float(design.w[mask & ~np.isnan(values)].sum())
        rows.append({"group": group, "level": level,
                     "label": (labels or {}).get(level, str(level)),
                     "estimate": est.value, "se": est.se, "lo": est.lo, "hi": est.hi,
                     "n": est.n, "weighted_adults": weighted_n})
    return pd.DataFrame(rows)
