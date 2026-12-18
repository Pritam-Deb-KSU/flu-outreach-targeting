"""Check the file and the estimation code against numbers CDC has published."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import prep, survey


def published_flu_shot_65plus(raw: pd.DataFrame, reference_csv: str | Path) -> pd.DataFrame:
    """CDC's Prevalence & Trends tool publishes, for every state, the share of adults 65+ with a
    flu vaccine in the past year (calculated variable _FLSHOT7) and the number of respondents.
    Recompute both from the raw file with the raw weights and compare."""
    ref = pd.read_csv(reference_csv)
    frame = pd.DataFrame({"strata": raw["_STSTR"].astype("int64"), "psu": raw["_PSU"].astype("int64"),
                          "wt": raw["_LLCPWT"].astype(float)})
    y = np.where(raw["_FLSHOT7"] == 1, 1.0, np.where(raw["_FLSHOT7"] == 2, 0.0, np.nan))
    design = survey.Design(frame)
    abbr = raw["_STATE"].map(prep.STATE_ABBR).to_numpy()
    rows = []
    for _, r in ref.iterrows():
        mask = abbr == r["abbr"]
        est = design.mean(y, mask)
        rows.append({"abbr": r["abbr"],
                     "n_yes_cdc": int(r["n_yes"]), "n_yes": int(np.sum(mask & (y == 1))),
                     "n_no_cdc": int(r["n_no"]), "n_no": int(np.sum(mask & (y == 0))),
                     "pct_yes_cdc": r["pct_yes"], "pct_yes": 100 * est.value,
                     "ci_cdc": f"{r['yes_lo']}-{r['yes_hi']}",
                     "ci": f"{100 * est.lo:.2f}-{100 * est.hi:.2f}",
                     "half_width_cdc": (r["yes_hi"] - r["yes_lo"]) / 2,
                     "half_width": 100 * (est.hi - est.lo) / 2})
    out = pd.DataFrame(rows)
    out["difference_points"] = out["pct_yes"] - out["pct_yes_cdc"]
    out["counts_match"] = (out["n_yes"] == out["n_yes_cdc"]) & (out["n_no"] == out["n_no_cdc"])
    return out
