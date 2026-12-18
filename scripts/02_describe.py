"""Step 2. Who has not had a flu vaccine: weighted shares with confidence intervals."""

from __future__ import annotations

import pandas as pd

from flutarget import config, decision, prep, survey


def main() -> None:
    cfg = config.load()
    tables = cfg["paths"]["tables"]
    a = pd.read_parquet(cfg["paths"]["interim"] / "analysis.parquet")
    a["conditions"] = decision.condition_count(a)
    design = survey.Design(a)
    state = int(cfg["featured_state"])
    regions = {f"{a['state'].nunique() - 1} states and DC": None,
               prep.STATE_NAME[state]: (a["state"] == state).to_numpy()}
    labels = {"age_band": dict(enumerate(prep.AGE_BAND_LABELS)), "female": {0: "Men", 1: "Women"},
              "conditions": {0: "No chronic condition", 1: "One", 2: "Two", 3: "Three", 4: "Four or more"},
              **prep.LABELS}
    rows = []
    for region, mask in regions.items():
        overall = design.mean(a["unvax"].to_numpy(), mask, proportion=True)
        rows.append({"region": region, "group": "all", "label": "All adults", "estimate": overall.value,
                     "lo": overall.lo, "hi": overall.hi, "n": overall.n,
                     "weighted_adults": float(a["wt"].sum() if mask is None else a.loc[mask, "wt"].sum())})
        for group in ["age_band", "female", "conditions", "raceeth", "educ", "income", "insurance",
                      "hasdoc", "checkup", "urban"]:
            t = survey.by_group(design, a, "unvax", group, labels[group], domain=mask)
            t.insert(0, "region", region)
            rows += t.drop(columns=["level", "se"]).to_dict("records")
    pd.DataFrame(rows).to_csv(tables / "coverage_by_group.csv", index=False)

    by_state = survey.by_group(design, a, "unvax", "state", prep.STATE_NAME)
    by_state["abbr"] = by_state["level"].map(prep.STATE_ABBR)
    by_state.drop(columns=["group"]).to_csv(tables / "coverage_by_state.csv", index=False)
    print(pd.DataFrame(rows).query("group in ['all', 'age_band']")[["region", "label", "estimate", "lo", "hi", "n"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
