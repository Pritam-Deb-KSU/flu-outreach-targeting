"""Shared set-up for the decision scripts: data, predictions, evidence, scores and regions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import decision, prep


@dataclass
class Setup:
    cfg: dict
    frame: pd.DataFrame
    preds: pd.DataFrame
    w: np.ndarray
    u: np.ndarray
    cells: np.ndarray
    book: decision.EvidenceBook
    ev: decision.Evidence
    pop: np.ndarray
    cov: np.ndarray
    gain: np.ndarray               # base-case hospitalizations prevented per vaccination, 4 x 5
    scores: dict[str, np.ndarray]
    regions: dict[str, np.ndarray]  # region key -> row numbers
    region_names: dict[str, str]
    shares: dict[str, list[float]]  # region key -> budget shares to evaluate

    def gain_for(self, ev: decision.Evidence) -> np.ndarray:
        return self.gain if ev is self.ev else decision.gain_per_vaccination(self.pop, self.cov, ev)

    def evaluate(self, region: str, member: np.ndarray, delta: float, ev: decision.Evidence | None = None,
                 multiplier: np.ndarray | None = None) -> dict:
        idx = self.regions[region]
        ev = ev or self.ev
        return decision.outcomes(member, self.w[idx], self.u[idx], self.cells[idx], self.gain_for(ev),
                                 decision.deaths_per_hosp(ev), delta, ev.cost,
                                 None if multiplier is None else multiplier[idx])

    def member(self, region: str, policy: str, share: float, scores: dict | None = None) -> np.ndarray:
        idx = self.regions[region]
        return decision.membership((scores or self.scores)[policy][idx], self.w[idx], share)


def load(cfg: dict) -> Setup:
    interim = cfg["paths"]["interim"]
    frame = pd.read_parquet(interim / "analysis.parquet")
    preds = pd.read_parquet(interim / "predictions.parquet")
    if not np.array_equal(frame["psu"].to_numpy(), preds["psu"].to_numpy()):
        raise RuntimeError("predictions.parquet does not line up with analysis.parquet; rerun step 3")
    w = frame["wt"].to_numpy(float)
    u = frame["unvax"].to_numpy(float)
    cells = decision.cell_index(frame)
    book = decision.load_evidence(cfg["paths"]["external"])
    ev = decision.base_case(book)
    pop, cov = decision.cell_tables(cells, w, u)
    gain = decision.gain_per_vaccination(pop, cov, ev)
    p = preds[f"p_{cfg['model']['main']}"].to_numpy()
    scores = decision.policy_scores(frame, p, gain.reshape(-1)[cells])
    state = int(cfg["featured_state"])
    state_rows = np.flatnonzero(frame["state"].to_numpy() == state)
    regions = {"us": np.arange(len(frame)), "state": state_rows}
    names = {"us": f"{frame['state'].nunique() - 1} states and DC", "state": prep.STATE_NAME[state]}
    budgets = [float(b) for b in cfg["decision"]["budgets"]]
    state_adults = w[state_rows].sum()
    shares = {"us": budgets,
              "state": budgets + [k / state_adults for k in cfg["decision"]["georgia_contacts"]]}
    return Setup(cfg, frame, preds, w, u, cells, book, ev, pop, cov, gain, scores, regions, names, shares)
