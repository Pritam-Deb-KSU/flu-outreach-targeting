"""Load config.yaml and resolve paths relative to the repository root."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as handle:
        cfg = yaml.safe_load(handle)
    cfg["paths"] = {key: ROOT / value for key, value in cfg["paths"].items()}
    for key in ("interim", "tables", "figures"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    return cfg
