"""Run the whole analysis, from the CDC file to RESULTS.md.

    python run_all.py                                   # CDC file at the path in config.yaml
    python run_all.py --source /path/to/LLCP2025XPT.zip

About 10 minutes on a two-core machine; most of it is step 3 (boosted trees, state by state).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("01_prepare.py", "read the CDC file, check it against CDC's published figures"),
    ("02_describe.py", "who is unvaccinated"),
    ("03_model.py", "prediction model, validated by leaving each state out"),
    ("04_decision.py", "decision model and targeting rules"),
    ("05_featured_state.py", "national versus local model in the featured state"),
    ("06_uncertainty.py", "probabilistic sensitivity analysis"),
    ("07_figures.py", "figures"),
    ("08_report.py", "RESULTS.md and the README findings"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, help="CDC zip or .XPT (default: the path in config.yaml)")
    parser.add_argument("--from-step", type=int, default=1, help="start at this step (1-8)")
    args = parser.parse_args()
    isolated = ["-I"] if sys.flags.isolated else []      # keep the parent's isolated mode
    isolated += [f"-W{option}" for option in sys.warnoptions]   # and its warning filters
    for number, (script, what) in enumerate(STEPS, start=1):
        if number < args.from_step:
            continue
        extra = ["--source", str(args.source)] if number == 1 and args.source else []
        print(f"\n[{number}/{len(STEPS)}] {what}  (scripts/{script})", flush=True)
        started = time.time()
        code = subprocess.run([sys.executable, *isolated, str(ROOT / "scripts" / script), *extra], cwd=ROOT).returncode
        if code != 0:
            print(f"step {number} failed; stopping", file=sys.stderr)
            return code
        print(f"    done in {time.time() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
