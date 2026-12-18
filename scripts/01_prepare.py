"""Step 1. Read the CDC BRFSS file and build the person-level analysis file.

    python scripts/01_prepare.py                      # uses the path in config.yaml
    python scripts/01_prepare.py --source /path/to/LLCP2025XPT.zip
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flutarget import config, io, prep, validate


def main() -> None:
    cfg = config.load()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=cfg["paths"]["raw"],
                        help="CDC zip (LLCP2025XPT.zip) or the unzipped .XPT file")
    args = parser.parse_args()
    if not args.source.exists():
        raise SystemExit(f"{args.source} not found. See data/README.md for the download link.")

    raw = io.read_brfss(args.source)
    derived = prep.derive(raw)
    analysis, flow = prep.analysis_sample(derived)

    interim = cfg["paths"]["interim"]
    analysis.to_parquet(interim / "analysis.parquet", index=False)
    flow.to_csv(cfg["paths"]["tables"] / "sample_flow.csv", index=False)
    provenance = {
        "source_file": args.source.name,
        "source_sha256": io.sha256(args.source),
        "records_in_source": int(len(raw)),
        "jurisdictions_in_source": int(raw["_STATE"].nunique()),
        "records_in_analysis": int(len(analysis)),
        "jurisdictions_in_analysis": int(analysis["state"].nunique()),
    }
    (cfg["paths"]["tables"] / "data_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(flow.to_string(index=False))
    print(json.dumps(provenance, indent=2))

    # Check the file and the weighting code against CDC's own published state figures.
    check = validate.published_flu_shot_65plus(raw, cfg["paths"]["validation"] / "cdc_brfss_2025_flu_shot_65plus.csv")
    check.to_csv(cfg["paths"]["tables"] / "validation_cdc_published.csv", index=False)
    worst = check["difference_points"].abs().max()
    width = (check["half_width"] - check["half_width_cdc"]).abs().max()
    print(f"CDC published check: {int(check['counts_match'].sum())} of {len(check)} jurisdictions match on "
          f"respondent counts; largest gap {worst:.3f} points; largest gap in interval half-width {width:.2f} points")
    if not check["counts_match"].all() or worst > 0.01:
        raise SystemExit("The file does not reproduce CDC's published figures. Stop and investigate.")


if __name__ == "__main__":
    main()
