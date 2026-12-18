"""Read the CDC BRFSS annual file (SAS transport format) without changing any value."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

# Columns the analysis reads. Everything else in the CDC file is left untouched.
READ_COLUMNS = [
    # design and timing
    "_STATE", "FMONTH", "IMONTH", "IDAY", "IYEAR", "DISPCODE", "_PSU", "_STSTR", "_LLCPWT",
    "QSTVER", "_METSTAT", "_URBSTAT",
    # demographics
    "SEXVAR", "_SEX", "_AGEG5YR", "_AGE65YR", "_AGE80", "_AGE_G", "_IMPRACE", "_RACE",
    "_HISPANC", "MARITAL", "EDUCA", "_EDUCAG", "RENTHOM1", "VETERAN3", "EMPLOY1", "CHILDREN",
    "_CHLDCNT", "INCOME3", "_INCOMG1", "PREGNANT",
    # health status
    "GENHLTH", "PHYSHLTH", "MENTHLTH", "_PHYS14D", "_MENT14D",
    # access to care
    "PRIMINS2", "PERSDOC3", "MEDCOST1", "CHECKUP1", "_HLTHPL2",
    # chronic conditions
    "BPHIGH6", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "ASTHMA3", "ASTHNOW", "_ASTHMS1",
    "CHCSCNC1", "CHCOCNC1", "CHCCOPD3", "ADDEPEV3", "CHCKDNY2", "HAVARTH4", "DIABETE4",
    # disability
    "DEAF", "BLIND", "DECIDE", "DIFFWALK", "DIFFDRES", "DIFFALON",
    # behaviors and body size
    "EXERANY2", "_TOTINDA", "_SMOKER3", "_RFBING6", "_BMI5", "_BMI5CAT",
    # immunization
    "FLUSHOT7", "FLSHTMY3", "PNEUVAC4", "TETANUS1", "SHINGLE2", "COVIDVA1", "_FLSHOT7",
]


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _unzip_xpt(source: Path, workdir: Path) -> Path:
    """CDC ships one .XPT inside the zip; its name ends in a space, so match loosely."""
    with zipfile.ZipFile(source) as archive:
        members = [m for m in archive.infolist() if m.filename.strip().upper().endswith(".XPT")]
        if len(members) != 1:
            raise ValueError(f"expected one .XPT file inside {source.name}, found {len(members)}")
        target = workdir / "brfss.xpt"
        with archive.open(members[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
    return target


def read_brfss(source: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Return the requested columns of a BRFSS annual file (a CDC .zip or an unzipped .XPT)."""
    import pyreadstat

    source = Path(source)
    columns = list(columns or READ_COLUMNS)
    with tempfile.TemporaryDirectory() as tmp:
        xpt = _unzip_xpt(source, Path(tmp)) if source.suffix.lower() == ".zip" else source
        _, meta = pyreadstat.read_xport(str(xpt), metadataonly=True)
        absent = [c for c in columns if c not in meta.column_names]
        if absent:
            raise KeyError(f"columns not in {source.name}: {absent}")
        frame, _ = pyreadstat.read_xport(str(xpt), usecols=columns)
    return frame[columns]
