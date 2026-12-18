"""Recodes are checked on a handful of made-up respondents."""

import numpy as np
import pandas as pd

from flutarget import io, prep


def raw_rows(**overrides):
    """Three made-up respondents with every column the analysis reads."""
    base = {c: [1.0, 1.0, 1.0] for c in io.READ_COLUMNS}
    base.update({
        "_STATE": [13.0, 13.0, 72.0], "_STSTR": [131011.0, 131012.0, 721011.0],
        "_PSU": [2025000001.0, 2025000002.0, 2025000003.0], "_LLCPWT": [100.0, 200.0, 50.0],
        "IYEAR": [2025.0, 2025.0, 2026.0], "IMONTH": [3.0, 11.0, 1.0],
        "FLUSHOT7": [2.0, 1.0, 7.0], "_AGE80": [34.0, 80.0, 66.0], "_SEX": [2.0, 1.0, 2.0],
        "_IMPRACE": [2.0, 1.0, 5.0], "_EDUCAG": [4.0, 9.0, 2.0], "_INCOMG1": [3.0, 9.0, 7.0],
        "EMPLOY1": [1.0, 7.0, 9.0], "MARITAL": [6.0, 3.0, 9.0], "RENTHOM1": [2.0, 1.0, 7.0],
        "VETERAN3": [2.0, 1.0, 9.0], "_CHLDCNT": [3.0, 1.0, 9.0], "PRIMINS2": [88.0, 3.0, 77.0],
        "PERSDOC3": [3.0, 2.0, 9.0], "MEDCOST1": [1.0, 2.0, 7.0], "CHECKUP1": [8.0, 1.0, 9.0],
        "CVDINFR4": [2.0, 1.0, 7.0], "CVDCRHD4": [2.0, 2.0, 2.0], "CVDSTRK3": [2.0, 1.0, 2.0],
        "_ASTHMS1": [1.0, 2.0, 9.0], "CHCCOPD3": [2.0, 1.0, 2.0], "DIABETE4": [4.0, 1.0, 2.0],
        "CHCKDNY2": [2.0, 2.0, 2.0], "_BMI5": [4150.0, 2400.0, np.nan], "_BMI5CAT": [4.0, 2.0, np.nan],
        "PREGNANT": [1.0, np.nan, 2.0], "_SMOKER3": [1.0, 3.0, 9.0], "_TOTINDA": [2.0, 1.0, 9.0],
        "GENHLTH": [2.0, 4.0, 9.0], "_METSTAT": [1.0, 2.0, np.nan], "_URBSTAT": [1.0, 2.0, np.nan],
    })
    base.update(overrides)
    return pd.DataFrame(base)


def test_outcome_age_and_demographics():
    d = prep.derive(raw_rows())
    assert d["unvax"].tolist()[:2] == [1.0, 0.0] and np.isnan(d["unvax"][2])   # 7 = don't know
    assert d["age_band"].tolist() == [0, 3, 2]
    assert d["age5"].tolist() == [2, 12, 9]
    assert d["female"].tolist() == [1, 0, 1]
    assert d["educ"].tolist() == [4, 0, 2] and d["income"].tolist() == [3, 0, 7]
    assert d["employ"].tolist() == [1, 4, 0] and d["marital"].tolist() == [1, 3, 0]
    assert d["kids"].tolist() == [2, 1, 0]


def test_access_and_conditions():
    d = prep.derive(raw_rows())
    assert d["insurance"].tolist() == [6, 2, 0]          # uninsured, Medicare, unknown
    assert d["hasdoc"].tolist() == [2, 1, 0]
    assert d["costbar"].tolist() == [1, 0, 0]
    assert d["checkup"].tolist() == [4, 1, 0]            # "never" joins "5 or more years"
    assert d["heart"].tolist() == [0, 1, 0]
    assert d["asthma_now"].tolist() == [1, 0, 0]
    assert d["diabetes"].tolist() == [0, 1, 0]           # prediabetes and pregnancy-only do not count
    assert d["bmi40"].tolist() == [1, 0, 0] and d["bmi"].tolist() == [4, 2, 0]
    assert d["pregnant"].tolist() == [1, 0, 0]
    assert d["n_highrisk"].tolist() == [2, 4, 0]         # asthma + BMI 40; heart, stroke, COPD, diabetes
    assert d["metro"].tolist() == [1, 2, 0] and d["urban"].tolist() == [1, 2, 0]


def test_every_category_has_a_label():
    d = prep.derive(raw_rows())
    for column, labels in prep.LABELS.items():
        assert set(d[column].unique()) <= set(labels) | {0}, column


def test_analysis_sample_drops_territories_and_reweights_within_cells():
    raw = pd.concat([raw_rows()] * 4, ignore_index=True)
    raw["_PSU"] = 2025000000.0 + np.arange(len(raw))
    raw.loc[3, "FLUSHOT7"] = 9.0           # one Georgia respondent aged 34 refuses
    d = prep.derive(raw)
    kept, flow = prep.analysis_sample(d)
    assert set(kept["state"]) == {13}
    assert kept["unvax"].notna().all()
    assert flow["records"].tolist() == [12, 8, 7]
    in_states = d[d["state"] == 13]
    assert kept["wt"].sum() == np.float64(in_states["wt"].sum())      # total preserved
    young = kept[kept["age_band"] == 0]
    assert young["wt"].sum() == in_states.loc[in_states["age_band"] == 0, "wt"].sum()
    assert np.allclose(young["wt"], 400 / 3)                           # 4 x 100 shared by 3 who answered
