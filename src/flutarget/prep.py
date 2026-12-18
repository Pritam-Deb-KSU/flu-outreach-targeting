"""Turn raw BRFSS codes into the analysis variables.

Every recode used anywhere in the project is in this file, so a reader can check each one
against the CDC codebook. "Don't know", "refused" and blank answers are never guessed:
for yes/no health questions they count as "not reported yes"; for categorical questions they
become their own "unknown" category (code 0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATE_ABBR = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL",
    13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA",
    23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE",
    32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK",
    41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT",
    51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY", 66: "GU", 72: "PR", 78: "VI",
}
STATE_NAME = {
    1: "Alabama", 2: "Alaska", 4: "Arizona", 5: "Arkansas", 6: "California", 8: "Colorado",
    9: "Connecticut", 10: "Delaware", 11: "District of Columbia", 12: "Florida", 13: "Georgia",
    15: "Hawaii", 16: "Idaho", 17: "Illinois", 18: "Indiana", 19: "Iowa", 20: "Kansas",
    21: "Kentucky", 22: "Louisiana", 23: "Maine", 24: "Maryland", 25: "Massachusetts",
    26: "Michigan", 27: "Minnesota", 28: "Mississippi", 29: "Missouri", 30: "Montana",
    31: "Nebraska", 32: "Nevada", 33: "New Hampshire", 34: "New Jersey", 35: "New Mexico",
    36: "New York", 37: "North Carolina", 38: "North Dakota", 39: "Ohio", 40: "Oklahoma",
    41: "Oregon", 42: "Pennsylvania", 44: "Rhode Island", 45: "South Carolina",
    46: "South Dakota", 47: "Tennessee", 48: "Texas", 49: "Utah", 50: "Vermont", 51: "Virginia",
    53: "Washington", 54: "West Virginia", 55: "Wisconsin", 56: "Wyoming", 66: "Guam",
    72: "Puerto Rico", 78: "U.S. Virgin Islands",
}
TERRITORIES = (66, 72, 78)

AGE5_LABELS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64",
               "65-69", "70-74", "75-79", "80+"]
AGE_BAND_LABELS = ["18-49", "50-64", "65-74", "75+"]

# Category labels for every categorical analysis variable (code 0 is always "unknown").
LABELS = {
    "raceeth": {1: "White, non-Hispanic", 2: "Black, non-Hispanic", 3: "Asian, non-Hispanic",
                4: "American Indian or Alaska Native, non-Hispanic", 5: "Hispanic",
                6: "Other or multiple, non-Hispanic"},
    "educ": {0: "Unknown", 1: "Less than high school", 2: "High school graduate",
             3: "Some college", 4: "College graduate"},
    "income": {0: "Unknown", 1: "Under $15,000", 2: "$15,000-24,999", 3: "$25,000-34,999",
               4: "$35,000-49,999", 5: "$50,000-99,999", 6: "$100,000-199,999",
               7: "$200,000 or more"},
    "employ": {0: "Unknown", 1: "Working", 2: "Out of work", 3: "Homemaker or student",
               4: "Retired", 5: "Unable to work"},
    "marital": {0: "Unknown", 1: "Married or partnered", 2: "Divorced or separated",
                3: "Widowed", 4: "Never married"},
    "home": {0: "Unknown", 1: "Owns home", 2: "Rents", 3: "Other arrangement"},
    "kids": {0: "Unknown", 1: "No children at home", 2: "One or two", 3: "Three or more"},
    "insurance": {0: "Unknown", 1: "Private", 2: "Medicare", 3: "Medicaid or other state plan",
                  4: "Military or VA", 5: "Indian Health Service or other public",
                  6: "Uninsured"},
    "hasdoc": {0: "Unknown", 1: "Has a personal provider", 2: "No personal provider"},
    "checkup": {0: "Unknown", 1: "Checkup within 1 year", 2: "1 to 2 years ago",
                3: "2 to 5 years ago", 4: "5 or more years ago, or never"},
    "bmi": {0: "Unknown", 1: "Underweight", 2: "Healthy weight", 3: "Overweight", 4: "Obesity"},
    "smoker": {0: "Unknown", 1: "Smokes every day", 2: "Smokes some days", 3: "Former smoker",
               4: "Never smoked"},
    "active": {0: "Unknown", 1: "Any leisure-time activity", 2: "No leisure-time activity"},
    "genhlth": {0: "Unknown", 1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    "phys14": {0: "Unknown", 1: "0 days", 2: "1-13 days", 3: "14 or more days"},
    "ment14": {0: "Unknown", 1: "0 days", 2: "1-13 days", 3: "14 or more days"},
    "metro": {0: "Unknown", 1: "Metropolitan county", 2: "Non-metropolitan county"},
    "urban": {0: "Unknown", 1: "Urban county", 2: "Rural county"},
}

# The conditions CDC lists as raising the risk of serious flu complications that BRFSS asks about.
HIGH_RISK_FLAGS = ["asthma_now", "copd", "heart", "stroke", "diabetes", "ckd", "bmi40"]


def _yes(series: pd.Series) -> pd.Series:
    return (series == 1).astype("int8")


def _recode(series: pd.Series, mapping: dict[int, int]) -> pd.Series:
    """Map raw codes to analysis codes; anything not listed (don't know, refused, blank) is 0."""
    return series.map(mapping).fillna(0).astype("int8")


def derive(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)

    # Design
    d["state"] = raw["_STATE"].astype("int16")
    d["strata"] = raw["_STSTR"].astype("int64")
    d["psu"] = raw["_PSU"].astype("int64")
    d["wt"] = raw["_LLCPWT"].astype("float64")
    d["iyear"] = raw["IYEAR"].astype("int16")
    d["imonth"] = raw["IMONTH"].astype("int8")

    # Outcome: no flu vaccine in the 12 months before the interview (FLUSHOT7: 1 yes, 2 no).
    d["unvax"] = np.where(raw["FLUSHOT7"] == 2, 1.0, np.where(raw["FLUSHOT7"] == 1, 0.0, np.nan))

    # Age: CDC's imputed age, top-coded at 80.
    age = raw["_AGE80"]
    d["age"] = age.astype("int16")
    d["age5"] = pd.cut(age, [17, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79, 200],
                       labels=False).astype("int8")
    d["age_band"] = pd.cut(age, [17, 49, 64, 74, 200], labels=False).astype("int8")
    d["female"] = (raw["_SEX"] == 2).astype("int8")
    d["raceeth"] = raw["_IMPRACE"].astype("int8")

    # Socioeconomic position
    d["educ"] = _recode(raw["_EDUCAG"], {1: 1, 2: 2, 3: 3, 4: 4})
    d["income"] = _recode(raw["_INCOMG1"], {i: i for i in range(1, 8)})
    d["employ"] = _recode(raw["EMPLOY1"], {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 5})
    d["marital"] = _recode(raw["MARITAL"], {1: 1, 6: 1, 2: 2, 4: 2, 3: 3, 5: 4})
    d["home"] = _recode(raw["RENTHOM1"], {1: 1, 2: 2, 3: 3})
    d["veteran"] = _yes(raw["VETERAN3"])
    d["kids"] = _recode(raw["_CHLDCNT"], {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3})

    # Access to care
    d["insurance"] = _recode(raw["PRIMINS2"], {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 9: 3, 7: 4,
                                               8: 5, 10: 5, 88: 6})
    d["hasdoc"] = _recode(raw["PERSDOC3"], {1: 1, 2: 1, 3: 2})
    d["costbar"] = _yes(raw["MEDCOST1"])
    d["checkup"] = _recode(raw["CHECKUP1"], {1: 1, 2: 2, 3: 3, 4: 4, 8: 4})

    # Chronic conditions ("has a health professional ever told you ...": 1 = yes)
    d["heart"] = ((raw["CVDINFR4"] == 1) | (raw["CVDCRHD4"] == 1)).astype("int8")
    d["stroke"] = _yes(raw["CVDSTRK3"])
    d["asthma_now"] = (raw["_ASTHMS1"] == 1).astype("int8")
    d["copd"] = _yes(raw["CHCCOPD3"])
    d["diabetes"] = _yes(raw["DIABETE4"])  # 2 = only during pregnancy, 4 = prediabetes: not counted
    d["ckd"] = _yes(raw["CHCKDNY2"])
    d["depression"] = _yes(raw["ADDEPEV3"])
    d["arthritis"] = _yes(raw["HAVARTH4"])
    d["cancer"] = _yes(raw["CHCOCNC1"])  # cancers other than skin cancer
    d["skin_cancer"] = _yes(raw["CHCSCNC1"])
    d["hypertension"] = _yes(raw["BPHIGH6"])
    d["bmi"] = raw["_BMI5CAT"].fillna(0).astype("int8")
    d["bmi40"] = (raw["_BMI5"] >= 4000).astype("int8")  # _BMI5 has two implied decimals
    d["pregnant"] = _yes(raw["PREGNANT"])
    d["n_highrisk"] = d[HIGH_RISK_FLAGS].sum(axis=1).astype("int8")
    d["highrisk"] = (d["n_highrisk"] > 0).astype("int8")

    # Health status, disability, behaviors
    d["genhlth"] = _recode(raw["GENHLTH"], {i: i for i in range(1, 6)})
    d["phys14"] = _recode(raw["_PHYS14D"], {1: 1, 2: 2, 3: 3})
    d["ment14"] = _recode(raw["_MENT14D"], {1: 1, 2: 2, 3: 3})
    for name, column in [("deaf", "DEAF"), ("blind", "BLIND"), ("decide", "DECIDE"),
                         ("diffwalk", "DIFFWALK"), ("diffdress", "DIFFDRES"),
                         ("diffalone", "DIFFALON")]:
        d[name] = _yes(raw[column])
    d["smoker"] = _recode(raw["_SMOKER3"], {1: 1, 2: 2, 3: 3, 4: 4})
    d["active"] = _recode(raw["_TOTINDA"], {1: 1, 2: 2})

    # Place
    d["metro"] = _recode(raw["_METSTAT"], {1: 1, 2: 2})
    d["urban"] = _recode(raw["_URBSTAT"], {1: 1, 2: 2})
    return d


def analysis_sample(d: pd.DataFrame, drop_territories: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep adults in the states and DC (territories set aside) with a yes/no answer to the flu vaccine question.

    BRFSS weights are not adjusted for skipped questions, so the weights of respondents who
    answered are scaled up, within state x age band x sex, to the weighted total of everyone
    interviewed in that cell. Returns the analysis file and a table that documents each step.
    """
    flow = [("Records in the CDC file", len(d), d["wt"].sum())]
    if drop_territories:
        d = d[~d["state"].isin(TERRITORIES)]
        flow.append(("In the 47 states and DC that have 2025 data (Guam and Puerto Rico set aside)", len(d), d["wt"].sum()))
    cell = [d["state"], d["age_band"], d["female"]]
    everyone = d.groupby(cell)["wt"].transform("sum")
    answered = d["unvax"].notna()
    kept = d[answered].copy()
    answered_total = kept.groupby([kept["state"], kept["age_band"], kept["female"]])["wt"].transform("sum")
    kept["wt_raw"] = kept["wt"]
    kept["wt"] = kept["wt"] * everyone[answered] / answered_total
    flow.append(("Answered the flu vaccine question (yes or no)", len(kept), kept["wt"].sum()))
    table = pd.DataFrame(flow, columns=["step", "records", "weighted_adults"])
    return kept.reset_index(drop=True), table
