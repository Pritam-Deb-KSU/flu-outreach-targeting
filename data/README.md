# Data

## 1. BRFSS 2025 (not stored here)

The analysis reads CDC's public file directly.

1. Download **2025 BRFSS Data (SAS Transport Format)**, `LLCP2025XPT.zip` (64 MB), from
   <https://www.cdc.gov/brfss/annual_data/annual_2025.html>
   (direct link: <https://www.cdc.gov/brfss/annual_data/2025/files/LLCP2025XPT.zip>).
2. Put it at `data/raw/LLCP2025XPT.zip` (create the folder), or pass its location: `python run_all.py --source /path/to/LLCP2025XPT.zip`.
   Do not unzip it.

The file used for the committed results had 356,158 records and SHA-256
`d26a8b391aa2966b58dc2a3ffddf8da050e9f38eb143d0f5ca7b3d21ece08f98` (zip). Step 1 stops if the
file does not reproduce CDC's published state figures (see section 3).

`data/raw/` and `data/interim/` (person-level files rebuilt by the scripts) are in `.gitignore`.
BRFSS is public-domain federal data; it is left out only because of its size.

## 2. Outside evidence (`data/external/`)

Every number was copied from the named source on 17 December 2026. `evidence.yaml` lists each
parameter with its source and how it is used.

| File | What it holds | Source |
|---|---|---|
| `cdc_flu_burden_by_season.csv` | CDC's estimated flu hospitalizations and deaths, counts and rates per 100,000, ages 18-49, 50-64 and 65+, twelve seasons from 2010-11 to 2023-24 | CDC "Estimated Flu Disease Burden", one archived page per season (URL in each row) |
| `flusurvnet_rates_by_season.csv` | Laboratory-confirmed flu hospitalization rates by age group, 2010-11 to 2024-25 | CDC, MMWR 2025;74(34), Supplementary Table 1 |
| `flusurvnet_race_ethnicity_rates.csv` | Age-adjusted flu hospitalization rates by race and ethnicity, 2010-11 to 2022-23 | CDC, MMWR Surveill Summ 2024;73(SS-6), Table 1 |
| `evidence.yaml` | Rate ratios by number of chronic conditions, vaccine effectiveness, outreach effects, hospital cost | Named in the file |

Two seasons with a CDC burden table are not in the first file: 2019-20 (its archived page could
not be read) and the preliminary 2024-25. Season 2020-21 has no estimate. The archived 2011-12
page labels its rate table "2010-2011"; its rates agree with that page's 2011-12 counts and
differ from the 2010-11 page, so they are taken as 2011-12.
A test checks that every count divided by its rate implies a plausible US population.

## 3. Validation (`data/validation/`)

`cdc_brfss_2025_flu_shot_65plus.csv`: for each of the 50 jurisdictions in BRFSS 2025, CDC's
published share of adults 65 and older vaccinated against flu in the past year, with respondent
counts and confidence limits. Source: CDC, "BRFSS Prevalence Data (2011 to present)"
(data.cdc.gov, dataset `dttw-5yxu`), year 2025, topic "Flu Shot", overall. Read 17 December 2026.
