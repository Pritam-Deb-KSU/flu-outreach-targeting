# Methods

This document says exactly what was done, in the order the scripts do it. Results are in
`RESULTS.md`; every number there is read from a file in `results/tables/`.

## 1. The decision

A health department can contact a fixed number of adults before a flu season (a text, a letter,
a call). It wants to prevent as many flu hospital stays as possible. The question is the order
in which to contact people.

For one contacted adult *i*, the expected number of hospital stays prevented is

    delta x u_i x r0(a_i, k_i) x VE(a_i)

| Symbol | Meaning | Where it comes from |
|---|---|---|
| `delta` | share of adults who would otherwise stay unvaccinated who vaccinate because they were contacted | randomized trials (section 5) |
| `u_i` | 1 if the adult would otherwise be unvaccinated | BRFSS 2025 (observed), or a model's prediction when a rule has to guess |
| `r0(a, k)` | risk of a flu hospital stay in one season if unvaccinated, at age band `a` with `k` chronic conditions | solved from CDC rates (section 4) |
| `VE(a)` | vaccine effectiveness against hospitalization | published meta-analysis |

A targeting rule is a way of ranking adults. Rules are compared on the same number of contacts.
Rules may use a prediction of `u_i`; they are always scored with the observed `u_i`.

CDC's 2026-27 interim clinical considerations keep the July 2025 schedule: routine annual flu
vaccination for everyone 6 months and older.

## 2. Data

**Source.** CDC BRFSS 2025 combined landline and cell phone file (`LLCP2025XPT.zip`,
356,158 records, 50 jurisdictions; California, Mississippi and Nevada have no 2025 data).
Interviews ran from February 2025 to March 2026.

**Analysis sample.** Guam and Puerto Rico are set aside because the outside evidence is for the
United States (350,386 records in 47 states and DC). Respondents without a yes or no answer to
the flu vaccine question are dropped (27,899; most ended the interview before that section),
leaving 322,487.

**Outcome.** `FLUSHOT7`: "During the past 12 months, have you had either flu vaccine that was
sprayed in your nose or flu shot injected into your arm?" Unvaccinated = "no".

**Weights.** BRFSS weights (`_LLCPWT`) are not adjusted for skipped questions. Within each
state x age band x sex cell, the weights of respondents who answered are scaled up to the
weighted total of everyone interviewed in that cell, so population totals are preserved.

**Recodes.** All in `src/flutarget/prep.py`. "Don't know", "refused" and blank are never guessed:
for yes/no health questions they count as "not reported yes"; for categorical questions they are
their own category. Age is CDC's imputed age (`_AGE80`); race and ethnicity is CDC's imputed
`_IMPRACE`.

**Design-based estimation.** Strata `_STSTR`, sampling unit `_PSU` (one respondent each in this
file), weight as above. Standard errors use Taylor linearization with strata; subgroup estimates
keep all respondents in the variance (domain estimation); strata with a single unit are centered
on the overall mean; confidence intervals for proportions are computed on the logit scale with
t critical values. Code: `src/flutarget/survey.py`.

**Checks.**
- CDC publishes, for each jurisdiction, the share of adults 65+ vaccinated against flu in the
  past year (`_FLSHOT7`) with respondent counts and confidence limits. Step 1 recomputes all 50
  from the raw file with the raw weights and stops if any count differs or any percentage is off
  by more than 0.01 points. Result: all counts identical; largest gap 0.005 points; confidence
  interval half-widths within 0.06 points of CDC's.
- The estimator agrees with the `samplics` package on test data to six significant digits.

## 3. Prediction model and how it was validated

**Outcome and predictors.** Probability of being unvaccinated, from three nested sets of
predictors that mirror what different organizations know:

| Set | Predictors |
|---|---|
| `mailing_list` | 5-year age group, sex, metropolitan county |
| `health_plan` (main) | adds insurance type, personal provider, time since last checkup, cost barrier, heart disease, stroke, current asthma, COPD, diabetes, kidney disease, hypertension, depression, arthritis, cancer, BMI class, BMI 40+, pregnancy, smoking |
| `full_survey` | adds race and ethnicity, education, income, employment, marital status, home ownership, children at home, veteran status, self-rated health, days of poor physical and mental health, leisure-time activity, six disability questions |

**Model.** Weighted logistic regression with indicator variables (a penalty too weak to matter at
this sample size). Two comparisons test whether the linear model leaves signal behind: the same
model with age-group interactions, and gradient-boosted trees on the same predictors.

**Validation.** Leave one state out: each of the 48 jurisdictions is scored by a model fitted to
the other 47. All performance figures, and all decision results that use the model, are based on
these out-of-state predictions.

**Measures** (all weighted): C-statistic; observed/predicted ratio; calibration-in-the-large;
calibration slope; integrated calibration index (mean absolute gap between predictions and a
spline-smoothed calibration curve); Brier score; log loss.

**Across states.** State-level standard errors come from 200 Rao-Wu bootstrap replicates per
state. The logit C-statistic, log observed/predicted ratio and calibration slope are pooled with
a random-effects model (REML between-state variance, Hartung-Knapp confidence interval) and a
95% prediction interval for a state not in the data (Higgins, Thompson and Spiegelhalter 2009).

**By population group.** Observed minus predicted share unvaccinated, with design-based
confidence intervals, by age, sex, race and ethnicity, urban or rural county, insurance,
education, income and checkup recency.

**Featured state.** For Georgia, three ways of scoring adults are compared on held-out Georgia
respondents: the national model (fitted without Georgia); the national model with intercept and
slope refitted on local interviews; and a model fitted to local interviews only, with a ridge
penalty chosen by 5-fold cross-validated log loss. Local samples of 250 to 4,000 interviews are
drawn at random 30 times each, and the rest of Georgia's respondents are the test set.

## 4. The risk layer

CDC publishes flu hospitalization rates by age group, not by vaccination status or chronic
conditions. The model needs the risk of an *unvaccinated* adult in each age x conditions cell.

Let `s_k` be the share of an age band with `k` conditions (k = 0, 1, 2, 3, 4+), `c_k` the share
of that cell vaccinated (both from BRFSS), `RR_k` the hospitalization rate ratio for `k`
conditions versus none, and `rate_a` CDC's rate for the age band. The published rate is the
average over cells, with vaccinated adults at `(1 - VE)` times the risk:

    rate_a = sum_k  s_k x r0(a,0) x RR_k x (1 - VE_a x c_k)

so

    r0(a,0) = rate_a / sum_k s_k x RR_k x (1 - VE_a x c_k),      r0(a,k) = RR_k x r0(a,0)

This reproduces CDC's rate in every age band exactly (a test checks it). One new vaccination in
cell (a, k) prevents `r0(a,k) x VE_a` hospital stays.

**Conditions.** `k` counts six conditions BRFSS asks about that are also in the source study of
rate ratios: current asthma, COPD, heart disease (heart attack or coronary disease), stroke,
diabetes, kidney disease.

**Ages 65-74 and 75+.** CDC's burden estimates give one rate for 65+. It is split using the ratio
of laboratory-confirmed rates at 75+ and 65-74 in the same season (FluSurv-NET), so that the two
rates average back to CDC's 65+ rate.

**Deaths** are hospital stays prevented times CDC's deaths per hospitalization in the age group.

**Plausibility check.** The share of modeled hospital stays falling on adults with at least one
of the six conditions is compared with the share of hospitalized adults with any underlying
condition in CDC's surveillance network (88% at 18-49, 93% at 50-64, 95% at 65+; MMWR Surveill
Summ 2024;73(SS-6), which uses a longer list of conditions). See `plausibility_check.csv`.

## 5. Outside evidence

| Quantity | Base case | Range in the uncertainty analysis | Source |
|---|---|---|---|
| Flu hospital stays per 100,000, ages 18-49 / 50-64 / 65+ | mean of 12 seasons | each draw uses one whole season, 2010-11 to 2023-24 | CDC Estimated Flu Disease Burden |
| Ratio of rates, 75+ to 65-74 | mean of the same seasons | same season as above | CDC FluSurv-NET, MMWR 2025;74(34) |
| Rate ratio for 1 / 2 / 3 / 4+ conditions | 3.38 / 8.08 / 14.01 / 23.64 | log-normal from the 95% CIs, one shared shock | Frutos et al., J Infect Dis 2025 |
| Vaccine effectiveness, ages 18-64 | 0.51 | 0.27 to 0.58 (PERT) | Rondy et al., J Infect 2017; low end: 2025-26 estimate quoted in Am Fam Physician 2026 |
| Vaccine effectiveness, ages 65+ | 0.37 | 0.14 to 0.44 (PERT), same quantile as ages 18-64 | Rondy et al., J Infect 2017 |
| Outreach effect `delta`, text reminder | 0.0283 | scenario, not drawn | Milkman et al., PNAS 2022: +2.0 points from 29.4% |
| Outreach effect `delta`, reminder trials | 0.130 | scenario, not drawn | Jacobson Vann et al., Cochrane 2018: RR 1.29, +9 points |
| Hospital cost per flu stay | $12,556 | $11,384 to $14,494 (uniform) | J Med Econ 2024, doi:10.1080/13696998.2024.2314429 |

`delta` is the published percentage-point gain divided by the share unvaccinated in the
comparison group: 0.020 / (1 - 0.294) for the text megastudy; for the trials, the comparison
rate is implied by the risk ratio and risk difference (0.09 / 0.29 = 31%), giving 0.09 / 0.69.
`delta` multiplies every rule's result by the same factor, so it changes the size of the benefit
but never the ranking of rules; it is therefore reported as two scenarios.

Exact values, with notes, are in `data/external/evidence.yaml`.

## 6. Targeting rules

| Rule | Order of contact |
|---|---|
| No targeting | at random |
| Least likely to be vaccinated first | highest predicted probability of being unvaccinated |
| Age 65 and older first | 65+ at random, then everyone else at random |
| Age 65+ or a chronic condition first | that group at random, then everyone else |
| Highest hospitalization risk first | highest `r0 x VE` (a 20-cell table of age band x number of conditions) |
| Risk x predicted unvaccinated | highest `r0 x VE x predicted probability` |
| Risk x known vaccination status | unvaccinated adults in order of `r0 x VE`; an upper bound that needs complete, current vaccination records |

A program works down a ranking until it has contacted a given share of adults (5%, 10%, 20%,
and for Georgia also 100,000, 250,000 and 500,000 contacts). Adults tied in the ranking share the
last places with equal probability, so results are exact expectations rather than one random pick.

Outputs per rule: share of contacts who were unvaccinated; new vaccinations, hospital stays and
deaths prevented per 100,000 contacts; contacts per hospital stay prevented; and the **break-even
price per contact** (hospital cost per stay x stays prevented per contact), which is the most a
contact can cost before outreach spending exceeds the hospital costs it avoids. The break-even
price leaves out the cost of the vaccine dose and any value of prevented illness beyond the
hospital bill, so it is not a cost-effectiveness ratio.

**Perspective.** Costs are counted from the health care sector's side over one flu season: what
the outreach program spends against the cost of the hospital stays it avoids. A stay is valued
at the mean direct medical cost recorded in a hospital database (PINC AI Healthcare Database;
J Med Econ 2024;27(1):324-336), which is what the stay costs to provide, not what an insurer
pays and not hospital revenue or profit. Patients' own costs and lost work are not counted, and
nothing is discounted because costs and effects fall in the same season.

## 7. Uncertainty

**Joint analysis (3,000 draws).** Each draw pairs
- one of 300 Rao-Wu bootstrap replicates of the survey weights (within each stratum of n
  respondents, n - 1 are drawn with replacement and weights rescaled), and
- one random set of outside evidence: a whole past season (age-specific rates, the 75+ to 65-74
  ratio and deaths per hospitalization move together), one shock to the condition rate ratios,
  one vaccine-effectiveness quantile shared by both age groups, and a hospital cost.

In each draw the risk layer is re-solved and every rule re-scored. The rules themselves stay as
designed under the base case, as a program would have to fix its rule before the season.
Reported: median and 2.5th to 97.5th percentiles; the share of draws in which one rule beats
another; and the interval from survey sampling alone. Not included: uncertainty in the fitted
prediction model's coefficients (the model is refitted per state, not per replicate).

**What-ifs.** Rules stay fixed while the truth is changed: no effect of chronic conditions; half
the effect (square root of the rate ratios); rate ratios at their confidence limits; lowest and
highest published vaccine effectiveness; no age split within 65+; outreach half as effective at
65+; outreach half as effective for adults with no checkup in two years; hospitalization rates
that differ by race and ethnicity (median FluSurv-NET age-adjusted ratio to White persons over 12
seasons, rescaled so each age band still matches CDC's rate); and each past season in turn.

**Threshold analysis.** If outreach is `k` times as effective at 65+ as below 65, a rule's benefit
is (benefit among under-65 contacts) + `k` x (benefit among 65+ contacts). The value of `k` at
which two rules tie is solved directly.

## 8. Who gets reached

For each rule, the share of contacts and of prevented hospital stays going to each age, sex,
race and ethnicity, urban or rural, income, insurance and education group, beside the group's
share of adults.

**Proportional-reach floors.** The risk-times-prediction ranking is re-solved under the
requirement that every group (by race and ethnicity, by urban or rural county, by income) receive
at least a set fraction of its population share of contacts. For an additive objective the
optimum is to fill each group's floor with its own top-ranked adults and spend the rest on the
best remaining adults overall. The cost of the floor is the fall in hospital stays prevented.
Race and ethnicity are not inputs to the risk ranking or the main model.

## 9. Reproducibility

- `python run_all.py` rebuilds every table, figure and `RESULTS.md` from the CDC file.
- Random steps use fixed seeds (`config.yaml`).
- 41 tests (`pytest`): the survey estimator against hand formulas, a loop implementation and
  `samplics`; every recode on hand-made respondents; model utilities on simulated data with known
  answers and against `statsmodels`; exact identities of the decision model; and consistency of
  the committed result tables with each other and with CDC's published figures.
- Figures take their titles from the result tables, and the figure script stops if a title's
  claim is no longer true.

## 10. Limitations

1. **Model-based.** Prevented hospital stays are calculated, not observed.
2. **No transmission.** Indirect protection is not counted; counting it would favor younger,
   more connected adults and narrow the gap between rules.
3. **Self-report and timing.** Vaccination is self-reported for the 12 months before the
   interview, which spans parts of two flu seasons, and the 2025 field period was late.
4. **Borrowed risk gradient.** Rate ratios by number of conditions come from members of two
   health systems and medical-record diagnoses; BRFSS has six self-reported conditions. BRFSS
   counts are therefore lower bounds on the study's counts. The what-ifs weaken the gradient.
5. **No vaccination history.** BRFSS does not record last season's vaccination, the strongest
   predictor in health-record models. The models here are therefore weaker than a health system
   could build; the "known vaccination status" rule bounds what such records could add.
6. **Same outreach effect for everyone.** The megastudy found no significant difference by age,
   sex or race, but real programs may differ; the threshold analysis shows how much difference
   it would take.
7. **Coverage of the survey.** BRFSS excludes adults in nursing homes and other institutions and
   has a low response rate (45% in Georgia in 2025).
8. **Outcomes.** Hospital stays and deaths only. Outpatient illness, lost work and the cost of
   vaccine doses are left out.
9. **Georgia.** State results apply national rates and effects to Georgia's population.
10. **Seasons.** Twelve of the fourteen seasons with CDC estimates since 2010-11 are used; 2019-20
   and the preliminary 2024-25 are not.
