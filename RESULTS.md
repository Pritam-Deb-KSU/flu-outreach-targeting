# Results

*Written by `scripts/08_report.py` from the tables in `results/tables/`. Numbers are for the 47 states and DC in BRFSS 2025 unless a line says Georgia. "UI" is a 95% uncertainty interval.*

## The short version

**Question.** A health department can afford to contact only some adults about the flu vaccine. Who should it contact first to prevent the most hospital stays?

1. **Contacting the adults least likely to be vaccinated backfires.** It is the obvious use of a prediction model, and it brings in 46% more new vaccinations than contacting adults at random. But it prevents only 0.54 times as many hospital stays as contacting adults at random (UI 0.35 to 0.82), and it was worse than random in 100% of 3,000 uncertainty draws. The least-vaccinated adults are young, and young adults are rarely hospitalized for flu.
2. **Contacting the highest-risk adults first works.** Ranking adults by age and number of chronic conditions prevents 4.9 times as many hospital stays as no targeting (UI 3.7 to 6.0). An age-65 cut-off alone gets 2.2 times (UI 1.5 to 2.8).
3. **The prediction model adds almost nothing to the risk ranking.** Multiplying risk by the model's predicted chance of being unvaccinated changes the result by +1.3% (ratio UI 0.97 to 1.08). A model with every survey question adds +2.5%.
4. **Vaccination records would add far more.** Knowing who is actually unvaccinated raises the result a further 35% (UI 30% to 39%). For this decision, complete vaccination records are worth much more than a better prediction model.
5. **A reminder is a small intervention, so targeting decides whether it is worth sending.** With a text reminder of the kind tested on 690,000 pharmacy customers (it raised vaccination by 2.0 points), 5.7 hospital stays are prevented per 100,000 adults contacted under risk targeting, against 1.2 at random: one stay per about 17,700 contacts instead of one per about 86,700. Counting hospital costs only, and leaving out the price of the dose, outreach breaks even if a contact costs less than $0.71 (risk targeting) or $0.14 (random).
6. **Georgia.** A model trained on the other states ranks Georgia adults with a C-statistic of 0.69 (0.71 on average across states) and predicts 63.1% unvaccinated where Georgia is at 66.9%. That gap in level can be corrected with local data, and it makes no practical difference to who should be contacted. With 250,000 text reminders, risk targeting prevents about 26 hospital stays (UI 5 to 58) and random contact about 3 (UI 1 to 5).

![Rules compared](results/figures/fig1_rules_compared.png)

## 1. The data, and a check against CDC's own numbers

| Step | Respondents | Adults represented |
|---|---:|---:|
| Records in the CDC file | 356,158 | 237,713,084 |
| In the 47 states and DC that have 2025 data (Guam and Puerto Rico set aside) | 350,386 | 234,889,786 |
| Answered the flu vaccine question (yes or no) | 322,487 | 234,889,786 |

CDC publishes, for every state, the share of adults 65 and older vaccinated against flu in the past year from this same file. Recomputing it here reproduces CDC's respondent counts in 50 of 50 jurisdictions and CDC's percentages to within 0.005 points (CDC rounds to 0.01). The confidence-interval half-widths agree to within 0.06 points. For Georgia: CDC 53.56%, this analysis 53.56%.

## 2. Who has not had a flu vaccine

| Group | Not vaccinated, 47 states and DC | Not vaccinated, Georgia |
|---|---:|---:|
| All adults | 62.4% (62.0 to 62.7) | 66.9% (65.2 to 68.5) |
| 18-49 | 71.6% (71.1 to 72.1) | 75.6% (73.2 to 77.8) |
| 50-64 | 62.3% (61.6 to 63.0) | 65.3% (61.8 to 68.7) |
| 65-74 | 45.9% (45.1 to 46.7) | 50.4% (46.1 to 54.6) |
| 75+ | 37.9% (37.0 to 38.7) | 41.2% (37.1 to 45.5) |
| No chronic condition | 66.2% (65.8 to 66.6) | 71.1% (69.1 to 73.0) |
| One | 55.5% (54.8 to 56.3) | 61.1% (57.3 to 64.7) |
| Two | 49.8% (48.5 to 51.1) | 51.3% (44.7 to 57.9) |
| Three | 46.1% (43.7 to 48.4) | 47.2% (35.9 to 58.8) |
| Four or more | 47.5% (44.2 to 50.8) | 46.5% (31.6 to 62.0) |

Share of adults with no flu vaccine in the 12 months before the interview (95% confidence interval).

## 3. Why risk beats coverage

| Age | Not vaccinated | Flu hospital stays per 100,000 (CDC, average season) | Stays prevented per 100,000 newly vaccinated | New vaccinations per 100,000 contacted | Stays prevented per 100,000 contacted |
|---|---:|---:|---:|---:|---:|
| 18-49 | 72% | 40 | 24 | 2,028 | 0.5 |
| 50-64 | 62% | 114 | 69 | 1,766 | 1.2 |
| 65-74 | 46% | 293 | 130 | 1,300 | 1.7 |
| 75+ | 38% | 750 | 341 | 1,073 | 3.7 |

Contacting 100,000 adults aged 18 to 49 produces the most new vaccinations, because most of them are unvaccinated. But one more vaccination at 75 and older prevents 14 times as many hospital stays, so the same 100,000 contacts prevent far more there. Chronic conditions widen the gap further (`results/tables/risk_cells.csv`).

A check on the borrowed risk gradient: the model puts 49% (ages 18-49), 77% (ages 50-64), 85% (ages 65-74), 88% (ages 75+) of flu hospital stays among adults with at least one of the six conditions. CDC's surveillance network reports that 88%, 93%, 95% of hospitalized adults aged 18 to 49, 50 to 64 and 65 and older had at least one underlying condition, using a longer list of conditions. The model's concentration of risk is therefore not more extreme than what surveillance sees.

![Why risk beats coverage](results/figures/fig2_why_risk_beats_coverage.png)

![Coverage versus prevention](results/figures/fig3_coverage_versus_prevention.png)

## 4. The rules compared on equal budgets

| Budget | Rule | Hospital stays prevented per 100,000 contacts (UI) | Relative to no targeting (UI) | New vaccinations per 100,000 contacts | Contacts per stay prevented | Break-even price per contact |
|---|---:|---:|---:|---:|---:|---:|
| 5% of adults | No targeting (random) | 1.2 (0.3 to 2.0) | 1.0x | 1,767 | 86,732 | $0.14 |
| 5% of adults | Least likely to be vaccinated first (prediction model) | 0.6 (0.2 to 1.0) | 0.5x (0.3 to 0.8) | 2,667 | 158,116 | $0.08 |
| 5% of adults | Age 65 and older first | 2.5 (0.5 to 5.3) | 2.2x (1.5 to 2.8) | 1,203 | 39,428 | $0.32 |
| 5% of adults | Age 65+ or a chronic condition first | 2.3 (0.5 to 4.2) | 2.0x (1.7 to 2.1) | 1,442 | 44,312 | $0.28 |
| 5% of adults | Highest hospitalization risk first (age and number of conditions) | 7.9 (1.6 to 16.1) | 6.9x (5.3 to 8.4) | 1,184 | 12,602 | $1.00 |
| 5% of adults | Risk x predicted chance of being unvaccinated (adds the model) | 8.0 (1.6 to 16.2) | 7.0x (5.3 to 8.5) | 1,279 | 12,447 | $1.01 |
| 5% of adults | Risk x known vaccination status (needs complete records) | 12.3 (2.5 to 24.3) | 10.7x (8.4 to 12.7) | 2,833 | 8,130 | $1.54 |
| 10% of adults | No targeting (random) | 1.2 (0.3 to 2.0) | 1.0x | 1,767 | 86,732 | $0.14 |
| 10% of adults | Least likely to be vaccinated first (prediction model) | 0.6 (0.2 to 1.0) | 0.5x (0.3 to 0.8) | 2,585 | 159,935 | $0.08 |
| 10% of adults | Age 65 and older first | 2.5 (0.5 to 5.3) | 2.2x (1.5 to 2.8) | 1,203 | 39,428 | $0.32 |
| 10% of adults | Age 65+ or a chronic condition first | 2.3 (0.5 to 4.2) | 2.0x (1.7 to 2.1) | 1,442 | 44,312 | $0.28 |
| 10% of adults | Highest hospitalization risk first (age and number of conditions) | 5.7 (1.1 to 11.4) | 4.9x (3.7 to 6.0) | 1,181 | 17,667 | $0.71 |
| 10% of adults | Risk x predicted chance of being unvaccinated (adds the model) | 5.7 (1.2 to 11.3) | 5.0x (4.0 to 5.9) | 1,294 | 17,443 | $0.72 |
| 10% of adults | Risk x known vaccination status (needs complete records) | 7.7 (1.6 to 15.0) | 6.7x (5.4 to 7.7) | 2,833 | 12,995 | $0.97 |
| 20% of adults | No targeting (random) | 1.2 (0.3 to 2.0) | 1.0x | 1,767 | 86,732 | $0.14 |
| 20% of adults | Least likely to be vaccinated first (prediction model) | 0.6 (0.2 to 1.0) | 0.6x (0.4 to 0.8) | 2,449 | 156,703 | $0.08 |
| 20% of adults | Age 65 and older first | 2.5 (0.5 to 5.3) | 2.2x (1.5 to 2.8) | 1,203 | 39,428 | $0.32 |
| 20% of adults | Age 65+ or a chronic condition first | 2.3 (0.5 to 4.2) | 2.0x (1.7 to 2.1) | 1,442 | 44,312 | $0.28 |
| 20% of adults | Highest hospitalization risk first (age and number of conditions) | 3.7 (0.8 to 7.2) | 3.2x (2.6 to 3.7) | 1,262 | 26,952 | $0.47 |
| 20% of adults | Risk x predicted chance of being unvaccinated (adds the model) | 3.8 (0.8 to 7.2) | 3.3x (2.8 to 3.7) | 1,421 | 26,217 | $0.48 |
| 20% of adults | Risk x known vaccination status (needs complete records) | 4.7 (1.1 to 8.7) | 4.1x (3.6 to 4.4) | 2,833 | 21,408 | $0.59 |

Text-reminder effect (2.8% of otherwise-unvaccinated adults vaccinate). With the average effect in reminder trials (13.0%), every count is 4.6 times larger and the relative columns do not change, because the outreach effect scales every rule equally. The base case is an average season with published point estimates; intervals come from 3,000 draws that vary the season, vaccine effectiveness, the risk gradient, hospital cost and survey sampling. "Break-even price" is the cost per contact at which outreach spending equals the hospital costs it avoids; it leaves out the price of the vaccine dose and everything a prevented illness is worth beyond the hospital bill.

![Budget curves](results/figures/fig4_budget_curves.png)

## 5. What is it worth to know who is vaccinated?

| Information used on top of the risk ranking | Hospital stays prevented per 100,000 contacts | Share of contacts who were unvaccinated | Relative to risk only | Share of the registry's gain captured |
|---|---:|---:|---:|---:|
| Risk only (no information on who is vaccinated) | 5.66 | 42% | 1.000 | 0% |
| Model: age, sex, metro area | 5.66 | 44% | 1.001 | 0% |
| Model: plus diagnoses, insurance, checkups | 5.73 | 46% | 1.013 | 4% |
| Same predictors, boosted trees | 5.76 | 46% | 1.018 | 5% |
| Model: every survey question | 5.80 | 47% | 1.025 | 7% |
| Known vaccination status (complete registry) | 7.70 | 100% | 1.360 | 100% |

The models are not bad models: out of state, the main one has a C-statistic of 0.707 and a calibration slope of 0.98; boosted trees on the same predictors reach 0.708. They add little for two reasons. First, risk varies far more than vaccination does: across adults, hospital stays prevented per vaccination differ 14-fold between the 10th and 90th percentile, while the predicted chance of being unvaccinated differs 2.3-fold. Second, inside the highest-risk tenth of adults the model has little to work with: 99% are insured, 97% have a personal provider and 95% had a checkup in the past year, and the C-statistic within that group falls to 0.61.

## 6. Does a national model hold up in a state it never saw?

| Measure | Average across 48 states (95% CI) | Where a new state is expected to fall (95%) | Georgia (95% CI) |
|---|---:|---:|---:|
| C-statistic (ranking) | 0.71 (0.71 to 0.71) | 0.68 to 0.74 | 0.69 (0.67 to 0.71) |
| Observed / predicted share unvaccinated | 0.97 (0.94 to 1.00) | 0.80 to 1.17 | 1.06 (1.04 to 1.08) |
| Calibration slope | 1.02 (0.99 to 1.04) | 0.88 to 1.15 | 0.90 (0.79 to 1.02) |

Every state was scored by a model fitted without it. Ranking carries over. The average level does not: in a new state the observed share can be 20% below to 17% above the prediction. This is the number to quote for California, Mississippi and Nevada, which have no 2025 data.

![State by state](results/figures/fig5_state_by_state.png)

**Would a Georgia-only model do better?** Not at any sample size that could be tested (up to 4,000 of Georgia's 5,606 interviews, keeping the rest to test on). On held-out Georgia adults, a model built from 4,000 local interviews has a log loss of 0.5872 against 0.5840 for the national model, and wins in 33% of 30 random splits; with 1,000 interviews it wins in 0%. Keeping the national model and refitting only its level and slope on local interviews gives the lowest error of the three (0.5808) and beats the unadjusted national model in 77% of splits at 1,000 interviews. For the decision the three are close: hospital stays prevented per 100,000 contacts are 5.9, 5.9 and 5.8 for the national, recalibrated and local models at 1,000 interviews.

![Featured state model](results/figures/fig6_featured_state_model.png)

## 7. Georgia: what a fixed number of reminders buys

| Contacts | Outreach effect | No targeting | Age 65+ first | Highest risk first | Risk x known status |
|---|---:|---:|---:|---:|---:|
| 100,000 | Text reminder | 1 (0 to 2) | 3 (1 to 6) | 12 (2 to 30) | 25 (5 to 55) |
| 100,000 | Reminder-trial average | 6 (1 to 10) | 13 (2 to 28) | 57 (10 to 139) | 117 (23 to 255) |
| 250,000 | Text reminder | 3 (1 to 5) | 7 (1 to 15) | 26 (5 to 58) | 41 (8 to 83) |
| 250,000 | Reminder-trial average | 14 (4 to 25) | 32 (6 to 70) | 118 (23 to 268) | 190 (37 to 383) |
| 500,000 | Text reminder | 6 (2 to 11) | 14 (3 to 30) | 38 (7 to 79) | 57 (12 to 111) |
| 500,000 | Reminder-trial average | 28 (7 to 49) | 65 (12 to 140) | 174 (34 to 362) | 261 (54 to 510) |

Hospital stays prevented in one average season (UI). For scale: Georgia has about 8.8 million adults, 5.9 million of them unvaccinated. The model puts adult flu hospital stays in Georgia at about 14,200 in an average season, of which about 3,700 would be prevented if every unvaccinated adult were vaccinated. A text reminder to every adult would prevent about 106, and the 250,000 highest-risk adults (3% of adults) account for 24% of that. Reminders move few people, so where they go matters.

![Featured state budget](results/figures/fig7_featured_state_budget.png)

## 8. Who gets reached

| Group | 47 states and DC: share of adults | contacts, highest risk first | contacts, least-vaccinated first | Georgia: share of adults | contacts, highest risk first | contacts, least-vaccinated first |
|---|---:|---:|---:|---:|---:|---:|
| Age 65 and older | 24% | 81% | 1% | 21% | 73% | 0% |
| Income under $35,000 | 20% | 33% | 30% | 23% | 38% | 35% |
| Rural county | 6% | 9% | 9% | 7% | 11% | 8% |
| Uninsured | 8% | 2% | 50% | 11% | 2% | 65% |
| Black, non-Hispanic | 12% | 13% | 9% | 30% | 29% | 18% |
| Hispanic | 16% | 9% | 30% | 10% | 4% | 25% |
| Asian, non-Hispanic | 5% | 2% | 3% | 4% | 1% | 2% |
| American Indian or Alaska Native | 1% | 2% | 2% | 2% | 4% | 3% |

Risk targeting follows age and chronic illness, so it reaches low-income and rural adults more than their share of the population and Hispanic and Asian adults, who are younger on average, less. Requiring every racial and ethnic group to receive at least its population share of contacts would cost 1.1% of the hospital stays prevented (1.6% in Georgia); the same requirement by income would cost 5.4% (8.7%). Race and ethnicity are not inputs to the risk ranking or to the main model; they are used here only to audit the result.

Calibration of the main model by race and ethnicity (it does not use them): White, non-Hispanic -0.7 points; Black, non-Hispanic +3.9 points; Asian, non-Hispanic -8.8 points; American Indian or Alaska Native, non-Hispanic +3.0 points; Hispanic +2.0 points; Other or multiple, non-Hispanic +2.9 points (observed minus predicted share unvaccinated).

![Who is reached](results/figures/fig8_who_is_reached.png)

## 9. What would change the answer

| If the truth were... | Least-vaccinated first | Age 65+ first | Highest risk first | Risk x predicted | Risk x known status |
|---|---:|---:|---:|---:|---:|
| Base case | 0.5x | 2.2x | 4.9x | 5.0x | 6.7x |
| Chronic conditions do not raise risk at all | 0.7x | 2.2x | 2.2x | 2.0x | 4.7x |
| Chronic conditions raise risk half as much (log scale) | 0.6x | 2.2x | 3.5x | 3.4x | 5.6x |
| Condition rate ratios at their lower 95% limits | 0.6x | 2.2x | 4.7x | 4.8x | 6.5x |
| Condition rate ratios at their upper 95% limits | 0.5x | 2.2x | 5.1x | 5.2x | 6.8x |
| Poorly matched vaccine (lowest published effectiveness) | 0.7x | 1.8x | 4.3x | 4.5x | 6.1x |
| Well matched vaccine (highest published effectiveness) | 0.5x | 2.3x | 5.0x | 5.1x | 6.8x |
| Same risk at 65-74 and 75+ | 0.5x | 2.2x | 4.6x | 4.7x | 6.5x |
| Outreach works half as well at 65 and older | 0.7x | 1.5x | 4.0x | 4.3x | 5.7x |
| Outreach works half as well with no checkup in 2 years | 0.4x | 2.3x | 5.0x | 5.1x | 6.8x |
| Hospitalization rates differ by race and ethnicity as in FluSurv-NET | 0.5x | 2.2x | 5.0x | 5.0x | 6.7x |
| A season like 2010-11 | 0.5x | 2.3x | 5.0x | 5.1x | 6.8x |
| A season like 2011-12 | 0.5x | 2.5x | 5.3x | 5.2x | 7.0x |
| A season like 2012-13 | 0.4x | 2.6x | 5.6x | 5.5x | 7.3x |
| A season like 2013-14 | 0.7x | 1.6x | 3.9x | 4.2x | 5.7x |
| A season like 2014-15 | 0.4x | 2.8x | 6.0x | 5.8x | 7.7x |
| A season like 2015-16 | 0.7x | 1.7x | 4.1x | 4.3x | 5.9x |
| A season like 2016-17 | 0.4x | 2.5x | 5.4x | 5.4x | 7.2x |
| A season like 2017-18 | 0.5x | 2.4x | 5.3x | 5.3x | 7.0x |
| A season like 2018-19 | 0.6x | 1.9x | 4.5x | 4.7x | 6.3x |
| A season like 2021-22 | 0.8x | 1.7x | 4.0x | 4.1x | 5.6x |
| A season like 2022-23 | 0.7x | 1.8x | 4.2x | 4.4x | 6.0x |
| A season like 2023-24 | 0.7x | 1.6x | 4.0x | 4.2x | 5.7x |

Hospital stays prevented relative to no targeting, 10% of adults contacted. The rules stay as designed under the base case; only the truth changes. In every row the least-vaccinated rule is below 1, and the risk rule is ahead of the age rule except in "Chronic conditions do not raise risk at all", where the two are within 1% of each other.

The comparison assumes a reminder works equally well at every age (the megastudy found no significant difference between adults under and over 65). The age-65 rule would lose to random contact only if reminders were less than 0.28 times as effective at 65 and older. For the risk rule no such value exists: it beats random contact even if reminders did nothing at 65 and older.

![Season by season](results/figures/fig9_season_by_season.png)

## 10. What this analysis cannot tell you

- **It is a model, not a trial.** Hospital stays prevented are calculated from published rates and effects, not observed.
- **No vaccination history.** BRFSS does not record last season's vaccination. A health system that does could predict this season much better than the models here; the "known vaccination status" rule shows the most such records could add.
- **Vaccination is self-reported** for the past 12 months, which is not the same as one flu season, and BRFSS 2025 was fielded late (February 2025 to March 2026).
- **No spread between people.** Vaccinating a young adult may protect the people around them; that indirect benefit is not counted, and counting it would favor younger adults.
- **Hospital stays only.** Deaths are reported in the tables, but milder illness, lost work and long-term harm are not valued.
- **The risk gradient is borrowed.** Rate ratios by number of conditions come from two insured health systems and are applied to six self-reported conditions. Halving the gradient still leaves risk targeting well ahead of the other rules (section 9).
- **Adults in nursing homes are not in BRFSS**, and they are at the highest risk.
- **Georgia uses national rates.** Hospitalization rates, vaccine effectiveness and outreach effects are not Georgia-specific.
- **California, Mississippi and Nevada are missing** from BRFSS 2025.
