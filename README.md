# Who should flu-vaccination outreach reach first?

A decision analysis built on CDC's BRFSS 2025 survey (322,487 adults in 47 states and DC), with
Georgia worked through as the example state.

**The question.** A health department can afford to contact only a limited number of adults about
the flu vaccine. Who should it contact first to prevent the most hospital stays?

**Why it is not obvious.** The natural use of a prediction model is to find the adults least
likely to be vaccinated, and recent papers build such models to guide outreach (for example
[non-vaccination among Danish adults with diabetes](https://www.nature.com/articles/s44482-026-00057-z)
and [calibrated prediction of vaccination uptake from health records](https://pmc.ncbi.nlm.nih.gov/articles/PMC13850740)).
In the general adult population, though, the least-vaccinated adults are mostly young, and a flu
vaccination prevents far fewer hospital stays in a young adult than in an older or chronically
ill one. This project tests whether predicting who is unvaccinated actually improves the
decision, by scoring each targeting rule on hospital stays prevented rather than on accuracy.

## Findings

<!-- results:start -->
- Contacting the adults **least likely to be vaccinated** first prevents **0.54 times** as many hospital stays as contacting adults at random (95% UI 0.35 to 0.82): worse than no targeting.
- Contacting the **highest-risk** adults first (age and number of chronic conditions) prevents **4.9 times** as many (UI 3.7 to 6.0).
- Adding a prediction model of who is unvaccinated changes that by **+1.3%**. Knowing actual vaccination status would add **35%**.
- A model trained on other states keeps its ranking ability across states (C-statistic 0.71; a new state: 0.68 to 0.74) but not its level (observed/predicted in a new state: 0.80 to 1.17).
- In Georgia, 250,000 text reminders prevent about **26** hospital stays under risk targeting (UI 5 to 58) and about **3** at random.
- The file reproduces CDC's published state figures: 50 of 50 jurisdictions match on respondent counts and all percentages agree within 0.005 points.
<!-- results:end -->

Plain-language results with every table: [RESULTS.md](RESULTS.md). Methods: [docs/methods.md](docs/methods.md).

![Rules compared](results/figures/fig1_rules_compared.png)

![Coverage versus prevention](results/figures/fig3_coverage_versus_prevention.png)

## What the analysis does

1. **Survey estimation.** Weighted estimates with design-based standard errors (strata, weights,
   Taylor linearization). The file and the estimator are checked against CDC's published 2025
   figures for all 50 jurisdictions, and against the `samplics` package.
2. **Prediction.** A logistic model of "no flu vaccine in the past 12 months" with three sets of
   predictors (what a mailing list, a health plan, or only a survey knows), compared with boosted
   trees. Every state is scored by a model fitted without it; discrimination and calibration are
   pooled across states with a random-effects model and a prediction interval for a new state.
3. **Decision model.** Hospital stays prevented by one contact =
   outreach effect x chance the adult is unvaccinated x risk if unvaccinated x vaccine effectiveness.
   Risk by age and number of chronic conditions is solved so the model reproduces CDC's published
   hospitalization rates exactly.
4. **Targeting rules on equal budgets.** Seven rules, from no targeting to a complete registry.
5. **Uncertainty.** 3,000 draws pairing a survey bootstrap replicate with a random past season,
   vaccine effectiveness, risk gradient and hospital cost; what-if scenarios; a threshold analysis.
6. **Georgia.** State budget table, and a test of whether a Georgia-only model would do better
   than the national one.

**Perspective.** Costs are counted from the health care sector's side for one flu season:
outreach spending against the cost of the hospital stays it avoids. A stay is valued at what it
costs to provide, not at what an insurer pays or a hospital earns.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                  # 41 tests; none needs the CDC file
# download LLCP2025XPT.zip (see data/README.md), then:
python run_all.py --source /path/to/LLCP2025XPT.zip
```

About 10 minutes on two cores. Georgia is set in `config.yaml` (`featured_state`, a FIPS
code). To feature another state, change it and run `python scripts/02_describe.py`, then
`python run_all.py --from-step 4`. The report and figure titles are rebuilt from that state's numbers
(checked for Georgia and Florida).

## Layout

```
config.yaml            settings (featured state, budgets, seeds)
data/external/         outside evidence, one source per number
data/validation/       CDC's published 2025 state figures used as a check
src/flutarget/         survey.py  prep.py  model.py  decision.py  analysis.py  plots.py
scripts/01 ... 08      one script per step; run_all.py runs them in order
results/tables/        every number in RESULTS.md
results/figures/       nine figures
tests/                 survey estimator, recodes, model utilities, decision model, result tables
```

## Limits

- This is a model, not a trial: hospital stays prevented are calculated from published rates and
  effects, not observed.
- No transmission: protection of other people by a vaccinated adult is not counted, which would
  favor younger adults.
- Vaccination is self-reported for the past 12 months; BRFSS 2025 was fielded from February 2025
  to March 2026 and has no data for California, Mississippi or Nevada.
- BRFSS has no vaccination history. A health system that knows who was vaccinated last season
  could predict this season far better than the models here; the "known vaccination status" rule
  shows the most such records could add.
- The risk gradient by number of chronic conditions comes from two insured health systems and is
  applied to six self-reported conditions; halving it still leaves risk targeting well ahead of the other rules.
- Outcomes are hospital stays (and deaths in the tables). The cost of vaccine doses and the value
  of milder illness are left out, so the break-even prices are not a full cost-effectiveness analysis.
- Georgia results use national hospitalization rates, vaccine effectiveness and outreach effects.

## Data and evidence

BRFSS 2025 public-use file (CDC). CDC flu burden estimates and FluSurv-NET rates; Frutos et al.,
J Infect Dis 2025 (risk by number of conditions); Rondy et al., J Infect 2017 (vaccine
effectiveness); Milkman et al., PNAS 2022 and Jacobson Vann et al., Cochrane 2018 (outreach
effects); J Med Econ 2024, doi:10.1080/13696998.2024.2314429 (hospital cost). Details and links:
[data/README.md](data/README.md) and `data/external/evidence.yaml`.

## License

MIT. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
