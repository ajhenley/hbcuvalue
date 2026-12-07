# HBCU Value-Added Dashboard

https://hbcuvalue-69ftz8qeorfwwt7k6e48tq.streamlit.app/?school=Howard+University

How do HBCU graduation rates compare with what we would expect given the students each school enrolls?

Raw graduation rates mostly reflect who a school enrolls. This dashboard estimates an expected six-year graduation rate for each school from its student mix, then shows how far the actual rate sits from it. It is built on public federal data (College Scorecard and IPEDS Graduation Rates, pooled over the IPEDS graduation-rate surveys 2021–2023 (students who entered in fall 2015–2017)). The comparison covers 1,604 public and private nonprofit four-year schools, 80 of the 101 HBCUs among them. Gaps are descriptive: they show how a result compares with expectation, not why.

Built by Alton J. Henley.

It has four tabs:

- **Expected vs. actual.** Which schools do better or worse than their student mix predicts, with every HBCU ranked by gap.
- **The fair comparison.** The HBCU minus other-school gap, raw and after accounting for student mix, for all students and for Pell students. About 27 points raw becomes about 4 points after student mix (students-weighted, overall, Students version: −3.9, 95% range −5.9 to −2.0). Most of the raw gap tracks who HBCUs enroll. With race and ethnicity added to the model the gap is +2.2 points (95% range −0.03 to 4.2), which is not clearly different from zero. Because nearly all schools with a majority-Black student body are HBCUs, this version partly compares HBCUs with one another; read it as a sensitivity check, not the main estimate. Every race-version range includes zero. The ranges come from a bootstrap over schools with each school's prediction held fixed, so they reflect which schools are in the data, not model-refit uncertainty. Bars on the tab show them. Using the older SAT fill-in (without HBCU status), the adjusted gap is −5.5 points instead of −3.9.
- **Scorecard.** For any HBCU: expected rate, actual rate, gap and label for the selected model version (every version is in the "See the numbers" expander), what moves the expected rate (each predictor's contribution, Students version), plus earnings and debt, and the full borrower-status breakdown two years into repayment, compared with the HBCU median and with non-HBCU schools of similar expected rate.
- **Data & methods.** Sources, definitions, checks and caveats.

## Analysis notebook

`notebooks/value_added_analysis.ipynb` walks through the analysis step by step. It imports `pipeline.data` and `pipeline.model`, the same code that builds the dashboard:

1. Loads and cleans the raw files.
2. Applies the universe filter and shows what each rule removes.
3. Checks our rates against IPEDS's own.
4. Fits each model version, with residual diagnostics by fitted value and cohort size.
5. Shows the fair-comparison result, weighted and unweighted.
6. Ends with a `scorecard(name)` function you can run for any school.

To run it, you need the raw files in `data/raw/` (see Refresh the data):

```bash
pip install -r requirements-notebook.txt
jupyter lab notebooks/value_added_analysis.ipynb
```

The saved copy includes its outputs, so it can be read without running anything. Charts are interactive in Jupyter. To also save static images that display on GitHub, run with `PLOTLY_RENDERER="notebook_connected+png"`.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The processed data in `data/processed/` is included, so the app runs immediately. The app needs only the packages in `requirements.txt`. The pipeline, tests and notebook also need `statsmodels` and `scikit-learn`; both are in `requirements-dev.txt` and `requirements-notebook.txt`.

## Deploy

**Streamlit Community Cloud (free, easiest).** Push this folder to a GitHub repo, then go to share.streamlit.io and choose New app. Pick the repo and set `app.py` as the entry point.

**Heroku:**

```bash
heroku create hbcu-value-added
git push heroku main
```

The `Procfile` and `.python-version` are already set up.

## Refresh the data

1. Run `python pipeline/download.py`. It fetches the IPEDS graduation-rate files (and the IPEDS derived rates used for validation) into `data/raw/`. The College Scorecard institution file is a manual download from collegescorecard.ed.gov/data; the script prints instructions.
2. Run `python pipeline/build_data.py`. It picks up years by file name, prefers revised (`_RV`) files, pools the three most recent survey years, rewrites `data/processed/` and prints a summary (universe size, excluded HBCUs, SAT fill-in rates, fit statistics and the validation check).

Raw files are git-ignored because they're large.

## Method notes

- **Outcome.** Six-year bachelor's graduation rate = completers / cohort, pooled over the IPEDS graduation-rate surveys 2021–2023 (students who entered in fall 2015–2017). IPEDS survey year N reports the bachelor's cohort that entered in fall N − 6. The Pell rate is left blank where the Pell cohort is under 30.
- **Universe.** Public and private nonprofit four-year schools that mainly award bachelor's degrees, are open, and have a six-year cohort of at least 30: 1,604 schools. Excluded HBCUs are listed in the Data & methods tab with reasons.
- **Models.** Weighted least squares (weights = cohort size) with robust standard errors, in three versions: Students; Students + resources; Students + race. Expected rates are out-of-fold (5-fold cross-validation), so no school is predicted by a model that saw it. Cross-validated R-squared is about 0.81 for the Students version (overall).
- **Labels.** A school is "clearly above" or "clearly below" only when its gap is at least 2 standard errors from zero and at least 3 points; otherwise "about as expected". The standard error combines the school's sampling noise with prediction uncertainty. A school whose expected rate had to be capped at 0 or 100 is never given a firm label. That flag is computed per model version (`label_version`). The label the dashboard shows (`label`) is firm only if the flag holds in the same direction in every model version the school appears in and, for a school whose SAT was estimated, also under the older SAT fill-in; otherwise it is "about as expected". Among 80 HBCUs in the Students/overall version, 8 are clearly above, 55 about as expected and 17 clearly below; judged by that version alone, the counts would be 11, 29 and 40.
- **Missing SAT.** Missing SAT is estimated from the other student predictors plus HBCU status, and flagged. HBCU status is used only in that fill-in step and never in the graduation model, because HBCUs that report SAT scores average about 79 points below what the other inputs predict. The earlier fill-in (without HBCU status) is kept in `meta.json` under `sensitivity` and shown in the methods tab: with it, the Students-version adjusted gap is −5.5 points overall and −4.3 for Pell students (students-weighted), against −3.9 and −2.3 now.
- **Validation.** Our rates, for the latest survey year (2023) alone, are compared with IPEDS's own derived six-year rate (DRVGR `GBA6RTT`). The largest difference is 0.5 points across the 1,601 schools with an IPEDS rate, as expected because IPEDS rounds `GBA6RTT` to whole numbers. Howard is 68.9 vs 69, Morehouse 52.7 vs 53 and NC A&T 55.3 vs 55. College Navigator wasn't reachable, so IPEDS's own derived rate was used. Results are in `data/processed/validation.csv`.
- **Repayment.** Uses the Scorecard column named in `meta.json` (`BBRR2_FED_UG_MAKEPROG_SUPP`, borrowers making progress two years after entering repayment), with about 93% coverage of the universe, plus the other borrower statuses of the same cohort (`repay_*` in institutions.csv: paid in full, not making progress, deferment, forbearance, delinquent, default, discharged). Small statuses are suppressed, so only 29 of 80 in-universe HBCUs report all of them; a suppressed status shows as "not reported", never as 0. It is shown, not modeled.
- **What this does not show.** Gaps do not say why a school is above or below expectation, and nothing here shows that any school or practice causes an outcome.

## Design notes

Type is Public Sans, bundled in `static/fonts/` under the SIL Open Font License, so the app needs no external font service. The palette matches the author's HBCU R1 dashboard: blue for the selected school, orange for reference lines, warm gray for other schools. Every chart has hover detail and the tables are sortable.

## Project layout

```
app.py, app_helpers.py     Streamlit app and its helpers
notebooks/                 analysis notebook (value_added_analysis.ipynb)
pipeline/download.py       fetch raw IPEDS files
pipeline/build_data.py     raw files -> tidy tables (data.py, model.py hold the logic)
data/processed/            institutions, predictions, model_summary, fit_stats, fair_gap, contributions, validation, meta.json
data/raw/                  raw downloads (git-ignored)
tests/                     pytest suite
```
