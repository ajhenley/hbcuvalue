# HBCU Value-Added Dashboard: Design

*2026-12-01 · Alton J. Henley*

## Intent

Raw graduation rates penalize schools that enroll more low-income, first-generation, part-time and less-prepared students. Critics compare HBCU graduation rates with those of selective, well-funded schools and call the gap underperformance.

This project predicts each four-year school's graduation rate from **who it enrolls**, then shows which HBCUs graduate **more students than expected**. College Scorecard earnings, debt and repayment figures add an economic-mobility view.

It is a public, interactive Streamlit app. It sits next to the author's existing [HBCU & R1 Benchmarking Dashboard](https://github.com/ajhenley/hbcu-r1-dashboard) and should read as a sibling of it. It has to:

1. tell a clear story about student success, the top priority in the 100-day plan;
2. show statistical modeling beyond charts, in a way that holds up to scrutiny;
3. give a fair, evidence-based answer to unfair HBCU comparisons.

## Goals

- Every four-year HBCU gets an **expected** graduation rate, an **actual** rate, and the **gap** between them, with an honest sense of how sure that gap is.
- One view answers the critics directly: the HBCU-versus-everyone gap in **raw** rates next to the gap **after accounting for who enrolls**.
- The viewer can switch between a few **fixed model versions** and see how the conclusions change, or don't.
- A scorecard for each HBCU adds Pell vs. non-Pell graduation, earnings, debt and repayment.
- A companion notebook walks through the analysis step by step and validates it, as the R1 project's notebook does.

## Non-goals (v1)

- Two-year HBCUs. Their outcomes, such as transfer, need a different model. They're excluded and the methods tab says so.
- Fitting models live in the app, or letting viewers pick their own predictors.
- Causal claims. "Beats the prediction" describes the data. It doesn't prove the school caused the result.
- Changing or merging into the R1 dashboard.

## Anti-goals (a failure even if it works)

- A ranking that shames individual HBCUs on small, noisy cohorts. Every gap carries an uncertainty label.
- A model that can be read as "HBCUs underperform" because of a hidden specification choice. Every version is named, explained and visible.
- Numbers that can't be traced back to a public federal file.

## Constraints

- **Data:** public federal data only. IPEDS from NCES and the College Scorecard from the U.S. Department of Education. No API keys. Raw files are downloaded into `data/raw/` and git-ignored. The processed CSVs are committed so the app runs right away (same as the R1 project).
- **Stack:** Python, pandas, Plotly and Streamlit, as in the R1 project, plus `statsmodels` for the models (a pipeline and notebook dependency only, not an app dependency).
- **Look:** use the R1 project's design system. Public Sans is bundled in `static/fonts/`, `static/style.css` and `.streamlit/config.toml` are copied, and the same palette applies: blue `#2a78d6` for the selected school, orange `#eb6834` for references (here, the prediction line and benchmarks), warm gray `#a9b0ba` for other schools. Same `section()` and `meter()` helpers, same sidebar brand block, same `?school=` deep links, and the "Built by Alton J. Henley" credit.
- **Deployment:** Streamlit Community Cloud, from a new GitHub repo (`ajhenley/hbcu-value-added`), plus the R1 project's `Procfile` and `.python-version` for Heroku.
- **Effort:** about one to two weeks.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A** | Separate sibling app. The pipeline fits the models once and writes CSVs. The app only displays them. | Fast, stable, defensible: every number traces to one fixed model. |
| B | Models fit live in the app, and viewers toggle predictors. | Flashier, but slower, and anyone can produce a misleading result by dropping key predictors. |
| C | A new tab in the R1 dashboard. | Reuses data and style, but mixes two stories in an already large file. |

**Chosen: A, plus one piece of B.** The pipeline fits two or three fixed model versions, and the viewer switches between them in the app. Alton approved this approach.

## Design

### Repository layout (mirrors the R1 project)

```
hbcuvalue/
  app.py
  pipeline/build_data.py      # raw files -> processed CSVs, fits the models
  pipeline/model.py           # model specs and fitting, shared with the notebook
  data/raw/                   # git-ignored downloads
  data/processed/
    institutions.csv          # one row per school in the universe: inputs + outcomes
    predictions.csv           # one row per school x model version: expected, actual, gap, band
    model_summary.csv         # one row per model version x term: coefficient, SE; plus fit stats
  notebooks/value_added_analysis.ipynb
  static/ (style.css, fonts/)
  .streamlit/config.toml
  requirements.txt, requirements-notebook.txt, Procfile, .python-version, README.md
```

### Universe

All U.S. four-year, degree-granting, Title IV institutions that are **public or private nonprofit**, award mainly bachelor's degrees or higher, and have a 6-year bachelor's graduation rate with a **cohort of at least 30** students. That's on the order of 1,500 schools, about 80 to 90 of them HBCUs.

Every school helps fit the model. HBCUs are the focus of every view. For-profits are left out because their outcomes and reporting differ enough to distort the fit (*my call*).

### Outcomes

- **Primary:** 6-year bachelor's graduation rate (IPEDS `DRVGR`, `GBA6RTT`), averaged over the **three most recent cohorts** and weighted by cohort size, to reduce year-to-year noise. Three-year averages also match the R1 project.
- **Secondary:** 6-year graduation rate for Pell recipients (`PGBA6RT`), modeled the same way, so the scorecard can show expected vs. actual for low-income students in particular.
- **Mobility (shown, not modeled, in v1):** Scorecard median earnings 10 years after entry, median debt at graduation, and a repayment measure. Scorecard has changed its repayment fields over time, so the builder uses whichever borrower-based repayment rate the current release offers and documents it.

### Predictors: "who it enrolls"

From the Scorecard institution file, plus IPEDS where Scorecard lacks a field. Values are for the entering years that match the outcome cohorts where practical; otherwise the latest available.

- Pell share of undergraduates
- Part-time share of undergraduates
- Share of undergraduates aged 25 and over
- Entering preparation: SAT average (ACT converted). Many schools are test-optional, so missing scores are **filled in using the other predictors**, with a **missing-score flag** in the model. The share filled in is reported for HBCUs and for all schools.
- Admission rate (open admission counts as 1.0)
- Size: log of undergraduate enrollment
- Control: public or private nonprofit
- Share of students living on campus, or the closest residential measure available (*builder may drop it if coverage is poor and say so*)

### Model versions (the switch in the app)

Each version is an ordinary least squares regression of graduation rate on the predictors, weighted by cohort size, with robust standard errors.

1. **Students (default).** The predictors above. This answers "given who they enroll, which schools graduate more than expected?"
2. **Students + resources.** Adds instructional spending per student and endowment per student. This answers "given who they enroll **and the money they have**?" HBCUs are historically underfunded, so this version shows how much of any remaining gap tracks resources.
3. **Students + race.** Adds the full set of undergraduate race and ethnicity shares from Scorecard (Black, Hispanic, Asian, American Indian/Alaska Native, Native Hawaiian/Pacific Islander, two or more races, nonresident and unknown), with White share as the baseline. This was Alton's decision. Black share alone was rejected because it works almost like an HBCU indicator. This is shown for openness, because critics and researchers make this choice both ways. The methods text explains that controlling for race can absorb part of a real HBCU effect, so this version isn't the headline.

There is **no HBCU indicator** in any version, so HBCU gaps aren't fit away.

### Expected rate, gap and uncertainty

- **Expected rate:** an out-of-sample prediction from 5-fold cross-validation, so a school's own result doesn't shape its own expected rate. Predictions are clipped to 0–100.
- **Gap:** actual minus expected, in percentage points.
- **Uncertainty band:** the standard error of the gap combines (a) the sampling error of the pooled actual rate, √(p(1−p)/N) with N the total of the three cohorts, and (b) the standard error of the school's prediction (parameter uncertainty from the fit). It does **not** add the residual SD, because the residual is the value-added being measured. Adding it would make almost every gap "about as expected." Labels: **"clearly above"** or **"clearly below"** only when the gap is at least 2 SE from zero **and** at least 3 percentage points, so large schools don't get a firm label for a trivial gap. Otherwise **"about as expected."** Labels and plain-language wording appear wherever a gap is shown. (*My call, to guard against the shaming anti-goal.*)
- **Fair-comparison gap:** the raw gap is the mean HBCU actual rate minus the mean non-HBCU actual rate. The adjusted gap is the mean HBCU cross-validated residual minus the mean non-HBCU cross-validated residual. The comparison group is every non-HBCU school in the common set (below). The headline weights schools by cohort size, matching the model weights and the "students" framing. The methods tab also shows the unweighted version (each school counts once), so a reader can see the choice doesn't drive the result. If the two differ in sign, the tab says so plainly. (*My call.*)
- **School sets:** each model version's school set is the universe minus schools missing that version's predictors. The **fair-comparison tab** uses the **common set**, schools with data for all three versions, so switching versions changes only the model. Every other tab uses the selected version's own set, so as many HBCUs as possible get an expected rate, and a note shows the count when it differs from the common set. HBCUs that fail the universe filter or lack predictors still appear in the school picker. Their scorecard shows a "not enough data for an expected rate" note with the reason, plus whatever raw rates and mobility figures exist. The pipeline prints and the methods tab lists every excluded HBCU and why. (*My call.*)
- **Fit stats per version:** R², the cross-validated R², and the residual standard deviation, all shown in Data & methods.

### App: four tabs

The sidebar matches the R1 app: brand block, "Choose an HBCU" select with `?school=` deep links (default Howard University), a **"Model version"** radio, short notes on sources, and the credit.

1. **Beating the odds.** A scatter of expected vs. actual graduation rate for every school in the universe, with a dashed orange 45° "as expected" line. Other schools are warm gray, HBCUs darker, the selected school blue. Hover shows name, expected, actual, gap and label. Below it, a ranked table of HBCUs by gap with the uncertainty label, sortable, with a toggle for overall vs. Pell rate.
2. **The fair comparison.** The answer to critics. A small chart: the average HBCU-minus-non-HBCU gap in **raw** graduation rates, then the same gap **after adjustment** under each model version, both overall and for Pell students. One plain sentence per bar, generated from the data, such as "Before adjustment, HBCUs graduate 18 points fewer students. After accounting for who enrolls, the gap is 2 points." Plus the count of HBCUs that are clearly above, as expected and clearly below in the selected version.
3. **Scorecard.** For the selected HBCU: meters for expected vs. actual, overall and Pell; the gap and its label; how its inputs compare with the universe (Pell share, part-time share and so on, as percentiles); mobility figures (earnings, debt, repayment) against the HBCU median and against non-HBCU schools with a **similar expected rate**; a table view of every number.
4. **Data & methods.** Sources with file names and years, the universe rules, the three model versions with coefficient tables (from `model_summary.csv`), fit stats, the missing-test-score handling, the uncertainty band, the explicit non-causal caveat, and why two-year HBCUs and for-profits are excluded.

### Notebook

`notebooks/value_added_analysis.ipynb` imports `pipeline/model.py` so it uses the same specs, and walks through: loading and cleaning, the universe filter and the counts it leaves, a check of a few schools' raw rates against College Navigator, model fits and diagnostics (residual plots, a check for heteroscedasticity by cohort size), the fair-comparison result, and a closing function that prints a value-added scorecard for any school. Saved with outputs, as in the R1 project.

### Refreshing the data

Same pattern as the R1 project: drop newer files into `data/raw/` and run `python pipeline/build_data.py`. Files are matched by name and year, and revised (`_RV`) IPEDS files win.

## Left to the builder

- Exact IPEDS and Scorecard file names and column codes, including the repayment field, all documented in the README and methods tab.
- How missing SAT scores are filled in (for example, a regression on the other predictors), as long as the flag is kept and the share filled in is reported.
- Whether the residential predictor stays, based on how many schools report it.
- Chart sizing, copy wording, and table formatting within the R1 design system.
- Test coverage for the pipeline: at minimum, checks on the universe filter, the cohort weighting, the cross-validated predictions and the uncertainty labels.

## Stretch (after v1)

- A modeled earnings value-added, with the same predictors plus local wage levels.
- Two-year HBCUs with a completion-or-transfer outcome.

## Addendum (2026-12-01): critique pass, approved by Alton ("fix all")

1. **Robust labels.** A firm label ("clearly above" / "clearly below") now requires the per-version rule (≥2 SE and ≥3 points, not clipped) to hold **in the same direction in every model version the school appears in**, and, for schools whose SAT was imputed, also under the older imputation without HBCU status. Otherwise "about as expected". Per-version labels stay available in the scorecard's numbers. Why: the per-version SE ignores model error, and 60% of HBCUs labeled "clearly below" had imputed SAT; a label that survives every specification is defensible, one that doesn't is not.
2. **Margins of error** on every fair-comparison gap: 95% percentile bootstrap over schools (resampling HBCUs and other schools separately within the common set; 2,000 resamples, seed 42), holding the cross-validated predictions fixed. The methods text says the interval reflects which schools are in the data, not model-refit uncertainty.
3. **Race-adjusted result as a second headline** on the fair-comparison tab.
4. **Repayment in context:** the full borrower-status breakdown two years into repayment (making progress, paid in full, not making progress, deferment, forbearance, delinquent, default, discharged — whichever the Scorecard release carries), for the school, the HBCU median and similar-expected schools.
5. **Methods tab** behind expanders, with readable term names.
6. **Tab 1 renamed** "Expected vs. actual".
7. **Scorecard "why"**: what moves the school's expected rate — each predictor's contribution (coefficient × difference from the universe average, full-sample Students fit), largest first.
