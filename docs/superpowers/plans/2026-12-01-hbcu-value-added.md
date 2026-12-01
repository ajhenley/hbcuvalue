# HBCU Value-Added Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Streamlit app, a sibling of the HBCU & R1 dashboard, that predicts each four-year school's graduation rate from who it enrolls and shows which HBCUs graduate more students than expected, with economic-mobility context.

**Architecture:** `pipeline/` reads raw IPEDS and College Scorecard files, builds one row per school, fits three fixed regression versions for two outcomes with 5-fold cross-validation, and writes processed CSVs. `app.py` only reads those CSVs and displays them, in the R1 dashboard's design system. A notebook reuses `pipeline/model.py` to walk through the analysis.

**Tech Stack:** Python 3.12, pandas ≥2.0, numpy, statsmodels ≥0.14 (pipeline and notebook only), plotly ≥5.20, streamlit ≥1.45, pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-hbcu-value-added-design.md`

**Reference project** (copy design assets and helper patterns from it): https://github.com/ajhenley/hbcu-r1-dashboard

## Global Constraints

- Public federal data only (IPEDS, College Scorecard). No API keys. Raw files in `data/raw/` are git-ignored; `data/processed/*.csv` are committed.
- All rates are stored and shown in **percentage points, 0–100**.
- Universe: Scorecard `ICLEVEL == 1`, `CONTROL in {1, 2}`, `PREDDEG == 3` (predominantly bachelor's), `CURROPER == 1`, and a pooled 6-year bachelor's cohort of **at least 30** students (`MIN_COHORT = 30`).
- Outcomes are pooled over the **three most recent** IPEDS GR years: pooled rate = Σ completers / Σ cohort × 100.
- Model versions, in this order and with these keys: `students` (default), `resources`, `race`. Outcomes: `overall`, `pell`.
- No HBCU indicator in any model. WLS weighted by cohort N; coefficient tables use HC1 robust SEs.
- Expected rate = 5-fold cross-validated prediction (`KFold(5, shuffle=True, random_state=42)`), clipped to [0, 100].
- Labels, exact strings: `"clearly above"`, `"about as expected"`, `"clearly below"`. Firm label needs |gap| ≥ 2 SE **and** |gap| ≥ 3 points (`Z = 2`, `MIN_GAP_PTS = 3`).
- Robust label (addendum item 1): the published `label` is firm only when the per-version label (`label_version`) is the same firm label in every version the school has a row for (per outcome) and, for schools with `sat_imputed`, also in every version under the older imputation without HBCU status (`impute_sat(df, use_hbcu=False)`). Otherwise "about as expected". `model.robust_labels(preds, preds_alt_sat)`.
- Fair-gap margins of error (addendum item 2): 95% percentile bootstrap, 2,000 resamples, `numpy.random.default_rng(42)`, HBCUs and other schools resampled separately within each outcome's common set (same draws for every basis and weighting), CV predictions held fixed. Reflects which schools are in the data, not model-refit uncertainty.
- Gap SE = sqrt(sampling_se² + prediction_se²), with sampling_se = 100·sqrt(p(1−p)/N), p = actual/100. No residual SD.
- Colors: focus `#2a78d6`, reference `#eb6834`, peer `#a9b0ba`, ink `#1b2433`, ink-2 `#4f5b6b`, grid `#e6eaef`. Font Public Sans, bundled. Credit line "Built by Alton J. Henley".
- Default school `Howard University`; `?school=` deep link.
- Copy never says a school "causes" its result; "beats the prediction" is descriptive.

## Review Focus

1. **A test-optional school with no SAT and no ACT.** It must still get an expected rate (imputed SAT + `sat_imputed = True`), not fall out silently. Test in Task 3.
2. **An HBCU that fails the universe filter** (cohort < 30, or missing a predictor). It must still be selectable in the app and show a reason. Tests in Tasks 1, 4 and 7.
3. **A school with a Pell cohort under 30 but an overall cohort ≥ 30.** It gets an overall expected rate and `NaN` for Pell, and the app shows "—" for Pell, not an error. Tests in Tasks 2 and 7.
4. **Actual rate of exactly 0 or 100** (tiny programs, data errors). Sampling SE becomes 0, and the label must still require the 3-point minimum and a finite SE. Test in Task 4.
5. **A school missing only finance data.** It's in the `students` and `race` sets but not `resources`, and not in the common set. Its scorecard still works under the default version. Tests in Tasks 4 and 7.

---

## File structure

```
hbcuvalue/
  pipeline/__init__.py
  pipeline/io.py            # raw-file discovery and reading (copied helpers from R1)
  pipeline/data.py          # Scorecard features, GR outcome pooling, universe filter
  pipeline/model.py         # specs, SAT imputation, WLS fit, CV predictions, labels, fair gap
  pipeline/build_data.py    # orchestration: raw -> data/processed/*.csv
  pipeline/download.py      # fetches the raw files into data/raw/
  app_helpers.py            # pure display helpers used by app.py (formatting, sentences, percentiles)
  app.py                    # Streamlit app, four tabs
  tests/conftest.py         # synthetic Scorecard/GR frames
  tests/test_data.py
  tests/test_model.py
  tests/test_build.py
  tests/test_app_helpers.py
  tests/test_app_smoke.py   # streamlit.testing AppTest
  data/processed/{institutions,predictions,model_summary,fit_stats,fair_gap,contributions}.csv
  notebooks/value_added_analysis.ipynb
  static/style.css, static/fonts/*   # copied from R1
  .streamlit/config.toml             # copied from R1
  requirements.txt, requirements-notebook.txt, requirements-dev.txt, Procfile, .python-version, .gitignore, README.md
```

Processed CSV schemas (the contract between pipeline and app):

- `institutions.csv`, one row per Scorecard school that is in the universe **or** is an HBCU: `unitid, name, city, state, hbcu (bool), control ("Public"|"Private nonprofit"), in_universe (bool), excluded_reason (str or empty), pell_share, parttime_share, age25_share, sat, sat_imputed (bool), adm_rate, ugds, log_ugds, instr_per_fte, endow_per_fte, race_black, race_hisp, race_asian, race_aian, race_nhpi, race_2mor, race_nra, race_unkn, race_white, earnings_10yr, median_debt, repayment_rate, repay_makeprog, repay_paidinfull, repay_noprog, repay_dfr, repay_fbr, repay_dlnq, repay_dflt, repay_discharge, grad_n, grad_rate, pell_n, pell_rate, grad_years (e.g. "2022–2024")`. Shares are 0–1; rates 0–100. The `repay_<status>` columns (addendum item 4) are the borrower-status shares two years into repayment for the same cohort as `repayment_rate` (`BBRR2_FED_UG_<STATUS>_SUPP`), in points; `repay_makeprog` equals `repayment_rate`. Small statuses are often suppressed (NaN), so the reported shares sum to 100 only where every status is reported; `meta.json` `repayment_statuses` lists `{key, status, column, label}` in display order for the statuses the release carries.
- `predictions.csv`: `unitid, version, outcome, expected, actual, gap, se, label_version, label, in_common_set (bool), expected_clipped (bool)`. `label_version` is the per-version label; `label` is the robust label (see Global Constraints), identical across a school's version rows for an outcome. `expected_clipped` is True when the raw CV prediction fell outside [0, 100]; such rows are always labelled "about as expected".
- `model_summary.csv`: `version, outcome, term, coef, se, p`.
- `fit_stats.csv`: `version, outcome, n, r2, cv_r2, resid_sd`.
- `fair_gap.csv`: `basis ("raw"|version key), outcome, weighting ("students"|"schools"), gap, n_hbcu, n_other, ci_low, ci_high`, computed on the common set; `ci_low`/`ci_high` are the 95% bootstrap interval.
- `contributions.csv` (addendum item 7): `unitid, outcome, term, contribution`, from the full-sample Students fit per outcome. `contribution = coef × (x_school − cohort-weighted mean of x over that model frame)`; a school's contributions plus `meta.json` `contribution_base[outcome]` (the weighted mean fitted value) equal its full-sample fitted value (not its CV `expected`). `contribution_version` in meta is `"students"`. Term names are the model predictors (`private` is not an `institutions.csv` column; it is `control == "Private nonprofit"`).

---

### Task 1: Repo scaffold, raw-file IO, Scorecard features and universe filter

**Files:**
- Create: `.gitignore`, `.python-version`, `Procfile`, `requirements.txt`, `requirements-dev.txt`, `.streamlit/config.toml`, `static/` (copy all from the R1 repo; add `pytest` and `statsmodels>=0.14` to `requirements-dev.txt`; `requirements.txt` stays `streamlit>=1.45`, `pandas>=2.0`, `plotly>=5.20`)
- Create: `pipeline/__init__.py`, `pipeline/io.py`, `pipeline/data.py`, `tests/conftest.py`, `tests/test_data.py`

**Interfaces:**
- Produces:
  - `pipeline.io.clean_cols(df) -> DataFrame`, `read_csv(path, **kw) -> DataFrame`, `files(pattern: str, raw: Path) -> dict[int, Path]`, `num(s) -> Series` (ported from R1 `_clean_cols`, `_read_ipeds`, `_files`, `_num`; `files` takes the raw dir as a parameter so tests can use `tmp_path`)
  - `pipeline.data.scorecard_features(sc: DataFrame) -> DataFrame` with the `institutions.csv` columns from `unitid` through `repayment_rate` (excluding `in_universe`, `excluded_reason`, and the GR columns)
  - `pipeline.data.apply_universe(df: DataFrame) -> DataFrame` adding `in_universe` and `excluded_reason`, keeping rows that are in the universe or `hbcu`
  - Constants in `pipeline/data.py`: `MIN_COHORT = 30`, `RACE_COLS` (the 9 `race_*` columns above, with `race_white` last), `STUDENT_COLS = ["pell_share","parttime_share","age25_share","sat","sat_imputed","adm_rate","log_ugds","private"]`, `RESOURCE_COLS = ["instr_per_fte","endow_per_fte"]`

Scorecard source columns: `UNITID, INSTNM, CITY, STABBR, HBCU, CONTROL, ICLEVEL, PREDDEG, CURROPER, PCTPELL, PPTUG_EF, UG25ABV, SAT_AVG, ADM_RATE, OPENADMP, UGDS, GRADS, INEXPFTE, ENDOWBEGIN, UGDS_BLACK, UGDS_HISP, UGDS_ASIAN, UGDS_AIAN, UGDS_NHPI, UGDS_2MOR, UGDS_NRA, UGDS_UNKN, UGDS_WHITE, MD_EARN_WNE_P10, GRAD_DEBT_MDN`, plus a repayment column chosen at build time (Task 5). `"PrivacySuppressed"` and `"NULL"` become NaN.

- [ ] **Step 1:** `git init` in `/Volumes/Nevvie/Library/Dropbox/hbcuvalue`, copy scaffold files from the R1 repo, `pip install -r requirements.txt -r requirements-dev.txt`. Commit with the spec and this plan: `chore: scaffold from hbcu-r1-dashboard`.
- [ ] **Step 2: Write failing tests** in `tests/test_data.py`, using a `scorecard_raw` fixture in `conftest.py` (about 8 rows covering: a public 4-year HBCU, a private nonprofit, a for-profit, a 2-year school, a closed school, a `PrivacySuppressed` earnings value, an open-admission school with null `ADM_RATE`, and a school with null `ENDOWBEGIN`):

```python
def test_features_parse_suppressed_as_nan(scorecard_raw):
    f = scorecard_features(scorecard_raw)
    assert f.loc[f.unitid == SUPPRESSED_ID, "earnings_10yr"].isna().all()

def test_open_admission_counts_as_one(scorecard_raw):
    f = scorecard_features(scorecard_raw)
    assert f.loc[f.unitid == OPEN_ID, "adm_rate"].item() == 1.0

def test_per_fte_and_log_size(scorecard_raw):
    f = scorecard_features(scorecard_raw).set_index("unitid")
    r = scorecard_raw.set_index("UNITID").loc[HBCU_ID]
    assert f.loc[HBCU_ID, "endow_per_fte"] == pytest.approx(r.ENDOWBEGIN / (r.UGDS + r.GRADS))
    assert f.loc[HBCU_ID, "log_ugds"] == pytest.approx(np.log(r.UGDS))

def test_universe_excludes_forprofit_2yr_closed(scorecard_raw):
    u = apply_universe(with_grad(scorecard_features(scorecard_raw), n=100))
    assert set(u.loc[u.in_universe, "unitid"]).isdisjoint({FORPROFIT_ID, TWOYEAR_ID, CLOSED_ID})

def test_small_cohort_hbcu_kept_with_reason(scorecard_raw):
    df = with_grad(scorecard_features(scorecard_raw), n=100)
    df.loc[df.unitid == HBCU_ID, "grad_n"] = 12
    u = apply_universe(df).set_index("unitid")
    assert not u.loc[HBCU_ID, "in_universe"]
    assert "cohort" in u.loc[HBCU_ID, "excluded_reason"]
```

(`with_grad(df, n)` is a conftest helper that adds `grad_n = n`, `grad_rate = 50`.)

- [ ] **Step 3:** Run `pytest tests/test_data.py -v`. Expected: FAIL (import errors).
- [ ] **Step 4:** Implement `pipeline/io.py` and `scorecard_features` / `apply_universe` in `pipeline/data.py`. `private` = `CONTROL == 2` as 0/1; `control` label from R1's `CONTROL` map. `excluded_reason` strings: `"for-profit"`, `"not a 4-year bachelor's institution"`, `"not currently operating"`, `"6-year cohort under 30"`, `"no graduation-rate data"`; first failing rule wins; empty string when in the universe. Missing-predictor exclusion is **not** done here; it's per version (Task 4).
- [ ] **Step 5:** Run `pytest tests/test_data.py -v`. Expected: PASS.
- [ ] **Step 6:** Commit: `feat: scorecard features and universe filter`.

---

### Task 2: Pooled graduation outcomes from IPEDS GR files

**Files:**
- Modify: `pipeline/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `pipeline.io.files`, `read_csv`, `num`
- Produces: `pipeline.data.pool_grad(gr: dict[int, DataFrame], gr_pell: dict[int, DataFrame], years: int = 3) -> tuple[DataFrame, str]` returning columns `unitid, grad_n, grad_rate, pell_n, pell_rate`, plus the label `"YYYY–YYYY"` of the years used. `pell_rate` is NaN where `pell_n < MIN_COHORT`.

Source codes. These are a best reading of the IPEDS layout. **Before writing code, check them against the data dictionary inside the downloaded zip** (Task 5, Step 5 can be run early), and fix the numbers in one `GR_CODES` dict at the top of `data.py`. The tests use the dict, not literals:
- `GRYYYY.csv`: rows with `GRTYPE == 8` give the adjusted 6-year bachelor's cohort, `GRTYPE == 12` completers within 150% (13 is within 4 years — corrected after checking the GR2023 dictionary); count column `GRTOTLT`.
- `GRYYYY_PELL_SSL.csv`: rows with `PSGRTYPE == 2` (bachelor's cohort); cohort `PGADJCT`, completers `PGCMBAC`.

- [ ] **Step 1: Write failing tests:**

```python
def test_pooled_rate_is_count_weighted():
    gr = {2022: gr_frame(uid=1, cohort=100, done=50),
          2023: gr_frame(uid=1, cohort=300, done=240),
          2024: gr_frame(uid=1, cohort=100, done=60)}
    out, label = pool_grad(gr, {}, years=3)
    assert out.set_index("unitid").loc[1, "grad_rate"] == pytest.approx(350 / 500 * 100)
    assert out.set_index("unitid").loc[1, "grad_n"] == 500
    assert label == "2022–2024"

def test_uses_three_most_recent_years_only():
    gr = {y: gr_frame(uid=1, cohort=100, done=10 if y == 2020 else 50) for y in [2020, 2021, 2022, 2023]}
    out, label = pool_grad(gr, {}, years=3)
    assert out.grad_rate.item() == pytest.approx(50.0) and label == "2021–2023"

def test_small_pell_cohort_gives_nan_rate():
    out, _ = pool_grad({2024: gr_frame(1, 200, 100)}, {2024: pell_frame(1, cohort=20, done=10)}, years=1)
    assert out.pell_rate.isna().item() and out.pell_n.item() == 20
```

- [ ] **Step 2:** Run `pytest tests/test_data.py -k pool -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `pool_grad` (sum counts by `unitid` over the chosen years, then divide).
- [ ] **Step 4:** Run `pytest tests/test_data.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: pool 6-year graduation outcomes over three cohorts`.

---

### Task 3: SAT imputation and model specs

**Files:**
- Create: `pipeline/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `STUDENT_COLS`, `RESOURCE_COLS`, `RACE_COLS` from `pipeline.data`
- Produces:
  - `VERSIONS: dict[str, list[str]]`, in order `students`, `resources`, `race`: `students = STUDENT_COLS`, `resources = STUDENT_COLS + RESOURCE_COLS`, `race = STUDENT_COLS + RACE_COLS[:-1]` (White omitted as the baseline)
  - `VERSION_LABELS = {"students": "Students", "resources": "Students + resources", "race": "Students + race"}`
  - `OUTCOMES = {"overall": ("grad_rate", "grad_n"), "pell": ("pell_rate", "pell_n")}`
  - `impute_sat(df: DataFrame) -> DataFrame`: returns a copy with `sat` filled and `sat_imputed` set (True where originally missing). Fill from an OLS of `sat` on `pell_share, parttime_share, age25_share, adm_rate, log_ugds, private`, fit on in-universe rows with a score. Rows missing any of those inputs stay NaN.
  - `model_frame(df, version, outcome) -> DataFrame`: in-universe rows with non-null outcome, weight and every column of the version; columns `unitid, y, w, <predictors>`

- [ ] **Step 1: Write failing tests:**

```python
def test_impute_fills_missing_and_flags(universe_df):
    df = universe_df.copy(); df.loc[0, "sat"] = np.nan
    out = impute_sat(df)
    assert out.loc[0, "sat_imputed"] and not np.isnan(out.loc[0, "sat"])
    assert not out.loc[1:, "sat_imputed"].any()
    assert (out.loc[1:, "sat"] == df.loc[1:, "sat"]).all()

def test_race_version_omits_white():
    assert "race_white" not in VERSIONS["race"] and "race_black" in VERSIONS["race"]
    assert "hbcu" not in sum(VERSIONS.values(), [])

def test_model_frame_drops_missing_finance_only_for_resources(universe_df):
    df = impute_sat(universe_df); df.loc[3, "endow_per_fte"] = np.nan
    uid = df.loc[3, "unitid"]
    assert uid in set(model_frame(df, "students", "overall").unitid)
    assert uid not in set(model_frame(df, "resources", "overall").unitid)
```

(`universe_df` fixture: about 120 synthetic in-universe rows generated with a fixed seed, where `grad_rate` is a known linear function of the predictors plus noise, and 10 rows flagged `hbcu`.)

- [ ] **Step 2:** Run `pytest tests/test_model.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement in `pipeline/model.py`.
- [ ] **Step 4:** Run `pytest tests/test_model.py -v`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: model specs and SAT imputation`.

---

### Task 4: Fitting, cross-validated predictions, labels, school sets and the fair gap

**Files:**
- Modify: `pipeline/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: Task 3's interfaces
- Produces:
  - `fit(mf: DataFrame, predictors: list[str]) -> statsmodels RegressionResults` (WLS with constant, `cov_type="HC1"`)
  - `cv_predict(mf, predictors, k=5, seed=42) -> DataFrame[unitid, expected, pred_se]`: each row predicted by a model fit without its fold; `pred_se` from `get_prediction().se_mean`; `expected` clipped to [0, 100]
  - `gap_se(actual, n, pred_se) -> Series` (pp)
  - `label(gap, se) -> Series[str]`, with constants `Z = 2`, `MIN_GAP_PTS = 3`
  - `predict_all(df) -> tuple[predictions, model_summary, fit_stats]` (frames with the CSV schemas above; `in_common_set` True where the school is in all three versions' frames for that outcome)
  - `fair_gap(df, predictions) -> DataFrame` (schema above; common set only; `gap` = HBCU mean − non-HBCU mean, of `actual` for `basis="raw"` and of `gap` for each version; `weighting="students"` weights by that outcome's cohort N)

- [ ] **Step 1: Write failing tests:**

```python
def test_cv_prediction_excludes_own_row(universe_df):
    df = impute_sat(universe_df); mf = model_frame(df, "students", "overall")
    base = cv_predict(mf, VERSIONS["students"]).set_index("unitid").expected
    mf2 = mf.copy(); mf2.loc[mf2.index[0], "y"] += 40
    moved = cv_predict(mf2, VERSIONS["students"]).set_index("unitid").expected
    assert moved.iloc[0] == pytest.approx(base.iloc[0])   # own outcome doesn't move own prediction

def test_cv_recovers_signal(universe_df):
    preds, _, stats = predict_all(impute_sat(universe_df))
    s = stats.query("version=='students' and outcome=='overall'").iloc[0]
    assert s.cv_r2 > 0.5 and s.cv_r2 <= s.r2

def test_label_requires_both_z_and_three_points():
    gap = pd.Series([2.5, 2.5, 6.0, -6.0, 6.0]); se = pd.Series([0.5, 0.5, 2.0, 2.0, 4.0])
    assert label(gap, se).tolist() == ["about as expected", "about as expected",
                                       "clearly above", "clearly below", "about as expected"]

def test_zero_rate_se_still_finite():
    se = gap_se(pd.Series([0.0, 100.0]), pd.Series([40, 40]), pd.Series([1.5, 1.5]))
    assert np.isfinite(se).all() and (se == 1.5).all()

def test_common_set_and_fair_gap(universe_df):
    df = impute_sat(universe_df); df.loc[3, "endow_per_fte"] = np.nan
    preds, _, _ = predict_all(df)
    uid = df.loc[3, "unitid"]
    assert not preds.query("unitid==@uid").in_common_set.any()
    fg = fair_gap(df, preds)
    assert set(fg.basis) == {"raw", "students", "resources", "race"}
    assert set(fg.weighting) == {"students", "schools"}
    raw = fg.query("basis=='raw' and outcome=='overall' and weighting=='schools'").gap.item()
    common = preds.query("version=='students' and outcome=='overall' and in_common_set").merge(df[["unitid","hbcu"]])
    assert raw == pytest.approx(common[common.hbcu].actual.mean() - common[~common.hbcu].actual.mean())
```

- [ ] **Step 2:** Run `pytest tests/test_model.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement. `fit_stats.r2` comes from the full-sample fit; `cv_r2` = 1 − Σw(y−expected)² / Σw(y−ȳ_w)²; `resid_sd` = weighted SD of `y − expected`. `model_summary` comes from the full-sample fit's `params`, `bse` and `pvalues`.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: cross-validated value-added, labels and fair comparison`.

---

### Task 5: Build pipeline, download script, real-data run and validation

**Files:**
- Create: `pipeline/build_data.py`, `pipeline/download.py`, `tests/test_build.py`
- Output: `data/processed/*.csv`

**Interfaces:**
- Consumes: everything in `pipeline.data` and `pipeline.model`
- Produces:
  - `build_data.build(raw: Path) -> dict[str, DataFrame]` with keys `institutions, predictions, model_summary, fit_stats, fair_gap`
  - `build_data.main()`, which writes them to `data/processed/` and prints a summary: universe size, HBCUs in the universe, excluded HBCUs with reasons, SAT-imputed share (HBCUs vs. all), and fit stats
  - `REPAYMENT_CANDIDATES` in `build_data.py`: an ordered list of Scorecard repayment columns to try (`BBRR2_FED_UG_MAKEPROG`, then `RPY_3YR_RT_SUPP`); the first present with ≥50% coverage becomes `repayment_rate`, and its name is printed and saved in `data/processed/meta.json` along with `grad_years` and the Scorecard file name

- [ ] **Step 1: Write a failing test** `test_build_end_to_end(tmp_path)`. It writes a synthetic Scorecard CSV (`Most-Recent-Cohorts-Institution.csv`) plus `GR2022–2024.csv` and `GR2022–2024_PELL_SSL.csv` into `tmp_path`, calls `build(tmp_path)`, and asserts: all five keys present; `predictions` has 3 versions × 2 outcomes; every HBCU in the fixture appears in `institutions`; out-of-universe HBCUs have a non-empty `excluded_reason` and no rows in `predictions`.
- [ ] **Step 2:** Run `pytest tests/test_build.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `build`, `main`. Scorecard file found by glob `Most-Recent-Cohorts-Institution*.csv`; GR files via `io.files(r"GR(\d{4})(_RV)?\.csv")` and `io.files(r"GR(\d{4})_PELL_SSL(_RV)?\.csv")`.
- [ ] **Step 4:** Run `pytest -v`. Expected: PASS.
- [ ] **Step 5:** Implement `pipeline/download.py`. It downloads into `data/raw/` the IPEDS zips `https://nces.ed.gov/ipeds/datacenter/data/GR{Y}.zip` and `GR{Y}_PELL_SSL.zip` for the latest three years available (try the current year back to five years before; keep the three newest that return 200), and unzips them. For Scorecard, it prints the instruction to download the current "Most Recent Institution-Level Data" zip from https://collegescorecard.ed.gov/data/ into `data/raw/`, since its URL changes with each release.
- [ ] **Step 6:** Run `python pipeline/download.py`, fetch the Scorecard file, then `python pipeline/build_data.py`. Expected: universe roughly 1,200–1,800 schools, roughly 70–95 HBCUs in it, `students/overall` `cv_r2` printed (expect roughly 0.6–0.85). If the counts fall well outside those ranges, stop and investigate the filter before going on.
- [ ] **Step 7:** Validate. For Howard University (`unitid 131520`) and two other HBCUs, compare `grad_rate` for the latest single year with the College Navigator 6-year rate (within 1 point). Record the comparison in the README's method notes.
- [ ] **Step 8:** Commit the code and `data/processed/`: `feat: build pipeline and processed data`.

---

### Task 6: App shell and helpers; tab 1 "Beating the odds" and tab 2 "The fair comparison"

**Files:**
- Create: `app_helpers.py`, `app.py`, `tests/test_app_helpers.py`, `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: the five processed CSVs and `meta.json`; `VERSION_LABELS` copied as a literal dict into `app_helpers.py` (the app must not import statsmodels)
- Produces in `app_helpers.py`: `fmt_rate(x) -> str` (`"—"` for NaN, else `"62%"`), `fmt_gap(x) -> str` (`"+4.2 pts"` / `"−3.1 pts"` / `"—"`), `fmt_money(x) -> str` (`"$41,200"`), `percentile(series, value) -> float | None` (ported from R1), `fair_sentence(raw_gap, adj_gap, outcome) -> str`

- [ ] **Step 1: Write failing tests:**

```python
def test_fair_sentence_reads_naturally():
    assert fair_sentence(-18.0, -2.0, "overall") == (
        "Before adjustment, HBCUs graduate 18 points fewer students than other schools. "
        "After accounting for who enrolls, the gap is 2 points.")
    assert fair_sentence(-18.0, 1.5, "overall").endswith("HBCUs graduate 1.5 points more than expected relative to other schools.")

def test_formatters_handle_nan():
    assert fmt_rate(float("nan")) == "—" and fmt_gap(float("nan")) == "—"
    assert fmt_gap(4.24) == "+4.2 pts" and fmt_gap(-3.1) == "−3.1 pts"
```

`tests/test_app_smoke.py` uses `streamlit.testing.v1.AppTest.from_file("app.py")` against the committed CSVs: it runs with no exception, has 4 tabs, and also runs with `query_params["school"]` set to an excluded HBCU from `institutions.csv`.

- [ ] **Step 2:** Run `pytest tests/test_app_helpers.py tests/test_app_smoke.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `app_helpers.py`, then `app.py`, following the R1 `app.py`'s structure: constants, `base_layout`, `section`, `meter`, the cached `load()`, the sidebar brand block ("HBCU Value-Added" / "Federal data, graduating cohorts {grad_years}"), the HBCU select (all `hbcu` rows in `institutions.csv`, default Howard, `?school=`), the "Model version" radio using `VERSION_LABELS`, the side notes and the credit. Tabs, in order: `Beating the odds`, `The fair comparison`, `Scorecard`, `Data & methods`.
  - **Beating the odds:** a Plotly scatter, x = expected, y = actual, for the selected version and the "overall"/"Pell" toggle. Non-HBCUs in peer gray at low opacity, HBCUs in ink-2, the selected school in focus blue and larger, a dashed reference-orange 45° line labeled "As expected". Hover shows name, expected, actual, gap and label. Below it, a `st.dataframe` of HBCUs sorted by gap: School, Expected, Actual, Gap, Label, Cohort size. A caption shows the count when the version's set is smaller than the `students` set.
  - **The fair comparison:** a horizontal bar chart from `fair_gap.csv` (`weighting=="students"`), one bar for "Raw graduation rate" plus one per version, for the chosen outcome. Bars in peer gray, the selected version's bar in focus blue, a zero line. Above it, `fair_sentence` for raw vs. the selected version. Below it, three stat tiles: counts of HBCUs labeled clearly above / about as expected / clearly below in the selected version.
- [ ] **Step 4:** Run `pytest -v`, then `streamlit run app.py` and look at both tabs. Expected: tests PASS; charts render with Howard highlighted.
- [ ] **Step 5:** Commit: `feat: app shell, beating-the-odds and fair-comparison tabs`.

---

### Task 7: Tab 3 "Scorecard" and tab 4 "Data & methods"

**Files:**
- Modify: `app.py`, `app_helpers.py`
- Test: `tests/test_app_helpers.py`, `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: Task 6's helpers and loaded frames
- Produces: `app_helpers.similar_expected(preds: DataFrame, inst: DataFrame, unitid: int, version: str, band: float = 5.0) -> DataFrame`, which returns non-HBCU rows in the same version/outcome `overall` whose `expected` is within ±`band` points of the school's

- [ ] **Step 1: Write failing tests:**

```python
def test_similar_expected_excludes_hbcus_and_self(preds_small, inst_small):
    out = similar_expected(preds_small, inst_small, unitid=HBCU_A, version="students")
    assert HBCU_A not in set(out.unitid) and not out.merge(inst_small).hbcu.any()
    assert (out.expected.sub(EXPECTED_A).abs() <= 5).all()
```

Extend the smoke test: for an HBCU with `pell_rate` NaN, the Scorecard tab renders "—" for Pell. For an HBCU in `students` but not in `resources`, selecting "Students + resources" shows an info note instead of meters.

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
  - **Scorecard:** a headline line with the school name, city and state. Two meters (overall, Pell), each showing actual vs. expected, the gap via `fmt_gap`, and the label as the note. A "Who it enrolls" table: each predictor's value and percentile in the universe (`percentile`), with an "(estimated)" marker on SAT when `sat_imputed`. A "After college" block: earnings, debt and repayment, each with the HBCU median and the median of `similar_expected` schools. An expander, "See the numbers", holding a table of every value. If the school has no prediction in the selected version, show `st.info` with `excluded_reason` (or "missing data for this model version") and still show the raw rates and the "After college" block.
  - **Data & methods:** sources with file names, years and Scorecard file from `meta.json`; universe rules; one paragraph per version (including that White share is the baseline in `race`, and that no version uses an HBCU indicator); a coefficient table from `model_summary.csv` filtered to the selected version and outcome; fit stats from `fit_stats.csv`; the SAT imputation and the imputed shares; how labels are set (2 SE and 3 points); the unweighted fair-gap figures from `fair_gap.csv` (`weighting=="schools"`); the list of excluded HBCUs with reasons; the non-causal caveat; why 2-year HBCUs and for-profits are out; and that the residential predictor named in the spec was omitted because neither source carries a share-living-on-campus measure for most schools.
- [ ] **Step 4:** Run `pytest -v` and `streamlit run app.py`. Check Howard, an excluded HBCU and a school missing finance data. Expected: PASS; all three render.
- [ ] **Step 5:** Commit: `feat: scorecard and methods tabs`.

---

### Task 8: Notebook, README and deployment

**Files:**
- Create: `notebooks/value_added_analysis.ipynb`, `requirements-notebook.txt` (R1's file plus `statsmodels>=0.14`), `README.md`

**Interfaces:**
- Consumes: `pipeline.data`, `pipeline.model` (imported, not copied)

- [ ] **Step 1:** Write the notebook in the spec's order: load and clean; the universe filter with the count each rule removes; the College Navigator check from Task 5; fits and diagnostics for each version (residual vs. fitted plot, residual vs. log cohort size); the fair-comparison result both weighted and unweighted; and a closing `scorecard(name)` function that prints one school's expected, actual, gap and label for every version.
- [ ] **Step 2:** Run `jupyter nbconvert --to notebook --execute --inplace notebooks/value_added_analysis.ipynb`. Expected: completes without error, with outputs saved.
- [ ] **Step 3:** Write the README in the R1 README's shape: the question, the four tabs, the notebook, running locally, deploying, refreshing the data (`download.py` then `build_data.py`), method notes (including the validation result and the repayment column used), design notes, and "Built by Alton J. Henley".
- [ ] **Step 4:** Run `pytest -v` one final time. Expected: all PASS.
- [ ] **Step 5:** Commit: `docs: analysis notebook and README`. Creating the GitHub repo `ajhenley/hbcu-value-added`, pushing, and deploying on Streamlit Community Cloud happen **only after Alton confirms**.
