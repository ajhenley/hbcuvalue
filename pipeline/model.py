"""Model specifications, SAT imputation, cross-validated value-added and the fair comparison."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold

from pipeline.data import RACE_COLS, RESOURCE_COLS, STUDENT_COLS

VERSIONS = {
    "students": list(STUDENT_COLS),
    "resources": STUDENT_COLS + RESOURCE_COLS,
    "race": STUDENT_COLS + RACE_COLS[:-1],  # White omitted as the baseline
}
VERSION_LABELS = {"students": "Students", "resources": "Students + resources",
                  "race": "Students + race"}
OUTCOMES = {"overall": ("grad_rate", "grad_n"), "pell": ("pell_rate", "pell_n")}

Z = 2
MIN_GAP_PTS = 3
LABELS = ("clearly above", "about as expected", "clearly below")
N_BOOT = 2000
BOOT_SEED = 42

_SAT_INPUTS = ["pell_share", "parttime_share", "age25_share", "adm_rate", "log_ugds", "private"]


def impute_sat(df: pd.DataFrame, use_hbcu: bool = True) -> pd.DataFrame:
    """Fill missing SAT from an OLS on student-mix inputs; flag filled rows in `sat_imputed`.

    `sat_imputed` is True only where a value was actually filled in; a school missing SAT and an
    imputation input keeps NaN SAT and `sat_imputed = False`.

    When `use_hbcu` and an `hbcu` column is present, HBCU status is an input to this imputation
    only (HBCUs report lower SAT than non-HBCUs with the same student mix; leaving it out would
    overstate their imputed SAT). It is never a predictor in the outcome models.
    """
    out = df.copy()
    missing = out["sat"].isna()
    inputs = _SAT_INPUTS + (["hbcu"] if use_hbcu and "hbcu" in out.columns else [])
    x = out[inputs].astype(float)
    fit = out["in_universe"].astype(bool) & ~missing & x.notna().all(axis=1)
    if fit.sum() <= len(inputs) + 1:
        raise ValueError(f"Too few rows to fit the SAT imputation: {int(fit.sum())}")
    A = np.column_stack([np.ones(fit.sum()), x[fit].to_numpy()])
    beta, *_ = np.linalg.lstsq(A, out.loc[fit, "sat"].astype(float).to_numpy(), rcond=None)
    target = missing & x.notna().all(axis=1)
    pred = np.column_stack([np.ones(target.sum()), x[target].to_numpy()]) @ beta
    out.loc[target, "sat"] = np.clip(pred, 400, 1600)
    out["sat_imputed"] = target
    return out


def model_frame(df: pd.DataFrame, version: str, outcome: str) -> pd.DataFrame:
    """In-universe rows with outcome, weight and all version predictors; bools cast to float."""
    y_col, w_col = OUTCOMES[outcome]
    preds = VERSIONS[version]
    sub = df.loc[df["in_universe"].astype(bool), ["unitid", y_col, w_col] + preds]
    sub = sub.rename(columns={y_col: "y", w_col: "w"}).dropna()
    sub = sub.astype({c: float for c in sub.columns if c != "unitid"})
    return sub.reset_index(drop=True)


def _design(mf: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    return sm.add_constant(mf[predictors], has_constant="add")


def fit(mf: pd.DataFrame, predictors: list[str]):
    """WLS of y on predictors plus a constant, weighted by w, with HC1 robust SEs.

    Raises ValueError if any predictor is constant in `mf` (its coefficient would be meaningless).
    """
    constant = [c for c in predictors if mf[c].nunique(dropna=False) < 2]
    if constant:
        raise ValueError(f"Zero-variance predictor(s) in model frame: {', '.join(constant)}")
    return sm.WLS(mf["y"], _design(mf, predictors), weights=mf["w"]).fit(cov_type="HC1")


def cv_predict(mf: pd.DataFrame, predictors: list[str], k: int = 5, seed: int = 42) -> pd.DataFrame:
    """Out-of-fold predictions: each row is predicted by a model fit without its fold.

    `expected` is clipped to [0, 100]; `expected_clipped` marks rows whose raw prediction fell
    outside that range (an extrapolation, so the gap is not trustworthy).
    """
    raw = np.full(len(mf), np.nan)
    pred_se = np.full(len(mf), np.nan)
    for train, test in KFold(k, shuffle=True, random_state=seed).split(mf):
        res = fit(mf.iloc[train], predictors)
        pr = res.get_prediction(_design(mf.iloc[test], predictors))
        raw[test] = pr.predicted_mean
        pred_se[test] = pr.se_mean
    return pd.DataFrame({"unitid": mf["unitid"].to_numpy(),
                         "expected": np.clip(raw, 0, 100), "pred_se": pred_se,
                         "expected_clipped": (raw < 0) | (raw > 100)})


def gap_se(actual: pd.Series, n: pd.Series, pred_se: pd.Series) -> pd.Series:
    """SE of actual - expected in points: binomial sampling SE and prediction SE in quadrature."""
    p = actual / 100
    sampling = 100 * np.sqrt(p * (1 - p) / n)
    return np.sqrt(sampling ** 2 + pred_se ** 2)


def label(gap: pd.Series, se: pd.Series) -> pd.Series:
    """Firm label only when |gap| >= Z * se and |gap| >= MIN_GAP_PTS."""
    firm = (gap.abs() >= Z * se) & (gap.abs() >= MIN_GAP_PTS)
    out = np.where(firm & (gap > 0), LABELS[0], np.where(firm & (gap < 0), LABELS[2], LABELS[1]))
    return pd.Series(out, index=gap.index)


def _weighted_cv_stats(y, w, expected) -> tuple[float, float]:
    resid = y - expected
    ybar = np.average(y, weights=w)
    cv_r2 = 1 - np.sum(w * resid ** 2) / np.sum(w * (y - ybar) ** 2)
    rbar = np.average(resid, weights=w)
    resid_sd = np.sqrt(np.average((resid - rbar) ** 2, weights=w))
    return float(cv_r2), float(resid_sd)


def _predict_one(df: pd.DataFrame, version: str, outcome: str):
    mf = model_frame(df, version, outcome)
    predictors = VERSIONS[version]
    full = fit(mf, predictors)
    cv = cv_predict(mf, predictors)
    pred = cv.assign(version=version, outcome=outcome, actual=mf["y"].to_numpy())
    pred["gap"] = pred["actual"] - pred["expected"]
    pred["se"] = gap_se(pred["actual"], mf["w"], pred["pred_se"])
    pred["label_version"] = label(pred["gap"], pred["se"]).where(~pred["expected_clipped"], LABELS[1])
    summary = pd.DataFrame({"version": version, "outcome": outcome, "term": full.params.index,
                            "coef": full.params.to_numpy(), "se": full.bse.to_numpy(),
                            "p": full.pvalues.to_numpy()})
    cv_r2, resid_sd = _weighted_cv_stats(mf["y"], mf["w"], cv["expected"])
    stats = dict(version=version, outcome=outcome, n=len(mf), r2=float(full.rsquared),
                 cv_r2=cv_r2, resid_sd=resid_sd)
    return pred, summary, stats


def predict_all(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predictions, coefficient table and fit stats for every version and outcome.

    `df` must already have been through `impute_sat`.
    """
    preds, summaries, stats = [], [], []
    for outcome in OUTCOMES:
        for version in VERSIONS:
            p, s, f = _predict_one(df, version, outcome)
            preds.append(p); summaries.append(s); stats.append(f)
    pred = pd.concat(preds, ignore_index=True)
    counts = pred.groupby(["outcome", "unitid"])["version"].nunique().rename("n_versions")
    pred = pred.join(counts, on=["outcome", "unitid"])
    pred["in_common_set"] = pred.pop("n_versions") == len(VERSIONS)
    cols = ["unitid", "version", "outcome", "expected", "actual", "gap", "se", "label_version",
            "in_common_set", "expected_clipped"]
    return pred[cols], pd.concat(summaries, ignore_index=True), pd.DataFrame(stats)


def robust_labels(preds: pd.DataFrame, preds_alt_sat: pd.DataFrame) -> pd.Series:
    """Robust label per row of `preds`: firm only when `label_version` is the same firm label in every
    version the school has a row for (for that outcome) and, for schools whose SAT was imputed, in
    every version under the alternative imputation too. Otherwise "about as expected".

    `preds_alt_sat` is `predict_all` output on the frame imputed without HBCU status, with a boolean
    `sat_imputed` column; only its rows with `sat_imputed` True are consulted. The result has
    `preds`' index and is constant within (unitid, outcome).
    """
    keys = ["unitid", "outcome"]
    alt = preds_alt_sat.loc[preds_alt_sat["sat_imputed"].astype(bool), keys + ["label_version"]]
    pool = pd.concat([preds[keys + ["label_version"]], alt], ignore_index=True)
    g = pool.groupby(keys)["label_version"].agg(["nunique", "first"])
    g["robust"] = g["first"].where((g["nunique"] == 1) & (g["first"] != LABELS[1]), LABELS[1])
    out = preds[keys].join(g["robust"], on=keys)["robust"]
    return out.rename("label")


def _mean_gap(sub: pd.DataFrame, col: str, weights) -> float:
    def mean(g):
        return np.average(g[col], weights=None if weights is None else g[weights])
    return float(mean(sub[sub["hbcu"]]) - mean(sub[~sub["hbcu"]]))


def _boot_ci(sub: pd.DataFrame, col: str, weights, idx_h, idx_o) -> tuple[float, float]:
    """95% percentile interval of the HBCU-minus-other mean over resampled row positions."""
    def means(g, idx):
        v = g[col].to_numpy(float)[idx]
        w = np.ones_like(v) if weights is None else g[weights].to_numpy(float)[idx]
        return (v * w).sum(axis=1) / w.sum(axis=1)
    h, o = sub[sub["hbcu"]], sub[~sub["hbcu"]]
    lo, hi = np.percentile(means(h, idx_h) - means(o, idx_o), [2.5, 97.5])
    return float(lo), float(hi)


def fair_gap(df: pd.DataFrame, predictions: pd.DataFrame, n_boot: int = N_BOOT,
             seed: int = BOOT_SEED) -> pd.DataFrame:
    """HBCU minus non-HBCU mean on the common set: raw actual rates and each version's gap.

    `ci_low` / `ci_high`: 95% percentile bootstrap over schools (`n_boot` resamples, HBCUs and other
    schools resampled separately within the outcome's common set, the same draws for every basis
    and weighting), holding the cross-validated predictions fixed. `n_boot=0` leaves them NaN.
    """
    rows = []
    first = next(iter(VERSIONS))
    rng = np.random.default_rng(seed)
    for outcome, (_, n_col) in OUTCOMES.items():
        common = predictions[(predictions["outcome"] == outcome) & predictions["in_common_set"]]
        common = common.merge(df[["unitid", "hbcu", n_col]], on="unitid", how="left")
        common["hbcu"] = common["hbcu"].astype(bool)
        subs = {v: common[common["version"] == v].sort_values("unitid").reset_index(drop=True)
                for v in VERSIONS}
        ref = subs[first]
        for v, sub in subs.items():
            if not sub["unitid"].equals(ref["unitid"]):
                raise ValueError(f"Common set differs between {first} and {v} for {outcome}")
        n_h, n_o = int(ref["hbcu"].sum()), int((~ref["hbcu"]).sum())
        boot = n_boot > 0 and n_h > 0 and n_o > 0
        if boot:
            idx_h = rng.integers(0, n_h, (n_boot, n_h))
            idx_o = rng.integers(0, n_o, (n_boot, n_o))
        bases = [("raw", first, "actual")] + [(v, v, "gap") for v in VERSIONS]
        for basis, version, col in bases:
            sub = subs[version]
            n_hbcu, n_other = int(sub["hbcu"].sum()), int((~sub["hbcu"]).sum())
            for weighting, w in (("students", n_col), ("schools", None)):
                lo, hi = _boot_ci(sub, col, w, idx_h, idx_o) if boot else (np.nan, np.nan)
                rows.append(dict(basis=basis, outcome=outcome, weighting=weighting,
                                 gap=_mean_gap(sub, col, w), n_hbcu=n_hbcu, n_other=n_other,
                                 ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def contributions(mf: pd.DataFrame, params: pd.Series) -> pd.DataFrame:
    """Long table (unitid, term, contribution): coef x (x_school - weighted mean of x over `mf`,
    weights `w`), one row per school and non-constant term. A school's contributions plus the
    weighted mean fitted value equal its fitted value."""
    terms = [t for t in params.index if t != "const"]
    x = mf[terms].to_numpy(float)
    xbar = np.average(x, weights=mf["w"].to_numpy(float), axis=0)
    c = (x - xbar) * params[terms].to_numpy(float)
    wide = pd.DataFrame(c, columns=terms).assign(unitid=mf["unitid"].to_numpy())
    long = wide.melt(id_vars="unitid", var_name="term", value_name="contribution")
    return long[["unitid", "term", "contribution"]]


def contributions_all(df: pd.DataFrame, version: str = "students") -> tuple[pd.DataFrame, dict]:
    """Contributions from the full-sample fit of `version` for every outcome, plus each outcome's
    weighted mean fitted value (the base the contributions are measured from)."""
    parts, base = [], {}
    for outcome in OUTCOMES:
        mf = model_frame(df, version, outcome)
        res = fit(mf, VERSIONS[version])
        parts.append(contributions(mf, res.params).assign(outcome=outcome))
        base[outcome] = float(np.average(res.fittedvalues, weights=mf["w"]))
    out = pd.concat(parts, ignore_index=True)
    return out[["unitid", "outcome", "term", "contribution"]], base
