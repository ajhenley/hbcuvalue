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
    pred["label"] = label(pred["gap"], pred["se"]).where(~pred["expected_clipped"], LABELS[1])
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
    cols = ["unitid", "version", "outcome", "expected", "actual", "gap", "se", "label",
            "in_common_set", "expected_clipped"]
    return pred[cols], pd.concat(summaries, ignore_index=True), pd.DataFrame(stats)


def _mean_gap(sub: pd.DataFrame, col: str, weights) -> float:
    def mean(g):
        return np.average(g[col], weights=None if weights is None else g[weights])
    return float(mean(sub[sub["hbcu"]]) - mean(sub[~sub["hbcu"]]))


def fair_gap(df: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """HBCU minus non-HBCU mean on the common set: raw actual rates and each version's gap."""
    rows = []
    first = next(iter(VERSIONS))
    for outcome, (_, n_col) in OUTCOMES.items():
        common = predictions[(predictions["outcome"] == outcome) & predictions["in_common_set"]]
        common = common.merge(df[["unitid", "hbcu", n_col]], on="unitid", how="left")
        common["hbcu"] = common["hbcu"].astype(bool)
        bases = [("raw", first, "actual")] + [(v, v, "gap") for v in VERSIONS]
        for basis, version, col in bases:
            sub = common[common["version"] == version]
            n_hbcu, n_other = int(sub["hbcu"].sum()), int((~sub["hbcu"]).sum())
            for weighting, w in (("students", n_col), ("schools", None)):
                rows.append(dict(basis=basis, outcome=outcome, weighting=weighting,
                                 gap=_mean_gap(sub, col, w), n_hbcu=n_hbcu, n_other=n_other))
    return pd.DataFrame(rows)
