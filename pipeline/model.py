"""Model specifications, SAT imputation and modeling frames."""
import numpy as np
import pandas as pd

from pipeline.data import RACE_COLS, RESOURCE_COLS, STUDENT_COLS

VERSIONS = {
    "students": list(STUDENT_COLS),
    "resources": STUDENT_COLS + RESOURCE_COLS,
    "race": STUDENT_COLS + RACE_COLS[:-1],  # White omitted as the baseline
}
VERSION_LABELS = {"students": "Students", "resources": "Students + resources",
                  "race": "Students + race"}
OUTCOMES = {"overall": ("grad_rate", "grad_n"), "pell": ("pell_rate", "pell_n")}

_SAT_INPUTS = ["pell_share", "parttime_share", "age25_share", "adm_rate", "log_ugds", "private"]


def impute_sat(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing SAT from an OLS on student-mix inputs; flag filled rows in `sat_imputed`."""
    out = df.copy()
    missing = out["sat"].isna()
    out["sat_imputed"] = missing
    x = out[_SAT_INPUTS].astype(float)
    fit = out["in_universe"].astype(bool) & ~missing & x.notna().all(axis=1)
    if fit.sum() <= len(_SAT_INPUTS) + 1:
        raise ValueError(f"Too few rows to fit the SAT imputation: {int(fit.sum())}")
    A = np.column_stack([np.ones(fit.sum()), x[fit].to_numpy()])
    beta, *_ = np.linalg.lstsq(A, out.loc[fit, "sat"].astype(float).to_numpy(), rcond=None)
    target = missing & x.notna().all(axis=1)
    pred = np.column_stack([np.ones(target.sum()), x[target].to_numpy()]) @ beta
    out.loc[target, "sat"] = np.clip(pred, 400, 1600)
    return out


def model_frame(df: pd.DataFrame, version: str, outcome: str) -> pd.DataFrame:
    """In-universe rows with outcome, weight and all version predictors; bools cast to float."""
    y_col, w_col = OUTCOMES[outcome]
    preds = VERSIONS[version]
    sub = df.loc[df["in_universe"].astype(bool), ["unitid", y_col, w_col] + preds]
    sub = sub.rename(columns={y_col: "y", w_col: "w"}).dropna()
    sub = sub.astype({c: float for c in sub.columns if c != "unitid"})
    return sub.reset_index(drop=True)
