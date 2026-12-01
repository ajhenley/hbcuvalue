"""Scorecard feature engineering and the model universe filter."""
import re

import numpy as np
import pandas as pd

from pipeline.io import num

MIN_COHORT = 30

# Verified against the GR2023 and GR2023_PELL_SSL data dictionaries.
# GRTYPE 8 = bachelor's subcohort adjusted cohort; GRTYPE 12 = bachelor's completers within
# 150% of normal time (13 is "in 4 years or less" and would understate 6-year rates).
GR_CODES = {
    "gr_type_col": "GRTYPE", "gr_count_col": "GRTOTLT", "gr_cohort": 8, "gr_done": 12,
    "pell_type_col": "PSGRTYPE", "pell_bach": 2,
    "pell_cohort_col": "PGADJCT", "pell_done_col": "PGCMBAC",
}
RACE_COLS = ["race_black", "race_hisp", "race_asian", "race_aian", "race_nhpi",
             "race_2mor", "race_nra", "race_unkn", "race_white"]
STUDENT_COLS = ["pell_share", "parttime_share", "age25_share", "sat", "sat_imputed",
                "adm_rate", "log_ugds", "private"]
RESOURCE_COLS = ["instr_per_fte", "endow_per_fte"]

# Borrower status two years into repayment, Scorecard BBRR{n}_FED_UG_<CODE>[_SUPP] columns (share of
# the cohort's undergraduate federal borrowers in each status). The Scorecard data dictionary is
# not in data/raw/, so the meanings are inferred from the column codes; the Nov 2026 release
# carries all eight. Order is the display order.
REPAY_STATUSES = {
    "makeprog": "Making progress",
    "paidinfull": "Paid in full",
    "noprog": "Not making progress",
    "dfr": "Deferment",
    "fbr": "Forbearance",
    "dlnq": "Delinquent",
    "dflt": "Default",
    "discharge": "Discharged",
}

CONTROL = {1: "Public", 2: "Private nonprofit", 3: "Private for-profit"}
_RACE_SRC = ["UGDS_BLACK", "UGDS_HISP", "UGDS_ASIAN", "UGDS_AIAN", "UGDS_NHPI",
             "UGDS_2MOR", "UGDS_NRA", "UGDS_UNKN", "UGDS_WHITE"]
_HELPERS = ["iclevel", "preddeg", "curroper"]


def _col(sc: pd.DataFrame, name: str) -> pd.Series:
    """Numeric column; 'PrivacySuppressed' / 'NULL' become NaN. Missing column -> all NaN."""
    if name not in sc.columns:
        return pd.Series(np.nan, index=sc.index)
    return pd.to_numeric(sc[name], errors="coerce")


def scorecard_features(sc: pd.DataFrame, repayment_col: str | None = None) -> pd.DataFrame:
    """Feature columns from a raw Scorecard frame. `repayment_col` (chosen at build time) is a
    0-1 share in the source and is stored in points as `repayment_rate`; None gives NaN."""
    sc = sc.reset_index(drop=True)
    code = _col(sc, "CONTROL")
    ugds, grads = _col(sc, "UGDS"), _col(sc, "GRADS").fillna(0)
    fte = ugds + grads
    adm = _col(sc, "ADM_RATE")
    adm = adm.where(~((_col(sc, "OPENADMP") == 1) & adm.isna()), 1.0)

    out = pd.DataFrame({
        "unitid": _col(sc, "UNITID").astype(int),
        "name": sc["INSTNM"],
        "city": sc["CITY"],
        "state": sc["STABBR"],
        "hbcu": _col(sc, "HBCU") == 1,
        "control": code.map(CONTROL).fillna("Other"),
        "private": (code == 2).astype(int),
        "pell_share": _col(sc, "PCTPELL"),
        "parttime_share": _col(sc, "PPTUG_EF"),
        "age25_share": _col(sc, "UG25ABV"),
        "sat": _col(sc, "SAT_AVG"),
        "adm_rate": adm,
        "ugds": ugds,
        "log_ugds": np.log(ugds.where(ugds > 0)),
        "instr_per_fte": _col(sc, "INEXPFTE"),
        "endow_per_fte": (_col(sc, "ENDOWBEGIN") / fte.where(fte > 0)),
    })
    for dst, src in zip(RACE_COLS, _RACE_SRC):
        out[dst] = _col(sc, src)
    out["earnings_10yr"] = _col(sc, "MD_EARN_WNE_P10")
    out["median_debt"] = _col(sc, "GRAD_DEBT_MDN")
    out["repayment_rate"] = (_col(sc, repayment_col) * 100 if repayment_col
                             else pd.Series(np.nan, index=sc.index))
    out["iclevel"] = _col(sc, "ICLEVEL")
    out["preddeg"] = _col(sc, "PREDDEG")
    out["curroper"] = _col(sc, "CURROPER")
    return out


def repayment_status_columns(columns, repayment_col: str | None) -> dict[str, str]:
    """{status: source column} for the borrower-status breakdown of the same cohort as
    `repayment_col` (a BBRR*_FED_UG_MAKEPROG[_SUPP] column). The _SUPP suffix must match: the _SUPP
    and unsuppressed columns cover different repayment cohorts, so they are never mixed. Statuses
    the release doesn't carry are left out; any other `repayment_col` gives {}."""
    m = re.fullmatch(r"(BBRR\d+_FED_UG)_MAKEPROG(_SUPP)?", repayment_col or "")
    if not m:
        return {}
    prefix, supp = m.group(1), m.group(2) or ""
    cols = set(columns)
    found = {s: f"{prefix}_{s.upper()}{supp}" for s in REPAY_STATUSES}
    return {s: c for s, c in found.items() if c in cols}


def repayment_breakdown(sc: pd.DataFrame, status_cols: dict[str, str]) -> pd.DataFrame:
    """unitid plus `repay_<status>` for every status in REPAY_STATUSES, in points (0-100; the
    source is a 0-1 share). Statuses absent from `status_cols` are NaN."""
    sc = sc.reset_index(drop=True)
    out = pd.DataFrame({"unitid": _col(sc, "UNITID").astype(int)})
    for s in REPAY_STATUSES:
        out[f"repay_{s}"] = _col(sc, status_cols[s]) * 100 if s in status_cols else np.nan
    return out


def apply_universe(df: pd.DataFrame) -> pd.DataFrame:
    """Add in_universe / excluded_reason; keep rows in the universe or HBCUs."""
    df = df.copy()
    rules = [
        ("for-profit", ~df["control"].isin(["Public", "Private nonprofit"])),
        ("not a 4-year bachelor's institution", df["iclevel"] != 1),
        ("mainly awards graduate degrees (IPEDS)", df["preddeg"] == 4),
        ("mainly awards certificates (IPEDS)", df["preddeg"] == 1),
        ("mainly awards associate's degrees (IPEDS)", df["preddeg"] == 2),
        ("not mainly a bachelor's-granting institution (IPEDS)", df["preddeg"] != 3),  # 0 / missing
        ("not currently operating", df["curroper"] != 1),
        ("no graduation-rate data", df["grad_n"].isna()),
        (f"6-year cohort under {MIN_COHORT}", df["grad_n"] < MIN_COHORT),
    ]
    reason = pd.Series("", index=df.index)
    for text, failed in rules:
        reason = reason.where(reason != "", pd.Series(np.where(failed, text, ""), index=df.index))
    df["excluded_reason"] = reason
    df["in_universe"] = reason == ""
    keep = df["in_universe"] | df["hbcu"]
    return df.loc[keep].drop(columns=_HELPERS).reset_index(drop=True)


def _year_counts(df: pd.DataFrame, type_col: str, cohort_type: int, done_type, n_col: str,
                 done_col: str) -> pd.DataFrame:
    """One year's (unitid, n, done). Only schools with a cohort row appear; a missing completer
    row or value counts as 0 completers."""
    t = num(df[type_col])
    coh = pd.DataFrame({"unitid": num(df.loc[t == cohort_type, "UNITID"]),
                        "n": num(df.loc[t == cohort_type, n_col])}).dropna(subset=["unitid", "n"])
    if done_type is None:  # completers sit in the same row as the cohort (Pell file)
        coh["done"] = num(df.loc[coh.index, done_col]).fillna(0)
        return coh
    dn = pd.DataFrame({"unitid": num(df.loc[t == done_type, "UNITID"]),
                       "done": num(df.loc[t == done_type, done_col])}).dropna(subset=["unitid"])
    dn = dn.groupby("unitid", as_index=False)["done"].sum()
    coh = coh.groupby("unitid", as_index=False)["n"].sum().merge(dn, on="unitid", how="left")
    coh["done"] = coh["done"].fillna(0)
    return coh


def _pool(frames: dict[int, pd.DataFrame], years: list[int], **kw) -> pd.DataFrame:
    parts = [_year_counts(frames[y], **kw) for y in years if y in frames]
    if not parts:
        return pd.DataFrame(columns=["unitid", "n", "done"])
    out = pd.concat(parts).groupby("unitid", as_index=False)[["n", "done"]].sum()
    out["unitid"] = out["unitid"].astype(int)
    return out


def pool_grad(gr: dict[int, pd.DataFrame], gr_pell: dict[int, pd.DataFrame],
              years: int = 3) -> tuple[pd.DataFrame, str]:
    """Pool 6-year bachelor's outcomes over the most recent `years` GR years (rates 0-100).

    Pooled rate = sum(completers) / sum(cohort) * 100. A school is pooled only over the years in
    which it has a cohort row; a missing completer row in such a year counts as 0 completers.
    Pell uses the same years as the GR selection; a year absent from `gr_pell` contributes nothing.
    pell_rate is NaN where pell_n < MIN_COHORT (or the school has no Pell row).
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    if not gr:
        raise ValueError("gr is empty: no graduation-rate years to pool")
    c = GR_CODES
    use = sorted(gr)[-years:]
    label = f"{use[0]}\u2013{use[-1]}"
    g = _pool(gr, use, type_col=c["gr_type_col"], cohort_type=c["gr_cohort"], done_type=c["gr_done"],
              n_col=c["gr_count_col"], done_col=c["gr_count_col"])
    out = g.rename(columns={"n": "grad_n", "done": "grad_done"})
    out["grad_rate"] = out["grad_done"] / out["grad_n"].where(out["grad_n"] > 0) * 100

    p = _pool(gr_pell, use, type_col=c["pell_type_col"], cohort_type=c["pell_bach"], done_type=None,
              n_col=c["pell_cohort_col"], done_col=c["pell_done_col"])
    p = p.rename(columns={"n": "pell_n", "done": "pell_done"})
    out = out.merge(p, on="unitid", how="left")
    rate = out["pell_done"] / out["pell_n"].where(out["pell_n"] > 0) * 100
    out["pell_rate"] = rate.where(out["pell_n"] >= MIN_COHORT)
    return out[["unitid", "grad_n", "grad_rate", "pell_n", "pell_rate"]], label
