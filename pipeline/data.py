"""Scorecard feature engineering and the model universe filter."""
import numpy as np
import pandas as pd

from pipeline.io import num

MIN_COHORT = 30

# Verified against the GR2023 and GR2023_PELL_SSL data dictionaries (Task 2 report).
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

CONTROL = {1: "Public", 2: "Private nonprofit", 3: "Private for-profit"}
REPAYMENT_COL = "RPY_3YR_RT"  # chosen at build time (Task 5); NaN when the column is absent
_RACE_SRC = ["UGDS_BLACK", "UGDS_HISP", "UGDS_ASIAN", "UGDS_AIAN", "UGDS_NHPI",
             "UGDS_2MOR", "UGDS_NRA", "UGDS_UNKN", "UGDS_WHITE"]
_HELPERS = ["iclevel", "preddeg", "curroper"]


def _col(sc: pd.DataFrame, name: str) -> pd.Series:
    """Numeric column; 'PrivacySuppressed' / 'NULL' become NaN. Missing column -> all NaN."""
    if name not in sc.columns:
        return pd.Series(np.nan, index=sc.index)
    return pd.to_numeric(sc[name], errors="coerce")


def scorecard_features(sc: pd.DataFrame) -> pd.DataFrame:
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
    out["repayment_rate"] = _col(sc, REPAYMENT_COL)
    out["iclevel"] = _col(sc, "ICLEVEL")
    out["preddeg"] = _col(sc, "PREDDEG")
    out["curroper"] = _col(sc, "CURROPER")
    return out


def apply_universe(df: pd.DataFrame) -> pd.DataFrame:
    """Add in_universe / excluded_reason; keep rows in the universe or HBCUs."""
    df = df.copy()
    rules = [
        ("for-profit", ~df["control"].isin(["Public", "Private nonprofit"])),
        ("not a 4-year bachelor's institution", (df["iclevel"] != 1) | (df["preddeg"] != 3)),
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


def _sum_by_unit(frames: dict[int, pd.DataFrame], years: list[int], type_col: str, type_val: int,
                 cols: dict[str, str]) -> pd.DataFrame:
    """Sum the named count columns by unitid over `years`, for rows of one cohort type."""
    parts = []
    for y in years:
        df = frames.get(y)
        if df is None:
            continue
        sub = df[num(df[type_col]) == type_val]
        part = pd.DataFrame({"unitid": num(sub["UNITID"])})
        for dst, src in cols.items():
            part[dst] = num(sub[src])
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["unitid", *cols])
    allp = pd.concat(parts).dropna(subset=["unitid"])
    allp["unitid"] = allp["unitid"].astype(int)
    return allp.groupby("unitid", as_index=False).sum(min_count=1)


def pool_grad(gr: dict[int, pd.DataFrame], gr_pell: dict[int, pd.DataFrame],
              years: int = 3) -> tuple[pd.DataFrame, str]:
    """Pool 6-year bachelor's outcomes over the most recent `years` GR years (rates 0-100).

    Pooled rate = sum(completers) / sum(cohort) * 100. pell_rate is NaN where pell_n < MIN_COHORT.
    """
    c = GR_CODES
    use = sorted(gr)[-years:]
    label = f"{use[0]}\u2013{use[-1]}"
    coh = _sum_by_unit(gr, use, c["gr_type_col"], c["gr_cohort"], {"grad_n": c["gr_count_col"]})
    done = _sum_by_unit(gr, use, c["gr_type_col"], c["gr_done"], {"done": c["gr_count_col"]})
    out = coh.merge(done, on="unitid", how="left")
    out["grad_rate"] = out["done"] / out["grad_n"].where(out["grad_n"] > 0) * 100

    pell = _sum_by_unit(gr_pell, [y for y in use if y in gr_pell], c["pell_type_col"], c["pell_bach"],
                        {"pell_n": c["pell_cohort_col"], "pell_done": c["pell_done_col"]})
    out = out.merge(pell, on="unitid", how="left")
    rate = out["pell_done"] / out["pell_n"].where(out["pell_n"] > 0) * 100
    out["pell_rate"] = rate.where(out["pell_n"] >= MIN_COHORT)
    return out[["unitid", "grad_n", "grad_rate", "pell_n", "pell_rate"]], label
