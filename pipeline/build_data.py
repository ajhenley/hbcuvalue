"""Build the processed CSVs from the raw Scorecard and IPEDS GR files.

Usage: python pipeline/build_data.py   (reads data/raw/, writes data/processed/)
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data import (REPAY_STATUSES, apply_universe, pool_grad,  # noqa: E402
                           repayment_breakdown, repayment_status_columns, scorecard_features)
from pipeline.io import files, num, read_csv  # noqa: E402
from pipeline.model import (LABELS, _SAT_INPUTS, contributions_all, fair_gap,  # noqa: E402
                            impute_sat, predict_all, robust_labels)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Ordered: the first column present with >= MIN_REPAYMENT_COVERAGE non-missing among universe
# schools becomes `repayment_rate`. Coverage is preferred: the _SUPP variant (suppressed only for
# n < 30) is the one shown on the Scorecard site and covers far more schools than the newer
# unsuppressed cohort. RPY_3YR_RT_SUPP is the discontinued cohort-based rate, a last resort.
# Cohorts are from the Scorecard data dictionary's Most_Recent_Inst_Cohort_Map (Nov 2026 release).
REPAYMENT_CANDIDATES = ["BBRR2_FED_UG_MAKEPROG_SUPP", "BBRR2_FED_UG_MAKEPROG", "RPY_3YR_RT_SUPP"]
REPAYMENT_NOTES = {
    "BBRR2_FED_UG_MAKEPROG_SUPP": (
        "Share of undergraduate federal student loan borrowers making progress (outstanding "
        "balance below the original amount) two years after entering repayment; borrowers who "
        "entered repayment in AY2015-16 and AY2016-17, pooled, measured in 2017-18 and 2018-19. "
        "Suppressed for fewer than 30 borrowers."),
    "BBRR2_FED_UG_MAKEPROG": (
        "Share of undergraduate federal student loan borrowers making progress (outstanding "
        "balance below the original amount) two years after entering repayment; borrowers who "
        "entered repayment in AY2016-17 and AY2017-18, pooled, measured in 2018-19 and 2019-20."),
    "RPY_3YR_RT_SUPP": (
        "Discontinued cohort-based 3-year repayment rate (share not in default and with a "
        "declining balance), suppressed for n < 30."),
}
MIN_REPAYMENT_COVERAGE = 0.5
GR_YEARS = 3

SCORECARD_GLOB = "Most-Recent-Cohorts-Institution*.csv"
GR_PATTERN = r"GR(\d{4})(_RV)?\.csv"
GR_PELL_PATTERN = r"GR(\d{4})_PELL_SSL(_RV)?\.csv"
DRVGR_PATTERN = r"DRVGR(\d{4})(_RV)?\.csv"
VALIDATION_IDS = {131520: "Howard", 140553: "Morehouse", 199102: "NC A&T"}

INSTITUTION_COLS = [
    "unitid", "name", "city", "state", "hbcu", "control", "in_universe", "excluded_reason",
    "pell_share", "parttime_share", "age25_share", "sat", "sat_imputed", "adm_rate", "ugds",
    "log_ugds", "instr_per_fte", "endow_per_fte", "race_black", "race_hisp", "race_asian",
    "race_aian", "race_nhpi", "race_2mor", "race_nra", "race_unkn", "race_white", "earnings_10yr",
    "median_debt", "repayment_rate", *[f"repay_{s}" for s in REPAY_STATUSES], "grad_n", "grad_rate", "pell_n", "pell_rate", "grad_years",
]
OUTPUTS = ["institutions", "predictions", "model_summary", "fit_stats", "fair_gap", "contributions"]


def scorecard_path(raw: Path) -> Path:
    found = sorted(Path(raw).glob(SCORECARD_GLOB))
    if not found:
        raise FileNotFoundError(f"No {SCORECARD_GLOB} in {raw}; see pipeline/download.py")
    if len(found) > 1:
        raise ValueError(f"{len(found)} Scorecard files match {SCORECARD_GLOB} in {raw}: "
                         f"{', '.join(p.name for p in found)}. Release suffixes don't sort by "
                         "date, so keep only one (the newest) and remove the others.")
    return found[0]


def choose_repayment(sc: pd.DataFrame, universe_ids) -> tuple[str | None, float]:
    """(column, coverage) for the first candidate with enough coverage among `universe_ids`."""
    rows = sc[sc["UNITID"].isin(list(universe_ids))]
    for col in REPAYMENT_CANDIDATES:
        if col not in sc.columns or rows.empty:
            continue
        coverage = float(pd.to_numeric(rows[col], errors="coerce").notna().mean())
        if coverage >= MIN_REPAYMENT_COVERAGE:
            return col, coverage
    return None, 0.0


def alt_sat_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frame, predictions) with SAT imputed without the HBCU input (the pre-ruling-K imputation).
    The predictions carry each school's `sat_imputed` flag, as `robust_labels` expects."""
    alt = impute_sat(df, use_hbcu=False)
    preds = predict_all(alt)[0]
    return alt, preds.merge(alt[["unitid", "sat_imputed"]], on="unitid", how="left")


def sat_sensitivity(alt: pd.DataFrame, alt_preds: pd.DataFrame) -> list[dict]:
    """Students-version fair gaps under the alternative SAT imputation, kept so the methods tab can
    show how much that choice matters (point estimates only)."""
    fg = fair_gap(alt, alt_preds, n_boot=0).drop(columns=["ci_low", "ci_high"])
    rows = fg[fg["basis"] == "students"]
    return [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
            for r in rows.to_dict("records")]


def sat_hbcu_residual(df: pd.DataFrame) -> float | None:
    """Mean SAT shortfall (points, negative = below) of HBCUs that report SAT, relative to what the
    other student-mix inputs predict for them (OLS fit on all reporting universe schools, no HBCU input)."""
    inputs = _SAT_INPUTS
    x = df[inputs].astype(float)
    ok = df["in_universe"].astype(bool) & df["sat"].notna() & x.notna().all(axis=1)
    A = np.column_stack([np.ones(ok.sum()), x[ok].to_numpy()])
    beta, *_ = np.linalg.lstsq(A, df.loc[ok, "sat"].astype(float).to_numpy(), rcond=None)
    resid = df.loc[ok, "sat"].astype(float).to_numpy() - A @ beta
    h = df.loc[ok, "hbcu"].astype(bool).to_numpy()
    return round(float(resid[h].mean()), 1) if h.any() else None


def _build(raw: Path) -> tuple[dict[str, pd.DataFrame], dict]:
    raw = Path(raw)
    sc_file = scorecard_path(raw)
    sc = read_csv(sc_file)
    sc["UNITID"] = pd.to_numeric(sc["UNITID"], errors="coerce")
    sc = sc.dropna(subset=["UNITID"]).astype({"UNITID": int})
    if sc["UNITID"].duplicated().any():
        raise ValueError(f"Duplicate UNITIDs in {sc_file.name}")

    gr_paths, pell_paths = files(GR_PATTERN, raw), files(GR_PELL_PATTERN, raw)
    use = sorted(gr_paths)[-GR_YEARS:]
    gr = {y: read_csv(gr_paths[y]) for y in use}
    gr_pell = {y: read_csv(pell_paths[y]) for y in use if y in pell_paths}
    pooled, grad_years = pool_grad(gr, gr_pell, years=GR_YEARS)

    df = scorecard_features(sc).drop(columns="repayment_rate")
    df = apply_universe(df.merge(pooled, on="unitid", how="left"))

    repay_col, coverage = choose_repayment(sc, df.loc[df["in_universe"], "unitid"])
    repay = scorecard_features(sc, repayment_col=repay_col)[["unitid", "repayment_rate"]]
    df = df.merge(repay, on="unitid", how="left")
    status_cols = repayment_status_columns(sc.columns, repay_col)
    df = df.merge(repayment_breakdown(sc, status_cols), on="unitid", how="left")
    df["grad_years"] = grad_years

    alt, alt_preds = alt_sat_predictions(df)
    sensitivity = sat_sensitivity(alt, alt_preds)
    sat_resid = sat_hbcu_residual(df)
    df = impute_sat(df)
    predictions, model_summary, fit_stats = predict_all(df)
    predictions.insert(predictions.columns.get_loc("label_version") + 1, "label",
                       robust_labels(predictions, alt_preds))
    contributions, contribution_base = contributions_all(df)
    frames = {
        "institutions": df[INSTITUTION_COLS],
        "predictions": predictions,
        "model_summary": model_summary,
        "fit_stats": fit_stats,
        "fair_gap": fair_gap(df, predictions),
        "contributions": contributions,
    }
    meta = {
        "grad_years": grad_years,
        "scorecard_file": sc_file.name,
        "repayment_column": repay_col,
        "repayment_coverage": round(coverage, 3),
        "repayment_note": REPAYMENT_NOTES.get(repay_col) if repay_col else None,
        "repayment_statuses": [{"key": f"repay_{s}", "status": s, "column": status_cols[s],
                                "label": label} for s, label in REPAY_STATUSES.items()
                               if s in status_cols],
        "gr_files": [gr_paths[y].name for y in use] + [pell_paths[y].name for y in use
                                                        if y in pell_paths],
        "built_at": dt.date.today().isoformat(),
        "sat_hbcu_residual": sat_resid,
        "sensitivity": {"sat_impute_without_hbcu": sensitivity},
        "contribution_version": "students",
        "contribution_base": {k: round(v, 6) for k, v in contribution_base.items()},
    }
    return frames, meta


def validation_table(raw: Path, institutions: pd.DataFrame, grad_years: str) -> pd.DataFrame | None:
    """Single-year grad_rate for the latest GR year vs IPEDS's own derived rate (DRVGR GBA6RTT),
    for every universe school. None when that year's DRVGR file is absent."""
    raw = Path(raw)
    year = int(grad_years[-4:])
    drv_path = files(DRVGR_PATTERN, raw).get(year)
    if drv_path is None:
        return None
    gr = {year: read_csv(files(GR_PATTERN, raw)[year])}
    pell = files(GR_PELL_PATTERN, raw)
    one, _ = pool_grad(gr, {year: read_csv(pell[year])} if year in pell else {}, years=1)
    drv = read_csv(drv_path)
    drv = pd.DataFrame({"unitid": num(drv["UNITID"]), "ipeds_gba6rtt": num(drv["GBA6RTT"])})
    uni = institutions.loc[institutions["in_universe"], ["unitid", "name"]]
    v = (uni.merge(one[["unitid", "grad_rate"]].rename(columns={"grad_rate": "our_rate"}),
                   on="unitid", how="left")
            .merge(drv.dropna(subset=["unitid"]).astype({"unitid": int}), on="unitid", how="left"))
    v["diff"] = v["our_rate"] - v["ipeds_gba6rtt"]
    return v[["unitid", "name", "our_rate", "ipeds_gba6rtt", "diff"]]


def validation_summary(v: pd.DataFrame, year: str) -> str:
    both = v.dropna(subset=["diff"])
    lines = [f"Validation vs IPEDS DRVGR{year} GBA6RTT (single year {year}): "
             f"{len(both)} of {len(v)} universe schools compared; "
             f"max |diff| {both['diff'].abs().max():.2f}; "
             f"within 1 pt {(both['diff'].abs() <= 1).mean():.1%}"]
    sel = v[v["unitid"].isin(list(VALIDATION_IDS))]
    if not sel.empty:
        lines.append(sel.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return "\n".join(lines)


def build(raw: Path) -> dict[str, pd.DataFrame]:
    return _build(raw)[0]


def summary(frames: dict[str, pd.DataFrame], meta: dict) -> str:
    inst, pred, stats = frames["institutions"], frames["predictions"], frames["fit_stats"]
    uni = inst[inst["in_universe"]]
    hb = inst[inst["hbcu"]]
    lines = [
        f"Graduation years: {meta['grad_years']}   Scorecard: {meta['scorecard_file']}",
        f"Universe: {len(uni)} schools; HBCUs in universe: {int(uni['hbcu'].sum())} "
        f"of {len(hb)} HBCUs in the Scorecard file",
    ]
    if meta["repayment_column"]:
        lines.append(f"Repayment column: {meta['repayment_column']} "
                     f"(coverage {meta['repayment_coverage']:.0%} of universe)")
    else:
        lines.append("!!! WARNING: no repayment column met the coverage threshold; "
                     "repayment_rate is empty !!!")
    out = hb[~hb["in_universe"]].sort_values("name")
    lines.append(f"Excluded HBCUs ({len(out)}):")
    lines += [f"  {r.unitid}  {r['name']} ({r.state}): {r.excluded_reason}" for _, r in out.iterrows()]
    base = pred[(pred["version"] == "students") & (pred["outcome"] == "overall")]
    no_pred = hb[hb["in_universe"] & ~hb["unitid"].isin(base["unitid"])]
    lines.append(f"In-universe HBCUs with no students/overall prediction (missing predictor): "
                 f"{len(no_pred)}")
    lines += [f"  {r.unitid}  {r['name']}" for _, r in no_pred.iterrows()]
    lines.append(f"SAT imputed: HBCUs {uni.loc[uni['hbcu'], 'sat_imputed'].mean():.0%}, "
                 f"all universe schools {uni['sat_imputed'].mean():.0%}")
    failed = uni[uni["sat"].isna()]
    lines.append(f"SAT imputation failed (no SAT and a missing imputation input): {len(failed)} "
                 f"universe schools ({int(failed['hbcu'].sum())} HBCUs)")
    other_no_pred = uni[~uni["hbcu"] & ~uni["unitid"].isin(base["unitid"])]
    lines.append(f"Non-HBCU universe schools with no students/overall prediction: "
                 f"{len(other_no_pred)}")
    clipped = pred[pred["expected_clipped"]]
    clipped_hb = clipped[clipped["unitid"].isin(hb["unitid"])]
    lines.append(f"Clipped predictions (forced 'about as expected'): {len(clipped)} rows, "
                 f"{clipped['unitid'].nunique()} schools; HBCUs: {clipped_hb['unitid'].nunique()} "
                 f"({', '.join(hb.set_index('unitid').loc[clipped_hb['unitid'].unique(), 'name'])})")
    keys = [r["key"] for r in meta.get("repayment_statuses", [])]
    if keys:
        full = uni[keys].dropna()
        total = full.sum(axis=1)
        lines.append(f"Repayment statuses ({len(keys)}): sum of shares for {len(full)} universe "
                     f"schools with all statuses reported: median {total.median():.1f}, "
                     f"5th-95th pct {total.quantile(.05):.1f}-{total.quantile(.95):.1f}, "
                     f"within 98-102: {total.between(98, 102).mean():.0%}")
    hb_ids = set(hb["unitid"])
    lines.append("HBCU label counts, robust label vs per-version label (label_version):")
    for (version, outcome), g in pred[pred["unitid"].isin(hb_ids)].groupby(["version", "outcome"],
                                                                            sort=False):
        rob = g["label"].value_counts().reindex(LABELS, fill_value=0)
        per = g["label_version"].value_counts().reindex(LABELS, fill_value=0)
        lines.append(f"  {version}/{outcome}: robust " + ", ".join(f"{k} {v}" for k, v in rob.items())
                     + " | per-version " + ", ".join(f"{k} {v}" for k, v in per.items()))
    lines.append("Robust labels: firm only if every version (and, for imputed SAT, the older "
                 "imputation) agrees.")
    lines.append("Fair gap (HBCU minus other schools, common set, 95% bootstrap CI):")
    lines.append(frames["fair_gap"].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    sens = pd.DataFrame(meta["sensitivity"]["sat_impute_without_hbcu"])
    lines.append("Sensitivity, students-version gap with SAT imputed WITHOUT hbcu input:")
    lines.append(sens.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    lines.append("Fit stats:")
    lines.append(stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return "\n".join(lines)


def main(raw: Path = RAW, out: Path = PROCESSED) -> None:
    frames, meta = _build(raw)
    if not meta["repayment_column"]:
        print(f"WARNING: none of {REPAYMENT_CANDIDATES} has >= {MIN_REPAYMENT_COVERAGE:.0%} "
              "coverage among universe schools; repayment_rate will be empty.", file=sys.stderr)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        frames[name].to_csv(out / f"{name}.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(summary(frames, meta))
    year = meta["grad_years"][-4:]
    v = validation_table(raw, frames["institutions"], meta["grad_years"])
    if v is None:
        print(f"Validation skipped: no DRVGR{year}.csv in {raw} (run pipeline/download.py).")
        stale = out / "validation.csv"
        if stale.exists():  # from an earlier build; it would no longer match these rates
            stale.unlink()
            print(f"Removed stale {stale.name}.")
    else:
        v.to_csv(out / "validation.csv", index=False)
        print(validation_summary(v, year))


if __name__ == "__main__":
    main()
