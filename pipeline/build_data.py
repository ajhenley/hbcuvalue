"""Build the processed CSVs from the raw Scorecard and IPEDS GR files.

Usage: python pipeline/build_data.py   (reads data/raw/, writes data/processed/)
"""
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data import apply_universe, pool_grad, scorecard_features  # noqa: E402
from pipeline.io import files, read_csv  # noqa: E402
from pipeline.model import fair_gap, impute_sat, predict_all  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Ordered: the first column present with >= MIN_REPAYMENT_COVERAGE non-missing among universe
# schools becomes `repayment_rate`. All are "share of undergraduate federal borrowers making
# progress (balance below the original amount) two years into repayment"; the _SUPP variant is the
# one shown on the Scorecard site (one cohort older, suppressed only for n < 30). RPY_3YR_RT_SUPP
# is the discontinued cohort-based rate, kept as a last resort.
REPAYMENT_CANDIDATES = ["BBRR2_FED_UG_MAKEPROG", "BBRR2_FED_UG_MAKEPROG_SUPP", "RPY_3YR_RT_SUPP"]
MIN_REPAYMENT_COVERAGE = 0.5
GR_YEARS = 3

SCORECARD_GLOB = "Most-Recent-Cohorts-Institution*.csv"
GR_PATTERN = r"GR(\d{4})(_RV)?\.csv"
GR_PELL_PATTERN = r"GR(\d{4})_PELL_SSL(_RV)?\.csv"

INSTITUTION_COLS = [
    "unitid", "name", "city", "state", "hbcu", "control", "in_universe", "excluded_reason",
    "pell_share", "parttime_share", "age25_share", "sat", "sat_imputed", "adm_rate", "ugds",
    "log_ugds", "instr_per_fte", "endow_per_fte", "race_black", "race_hisp", "race_asian",
    "race_aian", "race_nhpi", "race_2mor", "race_nra", "race_unkn", "race_white", "earnings_10yr",
    "median_debt", "repayment_rate", "grad_n", "grad_rate", "pell_n", "pell_rate", "grad_years",
]
OUTPUTS = ["institutions", "predictions", "model_summary", "fit_stats", "fair_gap"]


def scorecard_path(raw: Path) -> Path:
    found = sorted(Path(raw).glob(SCORECARD_GLOB))
    if not found:
        raise FileNotFoundError(f"No {SCORECARD_GLOB} in {raw}; see pipeline/download.py")
    return found[-1]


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
    df = impute_sat(df)
    df["grad_years"] = grad_years

    predictions, model_summary, fit_stats = predict_all(df)
    frames = {
        "institutions": df[INSTITUTION_COLS],
        "predictions": predictions,
        "model_summary": model_summary,
        "fit_stats": fit_stats,
        "fair_gap": fair_gap(df, predictions),
    }
    meta = {
        "grad_years": grad_years,
        "scorecard_file": sc_file.name,
        "repayment_column": repay_col,
        "repayment_coverage": round(coverage, 3),
        "gr_files": [gr_paths[y].name for y in use] + [pell_paths[y].name for y in use
                                                        if y in pell_paths],
        "built_at": dt.date.today().isoformat(),
    }
    return frames, meta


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


if __name__ == "__main__":
    main()
