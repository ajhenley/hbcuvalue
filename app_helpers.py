"""Pure helpers for app.py. No streamlit, no statsmodels."""
import math

import pandas as pd

# Literal copy of pipeline.model.VERSION_LABELS; the app must not import statsmodels.
VERSION_LABELS = {"students": "Students", "resources": "Students + resources",
                  "race": "Students + race"}
OUTCOME_LABELS = {"overall": "Overall", "pell": "Pell students"}
LABELS = ("clearly above", "about as expected", "clearly below")

_ENROLLS = {"students": "who enrolls",
            "resources": "who enrolls and school resources",
            "race": "who enrolls and students' race and ethnicity"}


def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x)) or bool(pd.isna(x))


def fmt_rate(x):
    return "—" if _isnan(x) else f"{x:.0f}%"


def fmt_gap(x):
    if _isnan(x):
        return "—"
    return f"{'+' if x >= 0 else '−'}{abs(x):.1f} pts"


def fmt_money(x):
    return "—" if _isnan(x) else f"${x:,.0f}"


def percentile(series, value, higher_is_better=True):
    """Share of the other schools beaten, so #1 reads 100%."""
    s = series.dropna()
    if _isnan(value) or len(s) < 2:
        return None
    beaten = (s < value).sum() if higher_is_better else (s > value).sum()
    return beaten / (len(s) - 1)


def _pts(x):
    v = round(abs(x), 1)
    text = f"{v:.0f}" if v == int(v) else f"{v:.1f}"
    return f"{text} point" if v == 1 else f"{text} points"


def fair_sentence(raw_gap, adj_gap, outcome, version="students"):
    who = "Pell students" if outcome == "pell" else "students"
    enrolls = _ENROLLS.get(version, _ENROLLS["students"])
    more_fewer = "more" if raw_gap > 0 else "fewer"
    first = f"Before adjustment, HBCUs graduate {_pts(raw_gap)} {more_fewer} {who} than other schools."
    if round(adj_gap, 1) > 0:
        pell = " Pell students" if outcome == "pell" else ""
        second = (f"After accounting for {enrolls}, HBCUs graduate {_pts(adj_gap)} more{pell} "
                  "than expected relative to other schools.")
    else:
        verb = "widens" if abs(adj_gap) > abs(raw_gap) else "narrows"
        second = f"After accounting for {enrolls}, the gap {verb} to {_pts(adj_gap)}."
    return f"{first} {second}"


CLIP_NOTE = "capped at 0–100"


def _pct1(x):
    return "—" if _isnan(x) else f"{x:.1f}%"


def hover_html(df):
    """Hover text for scatter rows; NaN shows as a dash."""
    return [f"<b>{r['name']}</b><br>Expected: {_pct1(r['expected'])}<br>Actual: {_pct1(r['actual'])}"
            f"<br>Gap: {fmt_gap(r['gap'])}<br>{r['label']}"
            + (f"<br><i>expected rate {CLIP_NOTE}</i>" if r["expected_clipped"] else "")
            for _, r in df.iterrows()]


def table_frame(sel):
    """Display table of HBCUs, already sorted by gap and numeric so columns sort properly (NaN shows blank)."""
    t = sel[sel["hbcu"]].sort_values("gap", ascending=False)
    return pd.DataFrame({
        "School": t["name"].values,
        "Expected": t["expected"].astype(float).values,
        "Actual": t["actual"].astype(float).values,
        "Gap": t["gap"].astype(float).values,
        "Label": t["label"].values,
        "Cohort size": t["n"].astype(float).values,
        "Note": [CLIP_NOTE if c else "" for c in t["expected_clipped"]]})


def similar_expected(preds, inst, unitid, version, band=5.0):
    """Non-HBCU rows (same version, overall) whose expected rate is within +/-band points of the school's."""
    p = preds[(preds["version"] == version) & (preds["outcome"] == "overall")]
    mine = p.loc[p["unitid"] == unitid, "expected"]
    if mine.empty or pd.isna(mine.iloc[0]):
        return p.iloc[0:0]
    hbcu_ids = set(inst.loc[inst["hbcu"].astype(bool), "unitid"])
    near = (p["expected"] - mine.iloc[0]).abs() <= band
    return p[near & ~p["unitid"].isin(hbcu_ids) & (p["unitid"] != unitid)]


def validation_summary(val, names):
    """Agreement with IPEDS' own six-year rate, plus the rows for the named schools."""
    d = val["diff"].dropna().abs()
    return {"n": int(len(d)), "no_rate": int(len(val) - len(d)), "max_abs": float(d.max()),
            "within_1": int((d <= 1).sum()),
            "rows": val[val["name"].isin(names)]}


def hbcu_gaps_listing(inst, pred, version):
    """(excluded HBCUs with reasons, in-universe HBCUs with no prediction in this version)."""
    h = inst[inst["hbcu"].astype(bool)]
    ex = h[~h["in_universe"].astype(bool)]
    ex = pd.DataFrame({"name": ex["name"].values, "reason": ex["excluded_reason"].fillna("").values})
    have = set(pred.loc[pred["version"] == version, "unitid"])
    mi = h[h["in_universe"].astype(bool) & ~h["unitid"].isin(have)]
    miss = pd.DataFrame({"name": mi["name"].values,
                         "reason": ["missing data for this model version"] * len(mi)})
    return ex, miss


def sat_shares(inst):
    """Share of SAT scores that are estimated: (HBCUs, all schools in the universe)."""
    u = inst[inst["in_universe"].astype(bool)]
    return (float(u.loc[u["hbcu"].astype(bool), "sat_imputed"].mean()), float(u["sat_imputed"].mean()))


_ENROLL_SPEC = [("Share receiving Pell grants", "pell_share", "pct"),
                ("Share attending part time", "parttime_share", "pct"),
                ("Share aged 25 and over", "age25_share", "pct"),
                ("SAT average", "sat", "int"),
                ("Admission rate", "adm_rate", "pct"),
                ("Undergraduate enrollment", "ugds", "int")]


def enrolls_rows(me, universe):
    """Each enrollment predictor's value and its percentile among universe schools."""
    rows = []
    for label, col, kind in _ENROLL_SPEC:
        v = me[col]
        if col == "sat" and bool(me.get("sat_imputed", False)):
            label += " (estimated)"
        text = "—" if _isnan(v) else (f"{v * 100:.0f}%" if kind == "pct" else f"{v:,.0f}")
        rows.append({"label": label, "value": text, "percentile": percentile(universe[col], v)})
    return rows
