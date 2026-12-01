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
    """Display table of HBCUs, already sorted by gap and pre-formatted so NaN reads as a dash."""
    t = sel[sel["hbcu"]].sort_values("gap", ascending=False)
    return pd.DataFrame({
        "School": t["name"].values,
        "Expected": [_pct1(x) for x in t["expected"]],
        "Actual": [_pct1(x) for x in t["actual"]],
        "Gap": [fmt_gap(x) for x in t["gap"]],
        "Label": t["label"].values,
        "Cohort size": ["—" if _isnan(x) else f"{x:,.0f}" for x in t["n"]],
        "Note": [CLIP_NOTE if c else "" for c in t["expected_clipped"]]})
