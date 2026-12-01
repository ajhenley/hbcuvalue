"""Pure helpers for app.py. No streamlit, no statsmodels."""
import math
import re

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


def _num(x):
    """Signed one-decimal number with a true minus; a rounded zero carries no sign."""
    x = float(x)
    if x != 0 and abs(x) < 0.05:  # would round to 0.0: keep two decimals so it does not read as borderline
        return f"{'−' if x < 0 else ''}{abs(x):.2f}"
    v = round(x, 1)
    return f"{abs(v):.1f}" if v == 0 else f"{'−' if v < 0 else ''}{abs(v):.1f}"


fmt_bound = _num


def _range(lo, hi):
    return f"95% range {_num(lo)} to {_num(hi)}"


def fair_sentence(raw_gap, adj_gap, outcome, version="students", ci=None):
    """Headline for the fair comparison. ci = (low, high) of the adjusted gap, added as a 95% range
    (for a shortfall, as the size of the shortfall)."""
    rate = "Pell graduation rate" if outcome == "pell" else "graduation rate"
    enrolls = _ENROLLS.get(version, _ENROLLS["students"])
    higher_lower = "higher" if raw_gap > 0 else "lower"
    first = f"Before adjustment, HBCUs' {rate} is {_pts(raw_gap)} {higher_lower} than other schools'."
    has_ci = ci is not None and not _isnan(ci[0]) and not _isnan(ci[1])
    if round(adj_gap, 1) > 0:
        rng = f" ({_range(ci[0], ci[1])})" if has_ci else ""
        above = f"{_pts(adj_gap)} above expected{rng} relative to other schools."
        second = (f"After accounting for {enrolls}, "
                  + (f"HBCUs' Pell graduation rate is {above}" if outcome == "pell"
                     else f"HBCUs graduate at a rate {above}"))
    else:
        verb = "widens" if abs(adj_gap) > abs(raw_gap) else "narrows"
        rng = f" ({_range(-ci[1], -ci[0])})" if has_ci else ""
        second = f"After accounting for {enrolls}, the gap {verb} to {_pts(adj_gap)}{rng}."
    return f"{first} {second}"


def race_sentence(gap, ci_low, ci_high, outcome="overall"):
    """Second headline: the race-adjusted result, as a description with its range. Says 'not clearly
    different from zero' only when the interval includes 0."""
    if round(gap, 1) == 0:
        rel = "at about the expected rate"
        lead = ("Adding students' race and ethnicity to the model, "
                + (f"HBCUs' Pell graduation rate is {rel}" if outcome == "pell"
                   else f"HBCUs graduate {rel}"))
    else:
        rel = f"{_pts(gap)} {'above' if gap > 0 else 'below'} expected"
        lead = ("Adding students' race and ethnicity to the model, "
                + (f"HBCUs' Pell graduation rate is {rel}" if outcome == "pell"
                   else f"HBCUs graduate at a rate {rel}"))
    s = f"{lead} ({_range(ci_low, ci_high)})"
    if ci_low <= 0 <= ci_high:
        s += ", which is not clearly different from zero"
    return s + "."


TERM_LABELS = {
    "const": "Intercept", "pell_share": "Pell share", "parttime_share": "Part-time share",
    "age25_share": "Share aged 25 and over", "sat": "SAT average", "sat_imputed": "SAT estimated (flag)",
    "adm_rate": "Admission rate", "log_ugds": "Undergraduate enrollment (log)",
    "private": "Private control", "instr_per_fte": "Instructional spending per student",
    "endow_per_fte": "Endowment per student", "race_black": "Black share",
    "race_hisp": "Hispanic share", "race_asian": "Asian share",
    "race_aian": "American Indian / Alaska Native share", "race_nhpi": "Pacific Islander share",
    "race_2mor": "Two or more races share", "race_nra": "Nonresident share",
    "race_unkn": "Race unknown share"}


def term_label(term):
    return TERM_LABELS.get(term, str(term))


def fmt_p(p):
    """p-value text: '<0.001' instead of '0.000'; blank for missing."""
    if _isnan(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def top_contributions(contrib, unitid, outcome, n=6, sat_imputed=False):
    """The n largest contributions (by absolute size) for one school and outcome, with readable
    labels. Empty frame when the school has none."""
    c = contrib[(contrib["unitid"] == unitid) & (contrib["outcome"] == outcome)].dropna(
        subset=["contribution"])
    c = c.reindex(c["contribution"].abs().sort_values(ascending=False).index).head(n)
    return pd.DataFrame({"term": c["term"].values, "label": [("SAT average (estimated)" if (t == "sat" and sat_imputed) else term_label(t))
                              for t in c["term"]],
                         "contribution": c["contribution"].astype(float).values})


NOT_REPORTED = "Not reported"
OTHER_NOT_REPORTED = "Other / not reported"


def repayment_stack(values, statuses, leftover=NOT_REPORTED):
    """Segments (label, share of 100) for one stacked bar. `values` maps a status key to a 0-100
    value (NaN = suppressed); `statuses` is the ordered [{key, label}]. Whatever the reported
    statuses leave out, including every suppressed status, is one 'Not reported' segment, never a 0."""
    segs = []
    for st_ in statuses:
        v = values.get(st_["key"])
        if not _isnan(v) and v > 0:
            segs.append([st_["label"], float(v)])
    total = sum(v for _, v in segs)
    if total > 100:  # rounding in the source can overshoot a little
        segs = [[k, v * 100 / total] for k, v in segs]
        total = 100.0
    segs.append([leftover, max(0.0, 100.0 - total)])
    return [(k, v) for k, v in segs]


def repayment_group_medians(df, statuses):
    """Median of each status among schools that report it (suppressed schools are skipped, not
    counted as 0), as {key: value}; a status nobody reports is NaN. Callers pass these to
    repayment_stack, which scales them down to 100 if the medians overshoot."""
    return {s["key"]: (df[s["key"]].median() if s["key"] in df and df[s["key"]].notna().any()
                       else float("nan")) for s in statuses}


def _signed(x):
    return f"{'+' if x >= 0 else '−'}{abs(x):.1f}"


def sign_disagreement(fair, basis, outcome):
    """Caption when the students-weighted and school-weighted gaps for this basis/outcome have
    opposite signs; None otherwise."""
    g = fair[(fair["basis"] == basis) & (fair["outcome"] == outcome)].set_index("weighting")["gap"]
    if not {"students", "schools"} <= set(g.index):
        return None
    w, u = float(g["students"]), float(g["schools"])
    if w * u >= 0:
        return None
    return (f"The direction depends on weighting: weighting schools by cohort size gives {_signed(w)} points, "
            f"but counting every school equally gives {_signed(u)} points.")


def sat_sensitivity_sentence(sens_rows, fair, outcome):
    """One line comparing the Students-version, students-weighted adjusted gap under the older SAT
    fill-in (meta.json sensitivity) with the current one. None if either value is missing."""
    old = [r["gap"] for r in sens_rows or [] if r.get("basis") == "students"
           and r.get("outcome") == outcome and r.get("weighting") == "students"]
    cur = fair[(fair["basis"] == "students") & (fair["outcome"] == outcome)
               & (fair["weighting"] == "students")]["gap"]
    if not old or cur.empty or _isnan(old[0]):
        return None
    return (f"Using the older SAT fill-in (without HBCU status), the Students-version adjusted gap is "
            f"{_signed(old[0])} points, against {_signed(float(cur.iloc[0]))} with the current fill-in.")


def display_names(inst):
    """School names made unique for display: a duplicated name gets its state, "Lincoln University (PA)",
    and its city too if the name repeats within a state. Same index as `inst`."""
    name = inst["name"].astype(str)
    out = name.where(~name.duplicated(keep=False), name + " (" + inst["state"].astype(str) + ")")
    still = out.duplicated(keep=False)
    return out.where(~still, name + " (" + inst["city"].astype(str) + ", " + inst["state"].astype(str) + ")")


GR_LAG = 6  # IPEDS GR survey year N reports the bachelor's cohort that entered in fall N - 6


def _span(years):
    return "" if not years else str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"


def _survey_years(grad_years):
    return [int(y) for y in re.findall(r"\d{4}", str(grad_years))]


def entry_years(grad_years):
    """'2021–2023' (GR survey years) -> '2015–2017' (fall entering years)."""
    return _span([y - GR_LAG for y in _survey_years(grad_years)])


def cohort_text(grad_years):
    return (f"IPEDS graduation-rate surveys {_span(_survey_years(grad_years))} "
            f"(students who entered in fall {entry_years(grad_years)})")


def meter_ratio(actual, expected):
    """actual / expected for the scorecard meter. A zero expected rate (a capped prediction) shows a
    full bar when the school graduated anyone, and 'as expected' when it graduated no one."""
    if _isnan(actual) or _isnan(expected):
        return None
    if expected <= 0:
        return 2.0 if actual > 0 else 1.0
    return actual / expected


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
    """Display table of HBCUs, sorted by gap (capped rows last) and numeric so columns sort properly (NaN shows blank)."""
    t = sel[sel["hbcu"]].assign(_clip=lambda d: d["expected_clipped"].astype(bool))
    t = t.sort_values(["_clip", "gap"], ascending=[True, False])  # capped rows are never firm: last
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


def validation_text(val, year, names):
    """(paragraph, rows for the named schools) for the methods tab; a note and None if no file."""
    if val is None:
        return ("The check against IPEDS's own rate is not available in this build (the IPEDS derived "
                "rate file was not downloaded).", None)
    vs = validation_summary(val, names)
    yr = f", {year}" if year else ""
    return (f"For the single latest survey year{yr}, we compared our six-year rate with the rate IPEDS "
            f"reports itself (DRVGR, GBA6RTT) for {vs['n']:,} schools that have an IPEDS rate "
            f"({vs['no_rate']:,} schools have none). The largest difference is {vs['max_abs']:.1f} points, "
            f"and {vs['within_1']:,} are within 1 point. Differences of up to 0.5 points are expected because "
            "IPEDS rounds GBA6RTT to whole numbers.", vs["rows"])


def sat_shortfall_clause(resid):
    """Sentence tail on the HBCU SAT shortfall, or '' when meta has none."""
    if _isnan(resid):
        return ""
    return (f", because HBCUs that report SAT scores average about {abs(resid):.0f} points "
            f"{'below' if resid < 0 else 'above'} what the other inputs predict")


def repayment_sentence(note, coverage):
    if not isinstance(note, str) or not note:
        return ""
    return f"Repayment: {note} Coverage: {coverage:.0%} of schools in the model report it. "


_MONEY = {"instr_per_fte", "endow_per_fte", "earnings_10yr", "median_debt"}
_RATES = {"grad_rate", "pell_rate", "repayment_rate"}   # already 0-100
_COUNTS = {"sat", "ugds", "grad_n", "pell_n"}


def _fmt_field(col, v):
    if isinstance(v, (bool,)) or (hasattr(v, "dtype") and v.dtype == bool):
        return "Yes" if v else "No"
    if _isnan(v) or v == "":
        return "—"
    if col in _MONEY:
        return fmt_money(v)
    if col in _RATES:
        return f"{v:.1f}%"
    if col.endswith("_share") or col.startswith("race_") or col == "adm_rate":
        return f"{v * 100:.1f}%"
    if col in _COUNTS:
        return f"{v:,.0f}"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def numbers_frame(me):
    """Every institution field for the 'See the numbers' expander, formatted for reading."""
    vals = me.drop(labels=["hbcu", "in_universe"], errors="ignore")
    return pd.DataFrame({"Field": vals.index, "Value": [_fmt_field(c, v) for c, v in vals.items()]})
