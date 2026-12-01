# HBCU value-added dashboard
# streamlit run app.py   (data comes from pipeline/build_data.py)

import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_helpers import (CLIP_NOTE, LABELS, OUTCOME_LABELS, VERSION_LABELS, cohort_text, display_names,
                         enrolls_rows, entry_years, fair_sentence, fmt_gap, fmt_money, fmt_rate,
                         hbcu_gaps_listing, hover_html, meter_ratio, numbers_frame, repayment_sentence,
                         sat_sensitivity_sentence, sat_shares, sat_shortfall_clause, sign_disagreement,
                         similar_expected, table_frame, validation_text)

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
DEFAULT_SCHOOL = "Howard University"

FOCUS = "#2a78d6"      # selected school
REFERENCE = "#eb6834"  # orange = prediction line and benchmarks
PEER = "#a9b0ba"
INK = "#1b2433"
INK_2 = "#4f5b6b"
GRID = "#e6eaef"
SURFACE = "#ffffff"
FONT = "Public Sans, system-ui, -apple-system, Segoe UI, sans-serif"
CHART_CONFIG = {"displayModeBar": False, "responsive": True}

st.set_page_config(page_title="HBCU Value-Added", page_icon="📊", layout="wide")

st.markdown(f"<style>{(ROOT / 'static' / 'style.css').read_text()}</style>", unsafe_allow_html=True)


# Data
@st.cache_data
def load():
    inst = pd.read_csv(DATA / "institutions.csv")
    pred = pd.read_csv(DATA / "predictions.csv")
    fair = pd.read_csv(DATA / "fair_gap.csv")
    summary = pd.read_csv(DATA / "model_summary.csv")
    fit = pd.read_csv(DATA / "fit_stats.csv")
    meta = json.loads((DATA / "meta.json").read_text())
    return inst, pred, fair, summary, fit, meta


inst, pred, fair, summary, fit, meta = load()
inst["display"] = display_names(inst)  # unique: "Lincoln University (PA)"
hbcu = inst[inst["hbcu"]].copy()
GRAD_YEARS = meta["grad_years"]
COHORTS = cohort_text(GRAD_YEARS)  # "IPEDS graduation-rate surveys 2021–2023 (students who entered ...)"


def base_layout(fig, height=440, **kw):
    fig.update_layout(
        height=height, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK, size=13),
        margin=dict(l=10, r=20, t=30, b=10),
        hoverlabel=dict(bgcolor="white", font_color=INK, font_family=FONT, bordercolor=GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font_color=INK_2), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=INK_2, title_font_color=INK_2)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=INK_2, title_font_color=INK_2)
    return fig


def section(title, text=None):
    st.markdown(f"<div class='sec'><h3>{title}</h3>" + (f"<p>{text}</p>" if text else "") + "</div>",
                unsafe_allow_html=True)


def meter(label, value_html, pct, note, zero_expected=False):
    pct = 0 if pd.isna(pct) else pct
    scale = max(1.5, min(pct, 2.0))
    width = min(pct / scale, 1) * 100
    tick = 0 if zero_expected else 100 / scale  # orange mark = expected rate
    cls = "fill met" if pct >= 1 else "fill"
    return (f"<div><div class='meter-label'>{label}</div><div class='meter-value'>{value_html}</div>"
            f"<div class='track'><div class='{cls}' style='width:{width:.1f}%'></div>"
            f"<div class='tick' style='left:{tick:.1f}%'></div></div>"
            f"<div class='meter-note'>{note}</div></div>")


# Sidebar
with st.sidebar:
    st.markdown("<div class='brand'>HBCU Value-Added</div>"
                f"<div class='brand-sub'>Federal data, students who entered in fall {entry_years(GRAD_YEARS)}"
                "</div>", unsafe_allow_html=True)
    # Picker and ?school= use the unique display name; the school itself is looked up by unitid.
    ids = dict(zip(hbcu["display"], hbcu["unitid"]))
    names = sorted(ids)
    # ?school= so links can point at a school
    wanted = st.query_params.get("school", DEFAULT_SCHOOL)
    default = names.index(wanted) if wanted in names else (
        names.index(DEFAULT_SCHOOL) if DEFAULT_SCHOOL in names else 0)
    if wanted not in names:
        st.info(f"School not found; showing {names[default]}.")
    pick = st.selectbox("Choose an HBCU", names, index=default)
    st.query_params["school"] = pick
    me = hbcu[hbcu["unitid"] == ids[pick]].iloc[0]
    version = st.radio("Model version", list(VERSION_LABELS), key="version",
                       format_func=VERSION_LABELS.get)
    outcome = st.radio("Graduation rate", list(OUTCOME_LABELS), key="outcome",
                       format_func=OUTCOME_LABELS.get)
    st.markdown(
        "<p class='side-note'>The <b>expected rate</b> is what a school with similar students "
        "would be predicted to graduate. The <b>gap</b> is the actual rate minus that. It describes a "
        "result; it does not say why.</p>"
        f"<p class='side-note'>Rates are six-year bachelor's graduation rates, pooled over {COHORTS}.</p>"
        "<p class='side-note'>Sources: IPEDS Graduation Rates and the U.S. Department of Education "
        "College Scorecard.</p>"
        "<div class='credit'>Built by <b>Alton J. Henley</b></div>", unsafe_allow_html=True)

out_label = OUTCOME_LABELS[outcome]
sel = pred[(pred["version"] == version) & (pred["outcome"] == outcome)].merge(
    inst[["unitid", "display", "hbcu", "grad_n", "pell_n"]].rename(columns={"display": "name"}),
    on="unitid", how="left")
sel["n"] = sel["pell_n"] if outcome == "pell" else sel["grad_n"]
sel["hbcu"] = sel["hbcu"].fillna(False).astype(bool)

tab_odds, tab_fair, tab_card, tab_about = st.tabs(
    ["Beating the odds", "The fair comparison", "Scorecard", "Data & methods"])


# Tab 1: beating the odds
with tab_odds:
    section("Which schools beat the odds?",
            f"Each dot is a school, placed by the graduation rate its students were expected to reach "
            f"(model: {VERSION_LABELS[version]}) and the rate it reached. Above the dashed line means "
            f"a school graduated more than expected. Showing: {out_label.lower()}.")
    others = sel[~sel["hbcu"]]
    hbcus = sel[sel["hbcu"] & (sel["unitid"] != me.unitid)]
    mine = sel[sel["unitid"] == me.unitid]
    fig = go.Figure()
    for df, nm, color, size, op in [(others, "Other schools", PEER, 7, 0.4),
                                    (hbcus, "HBCUs", INK_2, 9, 0.9),
                                    (mine, pick, FOCUS, 15, 1.0)]:
        if df.empty:
            continue
        fig.add_trace(go.Scatter(
            x=df["expected"], y=df["actual"], mode="markers", name=nm,
            marker=dict(size=size, color=color, opacity=op, line=dict(color=SURFACE, width=1)),
            text=hover_html(df), hoverinfo="text"))
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100], mode="lines", name="As expected", hoverinfo="skip",
        line=dict(color=REFERENCE, dash="dash", width=1.5)))
    fig.add_annotation(x=4, y=4, text="As expected", showarrow=False, xanchor="left", xshift=6, yshift=-12,
                       font=dict(color=REFERENCE, size=11))
    base_layout(fig, height=520)
    fig.update_xaxes(title=f"Expected graduation rate, {out_label.lower()} (%)", range=[0, 100])
    fig.update_yaxes(title="Actual graduation rate (%)", range=[0, 100])
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

    if mine.empty:
        why = me["excluded_reason"] if isinstance(me["excluded_reason"], str) and me["excluded_reason"] else \
            "missing data for this model version or outcome"
        st.info(f"{pick} has no expected rate here: {why}. It is not on the chart.")

    base_n = int(((pred["version"] == "students") & (pred["outcome"] == outcome)
                  & pred["unitid"].isin(hbcu["unitid"])).sum())
    n_here = int(sel["hbcu"].sum())
    if n_here < base_n:
        st.caption(f"This model version covers {n_here} HBCUs, against {base_n} in the default "
                   f"Students version, because some schools lack data for its predictors.")

    section("HBCUs ranked by gap",
            "Gap is actual minus expected, in percentage points. A firm label needs a gap of at least "
            "3 points and at least 2 standard errors from zero.")
    tbl = table_frame(sel)
    if not tbl["Note"].any():
        tbl = tbl.drop(columns="Note")
    cfg = {"Expected": st.column_config.NumberColumn(format="%.1f%%"),
           "Actual": st.column_config.NumberColumn(format="%.1f%%"),
           "Gap": st.column_config.NumberColumn(format="%+.1f pts"),
           "Cohort size": st.column_config.NumberColumn(format="localized"),
           "Note": st.column_config.TextColumn(width="medium")}
    st.dataframe(tbl, hide_index=True, use_container_width=True, column_config=cfg)

# Tab 2: the fair comparison
with tab_fair:
    section("Are HBCUs behind, once you account for who they enroll?",
            "The average gap between HBCUs and other schools, before and after adjusting for student "
            "characteristics. Every school counts in proportion to its cohort. All model versions use the "
            "same set of schools, so switching versions changes only the model.")
    fg = fair[(fair["weighting"] == "students") & (fair["outcome"] == outcome)].set_index("basis")["gap"]
    order = ["raw"] + list(VERSION_LABELS)
    labels = ["Raw graduation rate"] + [VERSION_LABELS[v] for v in VERSION_LABELS]
    vals = [fg.get(b, float("nan")) for b in order]
    colors = [FOCUS if b == version else PEER for b in order]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker_color=colors,
        text=[fmt_gap(v) for v in vals], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK_2, width=1.5))
    base_layout(fig, height=300, showlegend=False)
    fig.update_yaxes(autorange="reversed", automargin=True)
    lo, hi = min(vals + [0]), max(vals + [0])
    pad = (hi - lo) * 0.18 or 5
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(title=f"HBCU minus other schools, {out_label.lower()} graduation rate (points)")
    if "raw" in fg.index and version in fg.index:
        st.markdown(f"**{fair_sentence(fg['raw'], fg[version], outcome, version)}**")
        row = fair[(fair["basis"] == "raw") & (fair["weighting"] == "students") & (fair["outcome"] == outcome)].iloc[0]
        st.caption(f"{int(row['n_hbcu'])} HBCUs and {int(row['n_other'])} other schools with data for every model version.")
        sens = sat_sensitivity_sentence(meta.get("sensitivity", {}).get("sat_impute_without_hbcu"), fair, outcome)
        if sens:
            st.caption(sens + " See Data & methods.")
        flip = sign_disagreement(fair, version, outcome)
        if flip:
            st.caption(flip)
    else:
        st.info("No comparison is available for this selection.")
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

    section(f"How individual HBCUs fare, {VERSION_LABELS[version].lower()} model",
            f"Counts of HBCUs by label, {out_label.lower()} graduation rate.")
    counts = sel[sel["hbcu"]]["label"].value_counts()
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        col.metric(lab.capitalize(), int(counts.get(lab, 0)))



def _plain(df, **kw):
    st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def _meter_for(me, pr, oc):
    """One scorecard meter. pr = this school's prediction row for outcome oc (or None)."""
    actual = me["pell_rate" if oc == "pell" else "grad_rate"]
    title = "Pell students" if oc == "pell" else "All students"
    if pd.isna(actual):
        return meter(title, "—", None, "Cohort under 30 or not reported")
    if pr is None or pd.isna(pr["expected"]):
        return meter(title, fmt_rate(actual), None, "No expected rate for this model version")
    pct = meter_ratio(actual, pr["expected"])
    note = f"{fmt_gap(pr['gap'])}, {pr['label']}" + (f" ({CLIP_NOTE})" if pr["expected_clipped"] else "")
    return meter(title, f"{fmt_rate(actual)}<small>vs {fmt_rate(pr['expected'])} expected</small>", pct, note,
                 zero_expected=pr["expected"] <= 0)


def render_scorecard():
    mp = pred[(pred["version"] == version) & (pred["unitid"] == me.unitid)].set_index("outcome")
    get = lambda oc: mp.loc[oc] if oc in mp.index else None  # noqa: E731
    st.markdown(
        f"<div class='hero'><div class='hero-kicker'>{me['control']} HBCU, model: {VERSION_LABELS[version]}</div>"
        f"<h1>{pick}</h1><div class='hero-sub'>{me['city']}, {me['state']}. Six-year bachelor's graduation "
        f"rates, {COHORTS}. The orange mark is the expected rate.</div>"
        f"<div class='hero-grid'>{_meter_for(me, get('overall'), 'overall')}"
        f"{_meter_for(me, get('pell'), 'pell')}<div></div></div></div>", unsafe_allow_html=True)
    if get("overall") is None:
        why = me["excluded_reason"] if isinstance(me["excluded_reason"], str) and me["excluded_reason"] else \
            "missing data for this model version"
        st.info(f"{pick} has no expected rate here: {why}. The raw rates and after-college figures are "
                "still shown.")

    section("Who it enrolls", "Each value, and how it ranks among the schools in the model "
            "(100% means higher than every other school; the line marks the middle).")
    rows = []
    for r in enrolls_rows(me, inst[inst["in_universe"]]):
        p = r["percentile"]
        bar = ("<span class='pval'>—</span>" if p is None else
               f"<div class='pbar'><div class='ptrack'><div class='pfill' style='width:{p * 100:.0f}%'></div>"
               f"<div class='pmid'></div></div><span class='pval'>{p:.0%}</span></div>")
        rows.append(f"<tr><td>{r['label']}</td><td class='v'>{r['value']}</td><td>{bar}</td></tr>")
    st.markdown("<div class='score-wrap'><table class='score'><thead><tr><th>Measure</th><th>Value</th>"
                "<th>Percentile</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>",
                unsafe_allow_html=True)

    sim_ids = similar_expected(pred, inst, me.unitid, version)["unitid"]
    sim, ref = inst[inst["unitid"].isin(sim_ids)], hbcu[hbcu["in_universe"]]
    section("After college", "Federal figures for the same school. The last column is the median of non-HBCU "
            "schools whose expected overall graduation rate is within 5 points of this school's"
            + (f" ({len(sim)} schools)." if len(sim) else "; none are available for this model version."))
    med = lambda df, c, f: f(df[c].median()) if df[c].notna().any() else "—"  # noqa: E731
    pct1 = lambda x: "—" if pd.isna(x) else f"{x:.1f}%"  # noqa: E731
    rows = []
    for lbl, c, f in [("Median earnings, 10 years after entry", "earnings_10yr", fmt_money),
                      ("Median debt of graduates", "median_debt", fmt_money),
                      ("Borrowers making repayment progress", "repayment_rate", pct1)]:
        rows.append(f"<tr><td>{lbl}</td><td class='v'>{f(me[c])}</td><td class='m'>{med(ref, c, f)}</td>"
                    f"<td class='m'>{med(sim, c, f)}</td></tr>")
    st.markdown("<div class='score-wrap'><table class='score'><thead><tr><th>Measure</th><th>This school</th>"
                "<th>HBCU median</th><th>Similar-expected schools</th></tr></thead><tbody>"
                + "".join(rows) + "</tbody></table></div>", unsafe_allow_html=True)

    with st.expander("See the numbers"):
        _plain(numbers_frame(me.drop(labels="display")))
        mine_all = pred[pred["unitid"] == me.unitid][["version", "outcome", "expected", "actual", "gap", "se",
                                                       "label", "expected_clipped"]]
        if mine_all.empty:
            st.caption("No predictions for this school in any model version.")
        else:
            rate = st.column_config.NumberColumn(format="%.1f%%")
            pts = st.column_config.NumberColumn(format="%.1f pts")
            signed = st.column_config.NumberColumn(format="%+.1f pts")
            _plain(mine_all.assign(version=mine_all["version"].map(VERSION_LABELS),
                                   outcome=mine_all["outcome"].map(OUTCOME_LABELS)),
                   column_config={"expected": rate, "actual": rate, "gap": signed, "se": pts})


def render_methods():
    years = [int(y) for f in meta["gr_files"] for y in re.findall(r"gr(20\d\d)", f, re.I)]
    latest = max(years) if years else None
    sat_h, sat_all = sat_shares(inst)
    section("Where the data comes from")
    st.markdown(
        f"Graduation rates come from the {COHORTS}: files {', '.join(meta['gr_files'])}. Pell-recipient "
        f"rates come from the matching Pell files. Each rate is "
        f"completers divided by cohort, summed over the three most recent survey years. Student and school "
        f"characteristics, earnings, debt and repayment come from the College Scorecard file "
        f"`{meta['scorecard_file']}`. Data were built on {meta['built_at']}.\n\n"
        f"The timing differs: the predictors describe each school's recent students (the latest Scorecard "
        f"release), while the outcomes follow students who entered in fall {entry_years(GRAD_YEARS)}. The "
        f"design uses the latest available data for both; a school whose student mix changed a lot since "
        f"then is compared on its current mix.")
    section("Which schools are included")
    st.markdown("Public and private nonprofit schools that mainly award bachelor's degrees, are currently "
                "operating, and have a six-year bachelor's cohort of at least 30 students. Two-year HBCUs "
                "and for-profit schools are out of scope, because their students, missions and graduation "
                "measures differ too much to compare fairly with four-year schools.")
    section("Three model versions", "Each predicts a school's graduation rate from its students. HBCU status "
            "is never a predictor in the graduation model; it enters only through the SAT fill-in (see "
            "Missing SAT scores below).")
    st.markdown(
        "- **Students:** Pell share, part-time share, share aged 25 and over, SAT average, a SAT-estimated "
        "flag, admission rate, enrollment size and public or private control.\n"
        "- **Students + resources:** adds instructional spending per student and endowment per student. "
        "Schools missing finance data drop out of this version.\n"
        "- **Students + race:** adds the share of students of each race and ethnicity. White share is the "
        "baseline category left out.\n\n"
        "Models are weighted by cohort size. The expected rate for each school is a five-fold "
        "cross-validated prediction, so a school is never predicted from its own result, and it is capped "
        "at 0 and 100. The gap is actual minus expected.")
    a, b = st.columns(2)
    with a:
        section(f"Coefficients, {VERSION_LABELS[version]}, {out_label.lower()}")
        co = summary[(summary["version"] == version) & (summary["outcome"] == outcome)]
        _plain(co[["term", "coef", "se", "p"]].rename(columns={"term": "Term", "coef": "Coefficient",
               "se": "Std. error", "p": "p-value"}),
               column_config={"Coefficient": st.column_config.NumberColumn(format="%.2f"),
                              "Std. error": st.column_config.NumberColumn(format="%.2f"),
                              "p-value": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Robust (HC1) standard errors. Coefficients describe associations in the data.")
    with b:
        section(f"Fit, {out_label.lower()}")
        ft = fit[fit["outcome"] == outcome].copy()
        ft["version"] = ft["version"].map(VERSION_LABELS)
        _plain(ft[["version", "n", "r2", "cv_r2", "resid_sd"]].rename(columns={
            "version": "Version", "n": "Schools", "r2": "R²", "cv_r2": "CV R²",
            "resid_sd": "Miss (pts)"}),
            column_config={"R²": st.column_config.NumberColumn(format="%.2f"),
                           "CV R²": st.column_config.NumberColumn(format="%.2f"),
                           "Miss (pts)": st.column_config.NumberColumn(format="%.1f")})
    section("How labels are set")
    st.markdown("A school is labelled clearly above or clearly below only when its gap is at least 2 standard "
                "errors from zero and at least 3 percentage points. Otherwise it is about as expected. The "
                "standard error combines the school's own sampling noise with the uncertainty in its "
                "prediction. A school whose expected rate had to be capped at 0 or 100 is never given a "
                "firm label.")
    section("Missing SAT scores")
    st.markdown(
        "Where a school reports no SAT score, it is filled in from the school's other student predictors "
        "plus HBCU status, and flagged as estimated. HBCU status is used only in this fill-in step, never in "
        f"the graduation model{sat_shortfall_clause(meta.get('sat_hbcu_residual'))}. SAT scores are "
        f"estimated for {sat_h:.0%} of HBCUs and {sat_all:.0%} of all schools in the model.")
    cur = fair[(fair["basis"] == "students")].set_index(["outcome", "weighting"])["gap"]
    old = pd.DataFrame(meta["sensitivity"]["sat_impute_without_hbcu"],
                       columns=["outcome", "weighting", "gap"]).set_index(["outcome", "weighting"])["gap"]
    sens = pd.DataFrame([{"Group": OUTCOME_LABELS[o], "Weighting": "By students" if w == "students" else "By schools",
                          "Current fill-in": fmt_gap(cur.get((o, w))),
                          "Older fill-in (no HBCU status)": fmt_gap(old.get((o, w)))}
                         for o in OUTCOME_LABELS for w in ("students", "schools")])
    st.caption("Average HBCU minus other-school gap, Students version, under each fill-in:")
    _plain(sens)
    section("Unweighted fair-gap figures")
    st.markdown("The comparison tab weights each school by its cohort. Counting every school equally gives:")
    uw = fair[fair["weighting"] == "schools"].copy()
    uw["Basis"] = uw["basis"].map({"raw": "Raw graduation rate", **VERSION_LABELS})
    uw["Group"] = uw["outcome"].map(OUTCOME_LABELS)
    uw["Gap"] = uw["gap"].map(fmt_gap)
    _plain(uw[["Basis", "Group", "Gap", "n_hbcu", "n_other"]].rename(columns={"n_hbcu": "HBCUs", "n_other": "Other schools"}))
    section("Checking our rates")
    vpath = DATA / "validation.csv"
    text, r = validation_text(pd.read_csv(vpath) if vpath.exists() else None, latest,
                              ["Howard University", "Morehouse College", "North Carolina A & T State University"])
    st.markdown(text)
    if r is not None:
        _plain(pd.DataFrame({"School": r["name"].values, "Our rate": r["our_rate"].values,
                             "IPEDS rate": r["ipeds_gba6rtt"].values, "Difference": r["diff"].values}),
               column_config={c: st.column_config.NumberColumn(format="%.1f")
                              for c in ["Our rate", "IPEDS rate", "Difference"]})
    section("After-college measures")
    st.markdown(repayment_sentence(meta.get("repayment_note"), meta.get("repayment_coverage") or 0)
                + "Earnings and debt come from the Scorecard.")
    ex, miss = hbcu_gaps_listing(inst.assign(name=inst["display"]), pred, version)
    section("HBCUs without an expected rate")
    st.markdown(f"HBCUs outside the model, and those in the model but missing data for the "
                f"{VERSION_LABELS[version]} version, can still be opened on the Scorecard tab.")
    _plain(pd.concat([ex.assign(group="Excluded"), miss.assign(group="Model version")])
           .rename(columns={"name": "School", "reason": "Reason", "group": "Type"})[["School", "Type", "Reason"]])
    section("What this does not show")
    st.markdown("Gaps describe results; they do not say why a school's rate is higher or lower than "
                "expected, and nothing here shows that any school or practice causes an outcome. A "
                "residential-life predictor (share of students living on campus) was left out because "
                "neither source carries that measure for most schools.")


# Tab 3: scorecard
with tab_card:
    render_scorecard()

# Tab 4: data & methods
with tab_about:
    render_methods()
