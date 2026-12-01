# HBCU value-added dashboard
# streamlit run app.py   (data comes from pipeline/build_data.py)

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_helpers import LABELS, OUTCOME_LABELS, VERSION_LABELS, fair_sentence, fmt_gap

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
DEFAULT_SCHOOL = "Howard University"
CLIP_NOTE = "expected rate capped at 0–100"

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
hbcu = inst[inst["hbcu"]].copy()
GRAD_YEARS = meta["grad_years"]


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


def meter(label, value_html, pct, note):
    pct = 0 if pd.isna(pct) else pct
    scale = max(1.5, min(pct, 2.0))
    width = min(pct / scale, 1) * 100
    tick = 100 / scale
    cls = "fill met" if pct >= 1 else "fill"
    return (f"<div><div class='meter-label'>{label}</div><div class='meter-value'>{value_html}</div>"
            f"<div class='track'><div class='{cls}' style='width:{width:.1f}%'></div>"
            f"<div class='tick' style='left:{tick:.1f}%'></div></div>"
            f"<div class='meter-note'>{note}</div></div>")


# Sidebar
with st.sidebar:
    st.markdown("<div class='brand'>HBCU Value-Added</div>"
                f"<div class='brand-sub'>Federal data, graduating cohorts {GRAD_YEARS}</div>",
                unsafe_allow_html=True)
    names = hbcu.sort_values("name")["name"].tolist()
    # ?school= so links can point at a school
    wanted = st.query_params.get("school", DEFAULT_SCHOOL)
    default = names.index(wanted) if wanted in names else (
        names.index(DEFAULT_SCHOOL) if DEFAULT_SCHOOL in names else 0)
    pick = st.selectbox("Choose an HBCU", names, index=default)
    st.query_params["school"] = pick
    me = hbcu[hbcu["name"] == pick].iloc[0]
    version = st.radio("Model version", list(VERSION_LABELS), key="version",
                       format_func=VERSION_LABELS.get)
    outcome = st.radio("Graduation rate", list(OUTCOME_LABELS), key="outcome",
                       format_func=OUTCOME_LABELS.get)
    st.markdown(
        "<p class='side-note'>The <b>expected rate</b> is what a school with similar students "
        "would be predicted to graduate. The <b>gap</b> is the actual rate minus that. It describes a "
        "result; it does not say why.</p>"
        f"<p class='side-note'>Rates are six-year bachelor's graduation rates, pooled over cohorts {GRAD_YEARS}.</p>"
        "<p class='side-note'>Sources: IPEDS Graduation Rates and the U.S. Department of Education "
        "College Scorecard.</p>"
        "<div class='credit'>Built by <b>Alton J. Henley</b></div>", unsafe_allow_html=True)

out_label = OUTCOME_LABELS[outcome]
sel = pred[(pred["version"] == version) & (pred["outcome"] == outcome)].merge(
    inst[["unitid", "name", "hbcu", "grad_n", "pell_n"]], on="unitid", how="left")
sel["n"] = sel["pell_n"] if outcome == "pell" else sel["grad_n"]
sel["hbcu"] = sel["hbcu"].fillna(False).astype(bool)

tab_odds, tab_fair, tab_card, tab_about = st.tabs(
    ["Beating the odds", "The fair comparison", "Scorecard", "Data & methods"])


def hover_text(df):
    return [f"<b>{r['name']}</b><br>Expected: {r['expected']:.1f}%<br>Actual: {r['actual']:.1f}%"
            f"<br>Gap: {fmt_gap(r['gap'])}<br>{r['label']}"
            + (f"<br><i>{CLIP_NOTE}</i>" if r["expected_clipped"] else "")
            for _, r in df.iterrows()]


# Tab 1: beating the odds
with tab_odds:
    section("Which schools beat the odds?",
            f"Each dot is a school, placed by the graduation rate its students were expected to reach "
            f"({VERSION_LABELS[version].lower()} model) and the rate it reached. Above the dashed line means "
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
            text=hover_text(df), hoverinfo="text"))
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100], mode="lines", name="As expected", hoverinfo="skip",
        line=dict(color=REFERENCE, dash="dash", width=1.5)))
    fig.add_annotation(x=96, y=96, text="As expected", showarrow=False, yshift=-14, xanchor="right",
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
    tbl = sel[sel["hbcu"]].sort_values("gap", ascending=False)
    tbl = pd.DataFrame({
        "School": tbl["name"], "Expected": tbl["expected"], "Actual": tbl["actual"], "Gap": tbl["gap"],
        "Label": tbl["label"], "Cohort size": tbl["n"],
        "Note": tbl["expected_clipped"].map({True: CLIP_NOTE, False: ""})})
    cfg = {"Expected": st.column_config.NumberColumn(format="%.1f%%"),
           "Actual": st.column_config.NumberColumn(format="%.1f%%"),
           "Gap": st.column_config.NumberColumn(format="%+.1f pts"),
           "Cohort size": st.column_config.NumberColumn(format="%d")}
    if not tbl["Note"].any():
        tbl = tbl.drop(columns="Note")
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
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=f"HBCU minus other schools, {out_label.lower()} graduation rate (points)")
    if "raw" in fg.index and version in fg.index:
        st.markdown(f"**{fair_sentence(fg['raw'], fg[version], outcome, version)}**")
        row = fair[(fair["basis"] == "raw") & (fair["weighting"] == "students") & (fair["outcome"] == outcome)].iloc[0]
        st.caption(f"{int(row['n_hbcu'])} HBCUs and {int(row['n_other'])} other schools with data for every model version.")
    else:
        st.info("No comparison is available for this selection.")
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

    section(f"How individual HBCUs fare, {VERSION_LABELS[version].lower()} model",
            f"Counts of HBCUs by label, {out_label.lower()} graduation rate.")
    counts = sel[sel["hbcu"]]["label"].value_counts()
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        col.metric(lab.capitalize(), int(counts.get(lab, 0)))

# Tab 3: scorecard (next task)
with tab_card:
    section("Scorecard", "Coming soon.")

# Tab 4: data & methods (next task)
with tab_about:
    section("Data & methods", "Coming soon.")
