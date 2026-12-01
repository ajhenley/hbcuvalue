# HBCU value-added dashboard
# streamlit run app.py   (data comes from pipeline/build_data.py)

import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_helpers import (CLIP_NOTE, LABELS, NOT_REPORTED, OTHER_NOT_REPORTED, OUTCOME_LABELS, VERSION_LABELS, cohort_text,
                         display_names, enrolls_rows, entry_years, fair_sentence, fmt_bound, fmt_gap, fmt_money, fmt_p,
                         fmt_rate, hbcu_gaps_listing, hover_html, meter_ratio, numbers_frame, race_sentence,
                         repayment_group_medians, repayment_sentence, repayment_stack, sat_sensitivity_sentence,
                         sat_shares, sat_shortfall_clause, sign_disagreement, similar_expected, table_frame,
                         term_label, top_contributions, validation_text)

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
    cpath = DATA / "contributions.csv"
    contrib = pd.read_csv(cpath) if cpath.exists() else pd.DataFrame(
        columns=["unitid", "outcome", "term", "contribution"])
    return inst, pred, fair, summary, fit, meta, contrib


inst, pred, fair, summary, fit, meta, contrib = load()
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
    ["Expected vs. actual", "The fair comparison", "Scorecard", "Data & methods"])


# Tab 1: expected vs. actual
with tab_odds:
    section("Expected vs. actual graduation rates",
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
            "3 points and at least 2 standard errors from zero, and it has to hold in every model version "
            "we fit (see Data & methods).")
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
    fr = fair[(fair["weighting"] == "students") & (fair["outcome"] == outcome)].set_index("basis")
    fg = fr["gap"]
    order = ["raw"] + list(VERSION_LABELS)
    labels = ["Raw graduation rate"] + [VERSION_LABELS[v] for v in VERSION_LABELS]
    vals = [fg.get(b, float("nan")) for b in order]
    lows = [fr["ci_low"].get(b, float("nan")) for b in order]
    highs = [fr["ci_high"].get(b, float("nan")) for b in order]
    colors = [FOCUS if b == version else PEER for b in order]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker_color=colors,
        error_x=dict(type="data", symmetric=False, array=[h - v for h, v in zip(highs, vals)],
                     arrayminus=[v - lo for v, lo in zip(vals, lows)], color=INK_2, thickness=1.5, width=5),
        text=[fmt_gap(v) for v in vals], textposition="none",
        customdata=[[lo, hi] for lo, hi in zip(lows, highs)],
        hovertemplate="%{y}: %{text}<br>95% range %{customdata[0]:.1f} to %{customdata[1]:.1f}<extra></extra>"))
    # value labels sit beyond the end of each error bar so the two never overlap
    fig.add_trace(go.Scatter(
        x=[lo if v < 0 else hi for v, lo, hi in zip(vals, lows, highs)], y=labels, mode="text",
        text=[("  " + fmt_gap(v) if v >= 0 else fmt_gap(v) + "  ") for v in vals], hoverinfo="skip", showlegend=False, cliponaxis=False,
        textposition=["middle left" if v < 0 else "middle right" for v in vals],
        textfont=dict(color=INK, size=13)))
    fig.add_vline(x=0, line=dict(color=INK_2, width=1.5))
    base_layout(fig, height=300, showlegend=False)
    fig.update_yaxes(autorange="reversed", automargin=True)
    lo, hi = min(vals + lows + [0]), max(vals + highs + [0])
    pad = (hi - lo) * 0.2 or 5
    fig.update_xaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(title=f"HBCU minus other schools, {out_label.lower()} graduation rate (points; "
                           "bars show the 95% range)")
    if "raw" in fg.index and version in fg.index:
        st.markdown(f"**{fair_sentence(fg['raw'], fg[version], outcome, version, ci=(fr['ci_low'][version], fr['ci_high'][version]))}**")
        if "race" in fg.index:
            st.markdown(f"**{race_sentence(fg['race'], fr['ci_low']['race'], fr['ci_high']['race'], outcome)}**")
            st.caption("Because nearly all schools with a majority-Black student body are HBCUs, this version partly compares HBCUs with one another; read it as a sensitivity check, not the main estimate.")
        row = fair[(fair["basis"] == "raw") & (fair["weighting"] == "students") & (fair["outcome"] == outcome)].iloc[0]
        st.caption(f"{int(row['n_hbcu'])} HBCUs and {int(row['n_other'])} other schools with data for every model version. "
                   "The 95% range reflects which schools are in the data, not uncertainty in the model itself; "
                   "see Data & methods.")
        sens = sat_sensitivity_sentence(meta.get("sensitivity", {}).get("sat_impute_without_hbcu"), fair, outcome)
        if sens:
            st.caption(sens + " See Data & methods.")
        flip = sign_disagreement(fair, version, outcome)
        if flip:
            st.caption(flip)
    else:
        st.info("No comparison is available for this selection.")
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

    section("Label counts (firm in every version)",
            f"HBCUs by label, {out_label.lower()} graduation rate, {VERSION_LABELS[version]} version.")
    hb_sel = sel[sel["hbcu"]]
    counts = hb_sel["label"].value_counts()
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        col.metric(lab.capitalize(), int(counts.get(lab, 0)))
    single = hb_sel["label_version"].value_counts()
    st.caption("A firm label means the result holds in every model version we fit. Judged by the "
               f"{VERSION_LABELS[version]} version alone, the counts would be " + " / ".join(str(int(single.get(lab, 0))) for lab in LABELS)
               + " (clearly above / about as expected / clearly below).")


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


REPAY_COLORS = {"makeprog": "#1f5fae", "paidinfull": "#8db6ea", "noprog": "#d9531e", "dfr": "#8d96a3",
                "fbr": "#c5cbd3", "dlnq": "#f0a07a", "dflt": "#a8400f", "discharge": "#e9c3ae"}


def render_repayment(ref, sim):
    statuses = [{"key": r["key"], "label": r["label"], "status": r["status"]}
                for r in meta.get("repayment_statuses", []) if r["key"] in inst.columns]
    if not statuses:
        return
    groups = [(pick, me.to_dict()), ("HBCU median", repayment_group_medians(ref, statuses)),
              ("Similar-expected schools", repayment_group_medians(sim, statuses))]
    fig = go.Figure()
    stacks = [dict(repayment_stack(vals, statuses, NOT_REPORTED if i == 0 else OTHER_NOT_REPORTED))
              for i, (_, vals) in enumerate(groups)]  # the school's own bar says "Not reported"
    for st_ in statuses + [{"key": None, "label": NOT_REPORTED, "status": None},
                           {"key": None, "label": OTHER_NOT_REPORTED, "status": None}]:
        xs = [seg.get(st_["label"], 0.0) for seg in stacks]
        ys = [name for name, _ in groups]
        if not any(x > 0 for x in xs):
            continue
        nr = st_["key"] is None
        fig.add_trace(go.Bar(
            x=xs, y=ys, orientation="h", name=st_["label"],
            marker=dict(color="#f1f3f6" if nr else REPAY_COLORS.get(st_["status"], PEER),
                        line=dict(color=GRID if nr else SURFACE, width=1)),
            text=[f"{x:.0f}%" if x >= 7 else "" for x in xs], textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color=INK_2 if st_["status"] in (None, "paidinfull", "fbr", "dlnq", "discharge")
                          else "white", size=12),
            hovertemplate=f"%{{y}}: {st_['label']} %{{x:.1f}}%<extra></extra>"))
    base_layout(fig, height=300, barmode="stack")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.28, x=0, font_color=INK_2, traceorder="normal"),
                      margin=dict(l=10, r=20, t=10, b=10))
    fig.update_xaxes(range=[0, 100], title="Share of borrowers (%)")
    fig.update_yaxes(autorange="reversed", automargin=True)
    st.markdown("**Borrower status two years into repayment**")
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)
    st.caption("Share of a school's federal borrowers in each status. \"Making progress\" leaves out "
               "paid-in-full, deferment and forbearance, which are shown separately. Federal figures "
               "suppress small groups, so a status a school does not report is drawn in \"Not reported\", "
               "never as 0. For the HBCU and similar-expected bars, each status is the median across schools "
               "that report it, scaled down to 100% if the medians add to more; the leftover is "
               "\"Other / not reported\".")


def render_contributions():
    ct = top_contributions(contrib, me.unitid, outcome, 6, sat_imputed=bool(me.get("sat_imputed", False)))
    if ct.empty:
        return
    section("What moves the expected rate")
    if version != "students":
        st.caption("This breakdown is for the Students version, whichever model version is selected above.")
    ct = ct.iloc[::-1]  # largest on top
    fig = go.Figure(go.Bar(
        x=ct["contribution"], y=ct["label"], orientation="h",
        marker_color=[FOCUS if v >= 0 else REFERENCE for v in ct["contribution"]],
        text=[fmt_gap(v).replace(" pts", "") for v in ct["contribution"]], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: %{text} pts<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK_2, width=1.5))
    base_layout(fig, height=60 + 38 * len(ct), showlegend=False)
    lo, hi = min(ct["contribution"].min(), 0), max(ct["contribution"].max(), 0)
    pad = (hi - lo) * 0.2 or 1
    fig.update_xaxes(range=[lo - pad, hi + pad], title=f"Points, {out_label.lower()} expected rate")
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)
    base = meta.get("contribution_base", {}).get(outcome)
    avg = f" ({base:.1f}%)" if base is not None and not pd.isna(base) else ""
    st.caption("Points added to or subtracted from the cohort-weighted average expected rate" + avg + ", from "
               "the Students model fit to all schools. The cross-validated expected rate shown above can differ slightly. "
               "Blue adds, orange subtracts; the six largest are shown.")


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

    render_contributions()

    sim_ids = similar_expected(pred, inst, me.unitid, version)["unitid"]
    sim, ref = inst[inst["unitid"].isin(sim_ids)], hbcu[hbcu["in_universe"]]
    section("After college", "Federal figures for the same school. The last column is the median of non-HBCU "
            "schools whose expected overall graduation rate is within 5 points of this school's"
            + (f" ({len(sim)} schools)." if len(sim) else "; none are available for this model version."))
    med = lambda df, c, f: f(df[c].median()) if df[c].notna().any() else "—"  # noqa: E731
    rows = []
    for lbl, c, f in [("Median earnings, 10 years after entry", "earnings_10yr", fmt_money),
                      ("Median debt of graduates", "median_debt", fmt_money)]:
        rows.append(f"<tr><td>{lbl}</td><td class='v'>{f(me[c])}</td><td class='m'>{med(ref, c, f)}</td>"
                    f"<td class='m'>{med(sim, c, f)}</td></tr>")
    st.markdown("<div class='score-wrap'><table class='score'><thead><tr><th>Measure</th><th>This school</th>"
                "<th>HBCU median</th><th>Similar-expected schools</th></tr></thead><tbody>"
                + "".join(rows) + "</tbody></table></div>", unsafe_allow_html=True)
    render_repayment(ref, sim)

    with st.expander("See the numbers"):
        _plain(numbers_frame(me.drop(labels="display")))
        mine_all = pred[pred["unitid"] == me.unitid][["version", "outcome", "expected", "actual", "gap", "se",
                                                       "label", "label_version", "expected_clipped"]]
        if mine_all.empty:
            st.caption("No predictions for this school in any model version.")
        else:
            rate = st.column_config.NumberColumn(format="%.1f%%")
            pts = st.column_config.NumberColumn(format="%.1f pts")
            signed = st.column_config.NumberColumn(format="%+.1f pts")
            shown = mine_all.assign(version=mine_all["version"].map(VERSION_LABELS),
                                    outcome=mine_all["outcome"].map(OUTCOME_LABELS))
            _plain(shown.drop(columns="label_version"),
                   column_config={"expected": rate, "actual": rate, "gap": signed, "se": pts})
            st.markdown("**Label in this version alone**")
            st.caption("The label each model version would give by itself, before the check that it holds "
                       "in every version. The label shown elsewhere is the firm one.")
            _plain(shown[["version", "outcome", "label_version"]].rename(
                columns={"label_version": "Label in this version alone"}))


def render_methods():
    years = [int(y) for f in meta["gr_files"] for y in re.findall(r"gr(20\d\d)", f, re.I)]
    latest = max(years) if years else None
    sat_h, sat_all = sat_shares(inst)
    st.markdown(
        "This dashboard compares each school's actual graduation rate with the rate predicted for schools "
        "whose students look like its own. The difference is a description of results, not an explanation "
        "of them.")
    st.info("What this does not show: gaps describe results; they do not say why a school's rate is higher "
            "or lower than expected, and nothing here shows that any school or practice causes an outcome.")

    with st.expander("Where the data comes from"):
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
    with st.expander("Which schools are included"):
        st.markdown("Public and private nonprofit schools that mainly award bachelor's degrees, are currently "
                    "operating, and have a six-year bachelor's cohort of at least 30 students. Two-year HBCUs "
                    "and for-profit schools are out of scope, because their students, missions and graduation "
                    "measures differ too much to compare fairly with four-year schools.")
    with st.expander("Three model versions"):
        st.markdown(
            "Each predicts a school's graduation rate from its students. HBCU status "
            "is never a predictor in the graduation model; it enters only through the SAT fill-in (see "
            "Missing SAT scores below).\n\n"
            "- **Students:** Pell share, part-time share, share aged 25 and over, SAT average, a SAT-estimated "
            "flag, admission rate, enrollment size and public or private control.\n"
            "- **Students + resources:** adds instructional spending per student and endowment per student. "
            "Schools missing finance data drop out of this version.\n"
            "- **Students + race:** adds the share of students of each race and ethnicity. White share is the "
            "baseline category left out. Because nearly all schools with a majority-Black student body are HBCUs, this version partly compares HBCUs with one another; read it as a sensitivity check, not the main estimate.\n\n"
            "Models are weighted by cohort size. The expected rate for each school is a five-fold "
            "cross-validated prediction, so a school is never predicted from its own result, and it is capped "
            "at 0 and 100. The gap is actual minus expected.")
    with st.expander(f"Coefficients and fit, {VERSION_LABELS[version]}, {out_label.lower()}"):
        co = summary[(summary["version"] == version) & (summary["outcome"] == outcome)]
        _plain(pd.DataFrame({"Term": [term_label(t) for t in co["term"]], "Coefficient": co["coef"].values,
                             "Std. error": co["se"].values, "p-value": [fmt_p(x) for x in co["p"]]}),
               column_config={"Coefficient": st.column_config.NumberColumn(format="%.2f"),
                              "Std. error": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Robust (HC1) standard errors. Coefficients describe associations in the data.")
        ft = fit[fit["outcome"] == outcome].copy()
        ft["version"] = ft["version"].map(VERSION_LABELS)
        _plain(ft[["version", "n", "r2", "cv_r2", "resid_sd"]].rename(columns={
            "version": "Version", "n": "Schools", "r2": "R²", "cv_r2": "CV R²",
            "resid_sd": "Miss (pts)"}),
            column_config={"R²": st.column_config.NumberColumn(format="%.2f"),
                           "CV R²": st.column_config.NumberColumn(format="%.2f"),
                           "Miss (pts)": st.column_config.NumberColumn(format="%.1f")})
    with st.expander("How labels are set"):
        st.markdown(
            "For each model version, a school is flagged clearly above or clearly below when its gap is at "
            "least 2 standard errors from zero and at least 3 percentage points. The standard error combines "
            "the school's own sampling noise with the uncertainty in its prediction, but not the error that "
            "comes from choosing one model over another. So a flag has to hold up: the label shown in the "
            "dashboard is firm only if the school gets the same flag, in the same direction, in every model "
            "version it appears in and, for a school whose SAT score was estimated, also under the older "
            "SAT fill-in. If any version or the older fill-in disagrees, the school is about as expected. "
            "A school whose expected rate had to be capped at 0 or 100 is never given a firm label.\n\n"
            "The label each version gives by itself is still available under \"Label in this version alone\" "
            "in the scorecard's \"See the numbers\".")
    with st.expander("Margins of error"):
        st.markdown(
            "Each fair-comparison gap has a 95% range. We resample the HBCUs, and separately the other "
            "schools, 2,000 times, with replacement, and recompute the average gap each time; the range is the "
            "middle 95% of those results. It shows how much the average could move if a different set of "
            "similar schools had been in the data.\n\n"
            "It does not cover everything. Each school's expected rate is held fixed, so the range leaves out "
            "the uncertainty from refitting the model, from the SAT fill-in (see below), from how the model "
            "was chosen, and from anything about students that the data do not measure. A range that includes "
            "zero means the data do not clearly separate the average from zero. It is not evidence that the "
            "true difference is zero, and it says nothing about cause.")
        ci = fair[fair["weighting"] == "students"].copy()
        ci["Basis"] = ci["basis"].map({"raw": "Raw graduation rate", **VERSION_LABELS})
        ci["Group"] = ci["outcome"].map(OUTCOME_LABELS)
        ci["Gap"] = ci["gap"].map(fmt_gap)
        ci["95% range"] = [f"{fmt_bound(lo)} to {fmt_bound(hi)} pts" for lo, hi in
                           zip(ci["ci_low"], ci["ci_high"])]
        st.caption("Average HBCU minus other-school gap, weighted by cohort size:")
        _plain(ci[["Basis", "Group", "Gap", "95% range"]])
    with st.expander("Missing SAT scores"):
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
    with st.expander("Unweighted fair-gap figures"):
        st.markdown("The comparison tab weights each school by its cohort. Counting every school equally gives:")
        uw = fair[fair["weighting"] == "schools"].copy()
        uw["Basis"] = uw["basis"].map({"raw": "Raw graduation rate", **VERSION_LABELS})
        uw["Group"] = uw["outcome"].map(OUTCOME_LABELS)
        uw["Gap"] = uw["gap"].map(fmt_gap)
        _plain(uw[["Basis", "Group", "Gap", "n_hbcu", "n_other"]].rename(columns={"n_hbcu": "HBCUs", "n_other": "Other schools"}))
    with st.expander("Checking our rates"):
        vpath = DATA / "validation.csv"
        text, r = validation_text(pd.read_csv(vpath) if vpath.exists() else None, latest,
                                  ["Howard University", "Morehouse College", "North Carolina A & T State University"])
        st.markdown(text)
        if r is not None:
            _plain(pd.DataFrame({"School": r["name"].values, "Our rate": r["our_rate"].values,
                                 "IPEDS rate": r["ipeds_gba6rtt"].values, "Difference": r["diff"].values}),
                   column_config={c: st.column_config.NumberColumn(format="%.1f")
                                  for c in ["Our rate", "IPEDS rate", "Difference"]})
    with st.expander("After-college measures"):
        st.markdown(repayment_sentence(meta.get("repayment_note"), meta.get("repayment_coverage") or 0)
                    + "Earnings and debt come from the Scorecard. The repayment-status bars show every "
                    "status the Scorecard release carries; many small statuses are suppressed for small "
                    "groups, so only some schools report all of them.")
    with st.expander("HBCUs without an expected rate"):
        ex, miss = hbcu_gaps_listing(inst.assign(name=inst["display"]), pred, version)
        st.markdown(f"HBCUs outside the model, and those in the model but missing data for the "
                    f"{VERSION_LABELS[version]} version, can still be opened on the Scorecard tab.")
        _plain(pd.concat([ex.assign(group="Excluded"), miss.assign(group="Model version")])
               .rename(columns={"name": "School", "reason": "Reason", "group": "Type"})[["School", "Type", "Reason"]])
    with st.expander("Left out on purpose"):
        st.markdown("A residential-life predictor (share of students living on campus) was left out because "
                    "neither source carries that measure for most schools.")


# Tab 3: scorecard
with tab_card:
    render_scorecard()

# Tab 4: data & methods
with tab_about:
    render_methods()
