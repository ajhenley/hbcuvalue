from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def run(school=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    if school:
        at.query_params["school"] = school
    at.run()
    assert not at.exception, at.exception
    return at


def test_default_howard_has_four_tabs():
    at = run()
    assert len(at.tabs) == 4
    assert at.selectbox[0].value == "Howard University"


def test_excluded_hbcu_still_loads():
    inst = pd.read_csv(PROC / "institutions.csv")
    name = inst[inst.hbcu & ~inst.in_universe].iloc[0]["name"]
    at = run(name)
    assert at.selectbox[0].value == name


def test_hbcu_missing_from_resources_loads():
    inst = pd.read_csv(PROC / "institutions.csv")
    p = pd.read_csv(PROC / "predictions.csv")
    p = p[p.outcome == "overall"]
    ids = set(p[p.version == "students"].unitid) - set(p[p.version == "resources"].unitid)
    ids &= set(inst[inst.hbcu].unitid)
    assert ids
    name = inst[inst.unitid == sorted(ids)[0]].iloc[0]["name"]
    at = run(name)
    at.radio[0].set_value("resources").run()
    assert not at.exception, at.exception


def test_pell_toggle_runs():
    at = run()
    at.session_state["outcome"] = "pell"
    at.run()
    assert not at.exception, at.exception


def _tab_text(at, i):
    return " ".join(m.value for m in at.tabs[i].markdown)


def test_scorecard_shows_dash_for_missing_pell():
    inst = pd.read_csv(PROC / "institutions.csv")
    name = inst[inst.hbcu & inst.in_universe & inst.pell_rate.isna()].iloc[0]["name"]
    at = run(name)
    text = _tab_text(at, 2)
    assert "<div class='meter-value'>—</div>" in text
    assert not any("nan" in m.value.lower().split() for m in at.tabs[2].markdown)


def test_scorecard_info_when_missing_from_resources():
    inst = pd.read_csv(PROC / "institutions.csv")
    p = pd.read_csv(PROC / "predictions.csv")
    p = p[p.outcome == "overall"]
    ids = (set(p[p.version == "students"].unitid) - set(p[p.version == "resources"].unitid)) & set(
        inst[inst.hbcu].unitid)
    name = inst[inst.unitid == sorted(ids)[0]].iloc[0]["name"]
    at = run(name)
    at.radio[0].set_value("resources").run()
    assert not at.exception, at.exception
    assert any("no expected rate here" in i.value for i in at.tabs[2].info)
    assert "expected</small>" not in _tab_text(at, 2)


def test_scorecard_excluded_hbcu_shows_reason():
    inst = pd.read_csv(PROC / "institutions.csv")
    row = inst[inst.hbcu & ~inst.in_universe].iloc[0]
    at = run(row["name"])
    assert any(row["excluded_reason"] in i.value for i in at.tabs[2].info)


def test_methods_tab_content():
    at = run()
    text = _tab_text(at, 3)
    assert "plus HBCU status" in text and "GBA6RTT" in text and "never given a firm label" in text
    assert any("causes an outcome" in i.value for i in at.tabs[3].info)  # caveat sits outside the expanders
    assert "Intercept" in " ".join(str(v) for v in at.tabs[3].dataframe[0].value["Term"])
    assert len(at.tabs[3].expander) >= 8


def test_duplicate_name_hbcu_reachable_by_display_name():
    at = run("Lincoln University (PA)")
    assert at.selectbox[0].value == "Lincoln University (PA)"
    assert "Lincoln University (MO)" in at.selectbox[0].options
    text = _tab_text(at, 2)
    assert "<h1>Lincoln University (PA)</h1>" in text and ", PA." in text
    names = list(at.tabs[0].dataframe[0].value["School"])
    assert "Lincoln University (PA)" in names and "Lincoln University" not in names


def test_unknown_school_falls_back_with_note():
    at = run("No Such College")
    assert at.selectbox[0].value == "Howard University"
    assert any("School not found; showing Howard University" in i.value for i in at.sidebar.info)


def test_methods_copy_is_accurate():
    at = run()
    text = _tab_text(at, 3)
    assert "never sees which schools" not in text and "HBCU status is never a predictor" in text
    assert "fall 2015–2017" in text and "surveys 2021–2023" in text
    assert "SAT-estimated flag" in text and "pooled rate" not in text and "whole numbers" in text
    assert "None" not in text.split()


def test_fair_tab_shows_sat_sensitivity():
    at = run()
    caps = " ".join(c.value for c in at.tabs[1].caption)
    assert "older SAT fill-in (without HBCU status)" in caps and "−5.5" in caps


def test_tab_one_renamed():
    at = run()
    assert at.tabs[0].label == "Expected vs. actual"
    assert "Expected vs. actual graduation rates" in _tab_text(at, 0)


def test_fair_tab_headlines_ci_and_label_caption():
    at = run()
    text = _tab_text(at, 1)
    assert "95% range" in text and "not clearly different from zero" in text
    assert "Adding students' race and ethnicity to the model" in text
    caps = " ".join(c.value for c in at.tabs[1].caption)
    p = pd.read_csv(PROC / "predictions.csv")
    h = p[(p.version == "students") & (p.outcome == "overall") & p.unitid.isin(
        pd.read_csv(PROC / "institutions.csv").query("hbcu").unitid)]
    vc = h.label_version.value_counts()
    nums = " / ".join(str(int(vc.get(k, 0))) for k in ("clearly above", "about as expected", "clearly below"))
    assert "holds in every model version" in caps and nums in caps
    assert [m.label for m in at.tabs[1].metric] == ["Clearly above", "About as expected", "Clearly below"]


def test_scorecard_new_sections():
    at = run()
    text = _tab_text(at, 2)
    assert "What moves the expected rate" in text and "Borrower status two years into repayment" in text
    assert "Borrowers making repayment progress" not in text
    caps = " ".join(c.value for c in at.tabs[2].caption)
    assert "Points added to or subtracted" in caps and "never as 0" in caps
    assert "Students version" not in caps
    assert at.tabs[2].expander[0].markdown and "Label in this version alone" in " ".join(
        m.value for m in at.tabs[2].expander[0].markdown)


def test_scorecard_non_students_version_notes_contributions():
    at = run()
    at.radio[0].set_value("resources").run()
    assert not at.exception, at.exception
    assert "This breakdown is for the Students version" in " ".join(c.value for c in at.tabs[2].caption)


def test_scorecard_suppressed_repayment_and_pell_run():
    inst = pd.read_csv(PROC / "institutions.csv")
    h = inst[inst.hbcu & inst.in_universe]
    rcols = [c for c in inst.columns if c.startswith("repay_")]
    name = h[h[rcols].isna().any(axis=1)].iloc[0]["name"]
    at = run(name)
    at.session_state["outcome"] = "pell"
    at.run()
    assert not at.exception, at.exception


def test_scorecard_without_contributions_shows_nothing():
    inst = pd.read_csv(PROC / "institutions.csv")
    c = pd.read_csv(PROC / "contributions.csv")
    miss = inst[inst.hbcu & inst.in_universe & ~inst.unitid.isin(c.unitid)]
    name = (miss if len(miss) else inst[inst.hbcu & ~inst.in_universe]).iloc[0]["name"]
    at = run(name)
    assert "What moves the expected rate" not in _tab_text(at, 2)


def test_fix_pass_copy():
    at = run()
    caps = " ".join(c.value for c in at.tabs[1].caption)
    assert "sensitivity check, not the main estimate" in caps
    assert "Judged by the Students version alone" in caps
    assert "Label counts (firm in every version)" in _tab_text(at, 1)
    assert "which is not clearly different from zero" in _tab_text(at, 1)
    assert "−0.03 to 4.2" in _tab_text(at, 1)
    sc = " ".join(c.value for c in at.tabs[2].caption)
    assert "cohort-weighted average expected rate (65.1%)" in sc and "Other / not reported" in sc
    assert "sensitivity check, not the main estimate" in " ".join(m.value for m in at.tabs[3].expander[2].markdown)
