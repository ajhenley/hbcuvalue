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
