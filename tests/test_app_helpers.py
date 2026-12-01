from app_helpers import fair_sentence, hover_html, table_frame, fmt_gap, fmt_money, fmt_rate, percentile
import pandas as pd
import numpy as np


def test_fair_sentence_reads_naturally():
    assert fair_sentence(-18.0, -2.0, "overall") == (
        "Before adjustment, HBCUs graduate 18 points fewer students than other schools. "
        "After accounting for who enrolls, the gap narrows to 2 points.")
    assert fair_sentence(-18.0, 1.5, "overall").endswith(
        "HBCUs graduate 1.5 points more than expected relative to other schools.")


def test_fair_sentence_other_version():
    s = fair_sentence(-18.0, -2.0, "overall", "resources")
    assert "After accounting for who enrolls and school resources, the gap narrows to 2 points." in s
    s = fair_sentence(-18.0, -2.0, "overall", "race")
    assert "who enrolls and students' race and ethnicity" in s


def test_fair_sentence_pell():
    s = fair_sentence(-19.5, -2.3, "pell")
    assert "graduate 19.5 points fewer Pell students than other schools" in s
    assert "causes" not in s


def test_formatters_handle_nan():
    assert fmt_rate(float("nan")) == "—" and fmt_gap(float("nan")) == "—"
    assert fmt_gap(4.24) == "+4.2 pts" and fmt_gap(-3.1) == "−3.1 pts"
    assert fmt_rate(62.2) == "62%" and fmt_money(41200) == "$41,200"
    assert fmt_money(float("nan")) == "—"


def test_percentile():
    s = pd.Series([1, 2, 3, 4, 5.0])
    assert percentile(s, 5) == 1.0
    assert percentile(s, 1) == 0.0
    assert percentile(s, float("nan")) is None


def test_fair_sentence_widens():
    s = fair_sentence(-2.0, -5.0, "overall")
    assert s.endswith("After accounting for who enrolls, the gap widens to 5 points.")


def test_hover_dash_and_table_numeric_for_nan():
    nan = float("nan")
    df = pd.DataFrame({"name": ["A"], "expected": [nan], "actual": [nan], "gap": [nan],
                       "label": ["about as expected"], "expected_clipped": [False], "n": [nan]})
    h = hover_html(df)[0]
    assert "nan" not in h and "Expected: —" in h and "Gap: —" in h
    t = table_frame(df.assign(hbcu=True))
    for c in ["Expected", "Actual", "Gap", "Cohort size"]:
        assert pd.api.types.is_float_dtype(t[c]) and pd.isna(t.loc[0, c])
    assert t.loc[0, "Note"] == ""


def test_clipped_rows_are_marked():
    df = pd.DataFrame({"name": ["A", "B"], "expected": [100.0, 50.0], "actual": [90.0, 50.0],
                       "gap": [-10.0, 0.0], "label": ["about as expected"] * 2,
                       "expected_clipped": [True, False], "n": [100, 200], "hbcu": [True, True]})
    h = hover_html(df)
    assert "capped at 0–100" in h[0] and "capped" not in h[1]
    t = table_frame(df).set_index("School")
    assert t.loc["A", "Note"] == "capped at 0–100" and t.loc["B", "Note"] == ""
    t = table_frame(df)
    assert list(t["Gap"]) == [0.0, -10.0]  # sorted by gap, numeric


# ---- Task 7 helpers
from app_helpers import (similar_expected, validation_summary, hbcu_gaps_listing, sat_shares,
                         enrolls_rows)  # noqa: E402


def _toy():
    inst = pd.DataFrame({"unitid": [1, 2, 3, 4, 5, 6], "hbcu": [True, True, False, False, False, False]})
    rows = []
    for u, e in [(1, 50), (2, 52), (3, 53), (4, 44), (5, 55), (6, 56)]:
        rows.append(dict(unitid=u, version="students", outcome="overall", expected=e))
        rows.append(dict(unitid=u, version="resources", outcome="overall", expected=e + 20))
        rows.append(dict(unitid=u, version="students", outcome="pell", expected=e + 30))
    return pd.DataFrame(rows), inst


def test_similar_expected_excludes_hbcus_and_self():
    preds, inst = _toy()
    out = similar_expected(preds, inst, unitid=1, version="students")
    assert set(out.unitid) == {3, 5}  # 2 is an HBCU, 4 and 6 are outside +/-5
    assert 1 not in set(out.unitid) and not out.merge(inst).hbcu.any()
    assert (out.expected.sub(50).abs() <= 5).all()
    assert set(similar_expected(preds, inst, 1, "students", band=1).unitid) == set()


def test_similar_expected_missing_school_is_empty():
    preds, inst = _toy()
    out = similar_expected(preds[preds.unitid != 1], inst, 1, "students")
    assert out.empty


def test_validation_summary():
    v = pd.DataFrame({"unitid": [1, 2, 3], "name": ["Howard University", "Other", "Morehouse College"],
                      "our_rate": [60, 50, 70], "ipeds_gba6rtt": [60.4, 52.5, 70.0],
                      "diff": [-0.4, -2.5, 0.0]})
    v = pd.concat([v, pd.DataFrame({"unitid": [4], "name": ["No rate"], "our_rate": [50.0],
                                    "ipeds_gba6rtt": [np.nan], "diff": [np.nan]})], ignore_index=True)
    s = validation_summary(v, ["Howard University", "Morehouse College", "Absent"])
    assert s["n"] == 3 and s["no_rate"] == 1 and s["max_abs"] == 2.5 and s["within_1"] == 2
    assert list(s["rows"]["name"]) == ["Howard University", "Morehouse College"]


def test_hbcu_gaps_listing_reasons():
    inst = pd.DataFrame({"unitid": [1, 2, 3, 4], "name": ["A", "B", "C", "D"], "hbcu": [True, True, True, False],
                         "in_universe": [True, True, False, True],
                         "excluded_reason": ["", "", "tiny cohort", ""]})
    pred = pd.DataFrame({"unitid": [1], "version": ["students"], "outcome": ["overall"]})
    ex, miss = hbcu_gaps_listing(inst, pred, "students")
    assert list(ex["name"]) == ["C"] and list(ex["reason"]) == ["tiny cohort"]
    assert list(miss["name"]) == ["B"] and list(miss["reason"]) == ["missing data for this model version"]


def test_sat_shares():
    inst = pd.DataFrame({"hbcu": [True, True, False, False], "in_universe": [True, True, True, False],
                         "sat_imputed": [True, False, False, True]})
    assert sat_shares(inst) == (0.5, 1 / 3)


def test_enrolls_rows_marks_estimated_sat_and_nan():
    universe = pd.DataFrame({"pell_share": [0.2, 0.4, 0.6, 0.8], "sat": [900.0, 1000, 1100, 1200],
                             "sat_imputed": [False] * 4,
                             "parttime_share": [.1] * 4, "age25_share": [.1] * 4, "adm_rate": [.5] * 4,
                             "ugds": [1000.0] * 4})
    me = pd.Series({"pell_share": 0.8, "sat": 1000.0, "sat_imputed": True, "parttime_share": .1,
                    "age25_share": .1, "adm_rate": .5, "ugds": 1000.0})
    rows = {r["label"]: r for r in enrolls_rows(me, universe)}
    assert rows["Share receiving Pell grants"]["value"] == "80%"
    assert rows["Share receiving Pell grants"]["percentile"] == 1.0
    assert rows["SAT average (estimated)"]["value"] == "1,000"
    me2 = me.copy(); me2["pell_share"] = float("nan")
    assert {r["label"]: r for r in enrolls_rows(me2, universe)}["Share receiving Pell grants"]["value"] == "—"
