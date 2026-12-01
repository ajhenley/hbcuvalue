from app_helpers import fair_sentence, hover_html, table_frame, fmt_gap, fmt_money, fmt_rate, percentile
import pandas as pd
import numpy as np


def test_fair_sentence_reads_naturally():
    assert fair_sentence(-18.0, -2.0, "overall") == (
        "Before adjustment, HBCUs' graduation rate is 18 points lower than other schools'. "
        "After accounting for who enrolls, the gap narrows to 2 points.")
    assert fair_sentence(-18.0, 1.5, "overall").endswith(
        "HBCUs graduate at a rate 1.5 points above expected relative to other schools.")
    assert "higher than other schools'" in fair_sentence(4.0, -1.0, "overall")


def test_fair_sentence_other_version():
    s = fair_sentence(-18.0, -2.0, "overall", "resources")
    assert "After accounting for who enrolls and school resources, the gap narrows to 2 points." in s
    s = fair_sentence(-18.0, -2.0, "overall", "race")
    assert "who enrolls and students' race and ethnicity" in s


def test_fair_sentence_pell():
    s = fair_sentence(-19.5, -2.3, "pell")
    assert s.startswith("Before adjustment, HBCUs' Pell graduation rate is 19.5 points lower than other schools'.")
    assert "causes" not in s and "fewer" not in s
    assert fair_sentence(-19.5, 1.7, "pell").endswith(
        "HBCUs' Pell graduation rate is 1.7 points above expected relative to other schools.")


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


def test_table_sorts_clipped_rows_last():
    df = pd.DataFrame({"name": ["Clip", "Low", "High"], "expected": [0.0, 50.0, 40.0],
                       "actual": [30.0, 40.0, 50.0], "gap": [30.0, -10.0, 10.0],
                       "label": ["about as expected", "clearly below", "clearly above"],
                       "expected_clipped": [True, False, False], "n": [50, 200, 300], "hbcu": True})
    assert list(table_frame(df)["School"]) == ["High", "Low", "Clip"]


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


# ---- final-review helpers
from app_helpers import (display_names, entry_years, cohort_text, sign_disagreement, meter_ratio,
                         sat_sensitivity_sentence, numbers_frame, validation_text, sat_shortfall_clause,
                         repayment_sentence)  # noqa: E402


def test_display_names_suffix_state_only_for_duplicates():
    inst = pd.DataFrame({"unitid": [1, 2, 3, 4, 5], "name": ["Lincoln University", "Lincoln University",
                         "Howard University", "Bethel", "Bethel"],
                         "city": ["Jefferson City", "Lincoln University", "Washington", "A", "B"],
                         "state": ["MO", "PA", "DC", "TN", "TN"]}, index=[10, 11, 12, 13, 14])
    d = display_names(inst)
    assert list(d.index) == [10, 11, 12, 13, 14]
    assert list(d) == ["Lincoln University (MO)", "Lincoln University (PA)", "Howard University",
                       "Bethel (A, TN)", "Bethel (B, TN)"]
    assert d.is_unique


def test_display_names_on_real_data_are_unique():
    from pathlib import Path
    inst = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "processed" / "institutions.csv")
    d = display_names(inst)
    assert d.is_unique
    assert d[inst.unitid == 213598].item() == "Lincoln University (PA)"
    assert d[inst.unitid == 131520].item() == "Howard University"


def test_entry_years_and_cohort_text():
    assert entry_years("2021–2023") == "2015–2017"
    assert entry_years("2023") == "2017"
    assert cohort_text("2021–2023") == (
        "IPEDS graduation-rate surveys 2021–2023 (students who entered in fall 2015–2017)")
    assert entry_years("2022-2024") == "2016–2018"


def _fair(students, schools, basis="race", outcome="overall"):
    return pd.DataFrame([dict(basis=basis, outcome=outcome, weighting="students", gap=students),
                         dict(basis=basis, outcome=outcome, weighting="schools", gap=schools),
                         dict(basis="raw", outcome=outcome, weighting="students", gap=-20.0),
                         dict(basis="raw", outcome=outcome, weighting="schools", gap=-25.0)])


def test_sign_disagreement():
    msg = sign_disagreement(_fair(2.0, -0.6), "race", "overall")
    assert msg and "−0.6" in msg and "+2.0" in msg
    assert sign_disagreement(_fair(2.0, 0.9), "race", "overall") is None
    assert sign_disagreement(_fair(-2.0, -0.9), "race", "overall") is None
    assert sign_disagreement(_fair(2.0, 0.0), "race", "overall") is None
    assert sign_disagreement(_fair(2.0, -0.6), "race", "pell") is None  # no rows -> nothing


def test_meter_ratio_handles_zero_expected():
    assert meter_ratio(60.0, 50.0) == 1.2
    assert meter_ratio(30.0, 0.0) == 2.0       # above a zero expected: full bar
    assert meter_ratio(0.0, 0.0) == 1.0
    assert meter_ratio(float("nan"), 50.0) is None


def test_sat_sensitivity_sentence_reads_meta():
    sens = [dict(basis="students", outcome="overall", weighting="students", gap=-5.54, n_hbcu=78, n_other=1411),
            dict(basis="students", outcome="overall", weighting="schools", gap=-7.03, n_hbcu=78, n_other=1411),
            dict(basis="students", outcome="pell", weighting="students", gap=-4.33, n_hbcu=77, n_other=1370)]
    fair = pd.DataFrame([dict(basis="students", outcome="overall", weighting="students", gap=-3.92),
                         dict(basis="students", outcome="pell", weighting="students", gap=-2.33)])
    s = sat_sensitivity_sentence(sens, fair, "overall")
    assert "older SAT fill-in (without HBCU status)" in s and "−5.5" in s and "−3.9" in s
    assert "−4.3" in sat_sensitivity_sentence(sens, fair, "pell")
    assert sat_sensitivity_sentence([], fair, "overall") is None


def test_numbers_frame_formats_values():
    me = pd.Series({"unitid": 1, "name": "A", "hbcu": True, "in_universe": True, "pell_share": 0.6419,
                    "adm_rate": 0.5, "race_black": 0.9, "sat": 938.0, "sat_imputed": False, "ugds": 6124.0,
                    "log_ugds": 8.72, "instr_per_fte": 7254.0, "earnings_10yr": 41266.0,
                    "median_debt": float("nan"), "repayment_rate": 3.89, "grad_rate": 27.83, "grad_n": 3910.0,
                    "excluded_reason": float("nan")})
    f = numbers_frame(me).set_index("Field")["Value"]
    assert "hbcu" not in f.index and "in_universe" not in f.index
    assert f["pell_share"] == "64.2%" and f["adm_rate"] == "50.0%" and f["race_black"] == "90.0%"
    assert f["instr_per_fte"] == "$7,254" and f["earnings_10yr"] == "$41,266" and f["median_debt"] == "—"
    assert f["repayment_rate"] == "3.9%" and f["grad_rate"] == "27.8%"
    assert f["sat"] == "938" and f["ugds"] == "6,124" and f["grad_n"] == "3,910"
    assert f["excluded_reason"] == "—" and f["sat_imputed"] == "No"


def test_validation_text_and_missing_file():
    v = pd.DataFrame({"name": ["A", "B"], "our_rate": [60.0, 50.0], "ipeds_gba6rtt": [60.0, 50.0],
                      "diff": [0.4, -0.2]})
    t, rows = validation_text(v, 2023, ["A"])
    assert "single latest" in t and "2023" in t and "whole numbers" in t and "pool" not in t
    assert list(rows["name"]) == ["A"]
    t, rows = validation_text(None, 2023, ["A"])
    assert "not available" in t and rows is None


def test_meta_none_guards():
    assert sat_shortfall_clause(None) == ""
    assert "79 points below" in sat_shortfall_clause(-78.8)
    assert repayment_sentence(None, 0.0) == ""
    assert "Coverage: 93%" in repayment_sentence("Share repaying.", 0.928)


# --- critique pass ---
from app_helpers import (NOT_REPORTED, TERM_LABELS, fmt_p, race_sentence, repayment_group_medians,
                         repayment_stack, term_label, top_contributions)

STATUSES = [{"key": "repay_makeprog", "label": "Making progress"},
            {"key": "repay_paidinfull", "label": "Paid in full"},
            {"key": "repay_noprog", "label": "Not making progress"}]


def test_fair_sentence_with_ci_shortfall():
    s = fair_sentence(-27.3, -3.92, "overall", ci=(-5.91, -1.99))
    assert s.endswith("the gap narrows to 3.9 points (95% range 2.0 to 5.9).")


def test_fair_sentence_with_ci_above_and_nan_ci():
    s = fair_sentence(-18.0, 1.5, "overall", ci=(-0.03, 3.0))
    assert "1.5 points above expected (95% range −0.03 to 3.0) relative to other schools." in s
    assert fair_sentence(-18.0, -2.0, "overall", ci=(float("nan"), float("nan"))) == fair_sentence(-18.0, -2.0, "overall")


def test_race_sentence_includes_zero():
    s = race_sentence(2.16, -0.03, 4.19)
    assert s == ("Adding students' race and ethnicity to the model, HBCUs graduate at a rate 2.2 points above "
                 "expected (95% range −0.03 to 4.2), which is not clearly different from zero.")


def test_race_sentence_excludes_zero_and_pell_and_negative():
    s = race_sentence(3.0, 1.0, 5.0)
    assert "not clearly" not in s and s.endswith("(95% range 1.0 to 5.0).")
    p = race_sentence(-2.0, -4.0, 0.5, "pell")
    assert "HBCUs' Pell graduation rate is 2 points below expected (95% range −4.0 to 0.5)" in p
    assert "not clearly different from zero" in p and "which is not clearly" in p
    assert "cause" not in s and "because" not in s


def test_term_labels_and_p_format():
    assert TERM_LABELS["pell_share"] == "Pell share" and TERM_LABELS["const"] == "Intercept"
    assert term_label("sat_imputed") == "SAT estimated (flag)"
    assert term_label("log_ugds") == "Undergraduate enrollment (log)"
    assert term_label("race_black") != "race_black" and term_label("mystery") == "mystery"
    assert fmt_p(0.0) == "<0.001" and fmt_p(0.00049) == "<0.001"
    assert fmt_p(0.0234) == "0.023" and fmt_p(float("nan")) == "—"


def test_repayment_stack_nan_is_not_reported():
    segs = repayment_stack({"repay_makeprog": 60.0, "repay_paidinfull": float("nan"), "repay_noprog": 10.0},
                           STATUSES)
    assert segs[0] == ("Making progress", 60.0) and segs[1] == ("Not making progress", 10.0)
    assert segs[-1][0] == NOT_REPORTED and abs(segs[-1][1] - 30.0) < 1e-9
    assert all(k != "Paid in full" for k, _ in segs)  # suppressed is never drawn as 0
    assert abs(sum(v for _, v in segs) - 100) < 1e-9


def test_repayment_stack_all_missing_and_overshoot():
    segs = repayment_stack({}, STATUSES)
    assert segs == [(NOT_REPORTED, 100.0)]
    segs = repayment_stack({"repay_makeprog": 80.0, "repay_paidinfull": 40.0}, STATUSES)
    assert abs(sum(v for _, v in segs) - 100) < 1e-9 and segs[-1][1] == 0.0


def test_repayment_group_medians_skip_suppressed():
    df = pd.DataFrame({"repay_makeprog": [50.0, 70.0, np.nan], "repay_paidinfull": [np.nan] * 3,
                       "repay_noprog": [10.0, np.nan, np.nan]})
    m = repayment_group_medians(df, STATUSES)
    assert m["repay_makeprog"] == 60.0 and m["repay_noprog"] == 10.0 and np.isnan(m["repay_paidinfull"])


def test_top_contributions_largest_by_magnitude():
    c = pd.DataFrame({"unitid": [1] * 8 + [2], "outcome": ["overall"] * 9,
                      "term": ["pell_share", "private", "adm_rate", "sat", "sat_imputed", "log_ugds",
                               "age25_share", "parttime_share", "pell_share"],
                      "contribution": [-5.0, 3.6, 2.2, 0.06, -0.05, 0.5, 1.6, -1.7, 9.0]})
    t = top_contributions(c, 1, "overall")
    assert list(t["term"]) == ["pell_share", "private", "adm_rate", "parttime_share", "age25_share", "log_ugds"]
    assert t["label"].iloc[0] == "Pell share"
    assert top_contributions(c, 3, "overall").empty and top_contributions(c, 1, "pell").empty


def test_bound_formatting_small_values():
    from app_helpers import fmt_bound
    assert fmt_bound(-0.03) == "−0.03" and fmt_bound(0.04) == "0.04"
    assert fmt_bound(0.0) == "0.0" and fmt_bound(-0.06) == "−0.1" and fmt_bound(4.19) == "4.2"
    assert "−0.0 " not in race_sentence(2.16, -0.03, 4.19)


def test_repayment_stack_custom_leftover_label():
    from app_helpers import OTHER_NOT_REPORTED
    segs = repayment_stack({"repay_makeprog": 60.0}, STATUSES, leftover=OTHER_NOT_REPORTED)
    assert segs[-1] == (OTHER_NOT_REPORTED, 40.0)
    assert repayment_stack({"repay_makeprog": 60.0}, STATUSES)[-1][0] == NOT_REPORTED


def test_top_contributions_labels_estimated_sat():
    c = pd.DataFrame({"unitid": [1, 1], "outcome": ["overall"] * 2, "term": ["sat", "pell_share"],
                      "contribution": [-16.0, 1.0]})
    assert top_contributions(c, 1, "overall", sat_imputed=True)["label"].iloc[0] == "SAT average (estimated)"
    assert top_contributions(c, 1, "overall")["label"].iloc[0] == "SAT average"
