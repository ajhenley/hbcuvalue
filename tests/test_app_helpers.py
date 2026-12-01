from app_helpers import fair_sentence, hover_html, table_frame, fmt_gap, fmt_money, fmt_rate, percentile
import pandas as pd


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
