from app_helpers import fair_sentence, fmt_gap, fmt_money, fmt_rate, percentile
import pandas as pd


def test_fair_sentence_reads_naturally():
    assert fair_sentence(-18.0, -2.0, "overall") == (
        "Before adjustment, HBCUs graduate 18 points fewer students than other schools. "
        "After accounting for who enrolls, the gap is 2 points.")
    assert fair_sentence(-18.0, 1.5, "overall").endswith(
        "HBCUs graduate 1.5 points more than expected relative to other schools.")


def test_fair_sentence_other_version():
    s = fair_sentence(-18.0, -2.0, "overall", "resources")
    assert "After accounting for who enrolls and school resources, the gap is 2 points." in s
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
