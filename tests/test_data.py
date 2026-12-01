import numpy as np
import pandas as pd
import pytest

from conftest import (CLOSED_ID, FORPROFIT_ID, HBCU_ID, NOENDOW_ID, OPEN_ID, PRIVATE_ID,
                      SUPPRESSED_ID, TWOYEAR_ID, with_grad)
from pipeline.data import (GR_CODES, REPAY_STATUSES, apply_universe, pool_grad, repayment_breakdown,
                           repayment_status_columns, scorecard_features)


def test_features_parse_suppressed_as_nan(scorecard_raw):
    f = scorecard_features(scorecard_raw)
    assert f.loc[f.unitid == SUPPRESSED_ID, "earnings_10yr"].isna().all()
    assert f.loc[f.unitid == SUPPRESSED_ID, "median_debt"].isna().all()


def test_open_admission_counts_as_one(scorecard_raw):
    f = scorecard_features(scorecard_raw)
    assert f.loc[f.unitid == OPEN_ID, "adm_rate"].item() == 1.0
    assert f.loc[f.unitid == HBCU_ID, "adm_rate"].item() == pytest.approx(0.6)


def test_per_fte_and_log_size(scorecard_raw):
    f = scorecard_features(scorecard_raw).set_index("unitid")
    r = scorecard_raw.set_index("UNITID").loc[HBCU_ID]
    assert f.loc[HBCU_ID, "endow_per_fte"] == pytest.approx(r.ENDOWBEGIN / (r.UGDS + r.GRADS))
    assert f.loc[HBCU_ID, "log_ugds"] == pytest.approx(np.log(r.UGDS))
    assert np.isnan(f.loc[NOENDOW_ID, "endow_per_fte"])


def test_private_flag_control_label_and_raw_sat(scorecard_raw):
    f = scorecard_features(scorecard_raw).set_index("unitid")
    assert f.loc[PRIVATE_ID, "private"] == 1 and f.loc[HBCU_ID, "private"] == 0
    assert f.loc[PRIVATE_ID, "control"] == "Private nonprofit"
    assert f.loc[HBCU_ID, "hbcu"] and not f.loc[PRIVATE_ID, "hbcu"]
    assert f.loc[HBCU_ID, "sat"] == 1000 and np.isnan(f.loc[OPEN_ID, "sat"])
    assert "sat_imputed" not in f.columns


def test_universe_excludes_forprofit_2yr_closed(scorecard_raw):
    u = apply_universe(with_grad(scorecard_features(scorecard_raw), n=100))
    assert set(u.loc[u.in_universe, "unitid"]).isdisjoint({FORPROFIT_ID, TWOYEAR_ID, CLOSED_ID})
    assert set(u.unitid).isdisjoint({FORPROFIT_ID, TWOYEAR_ID, CLOSED_ID})  # none are HBCUs: dropped
    assert {HBCU_ID, PRIVATE_ID} <= set(u.loc[u.in_universe, "unitid"])


def test_excluded_reasons(scorecard_raw):
    f = with_grad(scorecard_features(scorecard_raw), n=100)
    f.loc[f.unitid.isin([FORPROFIT_ID, TWOYEAR_ID, CLOSED_ID, OPEN_ID]), "hbcu"] = True
    f.loc[f.unitid == OPEN_ID, "grad_n"] = np.nan
    u = apply_universe(f).set_index("unitid")
    assert u.loc[FORPROFIT_ID, "excluded_reason"] == "for-profit"
    assert u.loc[TWOYEAR_ID, "excluded_reason"] == "not a 4-year bachelor's institution"
    assert u.loc[CLOSED_ID, "excluded_reason"] == "not currently operating"
    assert u.loc[HBCU_ID, "excluded_reason"] == ""
    assert u.loc[OPEN_ID, "excluded_reason"] == "no graduation-rate data"
    assert not u.loc[OPEN_ID, "in_universe"]


def test_small_cohort_hbcu_kept_with_reason(scorecard_raw):
    df = with_grad(scorecard_features(scorecard_raw), n=100)
    df.loc[df.unitid == HBCU_ID, "grad_n"] = 12
    u = apply_universe(df).set_index("unitid")
    assert not u.loc[HBCU_ID, "in_universe"]
    assert "cohort" in u.loc[HBCU_ID, "excluded_reason"]
    assert u.loc[HBCU_ID, "excluded_reason"] == "6-year cohort under 30"


def gr_frame(uid, cohort, done):
    c = GR_CODES
    return pd.DataFrame({"UNITID": [uid, uid, uid],
                         c["gr_type_col"]: [c["gr_cohort"], c["gr_done"], 99],
                         c["gr_count_col"]: [cohort, done, 7]})


def pell_frame(uid, cohort, done):
    c = GR_CODES
    return pd.DataFrame({"UNITID": [uid, uid], c["pell_type_col"]: [c["pell_bach"], 99],
                         c["pell_cohort_col"]: [cohort, 5], c["pell_done_col"]: [done, 5]})


def test_pooled_rate_is_count_weighted():
    gr = {2022: gr_frame(uid=1, cohort=100, done=50),
          2023: gr_frame(uid=1, cohort=300, done=240),
          2024: gr_frame(uid=1, cohort=100, done=60)}
    out, label = pool_grad(gr, {}, years=3)
    assert out.set_index("unitid").loc[1, "grad_rate"] == pytest.approx(350 / 500 * 100)
    assert out.set_index("unitid").loc[1, "grad_n"] == 500
    assert label == "2022\u20132024"


def test_uses_three_most_recent_years_only():
    gr = {y: gr_frame(uid=1, cohort=100, done=10 if y == 2020 else 50) for y in [2020, 2021, 2022, 2023]}
    out, label = pool_grad(gr, {}, years=3)
    assert out.grad_rate.item() == pytest.approx(50.0) and label == "2021\u20132023"


def test_small_pell_cohort_gives_nan_rate():
    out, _ = pool_grad({2024: gr_frame(1, 200, 100)}, {2024: pell_frame(1, cohort=20, done=10)}, years=1)
    assert out.pell_rate.isna().item() and out.pell_n.item() == 20


def test_pell_rate_pooled_when_cohort_large_enough():
    out, _ = pool_grad({2024: gr_frame(1, 200, 100)}, {2024: pell_frame(1, cohort=40, done=10)}, years=1)
    assert out.pell_rate.item() == pytest.approx(25.0)


def test_school_without_pell_row_keeps_overall_and_nan_pell():
    out, _ = pool_grad({2024: gr_frame(1, 200, 100)}, {}, years=1)
    assert out.grad_rate.item() == pytest.approx(50.0) and out.pell_rate.isna().item()


def test_school_in_only_two_of_three_years_pools_those_two():
    gr = {2022: gr_frame(1, 100, 50), 2023: pd.concat([gr_frame(1, 100, 50), gr_frame(2, 200, 100)]),
          2024: pd.concat([gr_frame(1, 100, 50), gr_frame(2, 200, 160)])}
    out, _ = pool_grad(gr, {}, years=3)
    r = out.set_index("unitid")
    assert r.loc[2, "grad_n"] == 400 and r.loc[2, "grad_rate"] == pytest.approx(65.0)
    assert r.loc[1, "grad_n"] == 300


def test_missing_completer_row_counts_as_zero():
    no_done = gr_frame(1, 100, 0)
    no_done = no_done[no_done[GR_CODES["gr_type_col"]] != GR_CODES["gr_done"]]
    out, _ = pool_grad({2023: gr_frame(1, 100, 50), 2024: no_done}, {}, years=2)
    assert out.grad_n.item() == 200 and out.grad_rate.item() == pytest.approx(25.0)
    out, _ = pool_grad({2024: no_done}, {}, years=1)
    assert out.grad_rate.item() == pytest.approx(0.0)


def test_pell_pooled_over_three_years():
    gr = {y: gr_frame(1, 100, 50) for y in (2022, 2023, 2024)}
    pell = {2022: pell_frame(1, 40, 10), 2023: pell_frame(1, 60, 30), 2024: pell_frame(1, 100, 50)}
    out, _ = pool_grad(gr, pell, years=3)
    assert out.pell_n.item() == 200 and out.pell_rate.item() == pytest.approx(45.0)


def test_pell_years_follow_gr_selection_and_missing_years_add_nothing():
    gr = {y: gr_frame(1, 100, 50) for y in (2021, 2022, 2023, 2024)}
    pell = {2021: pell_frame(1, 500, 0), 2023: pell_frame(1, 40, 20), 2024: pell_frame(1, 60, 30)}
    out, _ = pool_grad(gr, pell, years=3)  # uses 2022-2024; 2021 ignored, 2022 absent
    assert out.pell_n.item() == 100 and out.pell_rate.item() == pytest.approx(50.0)


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        pool_grad({}, {})
    with pytest.raises(ValueError):
        pool_grad({2024: gr_frame(1, 100, 50)}, {}, years=0)


def test_repayment_column_is_a_parameter_in_points(scorecard_raw):
    sc = scorecard_raw.assign(BBRR2_FED_UG_MAKEPROG="0.25")
    sc.loc[sc.UNITID == SUPPRESSED_ID, "BBRR2_FED_UG_MAKEPROG"] = "PS"
    f = scorecard_features(sc, repayment_col="BBRR2_FED_UG_MAKEPROG").set_index("unitid")
    assert f.loc[HBCU_ID, "repayment_rate"] == pytest.approx(25.0)
    assert np.isnan(f.loc[SUPPRESSED_ID, "repayment_rate"])
    assert scorecard_features(sc)["repayment_rate"].isna().all()   # no column chosen -> NaN


def test_four_year_not_mainly_bachelors_reasons(scorecard_raw):
    f = with_grad(scorecard_features(scorecard_raw), n=100)
    f.loc[f.unitid == PRIVATE_ID, ["preddeg", "hbcu"]] = [2, True]   # ICLEVEL 1, mostly associate's
    f.loc[f.unitid == NOENDOW_ID, ["preddeg", "hbcu"]] = [4, True]   # ICLEVEL 1, mostly graduate
    f.loc[f.unitid == TWOYEAR_ID, "hbcu"] = True                     # ICLEVEL 2
    f.loc[f.unitid == SUPPRESSED_ID, ["preddeg", "hbcu"]] = [1, True]  # ICLEVEL 1, certificates
    u = apply_universe(f).set_index("unitid")
    assert u.loc[PRIVATE_ID, "excluded_reason"] == "mainly awards associate's degrees (IPEDS)"
    assert u.loc[NOENDOW_ID, "excluded_reason"] == "mainly awards graduate degrees (IPEDS)"
    assert u.loc[TWOYEAR_ID, "excluded_reason"] == "not a 4-year bachelor's institution"
    assert u.loc[SUPPRESSED_ID, "excluded_reason"] == "mainly awards certificates (IPEDS)"


def test_unclassified_or_missing_preddeg_gets_neutral_reason(scorecard_raw):
    f = with_grad(scorecard_features(scorecard_raw), n=100)
    f.loc[f.unitid == PRIVATE_ID, ["preddeg", "hbcu"]] = [0, True]
    f.loc[f.unitid == NOENDOW_ID, ["preddeg", "hbcu"]] = [np.nan, True]
    u = apply_universe(f).set_index("unitid")
    for uid in (PRIVATE_ID, NOENDOW_ID):
        assert u.loc[uid, "excluded_reason"] == "not mainly a bachelor's-granting institution (IPEDS)"


STATUS_CODES = ["DFLT", "DLNQ", "FBR", "DFR", "NOPROG", "MAKEPROG", "PAIDINFULL", "DISCHARGE"]


def test_repayment_status_columns_match_the_chosen_cohort():
    cols = (["UNITID"] + [f"BBRR2_FED_UG_{s}" for s in STATUS_CODES]
            + [f"BBRR2_FED_UG_{s}_SUPP" for s in STATUS_CODES if s != "DISCHARGE"]
            + [f"BBRR2_FED_UGCOMP_{s}_SUPP" for s in STATUS_CODES])
    supp = repayment_status_columns(cols, "BBRR2_FED_UG_MAKEPROG_SUPP")
    assert supp["makeprog"] == "BBRR2_FED_UG_MAKEPROG_SUPP" and supp["dflt"] == "BBRR2_FED_UG_DFLT_SUPP"
    assert "discharge" not in supp                       # never mixes in the other cohort's column
    plain = repayment_status_columns(cols, "BBRR2_FED_UG_MAKEPROG")
    assert set(plain) == set(REPAY_STATUSES) and plain["noprog"] == "BBRR2_FED_UG_NOPROG"
    assert repayment_status_columns(cols, "RPY_3YR_RT_SUPP") == {}
    assert repayment_status_columns(cols, None) == {}


def test_repayment_breakdown_in_points_with_all_columns():
    sc = pd.DataFrame({"UNITID": [1, 2], "BBRR2_FED_UG_MAKEPROG_SUPP": ["0.4", "PrivacySuppressed"],
                       "BBRR2_FED_UG_DFLT_SUPP": ["0.1", "0.2"]})
    cols = repayment_status_columns(sc.columns, "BBRR2_FED_UG_MAKEPROG_SUPP")
    out = repayment_breakdown(sc, cols)
    assert list(out.columns) == ["unitid"] + [f"repay_{s}" for s in REPAY_STATUSES]
    assert out.repay_makeprog.tolist()[0] == pytest.approx(40) and np.isnan(out.repay_makeprog[1])
    assert out.repay_dflt.tolist() == pytest.approx([10, 20])
    assert out.repay_noprog.isna().all()                 # status absent from the release
