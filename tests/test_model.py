import numpy as np
import pandas as pd
import pytest

from pipeline.model import (VERSIONS, cv_predict, fair_gap, gap_se, impute_sat, label,
                            model_frame, predict_all)


def _test_optional(df, rows=(5, 20, 40, 60, 80, 100)):
    """Blank SAT for a few schools so `sat_imputed` varies (fit() rejects constant predictors)."""
    df = df.copy(); df.loc[list(rows), "sat"] = np.nan
    return df


def test_impute_fills_missing_and_flags(universe_df):
    df = universe_df.copy(); df.loc[0, "sat"] = np.nan
    out = impute_sat(df)
    assert out.loc[0, "sat_imputed"] and not np.isnan(out.loc[0, "sat"])
    assert not out.loc[1:, "sat_imputed"].any()
    assert (out.loc[1:, "sat"] == df.loc[1:, "sat"]).all()


def test_race_version_omits_white():
    assert "race_white" not in VERSIONS["race"] and "race_black" in VERSIONS["race"]
    assert "hbcu" not in sum(VERSIONS.values(), [])
    assert list(VERSIONS) == ["students", "resources", "race"]


def test_model_frame_drops_missing_finance_only_for_resources(universe_df):
    df = impute_sat(universe_df); df.loc[3, "endow_per_fte"] = np.nan
    uid = df.loc[3, "unitid"]
    assert uid in set(model_frame(df, "students", "overall").unitid)
    assert uid not in set(model_frame(df, "resources", "overall").unitid)


def test_test_optional_school_still_gets_a_row(universe_df):
    df = universe_df.copy(); df.loc[5, "sat"] = np.nan
    mf = model_frame(impute_sat(df), "students", "overall")
    assert df.loc[5, "unitid"] in set(mf.unitid)
    assert mf.loc[mf.unitid == df.loc[5, "unitid"], "sat_imputed"].item() == 1.0


def test_missing_imputation_input_stays_nan(universe_df):
    df = universe_df.copy(); df.loc[0, ["sat", "adm_rate"]] = np.nan
    out = impute_sat(df)
    assert np.isnan(out.loc[0, "sat"]) and not out.loc[0, "sat_imputed"]   # nothing was filled in


def test_model_frame_shape_and_pell_nan(universe_df):
    df = impute_sat(universe_df); df.loc[2, "pell_rate"] = np.nan
    mf = model_frame(df, "students", "pell")
    assert list(mf.columns[:3]) == ["unitid", "y", "w"]
    assert df.loc[2, "unitid"] not in set(mf.unitid)
    assert all(str(t) == "float64" for t in mf.drop(columns="unitid").dtypes)


def test_weight_and_outcome_columns(universe_df):
    df = impute_sat(universe_df)
    for outcome, (y, w) in {"overall": ("grad_rate", "grad_n"), "pell": ("pell_rate", "pell_n")}.items():
        mf = model_frame(df, "students", outcome).set_index("unitid")
        src = df.set_index("unitid").loc[mf.index]
        assert (mf.y == src[y]).all() and (mf.w == src[w]).all()


def test_model_frame_excludes_out_of_universe(universe_df):
    df = impute_sat(universe_df); df.loc[4, "in_universe"] = False
    assert df.loc[4, "unitid"] not in set(model_frame(df, "students", "overall").unitid)


def test_impute_fit_ignores_out_of_universe(universe_df):
    df = universe_df.copy(); df.loc[0, "sat"] = np.nan
    df.loc[[10, 11, 12], "in_universe"] = False
    base = impute_sat(df).loc[0, "sat"]
    df.loc[[10, 11, 12], "sat"] = [5000.0, 10.0, 9000.0]
    assert impute_sat(df).loc[0, "sat"] == base


def test_impute_clips_and_requires_enough_rows(universe_df):
    import pytest
    df = universe_df.copy(); df.loc[0, "sat"] = np.nan; df.loc[0, "pell_share"] = 1e6
    assert 400 <= impute_sat(df).loc[0, "sat"] <= 1600
    df["in_universe"] = False
    df.loc[:5, "in_universe"] = True
    with pytest.raises(ValueError):
        impute_sat(df)


def test_cv_prediction_excludes_own_row(universe_df):
    df = impute_sat(_test_optional(universe_df)); mf = model_frame(df, "students", "overall")
    base = cv_predict(mf, VERSIONS["students"]).set_index("unitid").expected
    mf2 = mf.copy(); mf2.loc[mf2.index[0], "y"] += 40
    moved = cv_predict(mf2, VERSIONS["students"]).set_index("unitid").expected
    assert moved.iloc[0] == pytest.approx(base.iloc[0])   # own outcome doesn't move own prediction


def test_cv_recovers_signal(universe_df):
    preds, _, stats = predict_all(impute_sat(_test_optional(universe_df)))
    s = stats.query("version=='students' and outcome=='overall'").iloc[0]
    assert s.cv_r2 > 0.5 and s.cv_r2 <= s.r2


def test_label_requires_both_z_and_three_points():
    gap = pd.Series([2.5, 2.5, 6.0, -6.0, 6.0]); se = pd.Series([0.5, 0.5, 2.0, 2.0, 4.0])
    assert label(gap, se).tolist() == ["about as expected", "about as expected",
                                       "clearly above", "clearly below", "about as expected"]


def test_zero_rate_se_still_finite():
    se = gap_se(pd.Series([0.0, 100.0]), pd.Series([40, 40]), pd.Series([1.5, 1.5]))
    assert np.isfinite(se).all() and (se == 1.5).all()


def test_common_set_and_fair_gap(universe_df):
    df = impute_sat(_test_optional(universe_df)); df.loc[3, "endow_per_fte"] = np.nan
    preds, _, _ = predict_all(df)
    uid = df.loc[3, "unitid"]
    assert not preds.query("unitid==@uid").in_common_set.any()
    fg = fair_gap(df, preds)
    assert set(fg.basis) == {"raw", "students", "resources", "race"}
    assert set(fg.weighting) == {"students", "schools"}
    raw = fg.query("basis=='raw' and outcome=='overall' and weighting=='schools'").gap.item()
    common = preds.query("version=='students' and outcome=='overall' and in_common_set").merge(df[["unitid","hbcu"]])
    assert raw == pytest.approx(common[common.hbcu].actual.mean() - common[~common.hbcu].actual.mean())


def test_fit_rejects_zero_variance_predictor(universe_df):
    from pipeline.model import fit
    mf = model_frame(impute_sat(universe_df), "students", "overall")
    mf["private"] = 1.0
    with pytest.raises(ValueError, match="private"):
        fit(mf, VERSIONS["students"])


def test_impute_uses_hbcu_when_present(universe_df):
    df = universe_df.copy()
    df.loc[df.hbcu, "sat"] -= 150                       # HBCUs report lower SAT at the same inputs
    df.loc[[0, 50], "sat"] = np.nan                     # one HBCU, one non-HBCU test-optional
    with_hbcu = impute_sat(df)
    without = impute_sat(df, use_hbcu=False)
    assert with_hbcu.loc[0, "sat"] < without.loc[0, "sat"] - 50
    assert with_hbcu.loc[50, "sat"] > with_hbcu.loc[0, "sat"]


def test_impute_works_without_hbcu_column(universe_df):
    df = universe_df.drop(columns="hbcu"); df.loc[0, "sat"] = np.nan
    out = impute_sat(df)
    assert out.loc[0, "sat_imputed"] and np.isfinite(out.loc[0, "sat"])


def test_clipped_prediction_flagged_and_never_firm(universe_df):
    df = impute_sat(_test_optional(universe_df))
    df.loc[15, "sat"] = 4000.0                          # absurd SAT -> raw prediction far above 100
    preds, _, _ = predict_all(df)
    uid = df.loc[15, "unitid"]
    row = preds.query("unitid==@uid and version=='students' and outcome=='overall'").iloc[0]
    assert row.expected_clipped and row.expected == 100
    assert row.label_version == "about as expected"
    assert preds.expected_clipped.dtype == bool
    assert not preds.query("expected > 0 and expected < 100").expected_clipped.any()


def test_fair_gap_students_weighted_matches_hand_computation(universe_df):
    df = impute_sat(_test_optional(universe_df))
    preds, _, _ = predict_all(df)
    fg = fair_gap(df, preds).set_index(["basis", "outcome", "weighting"])
    for outcome, n_col in (("overall", "grad_n"), ("pell", "pell_n")):
        c = preds.query("version=='students' and outcome==@outcome and in_common_set").merge(
            df[["unitid", "hbcu", n_col]], on="unitid")
        h, o = c[c.hbcu], c[~c.hbcu]
        want = np.average(h.gap, weights=h[n_col]) - np.average(o.gap, weights=o[n_col])
        row = fg.loc[("students", outcome, "students")]
        assert row.gap == pytest.approx(want)
        assert row.n_hbcu == len(h) == 10 and row.n_other == len(o)


def test_hbcu_never_a_model_term(universe_df):
    df = impute_sat(_test_optional(universe_df))
    assert "hbcu" in df.columns
    _, summary, _ = predict_all(df)
    assert not summary.term.str.contains("hbcu", case=False).any()
    assert {"students", "resources", "race"} == set(summary.version)


# --- robust labels -------------------------------------------------------------------------------
A, M, B = "clearly above", "about as expected", "clearly below"


def _preds(rows):
    return pd.DataFrame(rows, columns=["unitid", "version", "outcome", "label_version"])


def _alt(rows):
    return pd.DataFrame(rows, columns=["unitid", "version", "outcome", "label_version", "sat_imputed"])


def test_robust_label_firm_when_all_versions_agree():
    from pipeline.model import robust_labels
    p = _preds([(1, v, "overall", B) for v in VERSIONS] + [(1, v, "pell", A) for v in VERSIONS])
    out = robust_labels(p, _alt([]))
    assert out.tolist() == [B] * 3 + [A] * 3
    assert out.index.equals(p.index)


def test_robust_label_not_firm_when_one_version_disagrees():
    from pipeline.model import robust_labels
    p = _preds([(1, "students", "overall", B), (1, "resources", "overall", B),
                (1, "race", "overall", M), (2, "students", "overall", A),
                (2, "race", "overall", B)])   # school 2: opposite directions; no resources row
    assert robust_labels(p, _alt([])).tolist() == [M] * 5


def test_robust_label_school_missing_a_version_judged_on_rows_it_has():
    from pipeline.model import robust_labels
    p = _preds([(1, "students", "overall", A), (1, "race", "overall", A)])
    assert robust_labels(p, _alt([])).tolist() == [A, A]


def test_robust_label_imputed_school_flipping_under_alt_imputation_is_not_firm():
    from pipeline.model import robust_labels
    p = _preds([(1, v, "overall", B) for v in VERSIONS] + [(2, v, "overall", B) for v in VERSIONS])
    alt = _alt([(1, "students", "overall", M, True), (1, "resources", "overall", B, True),
                (1, "race", "overall", B, True)]
               + [(2, v, "overall", B, True) for v in VERSIONS])
    assert robust_labels(p, alt).tolist() == [M] * 3 + [B] * 3


def test_robust_label_non_imputed_school_ignores_alternative():
    from pipeline.model import robust_labels
    p = _preds([(1, v, "overall", A) for v in VERSIONS])
    alt = _alt([(1, v, "overall", B, False) for v in VERSIONS])
    assert robust_labels(p, alt).tolist() == [A] * 3


# --- fair-gap bootstrap CIs -----------------------------------------------------------------------
def test_fair_gap_ci_contains_point_estimate_and_is_deterministic(universe_df):
    df = impute_sat(_test_optional(universe_df))
    preds, _, _ = predict_all(df)
    a = fair_gap(df, preds)
    b = fair_gap(df, preds)
    assert {"ci_low", "ci_high"} <= set(a.columns)
    assert len(a) == 16 and a[["ci_low", "ci_high"]].notna().all().all()
    assert ((a.ci_low <= a.gap) & (a.gap <= a.ci_high) & (a.ci_low < a.ci_high)).all()
    pd.testing.assert_frame_equal(a, b)
    c = fair_gap(df, preds, seed=7)
    assert not np.allclose(a.ci_low, c.ci_low)          # the seed actually drives the resampling


def test_fair_gap_ci_matches_hand_bootstrap(universe_df):
    df = impute_sat(_test_optional(universe_df))
    preds, _, _ = predict_all(df)
    fg = fair_gap(df, preds, n_boot=500, seed=3).set_index(["basis", "outcome", "weighting"])
    c = (preds.query("version=='students' and outcome=='overall' and in_common_set")
         .merge(df[["unitid", "hbcu", "grad_n"]], on="unitid").sort_values("unitid"))
    h, o = c[c.hbcu], c[~c.hbcu]
    rng = np.random.default_rng(3)
    ih = rng.integers(0, len(h), (500, len(h))); io = rng.integers(0, len(o), (500, len(o)))
    g = lambda d, i: (d.gap.to_numpy()[i] * d.grad_n.to_numpy()[i]).sum(1) / d.grad_n.to_numpy()[i].sum(1)
    lo, hi = np.percentile(g(h, ih) - g(o, io), [2.5, 97.5])
    row = fg.loc[("students", "overall", "students")]
    assert row.ci_low == pytest.approx(lo) and row.ci_high == pytest.approx(hi)


def test_fair_gap_point_estimates_unchanged_by_bootstrap(universe_df):
    df = impute_sat(_test_optional(universe_df))
    preds, _, _ = predict_all(df)
    with_ci, without = fair_gap(df, preds), fair_gap(df, preds, n_boot=0)
    assert (with_ci.gap == without.gap).all() and without.ci_low.isna().all()


# --- contributions --------------------------------------------------------------------------------
def test_contributions_sum_to_fitted_value(universe_df):
    from pipeline.model import contributions, fit
    df = impute_sat(_test_optional(universe_df))
    mf = model_frame(df, "students", "overall")
    res = fit(mf, VERSIONS["students"])
    c = contributions(mf, res.params)
    assert list(c.columns) == ["unitid", "term", "contribution"]
    assert set(c.term) == set(VERSIONS["students"]) and len(c) == len(mf) * len(VERSIONS["students"])
    base = np.average(res.fittedvalues, weights=mf.w)
    total = c.groupby("unitid").contribution.sum().reindex(mf.unitid).to_numpy() + base
    assert np.allclose(total, res.fittedvalues.to_numpy())
    # one term by hand: coef x (x - weighted mean of x)
    uid = mf.unitid.iloc[4]
    want = res.params["sat"] * (mf.sat.iloc[4] - np.average(mf.sat, weights=mf.w))
    assert c.query("unitid==@uid and term=='sat'").contribution.item() == pytest.approx(want)


def test_contributions_all_covers_both_outcomes(universe_df):
    from pipeline.model import contributions_all
    df = impute_sat(_test_optional(universe_df))
    c, base = contributions_all(df)
    assert list(c.columns) == ["unitid", "outcome", "term", "contribution"]
    assert set(c.outcome) == {"overall", "pell"} and set(base) == {"overall", "pell"}
