import numpy as np

from pipeline.model import VERSIONS, impute_sat, model_frame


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
    assert np.isnan(out.loc[0, "sat"]) and out.loc[0, "sat_imputed"]


def test_model_frame_shape_and_pell_nan(universe_df):
    df = impute_sat(universe_df); df.loc[2, "pell_rate"] = np.nan
    mf = model_frame(df, "students", "pell")
    assert list(mf.columns[:3]) == ["unitid", "y", "w"]
    assert df.loc[2, "unitid"] not in set(mf.unitid)
    assert all(str(t) == "float64" for t in mf.drop(columns="unitid").dtypes)
