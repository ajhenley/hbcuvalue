import json

import numpy as np
import pandas as pd
import pytest

from conftest import COLS, _row
from pipeline.data import GR_CODES, MIN_COHORT

YEARS = [2022, 2023, 2024]
N_SCHOOLS = 120
HBCU_SMALL, HBCU_FORPROFIT, HBCU_NOGR = 9001, 9002, 9003   # out-of-universe HBCUs
HBCU_IN = list(range(100, 110))                              # in-universe HBCUs
REPAY = "BBRR2_FED_UG_MAKEPROG_SUPP"


def _scorecard(rng) -> pd.DataFrame:
    rows = []
    for i in range(N_SCHOOLS):
        uid = 100 + i
        sat = "NULL" if i % 7 == 0 else str(int(rng.uniform(900, 1400)))   # some test-optional
        rows.append(_row(uid, f"School {uid}", HBCU=int(uid in HBCU_IN), CONTROL=1 + i % 2,
                         PCTPELL=f"{rng.uniform(0.1, 0.8):.3f}", PPTUG_EF=f"{rng.uniform(0, 0.4):.3f}",
                         UG25ABV=f"{rng.uniform(0, 0.4):.3f}", SAT_AVG=sat,
                         ADM_RATE=f"{rng.uniform(0.2, 1):.3f}", UGDS=int(rng.uniform(800, 20000)),
                         INEXPFTE=int(rng.uniform(5000, 25000)),
                         ENDOWBEGIN=int(rng.uniform(0, 1e8)),
                         **{c: f"{v:.3f}" for c, v in zip(
                             ["UGDS_BLACK", "UGDS_HISP", "UGDS_ASIAN", "UGDS_AIAN", "UGDS_NHPI",
                              "UGDS_2MOR", "UGDS_NRA", "UGDS_UNKN", "UGDS_WHITE"],
                             rng.dirichlet(np.ones(9)))}))
    rows += [_row(HBCU_SMALL, "Tiny HBCU", HBCU=1), _row(HBCU_FORPROFIT, "Profit HBCU", HBCU=1, CONTROL=3),
             _row(HBCU_NOGR, "No GR HBCU", HBCU=1), _row(9004, "Two-year", ICLEVEL=2, PREDDEG=2)]
    sc = pd.DataFrame(rows, columns=COLS)
    sc[REPAY] = [f"{v:.2f}" for v in rng.uniform(0.1, 0.6, len(sc))]
    sc["BBRR2_FED_UG_DFLT_SUPP"] = [f"{v:.2f}" for v in rng.uniform(0.0, 0.2, len(sc))]
    return sc


def _gr_files(sc: pd.DataFrame, rng, raw):
    c = GR_CODES
    for year in YEARS:
        gr, pell = [], []
        for uid in sc.UNITID:
            if uid == HBCU_NOGR:
                continue
            n = 5 if uid == HBCU_SMALL else int(rng.integers(40, 900))
            done = int(n * rng.uniform(0.3, 0.9))
            gr += [{"UNITID": uid, c["gr_type_col"]: c["gr_cohort"], c["gr_count_col"]: n},
                   {"UNITID": uid, c["gr_type_col"]: c["gr_done"], c["gr_count_col"]: done}]
            pn = n // 2
            pell.append({"UNITID": uid, c["pell_type_col"]: c["pell_bach"],
                         c["pell_cohort_col"]: pn, c["pell_done_col"]: int(pn * rng.uniform(0.2, 0.8))})
        pd.DataFrame(gr).to_csv(raw / f"GR{year}.csv", index=False)
        pd.DataFrame(pell).to_csv(raw / f"GR{year}_PELL_SSL.csv", index=False)


@pytest.fixture
def raw(tmp_path):
    rng = np.random.default_rng(11)
    sc = _scorecard(rng)
    sc.to_csv(tmp_path / "Most-Recent-Cohorts-Institution.csv", index=False)
    _gr_files(sc, rng, tmp_path)
    return tmp_path


def test_build_end_to_end(raw):
    from pipeline.build_data import build
    out = build(raw)
    assert set(out) == {"institutions", "predictions", "model_summary", "fit_stats", "fair_gap",
                        "contributions"}

    pred = out["predictions"]
    combos = set(zip(pred.version, pred.outcome))
    assert combos == {(v, o) for v in ("students", "resources", "race") for o in ("overall", "pell")}
    assert len(out["fit_stats"]) == 6

    inst = out["institutions"].set_index("unitid")
    hbcus = set(HBCU_IN) | {HBCU_SMALL, HBCU_FORPROFIT, HBCU_NOGR}
    assert hbcus <= set(inst.index)
    assert 9004 not in inst.index                                   # non-HBCU outside universe dropped
    for uid in (HBCU_SMALL, HBCU_FORPROFIT, HBCU_NOGR):
        assert not inst.loc[uid, "in_universe"] and inst.loc[uid, "excluded_reason"]
        assert uid not in set(pred.unitid)
    assert inst.loc[HBCU_SMALL, "excluded_reason"] == f"6-year cohort under {MIN_COHORT}"
    assert inst.loc[HBCU_IN, "in_universe"].all()
    assert set(HBCU_IN) <= set(pred.unitid)


def test_build_institution_columns_and_units(raw):
    from pipeline.build_data import INSTITUTION_COLS, build
    inst = build(raw)["institutions"]
    assert list(inst.columns) == INSTITUTION_COLS
    assert (inst.grad_years == "2022–2024").all()
    test_optional = inst[inst.unitid == 100].iloc[0]                # i == 0 -> SAT "NULL"
    assert test_optional.sat_imputed and np.isfinite(test_optional.sat)
    assert inst.repayment_rate.between(10, 60).all()                # 0-1 source -> points
    assert (inst.repay_makeprog == inst.repayment_rate).all()
    assert inst.repay_dflt.between(0, 20).all() and inst.repay_noprog.isna().all()
    pred = build(raw)["predictions"]
    assert list(pred.columns) == ["unitid", "version", "outcome", "expected", "actual", "gap", "se",
                                  "label_version", "label", "in_common_set", "expected_clipped"]
    # the robust label is one value per school and outcome, and firm only if every version agrees
    per = pred.groupby(["unitid", "outcome"])
    assert (per["label"].nunique() == 1).all()
    firm = pred[pred["label"] != "about as expected"]
    assert (firm["label"] == firm["label_version"]).all()


def test_choose_repayment_uses_first_candidate_with_coverage():
    from pipeline.build_data import choose_repayment
    from pipeline.build_data import REPAYMENT_CANDIDATES
    assert REPAYMENT_CANDIDATES[0] == "BBRR2_FED_UG_MAKEPROG_SUPP"     # coverage first
    sc = pd.DataFrame({"UNITID": [1, 2, 3, 4],
                       "BBRR2_FED_UG_MAKEPROG_SUPP": ["0.2", "PS", "PS", "0.3"],  # 50% in universe
                       "BBRR2_FED_UG_MAKEPROG": ["0.2", "0.1", "0.3", "0.4"]})
    assert choose_repayment(sc, [1, 2, 3, 4]) == ("BBRR2_FED_UG_MAKEPROG_SUPP", 0.5)
    assert choose_repayment(sc, [1, 2, 3]) == ("BBRR2_FED_UG_MAKEPROG", 1.0)
    assert choose_repayment(sc[["UNITID"]], [1, 2]) == (None, 0.0)


def test_main_writes_csvs_and_meta(raw, tmp_path_factory, capsys):
    from pipeline.build_data import main
    out = tmp_path_factory.mktemp("processed")
    main(raw=raw, out=out)
    for name in ("institutions", "predictions", "model_summary", "fit_stats", "fair_gap",
                 "contributions"):
        assert (out / f"{name}.csv").exists()
    fg = pd.read_csv(out / "fair_gap.csv")
    assert {"ci_low", "ci_high"} <= set(fg.columns) and fg[["ci_low", "ci_high"]].notna().all().all()
    contrib = pd.read_csv(out / "contributions.csv")
    assert list(contrib.columns) == ["unitid", "outcome", "term", "contribution"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["grad_years"] == "2022–2024"
    assert meta["scorecard_file"] == "Most-Recent-Cohorts-Institution.csv"
    assert meta["repayment_column"] == REPAY
    assert meta["gr_files"] == [f"GR{y}.csv" for y in YEARS] + [f"GR{y}_PELL_SSL.csv" for y in YEARS]
    assert len(meta["built_at"]) == 10
    assert "making progress" in meta["repayment_note"]
    statuses = {r["key"]: r for r in meta["repayment_statuses"]}
    assert set(statuses) == {"repay_makeprog", "repay_dflt"}         # only those the release carries
    assert statuses["repay_dflt"]["column"] == "BBRR2_FED_UG_DFLT_SUPP"
    assert statuses["repay_makeprog"]["label"] == "Making progress"
    assert set(meta["contribution_base"]) == {"overall", "pell"}
    sens = meta["sensitivity"]["sat_impute_without_hbcu"]
    assert {(r["outcome"], r["weighting"]) for r in sens} == {
        (o, w) for o in ("overall", "pell") for w in ("students", "schools")}
    assert all(r["basis"] == "students" and np.isfinite(r["gap"]) for r in sens)
    assert np.isfinite(meta["sat_hbcu_residual"])
    printed = capsys.readouterr().out
    assert "Universe" in printed and "Tiny HBCU" in printed and "cv_r2" in printed
    assert "Robust labels" in printed and "ci_low" in printed


def test_more_than_one_scorecard_file_is_an_error(raw):
    from pipeline.build_data import build
    (raw / "Most-Recent-Cohorts-Institution_03152027.csv").write_text("UNITID\n1\n")
    with pytest.raises(ValueError, match="keep only one"):
        build(raw)


def test_validation_written_when_drvgr_present(raw, tmp_path_factory, capsys):
    from pipeline.build_data import build, main
    from pipeline.io import read_csv
    gr = read_csv(raw / "GR2024.csv")
    # independent check: build's single-year 2024 rate for school 100, straight from the raw rows
    rows = gr[gr.UNITID == 100].set_index("GRTYPE")["GRTOTLT"]
    rate_100 = rows[GR_CODES["gr_done"]] / rows[GR_CODES["gr_cohort"]] * 100
    inst = build(raw)["institutions"]
    pd.DataFrame({"UNITID": inst.unitid, "GBA6RTT": 50}).to_csv(raw / "DRVGR2024.csv", index=False)
    out = tmp_path_factory.mktemp("processed")
    main(raw=raw, out=out)
    v = pd.read_csv(out / "validation.csv")
    assert list(v.columns) == ["unitid", "name", "our_rate", "ipeds_gba6rtt", "diff"]
    assert set(v.unitid) == set(inst.loc[inst.in_universe, "unitid"])
    r = v.set_index("unitid").loc[100]
    assert r.our_rate == pytest.approx(rate_100) and r["diff"] == pytest.approx(rate_100 - 50)
    assert "max |diff|" in capsys.readouterr().out


def test_validation_skipped_without_drvgr(raw, tmp_path_factory, capsys):
    from pipeline.build_data import main
    out = tmp_path_factory.mktemp("processed")
    main(raw=raw, out=out)
    assert not (out / "validation.csv").exists()
    assert "validation skipped" in capsys.readouterr().out.lower()


def test_stale_validation_removed_without_drvgr(raw, tmp_path_factory, capsys):
    from pipeline.build_data import main
    out = tmp_path_factory.mktemp("processed")
    (out / "validation.csv").write_text("unitid,name,our_rate,ipeds_gba6rtt,diff\n1,Old,1,1,0\n")
    main(raw=raw, out=out)
    assert not (out / "validation.csv").exists()
    assert "removed stale" in capsys.readouterr().out.lower()


def test_summary_counts_failed_imputation_and_missing_predictions(raw, capsys):
    from pipeline.build_data import main
    main(raw=raw, out=raw / "out")
    printed = capsys.readouterr().out
    assert "SAT imputation failed" in printed and "Non-HBCU universe schools with no" in printed
