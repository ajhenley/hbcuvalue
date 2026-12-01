import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HBCU_ID, PRIVATE_ID, FORPROFIT_ID, TWOYEAR_ID, CLOSED_ID = 1, 2, 3, 4, 5
SUPPRESSED_ID, OPEN_ID, NOENDOW_ID = 6, 7, 8

COLS = ["UNITID", "INSTNM", "CITY", "STABBR", "HBCU", "CONTROL", "ICLEVEL", "PREDDEG", "CURROPER",
        "PCTPELL", "PPTUG_EF", "UG25ABV", "SAT_AVG", "ADM_RATE", "OPENADMP", "UGDS", "GRADS",
        "INEXPFTE", "ENDOWBEGIN", "UGDS_BLACK", "UGDS_HISP", "UGDS_ASIAN", "UGDS_AIAN", "UGDS_NHPI",
        "UGDS_2MOR", "UGDS_NRA", "UGDS_UNKN", "UGDS_WHITE", "MD_EARN_WNE_P10", "GRAD_DEBT_MDN"]


def _row(uid, name, **kw):
    base = dict(UNITID=uid, INSTNM=name, CITY="Town", STABBR="DC", HBCU=0, CONTROL=1, ICLEVEL=1,
                PREDDEG=3, CURROPER=1, PCTPELL="0.5", PPTUG_EF="0.1", UG25ABV="0.2", SAT_AVG="1000",
                ADM_RATE="0.6", OPENADMP=2, UGDS=2000, GRADS=500, INEXPFTE=10000, ENDOWBEGIN=5_000_000,
                UGDS_BLACK="0.8", UGDS_HISP="0.05", UGDS_ASIAN="0.01", UGDS_AIAN="0.0", UGDS_NHPI="0.0",
                UGDS_2MOR="0.02", UGDS_NRA="0.02", UGDS_UNKN="0.02", UGDS_WHITE="0.08",
                MD_EARN_WNE_P10="35000", GRAD_DEBT_MDN="25000")
    base.update(kw)
    return base


@pytest.fixture
def scorecard_raw():
    rows = [
        _row(HBCU_ID, "Public HBCU", HBCU=1),
        _row(PRIVATE_ID, "Private College", CONTROL=2),
        _row(FORPROFIT_ID, "Profit U", CONTROL=3),
        _row(TWOYEAR_ID, "Community College", ICLEVEL=2, PREDDEG=2),
        _row(CLOSED_ID, "Closed College", CURROPER=0),
        _row(SUPPRESSED_ID, "Suppressed U", MD_EARN_WNE_P10="PrivacySuppressed", GRAD_DEBT_MDN="NULL"),
        _row(OPEN_ID, "Open Admission U", ADM_RATE="NULL", OPENADMP=1, SAT_AVG="NULL"),
        _row(NOENDOW_ID, "No Endowment U", ENDOWBEGIN="NULL"),
    ]
    return pd.DataFrame(rows, columns=COLS)


def with_grad(df, n):
    df = df.copy()
    df["grad_n"] = n
    df["grad_rate"] = 50
    return df


@pytest.fixture
def universe_df():
    """~120 synthetic in-universe schools; rates are a known linear function of predictors + noise."""
    from pipeline.data import RACE_COLS
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "unitid": np.arange(1000, 1000 + n),
        "hbcu": [True] * 10 + [False] * (n - 10),
        "in_universe": True,
        "pell_share": rng.uniform(0.1, 0.8, n),
        "parttime_share": rng.uniform(0.0, 0.4, n),
        "age25_share": rng.uniform(0.0, 0.4, n),
        "sat": rng.uniform(900, 1400, n),
        "adm_rate": rng.uniform(0.2, 1.0, n),
        "log_ugds": rng.uniform(6.5, 9.5, n),
        "private": rng.integers(0, 2, n),
        "instr_per_fte": rng.uniform(5000, 25000, n),
        "endow_per_fte": rng.uniform(0, 100000, n),
    })
    shares = rng.dirichlet(np.ones(len(RACE_COLS)), n)
    for i, c in enumerate(RACE_COLS):
        df[c] = shares[:, i]

    def lin(noise):
        y = (30 + 0.05 * (df.sat - 1000) - 30 * df.pell_share - 25 * df.parttime_share
             - 20 * df.age25_share - 8 * df.adm_rate + 2 * df.log_ugds + 5 * df.private
             + rng.normal(0, noise, n))
        return y.clip(0, 100)

    df["grad_rate"] = lin(2.0)
    df["pell_rate"] = lin(2.5) - 3
    df["pell_rate"] = df["pell_rate"].clip(0, 100)
    df["grad_n"] = rng.integers(30, 2000, n)
    df["pell_n"] = rng.integers(30, 1000, n)
    return df
