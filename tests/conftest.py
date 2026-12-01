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
