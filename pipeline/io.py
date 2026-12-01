"""Raw-file helpers shared by the pipeline builders."""
import re
from pathlib import Path

import pandas as pd


def clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.replace("﻿", "").replace("ï»¿", "").strip().upper() for c in df.columns]
    return df


def read_csv(path: Path, **kw) -> pd.DataFrame:
    return clean_cols(pd.read_csv(path, encoding="latin-1", low_memory=False, **kw))


def files(pattern: str, raw: Path) -> dict[int, Path]:
    """{year: path} for files in `raw` matching `pattern`; an _RV (revised) file replaces the original."""
    found: dict[int, Path] = {}
    rx = re.compile(pattern, re.IGNORECASE)
    for p in sorted(Path(raw).iterdir()):
        m = rx.fullmatch(p.name)
        if not m:
            continue
        year = int(m.group(1))
        if year not in found or "_rv" in p.name.lower():
            found[year] = p
    return found


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().replace({".": None, "": None}), errors="coerce")
