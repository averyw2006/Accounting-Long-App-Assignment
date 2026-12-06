"""Parsers for Ken French data-library files (Rf factor and SIC -> industry maps)."""
from __future__ import annotations

import io
import re
import zipfile

import pandas as pd
import requests

FF_FACTORS_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
                  "F-F_Research_Data_Factors_CSV.zip")
SIC48_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes48.zip"
SIC12_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes12.zip"


def download_text(url: str) -> str:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def parse_ff_monthly(text: str) -> pd.DataFrame:
    """Monthly 3-factor file -> DataFrame indexed by month-end, decimals (not percent)."""
    rows, started = [], False
    for line in text.splitlines():
        m = re.match(r"^\s*(\d{6})\s*,(.*)$", line)
        if m:
            started = True
            rows.append([m.group(1)] + [p.strip() for p in m.group(2).split(",")])
        elif started:
            break  # the annual table follows after a blank line
    df = pd.DataFrame(rows, columns=["yyyymm", "mkt_rf", "smb", "hml", "rf"])
    for c in ["mkt_rf", "smb", "hml", "rf"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
    df.index = pd.to_datetime(df.pop("yyyymm"), format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "month_end"
    return df


def parse_industry_defs(text: str) -> pd.DataFrame:
    """SiccodesNN.txt -> rows (code, name, sic_lo, sic_hi)."""
    out, code, name = [], None, None
    for line in text.splitlines():
        rng = re.match(r"^\s*(\d{4})-(\d{4})", line)
        if rng and code is not None:
            out.append((code, name, int(rng.group(1)), int(rng.group(2))))
            continue
        head = re.match(r"^\s*(\d+)\s+(\S+)", line)
        if head:
            code, name = int(head.group(1)), head.group(2)
    return pd.DataFrame(out, columns=["code", "name", "sic_lo", "sic_hi"])


def map_sic(sic: pd.Series, defs: pd.DataFrame) -> pd.Series:
    """Map numeric SIC codes to the industry code in `defs` (first matching range wins)."""
    result = pd.Series(pd.NA, index=sic.index, dtype="Int64")
    s = pd.to_numeric(sic, errors="coerce")
    for row in defs.itertuples(index=False):
        hit = result.isna() & s.between(row.sic_lo, row.sic_hi)
        result[hit] = row.code
    return result
