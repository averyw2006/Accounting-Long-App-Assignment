"""Class 8 signals and the quality score, built from the research panel (no web access needed at app time).
All features use only information public on the formation date T (point-in-time)."""
from __future__ import annotations
import numpy as np
import pandas as pd

ROUTINE_YEARS = 3
# From 18 Dec 2024 Schedule 13D is filed in a new structured format and the SEC index lists the same filing under every
# reporting person, which inflates counts about 7x. Activist data is therefore used only up to this date.
ACTIVIST_DATA_END = pd.Timestamp('2024-12-17')


def flag_routine(ins: pd.DataFrame) -> pd.Series:
    """Class 8: an insider who traded in the same calendar month in each of the previous 3 years is 'routine'
    (scheduled sales, annual grants, tax-driven trades). True = routine."""
    d = ins[["cik", "owner", "trade_date"]].copy()
    d["y"], d["m"] = d["trade_date"].dt.year, d["trade_date"].dt.month
    have = set(zip(d["cik"], d["owner"], d["y"], d["m"]))
    ok = np.ones(len(d), dtype=bool)
    keys = list(zip(d["cik"], d["owner"], d["y"], d["m"]))
    for k in range(1, ROUTINE_YEARS + 1):
        ok &= np.fromiter(((c, o, y - k, m) in have for c, o, y, m in keys), dtype=bool, count=len(keys))
    return pd.Series(ok, index=ins.index)


def insider_features(ins: pd.DataFrame, formations) -> pd.DataFrame:
    """Per (cik, formation): non-routine open-market purchases / sales filed in the 12 months before T."""
    d = ins.dropna(subset=["trade_date", "owner"]).copy()
    d["routine"] = flag_routine(d)
    d = d[~d["routine"] & ~d["plan_10b5_1"].astype(bool)]
    d["value"] = d["value"].fillna(0.0)
    out = []
    for T in formations:
        T = pd.Timestamp(T)
        w = d[(d["filed"] <= T) & (d["filed"] > T - pd.DateOffset(months=12))]
        buy, sell = w[w["code"] == "P"], w[w["code"] == "S"]
        f = pd.concat([
            buy.groupby("cik").agg(ins_buy_value=("value", "sum"), ins_n_buyers=("owner", "nunique")),
            sell.groupby("cik").agg(ins_sell_value=("value", "sum"), ins_n_sellers=("owner", "nunique"))], axis=1)
        f["formation"] = T
        out.append(f.reset_index().rename(columns={"index": "cik"}))
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["cik", "formation"])
    for c in ("ins_buy_value", "ins_n_buyers", "ins_sell_value", "ins_n_sellers"):
        res[c] = res.get(c, 0).fillna(0.0)
    res["insider_cluster_buy"] = (res["ins_n_buyers"] >= 2) & (res["ins_buy_value"] > res["ins_sell_value"])
    return res


def activist_campaigns(act: pd.DataFrame, gap_months: int = 12) -> pd.DataFrame:
    """The SEC index truncates the form name, so after 2024 new filings and amendments look the same. We therefore
    define a campaign START as the first Schedule 13D-family filing on a company after >= 12 months without any."""
    d = act.sort_values(["cik", "filed"])[["cik", "filed"]]
    gap = d.groupby("cik")["filed"].diff()
    start = gap.isna() | (gap > pd.Timedelta(days=30 * gap_months))
    return d[start]


def activist_features(act: pd.DataFrame, formations, months: int = 24) -> pd.DataFrame:
    """Per (cik, formation): activist campaign starts (5%+ holder filing Schedule 13D) in the prior 24 months.
    The first 12 months of the data cannot be told apart from continuing campaigns, so they are not used."""
    act = act[act["filed"] <= ACTIVIST_DATA_END]
    d = activist_campaigns(act)
    d = d[d["filed"] >= act["filed"].min() + pd.DateOffset(months=12)]
    out = []
    for T in formations:
        T = pd.Timestamp(T)
        w = d[(d["filed"] <= T) & (d["filed"] > T - pd.DateOffset(months=months))]
        g = w.groupby("cik").size().rename("activist_13d").reset_index()
        g["formation"] = T
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["cik", "formation", "activist_13d"])


def add_signals(panel: pd.DataFrame, ins: pd.DataFrame, act: pd.DataFrame, short: pd.DataFrame | None = None) -> pd.DataFrame:
    p = panel.copy()
    forms = sorted(p["formation"].unique())
    p = p.merge(insider_features(ins, forms), on=["cik", "formation"], how="left")
    p = p.merge(activist_features(act, forms), on=["cik", "formation"], how="left")
    for c in ("ins_buy_value", "ins_n_buyers", "ins_sell_value", "ins_n_sellers", "activist_13d"):
        p[c] = p[c].fillna(0.0)
    p["insider_cluster_buy"] = p["insider_cluster_buy"].fillna(False).astype(bool)
    p["buyback_flag"] = (p["d_shares"] <= -0.02)          # share count fell by at least 2% year on year
    p["dilution_flag"] = (p["d_shares"] >= 0.05)
    p["buyback_yield"] = np.where(p["mktcap"] > 0, p["buyback_cash"].abs() / p["mktcap"], np.nan)
    p["short_pct_shares"] = np.nan
    p["short_days_to_cover"] = np.nan
    if short is not None and len(short):
        s = short.drop_duplicates("ticker").set_index("ticker")
        last = p["formation"] == p["formation"].max()          # a snapshot exists only for today: attach to the newest date
        p.loc[last, "short_pct_shares"] = (p.loc[last, "ticker"].map(s["short_shares"]) / p.loc[last, "shares_tb"]).where(lambda x: x <= 1.0).values
        p.loc[last, "short_days_to_cover"] = p.loc[last, "ticker"].map(s["days_to_cover"]).values
    return add_quality(p)


def _prank(g: pd.Series) -> pd.Series:
    return g.rank(pct=True)


def add_quality(p: pd.DataFrame) -> pd.DataFrame:
    """Sustainable operating profitability (Class 8 idea): high and STABLE gross profit / assets, cash-backed earnings,
    low accruals. Score = average within-date percentile rank of four components (0-1, higher = better)."""
    d = p
    a = d["assets"].where(d["assets"] > 0)
    d["gp_assets"] = d["gp"] / a
    d["cfo_assets"] = d["cfo"] / a
    d["accruals"] = (d["net_income"] - d["cfo"]) / a
    cols = [f"gp_l{k}" for k in range(0, 5)]
    al = [f"assets_l{k}" for k in range(0, 5)]
    ratios = pd.concat([d[c] / d[b].where(d[b] > 0) for c, b in zip(cols, al)], axis=1)
    d["gp_assets_mean5"] = ratios.mean(axis=1, skipna=True).where(ratios.notna().sum(axis=1) >= 3)
    d["gp_assets_sd5"] = ratios.std(axis=1, skipna=True).where(ratios.notna().sum(axis=1) >= 3)
    g = d.groupby("formation")
    parts = pd.concat([g["gp_assets_mean5"].transform(_prank), g["cfo_assets"].transform(_prank),
                       1 - g["accruals"].transform(_prank), 1 - g["gp_assets_sd5"].transform(_prank)], axis=1)
    d["quality_score"] = parts.mean(axis=1, skipna=False)
    return d
