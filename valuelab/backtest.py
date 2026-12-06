"""Screening engine + historical backtest (Class 9 rules: form on 1 July, hold to 30 June, adjusted closes).

Return conventions (identical for stocks and the benchmark so they are comparable):
  July return      = last July close / FIRST July close - 1   (we buy at the first July trading close)
  other months     = last close / previous month's last close - 1
Missing prices after a stock's last quote (delisting) are treated as flat. Yahoo has no delisted
tickers, so this is the survivorship-bias limitation disclosed in the app.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import config, performance, ranking, ratios


# ----------------------------------------------------------------------------- screening
@dataclass
class ScreenParams:
    exclude_financials: bool = True
    size_cut: float = config.SIZE_CUT_BOTTOM_PCT
    components: tuple = ("earnings_yield", "enterprise_yield", "fcf_yield", "gp_yield")
    normalized: bool = False
    norm_years: int = config.NORMALIZATION_YEARS
    norm_min_years: int = config.NORMALIZATION_MIN_YEARS
    industry_adjust: bool = False
    demean_stat: str = "median"
    require_all: bool = True
    min_available: int = 3
    weights: tuple | None = None
    exclude_tickers: tuple = tuple(sorted(config.PITCH_EXCLUSIONS))


def normalized_numerator(df: pd.DataFrame, metric: str, n: int, min_years: int) -> pd.Series:
    """Through-time average of earning power (Class 7 slide 4): mean of the latest n fiscal years,
    requiring at least `min_years` observations."""
    cols = [f"{metric}_l{k}" for k in range(n) if f"{metric}_l{k}" in df]
    block = df[cols]
    return block.mean(axis=1).where(block.notna().sum(axis=1) >= min_years)


def compute_yields(df: pd.DataFrame, p: ScreenParams) -> pd.DataFrame:
    d = df.copy()
    if p.normalized:
        num = {m: normalized_numerator(d, m, p.norm_years, p.norm_min_years)
               for m in ("net_income", "ebit_used", "fcf", "gp")}
        d["earnings_yield"] = ratios._div(num["net_income"], d["mktcap"])
        d["enterprise_yield"] = ratios._div(num["ebit_used"], d["tev"])
        d["fcf_yield"] = ratios._div(num["fcf"], d["tev"])
        d["gp_yield"] = ratios._div(num["gp"], d["tev"])
    return d


def score_panel(panel: pd.DataFrame, p: ScreenParams) -> pd.DataFrame:
    """Apply the screen on every formation date independently: exclusions -> size cut -> yields ->
    (industry demean) -> composite rank -> deciles (1 = glamour, 10 = value)."""
    d = panel[~panel["ticker"].isin(p.exclude_tickers)]
    if p.exclude_financials:
        d = d[~d["is_financial"].fillna(False).astype(bool)]
    d = d[d["mktcap"].notna() & (d["mktcap"] > 0)]

    def per_date(g: pd.DataFrame) -> pd.DataFrame:
        if p.size_cut > 0:
            g = g[ranking.size_cut(g, bottom_pct=p.size_cut)]
        g = compute_yields(g, p)
        cols = list(p.components)
        if p.industry_adjust:
            for c in cols:
                g[c + "_adj"] = ranking.industry_demean(g, c, stat=p.demean_stat)
            cols = [c + "_adj" for c in cols]
        g = ranking.composite(g, cols, require_all=p.require_all, min_available=p.min_available,
                              weights=p.weights)
        g["decile"] = ranking.assign_deciles(g["composite_score"])
        return g

    return ranking.by_date(d, per_date)


# ----------------------------------------------------------------------------- returns
def _month_int(period_series: pd.Series) -> pd.Series:
    return period_series.dt.year * 12 + period_series.dt.month


def stock_returns_wide(prices: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns, rows = Period months, columns = tickers."""
    p = prices.copy()
    p["month"] = pd.PeriodIndex(p["month"].astype(str), freq="M")
    p = p.sort_values(["ticker", "month"])
    g = p.groupby("ticker")
    prev_last = g["last_adj"].shift(1)
    contiguous = (_month_int(p["month"]) - _month_int(p["month"]).groupby(p["ticker"]).shift(1)) == 1
    base = np.where(p["month"].dt.month == 7, p["first_adj"],
                    np.where(contiguous & prev_last.notna(), prev_last, p["first_adj"]))
    p["ret"] = p["last_adj"].astype(float) / base - 1.0
    return p.pivot(index="month", columns="ticker", values="ret")


def benchmark_returns(sp: pd.DataFrame, ff: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(S&P 500 total-return monthly series, risk-free monthly series) on a Period index."""
    s = sp.copy()
    s["month"] = pd.PeriodIndex(s["month"].astype(str), freq="M")
    s = s.sort_values("month").set_index("month")
    prev = s["last"].shift(1)
    base = np.where(s.index.month == 7, s["first"], np.where(prev.notna(), prev, s["first"]))
    mkt = pd.Series(s["last"].values / base - 1.0, index=s.index, name="sp500tr")
    f = ff.copy()
    idx = pd.to_datetime(f["month_end"]) if "month_end" in f else pd.to_datetime(f.index)
    rf = pd.Series(f["rf"].values, index=pd.PeriodIndex(idx, freq="M"), name="rf")
    return mkt, rf


def cap_weights(w: pd.Series, cap: float) -> pd.Series:
    """Cap each weight at `cap`, redistributing the excess pro rata to uncapped names (iterative)."""
    if cap * len(w) <= 1.0:
        return pd.Series(1.0 / len(w), index=w.index)
    w = w / w.sum()
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w < cap - 1e-12)
        w[under] += excess * w[under] / w[under].sum()
    return w / w.sum()


def make_weights(members: pd.DataFrame, weighting: str = "value", cap: float = 0.05) -> pd.Series:
    """'value' = market-cap weighted (course default), 'equal', or 'capped' (value-weighted, max `cap` each)."""
    if weighting == "equal":
        w = pd.Series(1.0, index=members["ticker"].values)
    else:
        w = pd.Series(members["mktcap"].astype(float).values, index=members["ticker"].values)
    w = w[~w.index.duplicated()]
    w = w / w.sum()
    return cap_weights(w, cap) if weighting == "capped" else w


def hold_returns(weights: pd.Series, year: int, rets: pd.DataFrame) -> pd.Series:
    """Buy-and-hold monthly portfolio returns for July `year` .. June `year+1` (weights drift)."""
    months = pd.period_range(f"{year}-07", periods=12, freq="M")
    months = months[months <= rets.index.max()]
    if len(months) == 0:
        return pd.Series(dtype=float)
    r = rets.reindex(index=months, columns=weights.index).fillna(0.0)
    value = (1.0 + r).cumprod().mul(weights, axis=1).sum(axis=1)
    out = value.pct_change()
    out.iloc[0] = value.iloc[0] - 1.0
    return out


def portfolio_series(scored: pd.DataFrame, select: Callable[[pd.DataFrame], pd.DataFrame],
                     rets: pd.DataFrame, weighting: str = "value", complete_only: bool = True) -> pd.Series:
    parts = []
    for T, g in scored.groupby("formation"):
        if complete_only and not bool(g["hold_complete"].iloc[0]):
            continue
        members = select(g)
        if len(members) == 0:
            continue
        parts.append(hold_returns(make_weights(members, weighting), T.year, rets))
    return pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)


def decile_returns(scored: pd.DataFrame, rets: pd.DataFrame, weighting: str = "value",
                   complete_only: bool = True) -> pd.DataFrame:
    """Monthly return series for deciles 1 (glamour) .. 10 (value)."""
    cols = {}
    for dec in range(1, 11):
        cols[dec] = portfolio_series(scored, lambda g, dec=dec: g[g["decile"] == dec], rets, weighting, complete_only)
    return pd.DataFrame(cols)


def annual_decile_table(scored: pd.DataFrame, weighting: str = "value") -> pd.DataFrame:
    """Formation year x decile one-year returns (heat-map data)."""
    rows = []
    for T, g in scored.groupby("formation"):
        for dec, m in g[g["decile"].notna()].groupby("decile"):
            m = m[m["ret_hold"].notna()]
            if len(m):
                w = make_weights(m, weighting).values
                rows.append((T.year, int(dec), float((w * m["ret_hold"].values).sum()), len(m)))
    t = pd.DataFrame(rows, columns=["year", "decile", "ret", "n"])
    return t.pivot(index="year", columns="decile", values="ret")


def run_backtest(panel: pd.DataFrame, p: ScreenParams, rets: pd.DataFrame, mkt: pd.Series, rf: pd.Series,
                 weighting: str = "value") -> dict:
    """Full pipeline for one parameter set. Returns scored panel, decile series and statistics."""
    scored = score_panel(panel, p)
    dec = decile_returns(scored, rets, weighting)
    stats = {}
    for c in dec.columns:
        r = dec[c].dropna()
        if len(r):
            stats[c] = performance.summary(r, mkt.reindex(r.index), rf.reindex(r.index))
    if len(dec.dropna(how="all")):
        idx = dec[10].dropna().index
        spread = dec[10].reindex(idx) - dec[1].reindex(idx)
        stats["spread_D10_minus_D1_ann_mean"] = float(spread.mean() * 12)
    b = mkt.reindex(dec[10].dropna().index)
    stats["sp500tr"] = performance.summary(b, b, rf.reindex(b.index)) if len(b) else {}
    return dict(scored=scored, deciles=dec, stats=pd.DataFrame({k: v for k, v in stats.items()
                                                               if isinstance(v, dict)}).T,
                spread=stats.get("spread_D10_minus_D1_ann_mean"), annual=annual_decile_table(scored, weighting))
