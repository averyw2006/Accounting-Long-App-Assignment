"""Data access + derived tables used by the Streamlit app. No Streamlit import here, so it can be tested anywhere."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import backtest as bt, config, panel as pn, performance as perf, signals

FF12_NAMES = {1: "Consumer Non-Durables", 2: "Consumer Durables", 3: "Manufacturing", 4: "Energy", 5: "Chemicals",
              6: "Business Equipment / Tech", 7: "Telecom", 8: "Utilities", 9: "Retail & Wholesale", 10: "Healthcare",
              11: "Finance", 12: "Other"}


def load_raw(D=config.DATA):
    panel = pd.read_parquet(D / "panel.parquet")
    ins = pd.read_parquet(D / "insider_trades.parquet") if (D / "insider_trades.parquet").exists() else pd.DataFrame(
        columns=["cik", "owner", "trade_date", "filed", "code", "shares", "price", "value", "plan_10b5_1"])
    act = pd.read_parquet(D / "activist_filings.parquet") if (D / "activist_filings.parquet").exists() else pd.DataFrame(
        columns=["form", "cik", "filed", "accn", "initial"])
    short = pd.read_parquet(D / "short_interest_latest.parquet") if (D / "short_interest_latest.parquet").exists() else None
    long = pd.read_parquet(D / "stock_returns.parquet")
    long["month"] = pd.PeriodIndex(long["month"].astype(str), freq="M")
    rets = long.pivot(index="month", columns="ticker", values="ret").astype(float)
    b = pd.read_parquet(D / "benchmarks_monthly.parquet")
    idx = pd.PeriodIndex(b["month"].astype(str), freq="M")
    mkt, rf = pd.Series(b["sp500tr"].values, index=idx), pd.Series(b["rf"].values, index=idx)
    return panel, ins, act, short, rets, mkt, rf


def prepare(D=config.DATA):
    panel, ins, act, short, rets, mkt, rf = load_raw(D)
    panel = pn.apply_wavg_size_rule(panel)
    panel = signals.add_signals(panel, ins, act, short)
    panel["sector"] = panel["ff12"].map(FF12_NAMES)
    return panel, rets, mkt, rf


def make_params(exclude_fin=True, size_cut=0.40, components=("earnings_yield", "enterprise_yield", "fcf_yield", "gp_yield"),
                normalized=True, norm_years=5, industry=True):
    return bt.ScreenParams(exclude_financials=exclude_fin, size_cut=size_cut, components=tuple(components),
                           normalized=normalized, norm_years=norm_years, industry_adjust=industry,
                           require_all=True)


def series_stats(r: pd.Series, mkt: pd.Series, rf: pd.Series) -> dict:
    r = r.dropna()
    return perf.summary(r, mkt.reindex(r.index), rf.reindex(r.index))


def select_returns(scored: pd.DataFrame, rets: pd.DataFrame, mask_fn, weighting="value") -> pd.Series:
    return bt.portfolio_series(scored, lambda g: g[mask_fn(g)], rets, weighting)


def annual_returns(r: pd.Series) -> pd.Series:
    """Calendar-year compounded return."""
    r = r.dropna()
    return (1 + r).groupby(r.index.year).prod() - 1


def fmt_pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def fmt_num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def stats_table(stats: pd.DataFrame, rows) -> pd.DataFrame:
    cols = [("cagr", "CAGR", "p"), ("volatility", "Volatility", "p"), ("sharpe", "Sharpe", "n"), ("sortino", "Sortino", "n"),
            ("max_drawdown", "Max drawdown", "p"), ("alpha", "Alpha (ann.)", "p"), ("t_alpha", "t(alpha)", "n"),
            ("beta", "Beta", "n"), ("r2", "R²", "n")]
    out = {}
    for k, label in rows:
        if k in stats.index:
            s = stats.loc[k]
            out[label] = {n: (fmt_pct(s.get(c)) if kind == "p" else fmt_num(s.get(c))) for c, n, kind in cols}
    return pd.DataFrame(out).T


def latest_picks(scored: pd.DataFrame, n: int = 25, weighting: str = "capped") -> pd.DataFrame:
    T = scored["formation"].max()
    g = scored[(scored["formation"] == T) & (scored["decile"] == 10)].sort_values("composite_score", ascending=False)
    g = g.head(n).copy()
    g["weight"] = g["ticker"].map(bt.make_weights(g, weighting)).values
    return g


def conviction_tier(g: pd.DataFrame) -> pd.Series:
    """Investment-conclusion tiers for current value-decile stocks (the 'confluence' idea of Class 8).
    A = cheap AND improving corporate signals AND quality; B = cheap with at least one supportive signal; C = cheap only."""
    good = (g["buyback_flag"].astype(int) + g["insider_cluster_buy"].astype(int)
            + (g["quality_score"] >= 0.5).astype(int))
    bad = (g["dilution_flag"] | (g["short_pct_shares"] > 0.15) | (g["quality_score"] < 0.25)).fillna(False)
    tier = pd.Series("C", index=g.index)
    tier[(good >= 1) & ~bad] = "B"
    tier[(good >= 2) & ~bad] = "A"
    tier[bad & (good < 2)] = "Avoid / check"
    return tier
