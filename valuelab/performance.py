"""Performance measures (Class 6, Chapter 7, slides 7-10). Inputs are MONTHLY simple returns (decimals).

Annualisation: mean x 12, volatility x sqrt(12). Max drawdown uses the compounded monthly wealth path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = 12


def holding_period_return(entry_price: float, exit_price: float) -> float:
    """Class 9: adjusted-close exit / entry - 1 (dividends/splits captured by the adjusted series)."""
    return exit_price / entry_price - 1.0


def weighted_return(weights, returns) -> float:
    """One-year portfolio return = sum of weight x realised stock return (Class 9 slide 17)."""
    w, r = np.asarray(weights, float), np.asarray(returns, float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must sum to 1")
    return float((w * r).sum())


def wealth_index(returns: pd.Series, start: float = 1.0) -> pd.Series:
    return start * (1.0 + returns.fillna(0.0)).cumprod()


def cagr(returns: pd.Series) -> float:
    """(Ending / Beginning)^(1/years) - 1 (slide 8), from compounded monthly returns."""
    r = returns.dropna()
    if len(r) == 0:
        return np.nan
    years = len(r) / PERIODS
    return float((1.0 + r).prod() ** (1.0 / years) - 1.0)


def volatility(returns: pd.Series) -> float:
    return float(returns.dropna().std(ddof=1) * np.sqrt(PERIODS))


def sharpe(returns: pd.Series, rf: pd.Series | float = 0.0) -> float:
    """(Portfolio return - Rf) / standard deviation of portfolio returns, annualised (slide 10)."""
    ex = (returns - rf).dropna()
    sd = ex.std(ddof=1)
    return float(ex.mean() * PERIODS / (sd * np.sqrt(PERIODS))) if sd and sd > 0 else np.nan


def sortino(returns: pd.Series, rf: pd.Series | float = 0.0) -> float:
    """Like Sharpe but the denominator is DOWNSIDE deviation of excess returns (below zero excess)."""
    ex = (returns - rf).dropna()
    dd = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    return float(ex.mean() * PERIODS / (dd * np.sqrt(PERIODS))) if dd > 0 else np.nan


def drawdown_series(returns: pd.Series) -> pd.Series:
    w = wealth_index(returns)
    peak = np.maximum.accumulate(np.r_[1.0, w.values])[1:]
    return pd.Series(w.values / peak - 1.0, index=returns.index)


def max_drawdown(returns: pd.Series) -> float:
    d = drawdown_series(returns.dropna())
    return float(d.min()) if len(d) else np.nan


def capm(returns: pd.Series, mkt: pd.Series, rf: pd.Series | float = 0.0) -> dict:
    """Regress (Rp - Rf) on (Rm - Rf): alpha = intercept, beta = slope (slide 9). Alpha annualised x12."""
    df = pd.concat([returns - rf, mkt - rf], axis=1, keys=["y", "x"]).dropna()
    n = len(df)
    if n < 6:
        return dict(alpha=np.nan, beta=np.nan, r2=np.nan, t_alpha=np.nan, t_beta=np.nan, n=n)
    x, y = df["x"].values, df["y"].values
    xbar, ybar = x.mean(), y.mean()
    sxx = ((x - xbar) ** 2).sum()
    beta = ((x - xbar) * (y - ybar)).sum() / sxx
    alpha = ybar - beta * xbar
    resid = y - (alpha + beta * x)
    ssr = (resid ** 2).sum()
    sst = ((y - ybar) ** 2).sum()
    s2 = ssr / (n - 2)
    se_beta = np.sqrt(s2 / sxx)
    se_alpha = np.sqrt(s2 * (1.0 / n + xbar ** 2 / sxx))
    return dict(alpha=float(alpha * PERIODS), beta=float(beta), r2=float(1 - ssr / sst) if sst > 0 else np.nan,
                t_alpha=float(alpha / se_alpha) if se_alpha > 0 else np.nan,
                t_beta=float(beta / se_beta) if se_beta > 0 else np.nan, n=n)


def summary(returns: pd.Series, mkt: pd.Series | None = None, rf: pd.Series | float = 0.0) -> dict:
    """All headline statistics requested in the project brief in one dictionary."""
    r = returns.dropna()
    out = dict(cagr=cagr(r), volatility=volatility(r), sharpe=sharpe(r, rf), sortino=sortino(r, rf),
               max_drawdown=max_drawdown(r), best_month=float(r.max()), worst_month=float(r.min()),
               pct_profitable_months=float((r > 0).mean()), months=int(len(r)))
    if mkt is not None:
        out.update(capm(returns, mkt, rf))
    return out
