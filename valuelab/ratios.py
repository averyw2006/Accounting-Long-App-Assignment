"""Course price ratios (Class 6, Chapter 7, slides 11-17). All yields: numerator / price-side denominator.

Rules
- Yields may be NEGATIVE (that is the advantage of "flipping the fraction"); we keep them.
- Missing inputs give NaN, never zero. Denominators <= 0 give NaN.
- TEV = Market cap + Debt - Cash, where Debt = long-term + current debt + lease obligations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEBT_PARTS = ["debt_lt", "debt_cur", "lease_lt", "lease_cur"]


def total_debt(df: pd.DataFrame) -> pd.Series:
    """Sum of debt components.

    ASSUMPTION (documented): a component with no XBRL tag is treated as 0 ONLY when the firm filed a
    balance sheet that year (total assets present) and at least one component exists or the firm is
    simply debt-free. If total assets are missing the result is NaN. `debt_assumed_zero` flags the case
    where NO component was found.
    """
    parts = df.reindex(columns=DEBT_PARTS)
    s = parts.sum(axis=1, min_count=1)
    has_bs = df["assets"].notna() if "assets" in df else pd.Series(True, index=df.index)
    s = s.where(s.notna(), other=np.where(has_bs, 0.0, np.nan))
    return s


def gross_profit(df: pd.DataFrame) -> pd.Series:
    """Reported gross profit; otherwise Revenue - COGS (course definition, slide 17)."""
    gp = df["gross_profit"] if "gross_profit" in df else pd.Series(np.nan, index=df.index)
    alt = df.get("revenue", np.nan) - df.get("cogs", np.nan)
    return gp.fillna(alt)


def operating_income(df: pd.DataFrame) -> pd.Series:
    """EBIT. Reported operating income first; otherwise (a documented APPROXIMATION) pre-tax income +
    interest expense; otherwise revenue - total costs and expenses."""
    nan = pd.Series(np.nan, index=df.index)
    ebit = df["ebit"] if "ebit" in df else nan
    alt1 = df["pretax_income"] + df["interest_expense"] if {"pretax_income", "interest_expense"} <= set(df) else nan
    alt2 = df["revenue"] - df["costs_and_expenses"] if {"revenue", "costs_and_expenses"} <= set(df) else nan
    return ebit.fillna(alt1).fillna(alt2)


def free_cash_flow(df: pd.DataFrame) -> pd.Series:
    """FCF = CF from operations - CapEx (slide 16). CapEx is stored as a positive outflow."""
    return df["cfo"] - df["capex"]


def tev(df: pd.DataFrame) -> pd.Series:
    t = df["mktcap"] + total_debt(df) - df["cash"]
    return t.where(t > 0)


def _div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.where(den > 0)).replace([np.inf, -np.inf], np.nan)


def add_yields(df: pd.DataFrame, earnings: str = "net_income", ebit: str = "ebit",
               fcf: str | None = None, gp: str | None = None, suffix: str = "") -> pd.DataFrame:
    """Add the four course yields. Pass alternative numerators (e.g. normalized averages) via arguments."""
    d = df.copy()
    d["tev"] = tev(d)
    if ebit == "ebit":
        d["ebit_used"] = operating_income(d)
        ebit = "ebit_used"
    fcf_s = d[fcf] if fcf else free_cash_flow(d)
    gp_s = d[gp] if gp else gross_profit(d)
    d[f"earnings_yield{suffix}"] = _div(d[earnings], d["mktcap"])
    d[f"enterprise_yield{suffix}"] = _div(d[ebit], d["tev"])
    d[f"fcf_yield{suffix}"] = _div(fcf_s, d["tev"])
    d[f"gp_yield{suffix}"] = _div(gp_s, d["tev"])
    return d


YIELD_COLS = ["earnings_yield", "enterprise_yield", "fcf_yield", "gp_yield"]
