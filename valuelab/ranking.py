"""Winsorizing, industry demeaning, composite ranks and deciles (Class 7 slide 4; Class 6 slide 6).

All functions work on ONE cross-section (one formation date). Use `by_date` to apply across dates so
that peers/ranks are never computed with future information.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import config


def winsorize(s: pd.Series, lo: float = config.WINSOR[0], hi: float = config.WINSOR[1]) -> pd.Series:
    if s.notna().sum() < 5:
        return s
    a, b = s.quantile([lo, hi])
    return s.clip(a, b)


def industry_demean(df: pd.DataFrame, col: str, fine: str = "ff48", coarse: str = "ff12",
                    min_peers: int = config.MIN_INDUSTRY_PEERS, stat: str = "median",
                    winsor: bool = True) -> pd.Series:
    """x - industry statistic. Uses the fine industry if it has >= min_peers observations, else the coarse
    one, else NaN. Winsorizing happens first so outliers don't distort the benchmark."""
    x = winsorize(df[col]) if winsor else df[col]

    def bench(group_col):
        g = x.groupby(df[group_col])
        return g.transform(stat), g.transform("count")

    f_stat, f_n = bench(fine)
    c_stat, c_n = bench(coarse)
    use_fine = f_n >= min_peers
    use_coarse = ~use_fine & (c_n >= min_peers)
    benchmark = pd.Series(np.nan, index=df.index)
    benchmark[use_fine] = f_stat[use_fine]
    benchmark[use_coarse] = c_stat[use_coarse]
    return x - benchmark


def pct_rank(s: pd.Series) -> pd.Series:
    """0-1 percentile rank, HIGHER value = higher rank (cheaper = better for yields). NaN stays NaN."""
    return s.rank(method="average", pct=True, na_option="keep")


def composite(df: pd.DataFrame, cols: Sequence[str], require_all: bool = True,
              min_available: int | None = None, weights: Sequence[float] | None = None) -> pd.DataFrame:
    """Rank each column, sum the ranks, then re-rank the sums (Chapter 8: "rank, sum ranks, re-rank").

    require_all=True follows the course rule "need a horse" (all variables present). Setting
    require_all=False with `min_available` is a labelled DEVIATION. Equal weights unless given.
    Returns the frame with `rank_sum`, `composite_score` (0-1, 1 = cheapest) and `n_signals`.
    """
    d = df.copy()
    ranks = pd.concat([pct_rank(d[c]) for c in cols], axis=1)
    ranks.columns = cols
    w = np.ones(len(cols)) if weights is None else np.asarray(weights, dtype=float)
    n = ranks.notna().sum(axis=1)
    need = len(cols) if require_all else (min_available or len(cols))
    weighted = ranks.mul(w, axis=1)
    # With partial data, rescale so firms with fewer inputs are not penalised on the sum
    total = weighted.sum(axis=1, min_count=1) * (w.sum() / ranks.notna().mul(w, axis=1).sum(axis=1).replace(0, np.nan))
    d["rank_sum"] = total.where(n >= need)
    d["n_signals"] = n
    d["composite_score"] = pct_rank(d["rank_sum"])
    return d


def assign_deciles(score: pd.Series, n: int = 10) -> pd.Series:
    """Decile 1 = glamour (lowest score), n = value (highest score). NaN when score missing."""
    valid = score.dropna()
    out = pd.Series(np.nan, index=score.index)
    if len(valid) < n:
        return out
    out[valid.index] = pd.qcut(valid.rank(method="first"), n, labels=False) + 1
    return out


def size_cut(df: pd.DataFrame, cap_col: str = "mktcap", bottom_pct: float = config.SIZE_CUT_BOTTOM_PCT) -> pd.Series:
    """True for firms ABOVE the bottom `bottom_pct` of market cap (Class 6 slide 6: cut the bottom 40%).
    The cut is computed on firms with a market cap in this cross-section."""
    cutoff = df[cap_col].quantile(bottom_pct)
    return df[cap_col] > cutoff


def by_date(df: pd.DataFrame, fn: Callable[[pd.DataFrame], pd.DataFrame], date_col: str = "formation") -> pd.DataFrame:
    """Apply a cross-sectional function independently on each formation date."""
    parts = [fn(g.copy()) for _, g in df.groupby(date_col, sort=True)]
    return pd.concat(parts) if parts else df.iloc[0:0]
