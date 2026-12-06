"""Point-in-time research panel: one row per (formation date, company).

For each 1 July formation date T the panel uses ONLY information public on T:
  * annual (10-K) statements whose filing date <= T AND fiscal year-end + 6 months < T  (Class 9 rule)
  * the latest vintage of each fact filed on or before T (restatement-safe)
  * statements no older than STALE_MONTHS (a company that stopped filing drops out)
Market cap = first July trading-day close x shares, with splits handled (see _split_after).
Share count source order: cover page -> balance sheet -> weighted-average (all classes). If the cover/balance-sheet
count is far below the weighted average (a multi-class firm reporting one class) or >20x above it (unit-scale
error) the weighted average is used instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, ratios
from .french import map_sic

LEVEL_FIELDS = ["revenue", "cogs", "gross_profit", "ebit", "pretax_income", "interest_expense",
                "costs_and_expenses", "net_income", "cfo", "capex", "assets", "cash", "debt_lt", "debt_cur",
                "lease_lt", "lease_cur", "buyback_cash", "issuance_cash"]
SHARE_FIELDS = ["shares_cover", "shares_bs", "wavg_basic", "wavg_diluted"]
LAG_METRICS = ["net_income", "ebit_used", "fcf", "gp", "revenue", "assets", "cfo"]
MAX_LAG = 6
STALE_MONTHS = 21
CORE_FOR_FY = ["assets", "net_income", "cfo", "revenue"]
CLASSFIX_RATIO = 0.6   # cover/balance-sheet count below 60% of the weighted average => one class only
SCALEFIX_RATIO = 20.0  # ... or more than 20x the weighted average => unit-scale error in the filing


def clean_facts(f: pd.DataFrame) -> pd.DataFrame:
    """Data-quality filter: a period cannot end after it was filed (catches typo'd dates like FY2034)."""
    f = f.copy()
    f["cik"] = f["cik"].astype("int64")
    return f[(f["end"] <= f["filed"])].reset_index(drop=True)


def _split_map(splits: pd.DataFrame) -> dict:
    out = {}
    if splits is not None and len(splits):
        for t, g in splits.groupby("ticker"):
            out[t] = (pd.to_datetime(g["date"]).values.astype("datetime64[ns]"), g["ratio"].values.astype(float))
    return out


def _split_after(smap: dict, ticker, date) -> float:
    """Product of all split ratios dated AFTER `date` (through today).
    Yahoo 'Close' is split-adjusted to today, shares in filings are as-of-then, so
    market cap = Close x (splits after the share-count date) x shares-as-reported."""
    arr = smap.get(ticker)
    if arr is None or pd.isna(date):
        return 1.0
    dates, ratios_ = arr
    return float(np.prod(ratios_[dates > np.datetime64(date)]))


def _basis(df: pd.DataFrame, date_col: str, cik2tic: dict, smap: dict, cik_col=None) -> np.ndarray:
    idx = df.index if cik_col is None else df[cik_col]
    return np.array([_split_after(smap, cik2tic.get(c), d) for c, d in zip(idx, df[date_col])])


def fix_share_scale(f: pd.DataFrame, cik2tic: dict, smap: dict) -> tuple[pd.DataFrame, dict]:
    """Repair isolated unit-scale errors in reported share counts (e.g. 47,000,000 tagged as 47,000,000,000).

    An observation is an ISOLATED SPIKE when, on the same split-adjusted basis, it is more than ~20x away from its
    neighbours in time while those neighbours agree with each other (within ~3x). Spikes are multiplied by
    10^(+-3 or +-6) if that lands within ~3x of the neighbours, otherwise dropped. Genuine changes (issuance,
    buybacks, splits) move several observations together and are never touched. Uses only share counts and the split
    table, never prices or returns.
    """
    mask = f["field"].isin(SHARE_FIELDS) & (f["value"] > 0)
    sh = f[mask]
    if sh.empty:
        return f, dict(observations=0, fixed=0, dropped=0)
    u = (sh.sort_values(["cik", "field", "end", "filed"]).groupby(["cik", "field", "end"], as_index=False)["value"].last())
    u["s_after"] = [_split_after(smap, cik2tic.get(c), d) for c, d in zip(u["cik"], u["end"])]
    u["lg"] = np.log10(u["value"] * u["s_after"])
    g = u.groupby(["cik", "field"])["lg"]
    p1, p2, n1, n2 = g.shift(1), g.shift(2), g.shift(-1), g.shift(-2)
    both = p1.notna() & n1.notna()
    ref = pd.Series(np.nan, index=u.index)
    ok_both = both & ((p1 - n1).abs() < 0.5)
    ref[ok_both] = ((p1 + n1) / 2)[ok_both]
    ok_last = p1.notna() & n1.isna() & p2.notna() & ((p1 - p2).abs() < 0.5)
    ref[ok_last] = p1[ok_last]
    ok_first = n1.notna() & p1.isna() & n2.notna() & ((n1 - n2).abs() < 0.5)
    ref[ok_first] = n1[ok_first]
    dev = u["lg"] - ref
    bad = dev.abs() > 1.3
    adj = pd.Series(0.0, index=u.index)
    fixed = pd.Series(False, index=u.index)
    for a in (-3, 3, -6, 6):
        cand = bad & ~fixed & ((dev + a).abs() < 0.5)
        adj[cand] = a
        fixed |= cand
    drop = bad & ~fixed
    u["factor"] = 10.0 ** adj
    u["drop"] = drop
    key = ["cik", "field", "end"]
    out = f[mask].merge(u[key + ["factor", "drop"]], on=key, how="left")
    out["value"] = out["value"] * out["factor"].fillna(1.0)
    out = out[~out["drop"].fillna(False)].drop(columns=["factor", "drop"])
    stats = dict(observations=int(len(u)), fixed=int(fixed.sum()), dropped=int(drop.sum()))
    return pd.concat([f[~mask], out[f.columns]], ignore_index=True), stats


def _latest(e: pd.DataFrame, field: str, sort=("cik", "end", "filed")) -> pd.DataFrame:
    x = e[(e.field == field) & (e.value > 0)].sort_values(list(sort))
    return x.groupby("cik").tail(1).set_index("cik")[["end", "value"]]


def _prior_count(rows: pd.DataFrame, cur_dates: pd.Series, cik2tic: dict, smap: dict) -> pd.Series:
    """Count ~1 year before `cur_dates`, restated to today's split basis."""
    m = rows.merge(cur_dates.rename("cur_date").rename_axis(None), left_on="cik", right_index=True)
    m["gap"] = (m["cur_date"] - m["end"]).dt.days
    cand = m[(m.gap >= 265) & (m.gap <= 465)].copy()
    cand["dist"] = (cand.gap - 365).abs()
    prev = cand.sort_values("dist").groupby("cik").head(1).set_index("cik")
    if prev.empty:
        return pd.Series(dtype=float)
    return prev["value"] * pd.Series([_split_after(smap, cik2tic.get(c), d) for c, d in zip(prev.index, prev["end"])],
                                     index=prev.index)


STALE_SHARES_MONTHS = 21
AGREE = 1.7            # two share counts "agree" if within 1.7x of each other


def _agree(x: pd.Series, y: pd.Series, tol: float = AGREE) -> pd.Series:
    hi, lo = np.maximum(x, y), np.minimum(x, y)
    return (lo > 0) & (hi / lo < tol)


def _src_frame(e: pd.DataFrame, field: str, sort, prefix: str) -> pd.DataFrame:
    x = e[(e.field == field) & (e.value > 0)].sort_values(sort)
    return x.groupby("cik").tail(1).set_index("cik")[["end", "value"]].add_prefix(prefix)


def _shares_at(f_sh: pd.DataFrame, T, cik2tic: dict, smap: dict) -> pd.DataFrame:
    """Shares outstanding known on T plus the YoY change (Class 8 repurchase signal), split-adjusted.

    Sources: cover page (c), balance sheet (b), weighted average (w, all classes). Each is ignored if older than
    STALE_SHARES_MONTHS. Weighted averages have unreliable SCALE in some filings (1000x too big or too small), so
    they are never trusted blindly:
      * cover and balance sheet agree            -> use cover
      * they disagree                            -> use the one nearer the weighted average (if trustworthy)
      * base far BELOW the weighted average (2%-80% of it): the base reports one share class only -> use weighted average
      * only a weighted average exists           -> use it (the market-cap plausibility rules catch scale errors)
    """
    e_all = f_sh[f_sh["filed"] <= T]
    e = e_all[e_all["end"] >= T - pd.DateOffset(months=STALE_SHARES_MONTHS)]
    sh = pd.concat([_src_frame(e, "shares_cover", ["cik", "filed", "end"], "c_"),
                    _src_frame(e, "shares_bs", ["cik", "end", "filed"], "b_"),
                    _src_frame(e, "wavg_basic", ["cik", "end", "filed"], "wb_"),
                    _src_frame(e, "wavg_diluted", ["cik", "end", "filed"], "wd_")], axis=1)
    cols = ["shares_date", "shares", "shares_src", "s_after", "shares_tb", "shares_prev_tb", "d_shares"]
    if sh.empty:
        return pd.DataFrame(columns=cols)

    def tb(prefix):
        d = sh[f"{prefix}_end"]
        return sh[f"{prefix}_value"] * _basis(sh.assign(_d=d), "_d", cik2tic, smap)

    c, b, wb, wd = tb("c"), tb("b"), tb("wb"), tb("wd")
    w = wb.combine_first(wd)
    w_trust = w.notna() & ~(wb.notna() & wd.notna() & ~_agree(wb, wd, 1.5))
    w = w.where(w_trust)
    dis = c.notna() & b.notna() & ~_agree(c, b)
    closer_b = dis & w.notna() & (np.log10(b / w).abs() < np.log10(c / w).abs())
    src = pd.Series("none", index=sh.index, dtype=object)
    src[b.notna()] = "balance_sheet"
    src[c.notna() & ~closer_b] = "cover"
    base = c.where(src == "cover", b.where(src == "balance_sheet"))
    r = base / w
    classfix = base.notna() & w.notna() & (r >= 0.02) & (r < CLASSFIX_RATIO)
    only_w = base.isna() & w.notna()
    src[classfix] = "wavg_classfix"
    src[only_w] = "wavg"
    sh["shares_src"] = src
    sh = sh[sh["shares_src"] != "none"].copy()
    if sh.empty:
        return pd.DataFrame(columns=cols)
    use_w = sh["shares_src"].isin(["wavg", "wavg_classfix"])
    w_basic = sh["wb_value"].notna() & w_trust.reindex(sh.index)
    w_val = sh["wb_value"].where(sh["wb_value"].notna(), sh["wd_value"])
    w_date = sh["wb_end"].where(sh["wb_value"].notna(), sh["wd_end"])
    sh["shares"] = np.select([sh.shares_src == "cover", sh.shares_src == "balance_sheet"], [sh["c_value"], sh["b_value"]],
                             default=w_val)
    sh["shares_date"] = pd.to_datetime(np.where(sh.shares_src == "cover", sh["c_end"],
                                                np.where(sh.shares_src == "balance_sheet", sh["b_end"], w_date)))
    sh["s_after"] = _basis(sh, "shares_date", cik2tic, smap)
    sh["shares_tb"] = sh["shares"] * sh["s_after"]
    # YoY change: cover-based when the count came from the cover page, otherwise from weighted averages
    cover_all = e_all[(e_all.field == "shares_cover") & (e_all.value > 0)]
    prev_c = _prior_count(cover_all, sh.loc[sh.shares_src == "cover", "shares_date"], cik2tic, smap)
    wb_rows = e_all[(e_all.field == "wavg_basic") & (e_all.value > 0)]
    wd_rows = e_all[(e_all.field == "wavg_diluted") & (e_all.value > 0) & ~e_all.cik.isin(wb_rows.cik)]
    wa_rows = pd.concat([wb_rows, wd_rows])
    wa_cur_date = sh["wb_end"].where(sh["wb_value"].notna(), sh["wd_end"])
    prev_w = _prior_count(wa_rows, wa_cur_date.dropna(), cik2tic, smap)
    wa_now_tb = (sh["wb_value"].where(sh["wb_value"].notna(), sh["wd_value"])
                 * _basis(sh.assign(_d=wa_cur_date), "_d", cik2tic, smap))
    from_cover = sh["shares_src"] == "cover"
    prev = prev_c.reindex(sh.index).where(from_cover)
    now = sh["shares_tb"].where(from_cover)
    use_wy = prev.isna() & wa_now_tb.notna() & prev_w.reindex(sh.index).notna()
    prev = prev.where(~use_wy, prev_w.reindex(sh.index))
    now = now.where(~use_wy, wa_now_tb)
    sh["shares_prev_tb"] = prev
    sh["d_shares"] = now / prev - 1.0
    return sh[cols]


def _statements_at(f: pd.DataFrame, T) -> pd.DataFrame:
    """Latest eligible fiscal year plus MAX_LAG prior years, point-in-time, one row per company."""
    lag_cut = T - pd.DateOffset(months=config.ACCOUNTING_LAG_MONTHS)
    d = f[f.field.isin(LEVEL_FIELDS) & (f.filed <= T) & (f.end < lag_cut)]
    d = d.sort_values("filed").groupby(["cik", "end", "field"], as_index=False)["value"].last()
    wide = d.pivot(index=["cik", "end"], columns="field", values="value").reindex(columns=LEVEL_FIELDS).reset_index()
    wide["ebit_used"] = ratios.operating_income(wide)
    wide["gp"] = ratios.gross_profit(wide)
    wide["fcf"] = wide["cfo"] - wide["capex"]
    valid = wide[wide[CORE_FOR_FY].notna().any(axis=1)]
    latest_end = valid.groupby("cik")["end"].max().rename("fy_end")
    latest_end = latest_end[latest_end >= T - pd.DateOffset(months=STALE_MONTHS)]
    base = wide.merge(latest_end.reset_index(), left_on=["cik", "end"], right_on=["cik", "fy_end"]).drop(columns="end")
    base = base.set_index("cik")
    rb = wide[["cik", "end"] + LAG_METRICS].sort_values("end")
    tgt = latest_end.reset_index()
    for k in range(1, MAX_LAG + 1):
        t = tgt.copy()
        t["key"] = t["fy_end"] - pd.Timedelta(days=int(round(365.25 * k)))
        m = pd.merge_asof(t.sort_values("key"), rb, left_on="key", right_on="end", by="cik",
                          direction="nearest", tolerance=pd.Timedelta(days=60))
        m = m.set_index("cik")[LAG_METRICS]
        m.columns = [f"{c}_l{k}" for c in LAG_METRICS]
        base = base.join(m)
    for c in LAG_METRICS:
        base[f"{c}_l0"] = base[c]
    return base


def flag_mktcap_spikes(panel: pd.DataFrame, factor: float = config.MKTCAP_SPIKE_FACTOR) -> pd.DataFrame:
    """Set to NaN a market cap that is isolated from the same company's neighbouring formation dates by > factor x
    in the same direction while those neighbours agree with each other (within ~4x). Catches unit-scale errors."""
    p = panel.sort_values(["cik", "formation"]).copy()
    lg = np.log10(p["mktcap"].where(p["mktcap"] > 0))
    g = lg.groupby(p["cik"])
    p1, p2, n1, n2 = g.shift(1), g.shift(2), g.shift(-1), g.shift(-2)
    tol = np.log10(4.0)
    ref = pd.Series(np.nan, index=p.index)
    both = p1.notna() & n1.notna() & ((p1 - n1).abs() < tol)
    ref[both] = ((p1 + n1) / 2)[both]
    last = p1.notna() & n1.isna() & p2.notna() & ((p1 - p2).abs() < tol)
    ref[last] = p1[last]
    first = n1.notna() & p1.isna() & n2.notna() & ((n1 - n2).abs() < tol)
    ref[first] = n1[first]
    spike = (lg - ref).abs() > np.log10(factor)
    p.loc[spike, "mktcap"] = np.nan
    p["mktcap_implausible"] = p["mktcap_implausible"] | spike
    return p.reset_index(drop=True)


def apply_wavg_size_rule(panel: pd.DataFrame) -> pd.DataFrame:
    """Idempotent: re-applies the stricter plausibility limit for weighted-average-only share counts to an already built
    panel (so older panel files get the fix without rebuilding), then recomputes the yields."""
    p = panel.copy()
    size = np.fmax(p["assets"].astype(float), p["revenue"].astype(float))
    bad = (p["shares_src"].isin(["wavg", "wavg_classfix"]) & p["mktcap"].notna() & (size > 0)
           & (p["mktcap"] > config.WAVG_MKTCAP_TO_SIZE * size))
    p.loc[bad, "mktcap"] = np.nan
    p["mktcap_implausible"] = p["mktcap_implausible"] | bad
    return ratios.add_yields(p) if bad.any() else p


def build_panel(f, meta, uni, prices, splits, ff48, ff12, years, verbose=True) -> pd.DataFrame:
    f = clean_facts(f)
    uni = uni.copy(); uni["cik"] = uni["cik"].astype("int64")
    cik2tic = uni.set_index("cik")["ticker"].to_dict()
    smap = _split_map(splits)
    f, fix_stats = fix_share_scale(f, cik2tic, smap)
    if verbose:
        print(f"Share-count cleaning (isolated spikes only): {fix_stats}")
    px = prices.copy(); px["month"] = px["month"].astype(str)
    sh_all = f[f.field.isin(SHARE_FIELDS)]
    stmt_f = f[~f.field.isin(SHARE_FIELDS)]

    m = meta.copy(); m["cik"] = m["cik"].astype("int64")
    m["sic_n"] = pd.to_numeric(m["sic"], errors="coerce")
    m["ff48"] = map_sic(m["sic_n"], ff48).values
    m["ff12"] = map_sic(m["sic_n"], ff12).values
    m["is_financial"] = m["sic_n"].between(*config.EXCLUDED_SECTOR_SIC_RANGES[0])
    m = m.set_index("cik")[["name", "sic_n", "ff48", "ff12", "is_financial"]].rename(columns={"sic_n": "sic"})
    last_month_avail = px["month"].max()

    parts = []
    for Y in years:
        T = pd.Timestamp(Y, config.FORMATION_MONTH, 1)
        st = _statements_at(stmt_f, T)
        sh = _shares_at(sh_all, T, cik2tic, smap)
        entry = px[px.month == f"{Y}-07"].set_index("ticker")[["first_raw", "first_adj"]]
        win = px[(px.month >= f"{Y}-07") & (px.month <= f"{Y + 1}-06")].sort_values("month")
        exit_ = win.groupby("ticker").tail(1).set_index("ticker")["last_adj"].rename("exit_adj")
        d = st.join(sh, how="inner").join(m, how="left")
        d["ticker"] = d.index.map(cik2tic)
        d = d.join(entry, on="ticker", how="inner").join(exit_, on="ticker")
        d["mktcap"] = d["first_raw"].astype(float) * d["s_after"] * d["shares"]
        # plausibility: market cap vastly larger than both total assets and revenue => data error (bad price/split table)
        size = np.fmax(d["assets"].astype(float), d["revenue"].astype(float))
        limit = np.where(d["shares_src"].isin(["wavg", "wavg_classfix"]), config.WAVG_MKTCAP_TO_SIZE, config.MAX_MKTCAP_TO_SIZE)
        d["mktcap_implausible"] = size.notna() & (size > 0) & (d["mktcap"] > limit * size)
        d.loc[d["mktcap_implausible"], "mktcap"] = np.nan
        d["ret_hold"] = d["exit_adj"] / d["first_adj"] - 1.0
        d["hold_complete"] = last_month_avail >= f"{Y + 1}-06"
        d["formation"] = T
        d = d.reset_index().rename(columns={"index": "cik"})
        parts.append(d)
    panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    panel = flag_mktcap_spikes(panel)
    panel = ratios.add_yields(panel)
    mc = panel.merge(uni[["cik", "multi_class"]], on="cik", how="left")["multi_class"].values
    panel["multi_class"] = mc
    num = panel.select_dtypes("float64").columns
    keep64 = ("mktcap", "shares", "shares_tb", "shares_prev_tb", "ret_hold", "wa_shares")
    return panel.astype({c: "float32" for c in num if c not in keep64})
