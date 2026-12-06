"""End-to-end tests of the point-in-time panel and backtest on SIMULATED data with known answers."""
import numpy as np
import pandas as pd

from valuelab import backtest as bt
from valuelab import config
from valuelab import panel as pn

N = 40
config.WAVG_MKTCAP_TO_SIZE = 1e12
config.MAX_MKTCAP_TO_SIZE = 1e12   # fixture balance sheets are tiny; the plausibility rule has its own test below
SPECIAL_LATE, SPECIAL_MAR = 41, 42


def make_data(inject_scale_error=False):
    ciks = list(range(1, N + 1)) + [SPECIAL_LATE, SPECIAL_MAR]
    tick = {c: f"T{c}" for c in ciks}
    rows = []

    def add(c, fld, end, filed, val):
        rows.append((c, fld, pd.Timestamp(end), pd.Timestamp(filed), float(val), "a"))

    for c in ciks:
        for fy in range(2008, 2017):
            end, filed = pd.Timestamp(fy, 12, 31), pd.Timestamp(fy, 12, 31) + pd.Timedelta(days=75)
            if c == SPECIAL_LATE and fy == 2010:
                filed = pd.Timestamp("2011-09-15")          # filed AFTER the July 2011 formation
            if c == SPECIAL_MAR:
                end = pd.Timestamp(fy, 3, 31); filed = end + pd.Timedelta(days=60)
            vals = dict(revenue=1000 + 10 * c, cogs=600, ebit=100 + c, pretax_income=95 + c, interest_expense=5,
                        net_income=80 + c, cfo=120 + c, capex=30, assets=2000, cash=100, debt_lt=300)
            for k, v in vals.items():
                add(c, k, end, filed, v)
            cover_end = pd.Timestamp(fy + 1, 2, 15)
            sh = 1e6 + 1e4 * c
            if c == 1 and cover_end >= pd.Timestamp("2012-02-01"):
                sh *= 2                                       # 2:1 split on 2012-01-15
            if c == 2:
                sh = (1e6 + 2e4) * 0.95 ** (fy + 1 - 2009)   # 5% buyback every year
            add(c, "shares_cover", cover_end, filed if c < SPECIAL_LATE else cover_end + pd.Timedelta(days=30), sh)
    f = pd.DataFrame(rows, columns=["cik", "field", "end", "filed", "value", "accn"])
    if inject_scale_error:   # a filer tags cik 5's Feb-2013 cover shares 1000x too large
        hit = (f.cik == 5) & (f.field == "shares_cover") & (f.end == pd.Timestamp("2013-02-15"))
        f.loc[hit, "value"] *= 1000
    meta = pd.DataFrame({"cik": ciks, "name": [f"Co{c}" for c in ciks],
                         "sic": ["3571" if c <= 20 else "2000" for c in ciks], "n_fact_rows": 10})
    uni = pd.DataFrame({"cik": ciks, "ticker": [tick[c] for c in ciks], "multi_class": False})
    months = pd.period_range("2009-06", "2017-12", freq="M")
    prow = []
    for c in ciks:
        p0, g = 20 + c, 0.004 + 0.0004 * (c % 7)
        for i, m in enumerate(months):
            first, last = p0 * (1 + g) ** i, p0 * (1 + g) ** (i + 0.95)
            prow.append((tick[c], str(m), first, last, first, last))
    prices = pd.DataFrame(prow, columns=["ticker", "month", "first_adj", "last_adj", "first_raw", "last_raw"])
    splits = pd.DataFrame({"ticker": ["T1"], "date": [pd.Timestamp("2012-01-15")], "ratio": [2.0]})
    d48 = pd.DataFrame({"code": [1, 2], "name": ["Tech", "Food"], "sic_lo": [3500, 2000], "sic_hi": [3599, 2099]})
    d12 = pd.DataFrame({"code": [1, 2], "name": ["Manuf", "Food"], "sic_lo": [3000, 2000], "sic_hi": [3999, 2099]})
    return f, meta, uni, prices, splits, d48, d12


def build():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    return pn.build_panel(f, meta, uni, prices, splits, d48, d12, range(2011, 2018)), prices


def test_point_in_time_rules():
    panel, _ = build()
    g = panel[panel.formation == "2011-07-01"].set_index("cik")
    assert g.loc[5, "fy_end"] == pd.Timestamp("2010-12-31")        # filed Mar 2011, FYE+6m < Jul 1
    assert g.loc[SPECIAL_LATE, "fy_end"] == pd.Timestamp("2009-12-31")   # FY2010 filed after formation
    assert g.loc[SPECIAL_MAR, "fy_end"] == pd.Timestamp("2010-03-31")    # Mar-2011 FYE: lag rule not met
    assert (g["fy_end"] < pd.Timestamp("2011-01-01")).all()


def test_split_handling_and_market_cap():
    panel, prices = build()
    t1 = prices[prices.ticker == "T1"].set_index("month")
    for Y in (2011, 2013):
        row = panel[(panel.cik == 1) & (panel.formation == f"{Y}-07-01")].iloc[0]
        expected = t1.loc[f"{Y}-07", "first_raw"] * 2.02e6      # same economic value before/after the split
        assert abs(row.mktcap / expected - 1) < 1e-9, (Y, row.mktcap, expected)
    assert (panel[panel.cik == 1].d_shares.abs() < 1e-9).all()  # split is NOT a buyback


def test_buyback_signal():
    panel, _ = build()
    r = panel[(panel.cik == 2) & (panel.formation == "2013-07-01")].iloc[0]
    assert abs(r.d_shares - (-0.05)) < 1e-6


def test_lags_for_normalized_earnings():
    panel, _ = build()
    r = panel[(panel.cik == 7) & (panel.formation == "2014-07-01")].iloc[0]
    assert r.fy_end == pd.Timestamp("2013-12-31") and r.net_income_l0 == 87 and r.net_income_l3 == 87
    assert not pd.isna(r.net_income_l5) and pd.isna(r.net_income_l6)   # FY2008 exists, FY2007 does not
    r11 = panel[(panel.cik == 7) & (panel.formation == "2011-07-01")].iloc[0]
    assert pd.isna(r11.net_income_l3)          # only FY2008-2010 exist -> lags 3+ missing


def test_returns_conventions():
    panel, prices = build()
    rets = bt.stock_returns_wide(prices)
    p = prices[prices.ticker == "T9"].set_index("month")
    assert abs(rets.loc[pd.Period("2012-07"), "T9"] - (p.loc["2012-07", "last_adj"] / p.loc["2012-07", "first_adj"] - 1)) < 1e-12
    assert abs(rets.loc[pd.Period("2012-08"), "T9"] - (p.loc["2012-08", "last_adj"] / p.loc["2012-07", "last_adj"] - 1)) < 1e-12


def test_portfolio_compounds_to_weighted_annual_return():
    panel, prices = build()
    rets = bt.stock_returns_wide(prices)
    scored = bt.score_panel(panel, bt.ScreenParams())
    for weighting in ("value", "equal"):
        dec = bt.decile_returns(scored, rets, weighting)
        g = scored[(scored.formation == "2012-07-01") & (scored.decile == 10)]
        w = bt.make_weights(g, weighting)
        expected = float((w.values * g.set_index("ticker").loc[w.index, "ret_hold"].values).sum())
        got = float((1 + dec.loc["2012-07":"2013-06", 10]).prod() - 1)
        assert abs(got - expected) < 1e-9, (weighting, got, expected)


def test_screen_rules_and_pitch_exclusion():
    panel, _ = build()
    p = bt.ScreenParams(exclude_tickers=("T3",))
    s = bt.score_panel(panel, p)
    assert "T3" not in set(s.ticker)
    one = s[s.formation == "2013-07-01"]
    assert one.decile.notna().sum() > 0 and one.decile.max() == 10 and one.decile.min() == 1
    # size cut removed roughly the smallest 40% of market caps
    all_n = (panel.formation == "2013-07-01").sum()
    assert len(one) <= 0.62 * all_n + 1


def test_end_to_end_with_normalized_and_industry_adjust():
    panel, prices = build()
    rets = bt.stock_returns_wide(prices)
    sp = pd.DataFrame({"month": [str(m) for m in pd.period_range("2009-06", "2017-12", freq="M")]})
    sp["first"] = 1000 * 1.006 ** np.arange(len(sp)); sp["last"] = 1000 * 1.006 ** (np.arange(len(sp)) + .95)
    ff = pd.DataFrame({"month_end": pd.period_range("2009-06", "2017-12", freq="M").to_timestamp("M"), "rf": 0.0002})
    mkt, rf = bt.benchmark_returns(sp, ff)
    res = bt.run_backtest(panel, bt.ScreenParams(normalized=True, norm_years=3, industry_adjust=True), rets, mkt, rf)
    assert {"cagr", "sharpe", "sortino", "max_drawdown", "alpha", "beta", "r2"} <= set(res["stats"].columns)
    assert 10 in res["stats"].index and "sp500tr" in res["stats"].index
    assert res["annual"].shape[1] == 10


def test_share_scale_error_is_repaired():
    f, meta, uni, prices, splits, d48, d12 = make_data(inject_scale_error=True)
    panel = pn.build_panel(f, meta, uni, prices, splits, d48, d12, range(2012, 2015))
    px = prices[(prices.ticker == "T5") & (prices.month == "2013-07")].first_raw.iloc[0]
    r = panel[(panel.cik == 5) & (panel.formation == "2013-07-01")].iloc[0]
    assert abs(r.mktcap / (px * (1e6 + 5e4)) - 1) < 1e-9          # back to the sane share count
    assert abs(r.d_shares) < 1e-9


def test_capped_weights():
    w = pd.Series([100.0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10])
    out = bt.cap_weights(w / w.sum(), 0.10)
    assert abs(out.sum() - 1) < 1e-9 and out.max() <= 0.10 + 1e-9 and out.iloc[0] == out.max()


def test_implausible_market_cap_is_dropped():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    # blow up one company's PRICE history 1,000,000x (like Yahoo's broken reverse-split adjustment)
    prices = prices.copy()
    hit = prices.ticker == "T9"
    for c in ["first_adj", "last_adj", "first_raw", "last_raw"]:
        prices.loc[hit, c] = prices.loc[hit, c] * 1e6
    old = config.MAX_MKTCAP_TO_SIZE
    config.MAX_MKTCAP_TO_SIZE = 1000
    try:
        # fixture assets are 2000 => any cap above 2e6 is "implausible"; use bigger balance sheet for the others
        f = f.copy(); f.loc[f.field.isin(["assets", "revenue"]), "value"] *= 1e5
        panel = pn.build_panel(f, meta, uni, prices, splits, d48, d12, range(2012, 2014), verbose=False)
    finally:
        config.MAX_MKTCAP_TO_SIZE = 1e12
    t9 = panel[panel.ticker == "T9"]
    assert t9.mktcap.isna().all() and t9.mktcap_implausible.all()
    others = panel[panel.ticker != "T9"]
    assert others.mktcap.notna().mean() > 0.95


def test_class_share_fix_uses_weighted_average():
    """A dual-class firm whose cover count covers only ONE class gets the all-class weighted average instead."""
    f, meta, uni, prices, splits, d48, d12 = make_data()
    rows = []
    for fy in range(2008, 2017):
        end, filed = pd.Timestamp(fy, 12, 31), pd.Timestamp(fy, 12, 31) + pd.Timedelta(days=75)
        rows.append((7, "wavg_basic", end, filed, 1.07e6 * 4, "a"))        # true total: 4.28M shares
    extra = pd.DataFrame(rows, columns=f.columns)
    f2 = pd.concat([f, extra], ignore_index=True)
    # cover count (1.07M) is only ~25% of the weighted average -> replaced
    panel = pn.build_panel(f2, meta, uni, prices, splits, d48, d12, range(2012, 2014), verbose=False)
    r = panel[(panel.cik == 7) & (panel.formation == "2013-07-01")].iloc[0]
    assert r.shares_src == "wavg_classfix" and abs(r.shares - 4.28e6) < 1
    other = panel[(panel.cik == 8) & (panel.formation == "2013-07-01")].iloc[0]
    assert other.shares_src == "cover"
    # a firm with ONLY weighted-average data (Meta-like) still gets a market cap
    f3 = f[~((f.cik == 9) & f.field.isin(["shares_cover"]))]
    f3 = pd.concat([f3, pd.DataFrame([(9, "wavg_basic", pd.Timestamp(fy, 12, 31), pd.Timestamp(fy, 12, 31) + pd.Timedelta(days=75),
                                        1.09e6, "a") for fy in range(2008, 2017)], columns=f.columns)], ignore_index=True)
    p3 = pn.build_panel(f3, meta, uni, prices, splits, d48, d12, range(2012, 2014), verbose=False)
    r9 = p3[(p3.cik == 9) & (p3.formation == "2013-07-01")].iloc[0]
    assert r9.shares_src == "wavg" and r9.mktcap > 0 and abs(r9.d_shares) < 1e-9


def test_spike_repair_does_not_touch_real_changes():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    # company 3: a genuine 10x one-time issuance that persists (neighbours agree after it) must NOT be altered
    hit = (f.cik == 3) & (f.field == "shares_cover") & (f.end >= pd.Timestamp("2012-01-01"))
    f.loc[hit, "value"] *= 10
    cik2tic = {c: f"T{c}" for c in range(1, 60)}
    out, stats = pn.fix_share_scale(f, cik2tic, pn._split_map(splits))
    a = out[(out.cik == 3) & (out.field == "shares_cover")].sort_values("end").value.values
    b = f[(f.cik == 3) & (f.field == "shares_cover")].sort_values("end").value.values
    assert len(a) == len(b) and np.allclose(a, b)


def _extra(f, cik, field, value, years=range(2008, 2017), month=12, day=31, lag=75):
    rows = [(cik, field, pd.Timestamp(fy, month, day), pd.Timestamp(fy, month, day) + pd.Timedelta(days=lag), float(value), "a")
            for fy in years]
    return pd.concat([f, pd.DataFrame(rows, columns=f.columns)], ignore_index=True)


def _row(f, meta, uni, prices, splits, d48, d12, cik, year=2013):
    panel = pn.build_panel(f, meta, uni, prices, splits, d48, d12, range(2012, 2015), verbose=False)
    return panel[(panel.cik == cik) & (panel.formation == f"{year}-07-01")].iloc[0]


def test_vote_cover_wrong_scale_for_three_years_bs_and_wavg_win():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    bad = (f.cik == 11) & (f.field == "shares_cover") & (f.end >= pd.Timestamp("2011-01-01")) & (f.end <= pd.Timestamp("2013-12-31"))
    f.loc[bad, "value"] *= 1000
    f = _extra(f, 11, "shares_bs", 1.11e6)
    f = _extra(f, 11, "wavg_basic", 1.11e6)
    r = _row(f, meta, uni, prices, splits, d48, d12, 11, 2012)
    assert r.shares_src == "balance_sheet" and abs(r.shares - 1.11e6) < 1


def test_wavg_with_wrong_scale_is_ignored_when_cover_is_fine():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    f = _extra(f, 12, "wavg_basic", 1.12e6 * 1000)      # O-I Glass: weighted average 1000x too big
    f = _extra(f, 13, "wavg_basic", 1.13e6 / 1000)      # Merck: weighted average 1000x too small
    r12 = _row(f, meta, uni, prices, splits, d48, d12, 12)
    r13 = _row(f, meta, uni, prices, splits, d48, d12, 13)
    assert r12.shares_src == "cover" and abs(r12.shares - 1.12e6) < 1
    assert r13.shares_src == "cover" and abs(r13.shares - 1.13e6) < 1


def test_stale_share_counts_are_ignored():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    f = f[~((f.cik == 14) & f.field.isin(["shares_cover"]) & (f.end > pd.Timestamp("2010-12-31")))]   # cover stops after 2010
    f = _extra(f, 14, "wavg_basic", 1.14e6)
    r = _row(f, meta, uni, prices, splits, d48, d12, 14, 2013)
    assert r.shares_src == "wavg" and abs(r.shares - 1.14e6) < 1


def test_mktcap_spike_filter():
    yrs = [pd.Timestamp(y, 7, 1) for y in range(2012, 2017)]
    rows = []
    for y, v in zip(yrs, [1e9, 1.1e9, 1e12, 0.9e9, 1e9]):          # cik 1: isolated 1000x spike in 2014
        rows.append((1, y, v))
    for y, v in zip(yrs, [1e9, 5e9, 30e9, 40e9, 45e9]):             # cik 2: a genuine boom, must be left alone
        rows.append((2, y, v))
    for y, v in zip(yrs, [1e9, 1e9, 1e9, 1.2e9, 900e9]):            # cik 3: spike in the LAST year (second-last pair agrees)
        rows.append((3, y, v))
    p = pd.DataFrame(rows, columns=["cik", "formation", "mktcap"])
    p["mktcap_implausible"] = False
    out = pn.flag_mktcap_spikes(p)
    flagged = out[out.mktcap_implausible]
    assert sorted(zip(flagged.cik, flagged.formation.dt.year)) == [(1, 2014), (3, 2016)]
    assert out[(out.cik == 2)].mktcap.notna().all()


def test_wavg_only_share_count_gets_stricter_size_check():
    f, meta, uni, prices, splits, d48, d12 = make_data()
    f = f[~((f.cik == 16) & f.field.isin(["shares_cover", "shares_bs"]))]
    f = _extra(f, 16, "wavg_basic", 1.16e6)
    f = _extra(f, 17, "wavg_basic", 1.17e6)
    f = f[~((f.cik == 17) & f.field.isin(["shares_cover", "shares_bs"]))]
    f.loc[(f.cik == 17) & (f.field == "wavg_basic"), "value"] *= 1000     # RBCAA-type 1000x-too-big weighted average
    size = f[(f.cik == 17) & f.field.isin(["assets", "revenue"])].value.max()
    config.MAX_MKTCAP_TO_SIZE, config.WAVG_MKTCAP_TO_SIZE = 1e12, 1e12
    ok = pn.build_panel(f, meta, uni, prices, splits, d48, d12, range(2013, 2014), verbose=False)
    mc = ok[(ok.cik == 17)].mktcap.iloc[0]
    config.WAVG_MKTCAP_TO_SIZE = max(1.0, mc / size / 2)                # a limit just below this firm's ratio
    try:
        bad = pn.build_panel(f, meta, uni, prices, splits, d48, d12, range(2013, 2014), verbose=False)
    finally:
        config.WAVG_MKTCAP_TO_SIZE = 1e12
    assert bad[bad.cik == 17].mktcap_implausible.iloc[0] and np.isnan(bad[bad.cik == 17].mktcap.iloc[0])
    assert ok[ok.cik == 17].shares_src.iloc[0] == "wavg"
