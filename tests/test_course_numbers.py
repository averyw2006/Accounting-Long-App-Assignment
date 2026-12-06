"""Unit tests that reproduce the numbers printed on the ACCT 3343 slides.
Run:  python tests/run_tests.py   (or `pytest` if installed)"""
import numpy as np
import pandas as pd

from valuelab import performance as perf
from valuelab import ranking, ratios
from valuelab.french import map_sic, parse_ff_monthly, parse_industry_defs
from valuelab.sec import extract_annual_facts


def test_empire_yields_class6():
    # Class 6 slides 14-17, EMP, CAD thousands/millions as printed
    df = pd.DataFrame([dict(mktcap=11_377_000, net_income=219_000, ebit=652_000, cfo=2_099_000,
                            capex=863_000, revenue=32_167_000, cogs=23_469_000,
                            debt_lt=7_857_000, debt_cur=0, lease_lt=0, lease_cur=0,
                            cash=291_000, assets=1.0)])
    out = ratios.add_yields(df)
    assert abs(out.earnings_yield[0] - 0.0192) < 0.0005          # slide says "= 2%"
    assert abs(out.tev[0] - 18_943_000) < 1
    assert abs(out.enterprise_yield[0] - 0.034) < 0.0005         # 3.4%
    assert abs(out.fcf_yield[0] - 0.065) < 0.0005                # 6.5%
    assert abs(out.gp_yield[0] - 0.459) < 0.0005                 # 45.9%


def test_missing_is_nan_not_zero():
    df = pd.DataFrame([dict(mktcap=100.0, net_income=np.nan, ebit=5.0, cfo=np.nan, capex=1.0,
                            cash=10.0, assets=np.nan)])
    out = ratios.add_yields(df)
    assert np.isnan(out.earnings_yield[0]) and np.isnan(out.fcf_yield[0])
    assert np.isnan(out.tev[0])             # no balance sheet -> debt unknown -> TEV unknown


def test_negative_earnings_keep_negative_yield():
    df = pd.DataFrame([dict(mktcap=100.0, net_income=-10.0, ebit=-5.0, cfo=1.0, capex=2.0,
                            cash=0.0, assets=1.0)])
    assert ratios.add_yields(df).earnings_yield[0] == -0.10


def test_class9_arithmetic():
    assert abs(perf.holding_period_return(33.976742, 54.958263) - 0.6175) < 5e-5
    assert abs(perf.holding_period_return(11939.3798828125, 13712.7099609375) - 0.1485) < 5e-5
    r = perf.weighted_return([.30, .25, .20, .15, .10], [-.0836, .4284, .3705, .3712, .1125])
    assert abs(r - 0.2231) < 5e-5


def test_cagr_sharpe_capm_drawdown():
    idx = pd.period_range("2015-01", periods=120, freq="M")
    rng = np.random.default_rng(0)
    mkt = pd.Series(rng.normal(0.008, 0.04, 120), index=idx)
    rf = pd.Series(0.001, index=idx)
    port = rf + 0.002 + 1.2 * (mkt - rf) + pd.Series(rng.normal(0, 1e-4, 120), index=idx)
    c = perf.capm(port, mkt, rf)
    assert abs(c["beta"] - 1.2) < 0.01 and abs(c["alpha"] - 0.024) < 0.002 and c["r2"] > 0.99
    const = pd.Series(0.01, index=idx)
    assert abs(perf.cagr(const) - (1.01 ** 12 - 1)) < 1e-12
    assert perf.max_drawdown(const) == 0
    dd = perf.max_drawdown(pd.Series([0.1, -0.5, 0.2], index=idx[:3]))
    assert abs(dd - (-0.5)) < 1e-12
    s = perf.summary(port, mkt, rf)
    assert s["sharpe"] > 0 and s["sortino"] > 0 and s["months"] == 120


def test_composite_and_deciles():
    rng = np.random.default_rng(1)
    n = 200
    d = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    d.loc[0, "b"] = np.nan
    strict = ranking.composite(d, ["a", "b"], require_all=True)
    assert np.isnan(strict.loc[0, "composite_score"])           # "need a horse"
    loose = ranking.composite(d, ["a", "b"], require_all=False, min_available=1)
    assert not np.isnan(loose.loc[0, "composite_score"])
    dec = ranking.assign_deciles(strict["composite_score"])
    assert dec.min() == 1 and dec.max() == 10
    # highest composite -> decile 10 (value)
    assert dec[strict["composite_score"].idxmax()] == 10


def test_industry_demean_fallback():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6.0], "ff48": [1, 1, 1, 2, 2, 3], "ff12": [1, 1, 1, 1, 1, 1]})
    out = ranking.industry_demean(df, "x", min_peers=3, winsor=False)
    assert list(out[:3]) == [-1, 0, 1]             # fine industry (3 peers): median 2
    assert abs(out[3] - (4 - 3.5)) < 1e-12          # falls back to ff12 median of all six = 3.5


def test_size_cut_bottom_40pct():
    d = pd.DataFrame({"mktcap": np.arange(1, 101, dtype=float)})
    keep = ranking.size_cut(d)
    assert keep.sum() == 60


def test_sec_extraction_point_in_time_and_filters():
    payload = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            {"start": "2023-01-01", "end": "2023-12-31", "val": 100, "form": "10-K", "filed": "2024-02-20", "accn": "a1"},
            {"start": "2023-01-01", "end": "2023-12-31", "val": 101, "form": "10-K/A", "filed": "2024-06-01", "accn": "a2"},
            {"start": "2023-10-01", "end": "2023-12-31", "val": 30, "form": "10-K", "filed": "2024-02-20", "accn": "a1"},  # quarter
            {"start": "2023-01-01", "end": "2023-12-31", "val": 99, "form": "10-Q", "filed": "2023-05-01", "accn": "q"}]}},
        "Assets": {"units": {"USD": [{"end": "2023-12-31", "val": 500, "form": "10-K", "filed": "2024-02-20", "accn": "a1"}]}}},
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            {"end": "2024-02-10", "val": 60, "form": "10-K", "filed": "2024-02-20", "accn": "a1"},
            {"end": "2024-02-10", "val": 40, "form": "10-K", "filed": "2024-02-20", "accn": "a1"}]}}}}}
    df = extract_annual_facts(123, payload)
    rev = df[df.field == "revenue"]
    assert sorted(rev.value) == [100.0, 101.0]               # both vintages kept; quarter & 10-Q dropped
    assert df[df.field == "shares_cover"].value.iloc[0] == 100.0   # dual-class classes summed
    assert df[df.field == "assets"].value.iloc[0] == 500.0


def test_french_parsers():
    ff = parse_ff_monthly("junk\n\n 202401, 1.00, 0.50, -0.20, 0.40\n 202402, 2.00, 0.10, 0.30, 0.41\n\n Annual\n 2024, 9,9,9,9\n")
    assert len(ff) == 2 and abs(ff.rf.iloc[0] - 0.004) < 1e-12 and ff.index[0] == pd.Timestamp("2024-01-31")
    defs = parse_industry_defs(" 1 Agric  Agriculture\n          0100-0199 Crops\n          0200-0299 Livestock\n"
                               " 2 Food   Food Products\n          2000-2099 Food\n")
    m = map_sic(pd.Series([150, 2050, 9999]), defs)
    assert m[0] == 1 and m[1] == 2 and pd.isna(m[2])


def test_ebit_fallbacks():
    df = pd.DataFrame([dict(ebit=np.nan, pretax_income=90.0, interest_expense=10.0, revenue=500.0, costs_and_expenses=450.0),
                       dict(ebit=np.nan, pretax_income=np.nan, interest_expense=np.nan, revenue=500.0, costs_and_expenses=450.0),
                       dict(ebit=70.0, pretax_income=90.0, interest_expense=10.0, revenue=500.0, costs_and_expenses=450.0)])
    assert list(ratios.operating_income(df)) == [100.0, 50.0, 70.0]
