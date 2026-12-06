"""Step 5: build the point-in-time research panel + monthly stock returns + benchmark series, then print
the first backtest results.   Run: python pipeline/05_build_panel.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from valuelab import backtest as bt
from valuelab import config, manifest, panel as pn


def main():
    D = config.DATA
    f = pd.read_parquet(D / "fundamentals_long.parquet")
    meta, uni = pd.read_parquet(D / "company_meta.parquet"), pd.read_parquet(D / "universe.parquet")
    prices, splits = pd.read_parquet(D / "prices_monthly.parquet"), pd.read_parquet(D / "splits.parquet")
    d48, d12 = pd.read_parquet(D / "ff48_defs.parquet"), pd.read_parquet(D / "ff12_defs.parquet")
    sp, ff = pd.read_parquet(D / "sp500tr_monthly.parquet"), pd.read_parquet(D / "ff_factors.parquet")

    last_year = int(prices["month"].max()[:4])
    years = range(config.FIRST_FORMATION_YEAR, last_year + 1)
    panel = pn.build_panel(f, meta, uni, prices, splits, d48, d12, years)
    panel.to_parquet(D / "panel.parquet", index=False)

    rets = bt.stock_returns_wide(prices)
    long = rets.stack().rename("ret").reset_index()
    long.columns = ["month", "ticker", "ret"]
    long["month"] = long["month"].astype(str)
    long["ret"] = long["ret"].astype("float32")
    long.to_parquet(D / "stock_returns.parquet", index=False)
    mkt, rf = bt.benchmark_returns(sp, ff)
    pd.DataFrame({"month": mkt.index.astype(str), "sp500tr": mkt.values,
                  "rf": rf.reindex(mkt.index).values}).to_parquet(D / "benchmarks_monthly.parquet", index=False)

    base = bt.score_panel(panel, bt.ScreenParams())
    diag = panel.groupby("formation").agg(firms=("cik", "size"), with_mktcap=("mktcap", lambda s: s.notna().sum()))
    diag["after_screen_and_size_cut"] = base.groupby("formation").size()
    diag["scored_all_4_yields"] = base[base.decile.notna()].groupby("formation").size()
    diag.index = diag.index.year
    print("\n=== Firms per formation date (default screen: ex-Financials, size cut 40%, all 4 yields) ===")
    print(diag.to_string())

    configs = {
        "A raw composite": bt.ScreenParams(),
        "B normalized (5y)": bt.ScreenParams(normalized=True),
        "C industry-adjusted": bt.ScreenParams(industry_adjust=True),
        "D normalized + industry-adj": bt.ScreenParams(normalized=True, industry_adjust=True),
    }
    rows, spx = [], None
    for name, p in configs.items():
        res = bt.run_backtest(panel, p, rets, mkt, rf, "value")
        s = res["stats"]
        spx = s.loc["sp500tr"]
        n_sc = res["scored"][res["scored"].decile.notna()].groupby("formation").size()
        rows.append(dict(config=name, D1_cagr=s.loc[1, "cagr"], D10_cagr=s.loc[10, "cagr"],
                         gap_cagr=s.loc[10, "cagr"] - s.loc[1, "cagr"], D10_sharpe=s.loc[10, "sharpe"],
                         D10_sortino=s.loc[10, "sortino"], D10_alpha=s.loc[10, "alpha"],
                         alpha_t=s.loc[10, "t_alpha"], D10_beta=s.loc[10, "beta"], D10_r2=s.loc[10, "r2"],
                         D10_maxdd=s.loc[10, "max_drawdown"], firms_first=int(n_sc.iloc[0]),
                         firms_last=int(n_sc.iloc[-1]), months=int(s.loc[10, "months"])))
    out = pd.DataFrame(rows).set_index("config")
    print("\n=== FIRST RESULTS (value-weighted deciles, 1=glamour, 10=value; NOT final, rules not yet frozen) ===")
    print(out.round(3).to_string())
    print("\n=== S&P 500 total return over the same months ===")
    print(spx[["cagr", "volatility", "sharpe", "sortino", "max_drawdown", "months"]].astype(float).round(3).to_string())
    print("\n=== Strategy D (normalized + industry-adjusted) under three weighting schemes ===")
    wrows = []
    for wt in ("value", "capped", "equal"):
        r = bt.run_backtest(panel, configs["D normalized + industry-adj"], rets, mkt, rf, wt)["stats"]
        wrows.append(dict(weighting=wt, D1_cagr=r.loc[1, "cagr"], D10_cagr=r.loc[10, "cagr"], D10_sharpe=r.loc[10, "sharpe"],
                          D10_alpha=r.loc[10, "alpha"], alpha_t=r.loc[10, "t_alpha"], D10_maxdd=r.loc[10, "max_drawdown"]))
    print(pd.DataFrame(wrows).set_index("weighting").round(3).to_string())
    manifest.update("panel", dict(rows=len(panel), formations=f"{years[0]}-{years[-1]}",
                                  first_results=out.round(4).reset_index().to_dict("records")))


if __name__ == "__main__":
    main()
