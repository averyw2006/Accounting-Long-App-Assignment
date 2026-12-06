"""Step 6: data sanity audit. Look for things that would make backtest numbers untrustworthy.
Run: python pipeline/06_audit.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from valuelab import backtest as bt
from valuelab import config

pd.set_option("display.width", 200)


GIANTS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "XOM", "CVX", "JNJ", "PFE", "MRK", "PG", "KO", "PEP", "WMT", "HD", "UNH",
          "V", "MA", "CSCO", "INTC", "ORCL", "T", "VZ", "CMCSA", "DIS", "IBM", "GE", "NVDA", "TSLA", "LLY", "AVGO"]


def main():
    panel = pd.read_parquet(config.DATA / "panel.parquet")
    print("=== 0. Are the well-known giants present? (market cap in $B; MISSING = not in the research table) ===")
    chk = {}
    for y in (2013, 2019, 2026):
        g = panel[panel.formation == pd.Timestamp(y, 7, 1)].set_index("ticker")["mktcap"] / 1e9
        chk[y] = {t: (f"{g[t]:,.0f}" if t in g.index and pd.notna(g[t]) else "MISSING") for t in GIANTS}
    print(pd.DataFrame(chk).to_string())
    print("\nShare-count sources:", panel.shares_src.value_counts().to_dict(),
          "| market caps dropped as implausible:", int(panel.mktcap_implausible.sum()))

    years = sorted(panel.formation.dt.year.unique())
    pick = [y for y in (2013, 2019, 2026) if y in years] or years[:1]
    print("=== 1. Ten largest companies by market cap (do these look right?) ===")
    for y in pick:
        g = panel[panel.formation == pd.Timestamp(y, 7, 1)].nlargest(10, "mktcap")
        t = g[["ticker", "name", "shares_src"]].copy()
        t["price"] = g["first_raw"].round(2)
        t["shares_M"] = (g["shares"] / 1e6).round(1)
        t["split_factor"] = g["s_after"].round(3)
        t["mktcap_$B"] = (g["mktcap"] / 1e9).round(1)
        print(f"\nJuly 1 {y}"); print(t.to_string(index=False))

    print("\n=== 2. Suspicious-data counts by formation date ===")
    a = panel.copy()
    a["year"] = a.formation.dt.year
    sus = a.groupby("year").agg(firms=("cik", "size"),
                                share_change_over_50pct=("d_shares", lambda s: int((s.abs() > 0.5).sum())),
                                lost_over_90pct=("ret_hold", lambda s: int((s < -0.9).sum())),
                                gained_over_500pct=("ret_hold", lambda s: int((s > 5).sum())),
                                multi_class_firms=("multi_class", lambda s: int(s.fillna(False).sum())),
                                yield_over_100pct=("earnings_yield", lambda s: int((s.abs() > 1).sum())),
                                mktcap_over_1T=("mktcap", lambda s: int((s > 1e12).sum())),
                                mktcap_over_5T=("mktcap", lambda s: int((s > 5e12).sum())))
    print(sus.to_string())

    scored = bt.score_panel(panel, bt.ScreenParams())
    print("\n=== 3. Biggest holdings in glamour (D1) vs value (D10), raw composite, value-weighted ===")
    for y in [x for x in (2015, 2020) if x in years]:
        for dec in (1, 10):
            g = scored[(scored.formation == pd.Timestamp(y, 7, 1)) & (scored.decile == dec)].drop_duplicates("ticker")
            g = g.set_index("ticker")
            g["weight"] = bt.make_weights(g.reset_index(), "value")
            top = g.nlargest(5, "weight")[["name", "weight", "ret_hold"]]
            print(f"\nJuly {y}, decile {dec} ({len(g)} stocks)"); print(top.round(3).to_string())

    print("\n=== 4. Average weight of the single biggest stock in each decile (value-weighted) ===")
    mw = {}
    for dec in range(1, 11):
        v = []
        for T, g in scored[scored.decile == dec].groupby("formation"):
            v.append(bt.make_weights(g.drop_duplicates("ticker"), "value").max())
        mw[dec] = np.mean(v) if v else np.nan
    print(pd.Series(mw).round(3).to_string())

    y = pick[-2] if len(pick) > 1 else pick[0]
    g = panel[panel.formation == pd.Timestamp(y, 7, 1)]
    print(f"\n=== 5. Yield percentiles, July 1 {y} (1%, 25%, 50%, 75%, 99%) ===")
    print(g[["earnings_yield", "enterprise_yield", "fcf_yield", "gp_yield"]].quantile([.01, .25, .5, .75, .99]).round(3).to_string())


if __name__ == "__main__":
    main()
