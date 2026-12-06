"""Step 3: monthly prices + splits from Yahoo Finance (yfinance) for companies that have SEC facts.

Incremental: only tickers NOT already in data/prices_monthly.parquet are downloaded, so re-running after the
universe changed (e.g. Exxon added) takes seconds. Stored per ticker-month: first/last trading-day close,
split+dividend ADJUSTED (returns) and split-only RAW (market cap).
Run:  python pipeline/03_prices.py --limit 200    # trial
      python pipeline/03_prices.py
"""
import argparse, hashlib, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
import yfinance as yf
from tqdm import tqdm
from valuelab import config, manifest

OUT = config.RAW / "prices"
START = "2009-06-01"


def monthly(df: pd.DataFrame, ticker: str):
    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        return None, None
    df.index = pd.to_datetime(df.index).tz_localize(None)
    g = df.groupby(df.index.to_period("M"))
    m = pd.DataFrame({
        "first_adj": g["Adj Close"].first(), "last_adj": g["Adj Close"].last(),
        "first_raw": g["Close"].first(), "last_raw": g["Close"].last(),
        "first_date": g.apply(lambda x: x.index[0]), "last_date": g.apply(lambda x: x.index[-1]),
    })
    m.insert(0, "ticker", ticker)
    m.index.name = "month"
    sp = df.loc[df["Stock Splits"] > 0, "Stock Splits"] if "Stock Splits" in df else pd.Series(dtype=float)
    splits = pd.DataFrame({"ticker": ticker, "date": sp.index, "ratio": sp.values})
    return m.reset_index(), splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=50)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    D = config.DATA
    uni = pd.read_parquet(D / "universe.parquet")
    meta = pd.read_parquet(D / "company_meta.parquet")
    ok = set(meta.loc[meta["n_fact_rows"] > 0, "cik"].astype(int))
    needed = uni.loc[uni["cik"].astype(int).isin(ok), "ticker"].tolist()
    base_p, base_s = D / "prices_monthly.parquet", D / "splits.parquet"
    base = pd.read_parquet(base_p) if base_p.exists() else pd.DataFrame()
    have = set(base["ticker"]) if len(base) else set()
    todo = [t for t in needed if t not in have][: a.limit]
    print(f"{len(needed)} tickers needed, {len(have)} already have prices, downloading {len(todo)}")
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    for batch in tqdm(batches):
        h = hashlib.sha1(",".join(batch).encode()).hexdigest()[:10]
        f_prices, f_splits = OUT / f"prices_{h}.parquet", OUT / f"splits_{h}.parquet"
        if f_prices.exists():
            continue
        raw = yf.download(batch, start=START, group_by="ticker", auto_adjust=False, actions=True,
                          threads=True, progress=False)
        ps, ss = [], []
        for t in batch:
            try:
                sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                m, s = monthly(sub, t)
            except Exception:
                continue
            if m is not None:
                ps.append(m); ss.append(s)
        if ps:
            pd.concat(ps, ignore_index=True).to_parquet(f_prices, index=False)
            pd.concat(ss, ignore_index=True).to_parquet(f_splits, index=False)
    parts = ([base] if len(base) else []) + [pd.read_parquet(p) for p in sorted(OUT.glob("prices_*.parquet"))]
    prices = pd.concat(parts, ignore_index=True)
    prices["month"] = prices["month"].astype(str)
    prices = prices.drop_duplicates(["ticker", "month"], keep="last")
    for c in ["first_adj", "last_adj", "first_raw", "last_raw"]:
        prices[c] = prices[c].astype("float32")
    prices.to_parquet(base_p, index=False)
    sparts = ([pd.read_parquet(base_s)] if base_s.exists() else []) + [pd.read_parquet(p) for p in sorted(OUT.glob("splits_*.parquet"))]
    splits = pd.concat(sparts, ignore_index=True).drop_duplicates(["ticker", "date"], keep="last") if sparts else pd.DataFrame()
    splits.to_parquet(base_s, index=False)
    manifest.update("prices", dict(tickers=int(prices.ticker.nunique()), rows=len(prices), requested=len(needed),
                                   note="Yahoo has no delisted tickers: survivorship bias."))
    print(f"{prices.ticker.nunique()} tickers with prices ({len(needed)} requested)")


if __name__ == "__main__":
    main()
