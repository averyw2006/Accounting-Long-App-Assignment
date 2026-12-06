"""Step 4: S&P 500 total return (^SP500TR), risk-free rate and Fama-French industry maps.
Run:  python pipeline/04_benchmarks.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
import yfinance as yf
from valuelab import config, french, manifest


def main():
    raw = yf.download("^SP500TR", start="2009-06-01", auto_adjust=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    close = raw["Close"].dropna()
    g = close.groupby(close.index.to_period("M"))
    sp = pd.DataFrame({"first": g.first(), "last": g.last()})
    sp.index = sp.index.astype(str)
    sp.index.name = "month"
    sp.reset_index().to_parquet(config.DATA / "sp500tr_monthly.parquet", index=False)

    ff = french.parse_ff_monthly(french.download_text(french.FF_FACTORS_URL))
    ff.reset_index().to_parquet(config.DATA / "ff_factors.parquet", index=False)
    d48 = french.parse_industry_defs(french.download_text(french.SIC48_URL))
    d12 = french.parse_industry_defs(french.download_text(french.SIC12_URL))
    d48.to_parquet(config.DATA / "ff48_defs.parquet", index=False)
    d12.to_parquet(config.DATA / "ff12_defs.parquet", index=False)
    manifest.update("benchmarks", dict(sp500tr_months=len(sp), ff_months=len(ff), ff_last=str(ff.index.max().date()),
                                       ff48_ranges=len(d48), ff12_ranges=len(d12)))
    print(f"S&P 500 TR months: {len(sp)}; FF factors through {ff.index.max().date()}; "
          f"FF48 ranges {len(d48)}, FF12 ranges {len(d12)}")


if __name__ == "__main__":
    main()
