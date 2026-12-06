"""Step 1: build the candidate universe from SEC's ticker file (US exchanges), drop pitch companies.
Run:  python pipeline/01_universe.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from valuelab import config, manifest, sec

URL = "https://www.sec.gov/files/company_tickers_exchange.json"


def main():
    s = sec.make_session(sec.require_user_agent())
    payload, status = sec.get_json(s, URL, sec.RateLimiter(5))
    if payload is None:
        raise SystemExit(f"Could not download {URL}: {status}")
    df = pd.DataFrame(payload["data"], columns=payload["fields"])
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df = df[df["exchange"].isin(["Nasdaq", "NYSE"])].copy()
    n_raw = len(df)

    pitch_ciks = set(df.loc[df.ticker.isin(config.PITCH_EXCLUSIONS), "cik"])
    df = df[~df["cik"].isin(pitch_ciks)]

    df["n_tickers"] = df.groupby("cik")["ticker"].transform("count")   # >1 => multiple share classes
    df = df.drop_duplicates("cik", keep="first").reset_index(drop=True)
    df["multi_class"] = df["n_tickers"] > 1
    config.DATA.mkdir(exist_ok=True)
    df.to_parquet(config.DATA / "universe.parquet", index=False)
    manifest.update("universe", dict(rows_listed=n_raw, companies=len(df),
                                     pitch_excluded=sorted(config.PITCH_EXCLUSIONS),
                                     pitch_ciks_removed=len(pitch_ciks)))
    print(f"{n_raw} listings -> {len(df)} companies (pitch excluded: {sorted(config.PITCH_EXCLUSIONS)})")


if __name__ == "__main__":
    main()
