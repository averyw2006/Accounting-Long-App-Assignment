"""Step 7: corporate signals (Class 8). Each part is independent, resumable, and skips anything that fails.
  A. Insider trades   - SEC bulk "Insider Transactions Data Sets" (Form 3/4/5), open-market purchases (code P) and sales (S).
                        Routine rule: an insider who traded in the same calendar month in each of the 3 prior years is "routine"
                        and excluded; 10b5-1 plan trades are excluded when the filing says so (flag exists from 2023).
  B. Activist filings - SEC quarterly form index, Schedule 13D / 13D/A (5%+ holders who intend to influence the company).
  C. Short interest   - FINRA twice-monthly files (latest snapshot only; best effort).
Run:  export VALUELAB_SEC_UA="Your Name your.email@example.com"
      python pipeline/07_signals.py
"""
import io, sys, zipfile, pathlib, datetime as dt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from valuelab import config, sec, manifest

SIG = config.RAW / "signals"
SIG.mkdir(parents=True, exist_ok=True)


def _get(session, limiter, url):
    try:
        limiter.wait() if hasattr(limiter, "wait") else None
        r = session.get(url, timeout=120)
        return r.content if r.status_code == 200 else None
    except Exception as e:
        print(f"   could not fetch {url.split('/')[-1]}: {e}")
        return None


def insider_quarter(session, limiter, year, q, ciks):
    out = SIG / f"ins_{year}q{q}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    url = f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{year}q{q}_form345.zip"
    raw = _get(session, limiter, url)
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    rd = lambda n, cols: pd.read_csv(z.open(n), sep="\t", usecols=lambda c: c in cols, dtype=str, low_memory=False)
    sub = rd("SUBMISSION.tsv", {"ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "DOCUMENT_TYPE"})
    sub = sub[sub.DOCUMENT_TYPE.isin(["4", "4/A"])]
    own = rd("REPORTINGOWNER.tsv", {"ACCESSION_NUMBER", "RPTOWNERCIK"}).drop_duplicates("ACCESSION_NUMBER")
    tr = rd("NONDERIV_TRANS.tsv", {"ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                   "TRANS_ACQUIRED_DISP_CD", "EQUITY_SWAP_INVOLVED", "TRANS_FORM_TYPE_CODE", "RULE10B5_1"})
    tr = tr[tr.TRANS_CODE.isin(["P", "S"])]
    d = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    d["cik"] = pd.to_numeric(d.ISSUERCIK, errors="coerce")
    d = d[d.cik.isin(ciks)]
    d["shares"] = pd.to_numeric(d.TRANS_SHARES, errors="coerce")
    d["price"] = pd.to_numeric(d.TRANS_PRICEPERSHARE, errors="coerce")
    d["trade_date"] = pd.to_datetime(d.TRANS_DATE, format="%d-%b-%Y", errors="coerce")
    d["filed"] = pd.to_datetime(d.FILING_DATE, format="%d-%b-%Y", errors="coerce")
    d["plan_10b5_1"] = d.get("RULE10B5_1", pd.Series("", index=d.index)).fillna("").isin(["1", "true", "TRUE", "Y"])
    d["owner"] = pd.to_numeric(d.RPTOWNERCIK, errors="coerce")
    d["value"] = d.shares * d.price
    d = d[["cik", "owner", "trade_date", "filed", "TRANS_CODE", "shares", "price", "value", "plan_10b5_1"]]
    d = d.rename(columns={"TRANS_CODE": "code"}).dropna(subset=["filed"])
    d["cik"] = d.cik.astype("int64")
    d.to_parquet(out, index=False)
    return d


def build_insiders(session, limiter, ciks):
    parts = []
    today = dt.date.today()
    for y in range(2009, today.year + 1):
        for q in range(1, 5):
            if dt.date(y, 3 * q - 2, 1) > today:
                continue
            d = insider_quarter(session, limiter, y, q, ciks)
            print(f"  insider {y}Q{q}: {'unavailable' if d is None else f'{len(d):,} P/S trades'}")
            if d is not None and len(d):
                parts.append(d)
    if not parts:
        return
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(config.DATA / "insider_trades.parquet", index=False)
    manifest.update("insiders", dict(trades=int(len(t)), first=str(t.filed.min().date()), last=str(t.filed.max().date())))


def build_activists(session, limiter, ciks):
    rows = []
    today = dt.date.today()
    for y in range(2009, today.year + 1):
        for q in range(1, 5):
            if dt.date(y, 3 * q - 2, 1) > today:
                continue
            out = SIG / f"idx_{y}q{q}.parquet"
            if out.exists():
                rows.append(pd.read_parquet(out)); continue
            raw = _get(session, limiter, f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.idx")
            if raw is None:
                print(f"  13D index {y}Q{q}: unavailable"); continue
            recs = []
            for ln in raw.decode("latin-1").splitlines():
                if ln[:12].strip() in ("SC 13D", "SC 13D/A", "SCHEDULE 13D", "SCHEDULE 13D/A"):
                    p = ln[12:].split()
                    try:
                        date, path = p[-2], p[-1]; cik = int(p[-3])
                        recs.append((ln[:12].strip(), cik, pd.Timestamp(date), path.split("/")[-1].replace(".txt", "")))
                    except Exception:
                        pass
            d = pd.DataFrame(recs, columns=["form", "cik", "filed", "accn"])
            d.to_parquet(out, index=False)
            rows.append(d)
            print(f"  13D index {y}Q{q}: {len(d):,} lines")
    if not rows:
        return
    d = pd.concat(rows, ignore_index=True)
    # The same filing is listed once for the filer and once for the company it is about: keep the company in our universe
    d = d[d.cik.isin(ciks)].drop_duplicates(["cik", "accn"])
    d["initial"] = ~d.form.str.endswith("/A")
    d.to_parquet(config.DATA / "activist_filings.parquet", index=False)
    manifest.update("activists", dict(filings=int(len(d)), companies=int(d.cik.nunique())))


def build_short_interest(session, limiter, uni):
    """Latest FINRA settlement-date file. Best effort: the URL pattern is tried for recent dates and skipped if none works."""
    d0 = dt.date.today()
    for back in range(0, 75):
        d = d0 - dt.timedelta(days=back)
        if d.day not in (15, 14, 13, 12, 28, 29, 30, 27, 26, 31):
            continue
        raw = _get(session, limiter, f"https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d:%Y%m%d}.csv")
        if raw:
            s = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str)
            s.columns = [c.strip() for c in s.columns]
            tick = next((c for c in s.columns if "symbol" in c.lower()), None)
            cur = next((c for c in s.columns if "current" in c.lower() and "short" in c.lower()), None)
            dtc = next((c for c in s.columns if "days" in c.lower()), None)
            if tick and cur:
                out = pd.DataFrame({"ticker": s[tick], "short_shares": pd.to_numeric(s[cur], errors="coerce"),
                                    "days_to_cover": pd.to_numeric(s[dtc], errors="coerce") if dtc else np.nan, "settlement": pd.Timestamp(d)})
                out.to_parquet(config.DATA / "short_interest_latest.parquet", index=False)
                print(f"  short interest: {len(out):,} tickers, settlement {d}")
                manifest.update("short_interest", dict(tickers=int(len(out)), settlement=str(d)))
                return
    print("  short interest: no FINRA file could be fetched (skipped; the app will say so)")


def main():
    uni = pd.read_parquet(config.DATA / "universe.parquet")
    ciks = set(uni.cik.astype(int))
    session, limiter = sec.make_session(sec.require_user_agent()), sec.RateLimiter(8)
    for name, fn in [("insider trades", lambda: build_insiders(session, limiter, ciks)),
                     ("activist filings", lambda: build_activists(session, limiter, ciks)),
                     ("short interest", lambda: build_short_interest(session, limiter, uni))]:
        print(f"== {name}")
        try:
            fn()
        except Exception as e:
            print(f"   {name} failed ({type(e).__name__}: {e}); continuing")


if __name__ == "__main__":
    main()
