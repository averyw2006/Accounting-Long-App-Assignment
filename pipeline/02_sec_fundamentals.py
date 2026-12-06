"""Step 2: download annual XBRL facts + SIC codes from SEC EDGAR for every company in the universe.

Resumable: per-company files are cached in data/raw/. Re-run after an interruption.
Run:  export VALUELAB_SEC_UA="Your Name your.email@example.com"
      python pipeline/02_sec_fundamentals.py --limit 200      # Phase 0 trial run
      python pipeline/02_sec_fundamentals.py                  # full run (~30-60 min)
"""
import argparse, json, sys, pathlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm import tqdm
from valuelab import config, manifest, sec

FACTS_DIR, META_DIR = config.RAW / "facts", config.RAW / "meta"


def fetch_company(session, limiter, cik: int):
    meta_path = META_DIR / f"{sec.cik10(cik)}.json"
    if meta_path.exists():
        return
    c10 = sec.cik10(cik)
    sub, s1 = sec.get_json(session, f"https://data.sec.gov/submissions/CIK{c10}.json", limiter)
    facts, s2 = sec.get_json(session, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c10}.json", limiter)
    if s1 == "error" or s2 == "error":
        return  # transient failure: no meta file written, so it is retried next run
    meta = dict(cik=cik, name=(sub or {}).get("name"), sic=(sub or {}).get("sic"),
                sic_desc=(sub or {}).get("sicDescription"), fiscal_year_end=(sub or {}).get("fiscalYearEnd"),
                facts_status=s2, n_fact_rows=0)
    if facts is not None:
        df = sec.extract_annual_facts(cik, facts)
        meta["n_fact_rows"] = int(len(df))
        if len(df):
            df.to_parquet(FACTS_DIR / f"{c10}.parquet", index=False)
    meta_path.write_text(json.dumps(meta))


def combine():
    metas = [json.loads(p.read_text()) for p in META_DIR.glob("*.json")]
    pd.DataFrame(metas).to_parquet(config.DATA / "company_meta.parquet", index=False)
    parts = [pd.read_parquet(p) for p in FACTS_DIR.glob("*.parquet")]
    long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    long["value"] = long["value"].astype("float64")
    long.to_parquet(config.DATA / "fundamentals_long.parquet", index=False)
    manifest.update("fundamentals", dict(companies_with_meta=len(metas), companies_with_facts=len(parts),
                                         fact_rows=len(long)))
    print(f"Combined: {len(metas)} companies, {len(parts)} with annual facts, {len(long):,} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--combine-only", action="store_true")
    a = ap.parse_args()
    FACTS_DIR.mkdir(parents=True, exist_ok=True); META_DIR.mkdir(parents=True, exist_ok=True)
    if not a.combine_only:
        uni = pd.read_parquet(config.DATA / "universe.parquet")
        ciks = uni["cik"].astype(int).tolist()[: a.limit]
        session, limiter = sec.make_session(sec.require_user_agent()), sec.RateLimiter(8)
        with ThreadPoolExecutor(a.workers) as ex:
            list(tqdm(ex.map(lambda c: fetch_company(session, limiter, c), ciks), total=len(ciks)))
    combine()


if __name__ == "__main__":
    main()
