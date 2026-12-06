"""Step 2b: two fixes found by auditing the first build.
  (1) Weighted-average share counts (all share classes) for every company: gives a market-cap share count for
      multi-class firms such as Meta whose cover-page counts the SEC feed omits, and arbitrates unit-scale errors.
  (2) Older SEC IDs for companies that reorganised (config.CIK_PREDECESSORS: Exxon, Alphabet).
Run:  export VALUELAB_SEC_UA="Your Name your.email@example.com"
      python pipeline/02b_extra_facts.py            (about 15-25 minutes; resumable)
"""
import argparse, sys, pathlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from tqdm import tqdm
from valuelab import config, manifest, sec

EXTRA = config.RAW / "extra"
WAVG = ["wavg_basic", "wavg_diluted"]


def fetch_wavg(session, limiter, cik: int):
    out = EXTRA / f"w_{sec.cik10(cik)}.parquet"
    if out.exists():
        return
    payload, status = sec.get_json(session, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{sec.cik10(cik)}.json", limiter)
    if status == "error":
        return                                   # transient: retried on the next run
    df = sec.extract_annual_facts(cik, payload, fields=set(WAVG)) if payload else pd.DataFrame()
    if df.empty:
        df = pd.DataFrame(columns=["cik", "field", "end", "filed", "value", "accn"])
    df.to_parquet(out, index=False)


def _words(name: str) -> set:
    stop = {"inc", "corp", "corporation", "co", "company", "plc", "ltd", "the", "holdings", "holding", "group", "de", "new", "&"}
    return {w for w in "".join(ch if ch.isalnum() else " " for ch in (name or "").lower()).split() if w not in stop}


def fetch_alias(session, limiter, old_cik: int, new_cik: int, tic: str = "", new_name: str = ""):
    out = EXTRA / f"a_{sec.cik10(old_cik)}_{sec.cik10(new_cik)}.parquet"
    if out.exists():
        return
    payload, status = sec.get_json(session, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{sec.cik10(old_cik)}.json", limiter)
    if payload is None:
        print(f"  could not fetch predecessor CIK {old_cik} ({status})")
        return
    old_name = payload.get("entityName", "")
    print(f"  {tic}: predecessor CIK {old_cik} is '{old_name}' (current: '{new_name}')")
    if tic not in config.ALIAS_NAME_EXEMPT and new_name and not (_words(old_name) & _words(new_name)):
        print(f"    names share no word: NOT merged (add {tic} to ALIAS_NAME_EXEMPT if this is really the same business)")
        return
    df = sec.extract_annual_facts(old_cik, payload)
    df["cik"] = new_cik                          # same business, filed under its new SEC ID
    df.to_parquet(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    EXTRA.mkdir(parents=True, exist_ok=True)
    D = config.DATA
    meta, uni = pd.read_parquet(D / "company_meta.parquet"), pd.read_parquet(D / "universe.parquet")
    session, limiter = sec.make_session(sec.require_user_agent()), sec.RateLimiter(8)

    aliases = []
    for tic, olds in config.CIK_PREDECESSORS.items():
        row = uni[uni.ticker == tic]
        if row.empty:
            print(f"  {tic} not in universe; skipping its predecessor CIKs"); continue
        aliases += [(old, int(row.cik.iloc[0]), tic, str(row.get("name", pd.Series([""])).iloc[0])) for old in olds]
    for old, new, tic, nm in aliases:
        fetch_alias(session, limiter, old, new, tic, nm)

    ciks = meta.loc[meta["n_fact_rows"] > 0, "cik"].astype(int).tolist()
    ciks += [x[1] for x in aliases if x[1] not in ciks]
    have = set(pd.read_parquet(D / "fundamentals_long.parquet", columns=["cik", "field"]).query("field in @WAVG")["cik"].astype(int))
    alias_new = {x[1] for x in aliases}
    ciks = [c for c in ciks if c not in have or c in alias_new]      # skip companies already done in an earlier run
    print(f"Weighted-average shares still to download for {len(ciks):,} companies")
    ciks = ciks[: a.limit]
    with ThreadPoolExecutor(a.workers) as ex:
        list(tqdm(ex.map(lambda c: fetch_wavg(session, limiter, c), ciks), total=len(ciks)))

    base = pd.read_parquet(D / "fundamentals_long.parquet")
    base = base[~base["field"].isin(WAVG)]
    alias_parts = [pd.read_parquet(p) for p in EXTRA.glob("a_*.parquet")]
    for ap_ in alias_parts:                      # idempotent: remove an earlier copy of these same filings
        if len(ap_):
            base = base[~((base["cik"] == ap_["cik"].iloc[0]) & base["accn"].isin(ap_["accn"]))]
    wparts = [pd.read_parquet(p) for p in EXTRA.glob("w_*.parquet")]
    new = [x for x in alias_parts + wparts if len(x)]
    out = pd.concat([base] + new, ignore_index=True)
    out["cik"] = out["cik"].astype("int64")
    out = out.drop_duplicates(["cik", "field", "end", "filed"], keep="first")
    out.to_parquet(D / "fundamentals_long.parquet", index=False)

    counts = out.groupby("cik").size()
    meta["n_fact_rows"] = meta["cik"].map(counts).fillna(0).astype(int)
    meta.to_parquet(D / "company_meta.parquet", index=False)
    have_w = out[out.field.isin(WAVG)].cik.nunique()
    manifest.update("extra_facts", dict(companies_with_weighted_avg_shares=int(have_w), alias_filings=int(sum(len(x) for x in alias_parts)),
                                        aliases=[f"{x[0]}->{x[1]}" for x in aliases]))
    print(f"Weighted-average share counts for {have_w:,} companies; predecessor filings added: {sum(len(x) for x in alias_parts):,}")


if __name__ == "__main__":
    main()
