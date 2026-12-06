"""SEC EDGAR helpers (used by the offline pipeline, never by the deployed app).

SEC fair-access policy: send a descriptive User-Agent with contact info and stay <= 10 requests/second.
Set the environment variable VALUELAB_SEC_UA, e.g.  "Jane Student jane@smu.ca".
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date

import pandas as pd
import requests

from . import config


def require_user_agent() -> str:
    ua = os.environ.get("VALUELAB_SEC_UA", "").strip()
    if "@" not in ua:
        raise SystemExit('Set VALUELAB_SEC_UA to "Your Name your.email@example.com" (SEC requires contact info).')
    return ua


class RateLimiter:
    def __init__(self, per_second: float = 8.0):
        self.min_interval = 1.0 / per_second
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            sleep = self._last + self.min_interval - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            self._last = time.monotonic()


def make_session(user_agent: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    return s


def get_json(session, url, limiter, retries: int = 4):
    """Return (payload | None, status) where status in {'ok','not_found','error'}."""
    for attempt in range(retries):
        limiter.wait()
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 404:
                return None, "not_found"
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 2)
                continue
            r.raise_for_status()
            return r.json(), "ok"
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    return None, "error"


def cik10(cik) -> str:
    return f"{int(cik):010d}"


def _entries(payload: dict, taxonomy: str, tag: str, unit: str) -> list:
    return payload.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def extract_annual_facts(cik: int, payload: dict, fields: set | None = None) -> pd.DataFrame:
    """Flatten a companyfacts JSON into long rows: one row per (field, period end, filing).

    Keeps ONLY facts reported in 10-K filings. Every filing vintage is kept, so the panel builder can pick
    "the latest value filed on or before the formation date" (point-in-time, restatement-safe).
    Columns: cik, field, end, filed, value, tag_rank, accn
    """
    rows = []
    specs = [(f, t, "USD", True) for f, t in config.DURATION_TAGS.items()]
    specs += [(f, t, "USD", False) for f, t in config.INSTANT_TAGS.items()]
    specs += [(f, t, "shares", False) for f, t in config.SHARE_INSTANT_TAGS.items()]
    specs += [(f, t, "shares", True) for f, t in config.SHARE_DURATION_TAGS.items()]
    if fields is not None:
        specs = [x for x in specs if x[0] in fields]
    for field, tags, unit, is_duration in specs:
        for rank, tag in enumerate(tags):
            for e in _entries(payload, "us-gaap", tag, unit):
                if not str(e.get("form", "")).startswith("10-K"):
                    continue
                end, filed, val = e.get("end"), e.get("filed"), e.get("val")
                if end is None or filed is None or val is None:
                    continue
                if is_duration:
                    start = e.get("start")
                    if not start:
                        continue
                    d = _days(start, end)
                    if not (config.ANNUAL_DAYS[0] <= d <= config.ANNUAL_DAYS[1]):
                        continue
                rows.append((int(cik), field, end, filed, float(val), rank, e.get("accn")))
    # Cover-page shares (dei). Dual-class firms report one value per class under the same accession:
    # we SUM within (accession, date). Heuristic - flagged in the README.
    cover = {}
    for e in (_entries(payload, "dei", "EntityCommonStockSharesOutstanding", "shares")
              if (fields is None or "shares_cover" in fields) else []):
        if not str(e.get("form", "")).startswith("10-K"):
            continue
        if e.get("end") is None or e.get("filed") is None or e.get("val") is None:
            continue
        key = (e["end"], e["filed"], e.get("accn"))
        cover[key] = cover.get(key, 0.0) + float(e["val"])
    for (end, filed, accn), val in cover.items():
        rows.append((int(cik), "shares_cover", end, filed, val, 0, accn))

    cols = ["cik", "field", "end", "filed", "value", "tag_rank", "accn"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols)
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    df = (df.sort_values(["field", "end", "filed", "tag_rank"])
            .drop_duplicates(["field", "end", "filed"], keep="first")
            .reset_index(drop=True))
    return df.drop(columns="tag_rank")
