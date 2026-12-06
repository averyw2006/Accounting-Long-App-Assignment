# ValueLab — Quantitative Equity Research (ACCT 3343 Long Analysis)

**Deploy:** push this folder to GitHub, then on https://share.streamlit.io choose "New app" -> your repo -> main file `app.py`.
The app reads only the files in `data/` (already built). The `pipeline/` scripts rebuild them; you do not need to run them again.


Long-only, course-faithful value research app: earnings / enterprise / FCF / gross-profit yields,
normalized earning power, industry demeaning, composite ranks, decile backtests, CAPM alpha/beta/R²,
CAGR / Sharpe / Sortino / max drawdown, versus the S&P 500 total return.

**Pitch companies permanently excluded:** PLUG, LOW (see `valuelab/config.py`).

## Phase 3 status (data audit fixes)
Audit of the first full build found and fixed: Exxon/Alphabet registered under new SEC IDs (`CIK_PREDECESSORS`), ~250 multi-class
firms with no share count (weighted-average fallback, `pipeline/02b_extra_facts.py`), unit-scale errors in share counts
(isolated-spike repair + weighted-average arbiter), and absurd market caps from broken reverse-split prices (plausibility rule).
Run order after the first build: `02b_extra_facts.py` -> `03_prices.py` (incremental) -> `validate.py` -> `05_build_panel.py` -> `06_audit.py`.

## Phase 2 status
Added: `pipeline/05_build_panel.py` (point-in-time panel for each July 1, split-safe market cap, 7 years of lags for normalized
earnings, repurchase signal, monthly returns), `valuelab/backtest.py` (screen engine, decile backtest, S&P comparison),
and simulated-data tests that check the point-in-time rules, split handling and return compounding.

## Phase 1 status
Done: project skeleton, SEC/Yahoo data pipeline, ratio / ranking / performance engine, unit tests that
reproduce the Empire (Class 6) and Class 9 numbers, placeholder app (data-status page).
Not yet built: signals pipelines (insiders, 13D, short interest), backtest engine, the 12 analysis pages.

## Build the dataset (run on YOUR computer or Google Colab — takes ~1 hour, mostly waiting)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-pipeline.txt
export VALUELAB_SEC_UA="Your Name your.email@example.com"   # Windows: set VALUELAB_SEC_UA=...

# 0) sanity-check the code (no internet needed)
python tests/run_tests.py

# 1) TRIAL RUN first (about 5 minutes) — proves everything works on 200 companies
python pipeline/01_universe.py
python pipeline/02_sec_fundamentals.py --limit 200
python pipeline/03_prices.py --limit 200
python pipeline/04_benchmarks.py
python pipeline/validate.py

# 2) FULL RUN: delete data/raw, data/*.parquet then repeat without --limit
```
Scripts are resumable: if one is interrupted, just run it again.

## Deploy (free)
1. Put this whole folder in a GitHub repo (commit `data/*.parquet`, `data/manifest.json`,
   `data/validation_report.md`; `data/raw/` is git-ignored).
2. share.streamlit.io → New app → pick the repo → main file `app.py`.

## Known approximations (disclosed in the app's Methodology page)
- Yahoo has no delisted companies → survivorship bias flatters backtested value returns.
- Debt components without an XBRL tag are treated as zero only if the firm filed a balance sheet that year.
- Only operating-lease liabilities are added to debt (finance leases may sit inside tagged long-term debt).
- Current-debt tag priority (DebtCurrent > LongTermDebtCurrent > ShortTermBorrowings) can undercount.
- Dual-class cover-page share counts are summed within a filing (heuristic); multi-class firms are flagged.
- Market cap at formation = raw price x shares at latest eligible filing x later splits (built in Phase 2).
