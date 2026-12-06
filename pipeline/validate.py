"""Coverage report: how much of the universe has each field, by fiscal year, and which inputs block the
'need a horse' rule. Compare with the old 100/903.   Run: python pipeline/validate.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from valuelab import config
from valuelab.panel import clean_facts

KEY = ["revenue", "gross_profit", "cogs", "ebit", "pretax_income", "net_income", "cfo", "capex", "assets",
       "cash", "debt_lt", "debt_cur", "shares_cover", "shares_bs"]


def wide_for_year(f, fy):
    sub = f[f.fy == fy]
    return sub.sort_values("filed").pivot_table(index="cik", columns="field", values="value", aggfunc="last")


def inputs_ok(w):
    """Which of the four-yield inputs each firm has (with the documented fallbacks)."""
    g = lambda c: w[c] if c in w else pd.Series(np.nan, index=w.index)
    ebit = g("ebit").fillna(g("pretax_income") + g("interest_expense")).fillna(g("revenue") - g("costs_and_expenses"))
    gp = g("gross_profit").fillna(g("revenue") - g("cogs"))
    return pd.DataFrame({"net_income": g("net_income").notna(), "ebit": ebit.notna(), "cfo": g("cfo").notna(),
                         "capex": g("capex").notna(), "gross_profit": gp.notna(), "balance_sheet(assets)": g("assets").notna(),
                         "cash": g("cash").notna(), "shares": g("shares_cover").fillna(g("shares_bs")).notna()})


def main():
    uni = pd.read_parquet(config.DATA / "universe.parquet")
    meta = pd.read_parquet(config.DATA / "company_meta.parquet")
    f = pd.read_parquet(config.DATA / "fundamentals_long.parquet")
    n_before = len(f)
    f = clean_facts(f)   # drops facts whose period ends after the filing date (typos like FY2034)
    f["fy"] = f["end"].dt.year
    meta["sic_n"] = pd.to_numeric(meta["sic"], errors="coerce")
    fin = meta.set_index("cik")["sic_n"].between(6000, 6799)
    has = meta["n_fact_rows"] > 0
    lines = ["# ValueLab data validation report", "",
             f"- Companies in universe: **{len(uni):,}**",
             f"- Companies downloaded: **{len(meta):,}**; with any annual XBRL facts: **{has.sum():,}** ({has.mean():.0%})",
             f"- Of those, Financials/Real Estate (SIC 6000-6799, excluded by default): **{int(fin.reindex(meta[has].cik).sum()):,}**",
             "- Old short-app dataset for comparison: 100 of 903 rows (11%) had statements.", ""]
    stmt_f = f[~f.field.isin(["shares_cover", "shares_bs"])]
    n_firms = stmt_f.groupby("fy")["cik"].nunique()
    n_all = f.groupby("fy")["cik"].nunique()
    lines += ["## Share of companies with each field, by fiscal year", "",
              "| FY | firms | " + " | ".join(KEY) + " |", "|---|---|" + "---|" * len(KEY)]
    for fy in range(2010, int(f.fy.max()) + 1):
        sub = f[f.fy == fy]
        if sub.empty or fy not in n_firms.index:
            continue
        cnt = sub.groupby("field")["cik"].nunique().reindex(KEY).fillna(0)
        den = pd.Series(float(n_firms[fy]), index=KEY)
        den[["shares_cover", "shares_bs"]] = float(n_all[fy])
        cov = cnt / den
        lines.append(f"| {fy} | {n_firms[fy]:,} | " + " | ".join(f"{v:.0%}" for v in cov) + " |")
    big = n_firms[n_firms >= 1000]
    fy = int(big.index.max() if len(big) else n_firms.index.max())   # latest (nearly) complete fiscal year
    w = wide_for_year(f, fy)
    ok = inputs_ok(w)
    all4 = ok.all(axis=1)
    nonfin = ~fin.reindex(w.index).fillna(False)
    lines += ["", f"## Fiscal {fy}: firms that have EVERY input for the four yields",
              f"- All firms: **{int(all4.sum()):,}** of {len(w):,} ({all4.mean():.0%})",
              f"- Excluding Financials/Real Estate (the default screen): **{int(all4[nonfin].sum()):,}** of "
              f"{int(nonfin.sum()):,} ({all4[nonfin].mean():.0%})", "",
              "### Which input is missing most often (non-financial firms)", "", "| input | % of firms missing it |", "|---|---|"]
    miss = (~ok[nonfin]).mean().sort_values(ascending=False)
    lines += [f"| {k} | {v:.0%} |" for k, v in miss.items()]
    lines += ["", f"(Data-quality filter removed {n_before - len(f):,} facts with impossible dates.)", "", "The input at the top of that table is what limits the 'need a horse' rule."]
    out = "\n".join(lines)
    (config.DATA / "validation_report.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
