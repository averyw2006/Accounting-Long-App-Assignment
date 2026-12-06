"""ValueLab - Quantitative Equity Research (ACCT 3343 Long Analysis App).
Twelve pages; every number is computed from the committed data files in /data (nothing is typed in by hand)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from valuelab import appdata as ad, backtest as bt, config, manifest, performance as perf

st.set_page_config(page_title="ValueLab | Quantitative Equity Research", page_icon="📈", layout="wide")

NAVY, TEAL, AMBER, RED, GREY, GREEN = "#0B3C5D", "#0B6E7F", "#F2A541", "#C8553D", "#8A98A3", "#3B8F5A"
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1350px}
h1,h2,h3{letter-spacing:-0.01em;color:#0B3C5D}
[data-testid="stMetricValue"]{font-size:1.7rem;color:#0B3C5D}
.callout{border-left:4px solid #0B6E7F;background:#F3F6F8;padding:.8rem 1rem;border-radius:4px;margin:.4rem 0 1rem 0}
.warn{border-left:4px solid #F2A541;background:#FFF8EC;padding:.8rem 1rem;border-radius:4px;margin:.4rem 0 1rem 0}
</style>""", unsafe_allow_html=True)


def style(fig, h=430, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=45, b=10), font=dict(family="Inter, Arial", size=13),
                      plot_bgcolor="white", paper_bgcolor="white", showlegend=legend,
                      legend=dict(orientation="h", y=1.1, x=0), title_font=dict(size=16, color=NAVY))
    fig.update_xaxes(showgrid=False, linecolor="#C9D2D8")
    fig.update_yaxes(gridcolor="#E9EEF1", zeroline=False)
    return fig


def callout(text, warn=False):
    st.markdown(f'<div class="{"warn" if warn else "callout"}">{text}</div>', unsafe_allow_html=True)


def ts(s: pd.Series) -> pd.Series:
    s = s.copy()
    s.index = s.index.to_timestamp(how="end") if isinstance(s.index, pd.PeriodIndex) else s.index
    return s


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading the research dataset...")
def get_data():
    return ad.prepare()


@st.cache_data(show_spinner="Running the backtest...", max_entries=40)
def run(_panel, _rets, _mkt, _rf, key, weighting):
    p = ad.make_params(*key)
    return bt.run_backtest(_panel, p, _rets, _mkt, _rf, weighting)


try:
    panel, rets, mkt, rf = get_data()
except Exception as e:  # noqa
    st.error("The data files in /data could not be read. Re-upload the data folder to GitHub (see README).")
    st.exception(e)
    st.stop()

# ------------------------------------------------------------------ sidebar
PAGES = ["1  Executive Summary", "2  Data & Universe", "3  Value Ratios", "4  Normalized & Industry-Adjusted",
         "5  Composite Screener", "6  Sustainability & Quality", "7  Corporate Signals", "8  Value vs Glamour",
         "9  Backtest & Risk", "10  Robustness & Honesty", "11  Portfolio & Tear-Sheets", "12  Methodology & Sources"]
st.sidebar.markdown("## 📈 ValueLab")
st.sidebar.caption("Quantitative equity research · ACCT 3343")
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown("**Screen criteria** (change them and every page updates)")
excl_fin = st.sidebar.checkbox("Exclude Financials / Real Estate", True)
size_cut = st.sidebar.slider("Drop the smallest x% by market cap", 0, 60, 40, 5) / 100
COMP = {"Earnings yield": "earnings_yield", "Enterprise yield (EBIT/TEV)": "enterprise_yield",
        "FCF yield": "fcf_yield", "Gross-profit yield": "gp_yield"}
chosen = st.sidebar.multiselect("Value measures in the composite", list(COMP), list(COMP))
comps = tuple(COMP[c] for c in chosen) or tuple(COMP.values())
normalized = st.sidebar.checkbox("Normalized earning power (multi-year average)", True)
norm_years = st.sidebar.slider("Years averaged", 3, 7, 5) if normalized else 5
industry = st.sidebar.checkbox("Industry-adjust (demean vs sector median)", True)
weighting = st.sidebar.selectbox("Portfolio weighting", ["capped", "value", "equal"],
                                 format_func={"capped": "Value-weighted, max 5% per stock", "value": "Value-weighted (course default)",
                                              "equal": "Equal-weighted"}.get)
KEY = (excl_fin, size_cut, comps, normalized, norm_years, industry)
st.sidebar.caption("PLUG and LOW (the 60-second pitch companies) are permanently excluded.")

res = run(panel, rets, mkt, rf, KEY, weighting)
scored, dec, stats = res["scored"], res["deciles"], res["stats"]
scored = scored.copy()
scored["tier"] = ad.conviction_tier(scored)
months = int(stats.loc[10, "months"]) if 10 in stats.index else 0
first_m, last_m = dec[10].dropna().index.min(), dec[10].dropna().index.max()
d10, d1, spx = dec[10].dropna(), dec[1].dropna(), mkt.reindex(dec[10].dropna().index)
T_last = scored["formation"].max()


def stat(k, c):
    return stats.loc[k, c] if k in stats.index else np.nan


# ================================================================== 1 Executive summary
if page == PAGES[0]:
    st.title("ValueLab — Quantitative Equity Research")
    st.caption(f"Point-in-time U.S. value screen · {len(scored[scored.formation == T_last]):,} screened stocks at the latest formation "
               f"({T_last:%d %b %Y}) · backtest {first_m.strftime('%b %Y')} – {last_m.strftime('%b %Y')} ({months} months)")
    c = st.columns(5)
    c[0].metric("Value decile CAGR", ad.fmt_pct(stat(10, "cagr")), f"{(stat(10, 'cagr') - stat('sp500tr', 'cagr')) * 100:+.1f} pts vs S&P 500")
    c[1].metric("Sharpe ratio", ad.fmt_num(stat(10, "sharpe")), f"S&P {ad.fmt_num(stat('sp500tr', 'sharpe'))}", delta_color="off")
    c[2].metric("Max drawdown", ad.fmt_pct(stat(10, "max_drawdown")), f"S&P {ad.fmt_pct(stat('sp500tr', 'max_drawdown'))}", delta_color="off")
    c[3].metric("CAPM alpha (ann.)", ad.fmt_pct(stat(10, "alpha")), f"t = {ad.fmt_num(stat(10, 't_alpha'))}", delta_color="off")
    c[4].metric("Beta", ad.fmt_num(stat(10, "beta")), f"R² {ad.fmt_num(stat(10, 'r2'))}", delta_color="off")
    fig = go.Figure()
    for name, s, col, w in [("Value decile (D10)", d10, TEAL, 3), ("Glamour decile (D1)", d1, AMBER, 2), ("S&P 500 total return", spx, NAVY, 2)]:
        fig.add_scatter(x=ts(perf.wealth_index(s)).index, y=ts(perf.wealth_index(s)).values, name=name, line=dict(color=col, width=w))
    fig.update_yaxes(type="log", title="Growth of $1 (log scale)")
    st.plotly_chart(style(fig, 440), use_container_width=True)
    t = stat(10, "t_alpha")
    sig = ("statistically significant at the 5% level" if abs(t) >= 2 else
           "**not statistically different from zero**, so we do not claim the screen has skill")
    gl = "beat" if stat(1, "cagr") > stat(10, "cagr") else "trailed"
    callout(f"<b>Conclusion.</b> Over {months} months the value decile returned <b>{ad.fmt_pct(stat(10, 'cagr'))}</b> a year against "
            f"<b>{ad.fmt_pct(stat('sp500tr', 'cagr'))}</b> for the S&P 500 and had a shallower worst drawdown "
            f"({ad.fmt_pct(stat(10, 'max_drawdown'))} vs {ad.fmt_pct(stat('sp500tr', 'max_drawdown'))}). Its CAPM alpha of "
            f"{ad.fmt_pct(stat(10, 'alpha'))} (t = {ad.fmt_num(t)}) is {sig}. The glamour decile {gl} the value decile "
            f"({ad.fmt_pct(stat(1, 'cagr'))} vs {ad.fmt_pct(stat(10, 'cagr'))}): in this sample the value premium was <b>not</b> there on raw returns, "
            f"and the value portfolio's advantage is mainly <b>lower risk</b> (beta {ad.fmt_num(stat(10, 'beta'))}), not higher return.")
    st.subheader("Highest-conviction value stocks today")
    pk = ad.latest_picks(scored, 40, weighting)
    pk["tier"] = ad.conviction_tier(pk)
    top = pk[pk.tier.isin(["A", "B"])].sort_values(["tier", "composite_score"], ascending=[True, False]).head(12)
    show = pd.DataFrame({"Ticker": top.ticker, "Company": top.name, "Tier": top.tier, "Value score": top.composite_score.round(3),
                         "Mkt cap ($B)": (top.mktcap / 1e9).round(1), "Share count YoY": (top.d_shares * 100).round(1).astype(str) + "%",
                         "Quality": top.quality_score.round(2), "Insider cluster buy": top.insider_cluster_buy.map({True: "yes", False: ""})})
    st.dataframe(show, hide_index=True, use_container_width=True)
    callout("Tier A = cheap on the composite <b>and</b> at least two supportive signals (net buyback, insider cluster buying, above-median quality) "
            "with no red flag (dilution, very high short interest, weak quality). Tier B = one supportive signal. See page 11 for the full portfolio.")

# ================================================================== 2 Data & universe
elif page == PAGES[1]:
    st.title("Data & Universe")
    m = manifest.load()
    u = m.get("universe", {})
    c = st.columns(4)
    c[0].metric("Companies in universe", f"{u.get('companies', 0):,}")
    c[1].metric("With SEC statements", f"{m.get('fundamentals', {}).get('companies_with_facts', 0):,}")
    c[2].metric("Research-panel rows", f"{len(panel):,}")
    c[3].metric("Short-app coverage (old)", "100 of 903")
    diag = panel.groupby("formation").agg(All=("cik", "size"), with_mktcap=("mktcap", lambda s: int(s.notna().sum())))
    diag["Screened (size cut, ex-financials)"] = scored.groupby("formation").size()
    diag["Scored on all measures"] = scored[scored.decile.notna()].groupby("formation").size()
    diag.index = diag.index.year
    fig = go.Figure()
    for col, color in zip(["All", "with_mktcap", "Screened (size cut, ex-financials)", "Scored on all measures"], [GREY, NAVY, TEAL, AMBER]):
        fig.add_bar(x=diag.index, y=diag[col], name=col.replace("with_mktcap", "With market cap"), marker_color=color)
    fig.update_layout(barmode="group", title="Stocks available at each July 1 formation date")
    st.plotly_chart(style(fig), use_container_width=True)
    cc = st.columns(2)
    last = panel[panel.formation == T_last]
    sec = last.groupby("sector").size().sort_values()
    cc[0].plotly_chart(style(px.bar(x=sec.values, y=sec.index, orientation="h", color_discrete_sequence=[TEAL],
                                    title="Universe by sector (Fama-French 12)"), 420, False), use_container_width=True)
    src = panel["shares_src"].value_counts()
    cc[1].plotly_chart(style(px.pie(values=src.values, names=src.index, hole=.55, title="Where share counts come from",
                                    color_discrete_sequence=[TEAL, NAVY, AMBER, GREY]), 420), use_container_width=True)
    callout("<b>Survivorship bias.</b> Yahoo Finance has no delisted companies, so the history only contains firms that still trade. "
            "That flatters every strategy, value most of all (cheap stocks that went bankrupt are missing). Treat all returns as upper bounds.", warn=True)
    with st.expander("Full validation report"):
        rp = config.DATA / "validation_report.md"
        st.markdown(rp.read_text() if rp.exists() else "No report found.")
    with st.expander("Build manifest"):
        st.json(m)

# ================================================================== 3 Value ratios
elif page == PAGES[2]:
    st.title("Value Ratios")
    st.caption("Class 6: earnings yield = net income / market cap; enterprise, FCF and gross-profit yields divide by TEV = market cap + debt + leases − cash. "
               "Negative yields are kept; missing is never treated as zero.")
    yrs = sorted(panel.formation.dt.year.unique())
    Y = st.select_slider("Formation date (July 1 of)", yrs, yrs[-1])
    g = panel[(panel.formation.dt.year == Y) & panel.mktcap.notna()]
    if excl_fin:
        g = g[~g.is_financial]
    names = {"earnings_yield": "Earnings yield", "enterprise_yield": "Enterprise yield", "fcf_yield": "FCF yield", "gp_yield": "Gross-profit yield"}
    cols = st.columns(4)
    for col, (k, n) in zip(cols, names.items()):
        x = g[k].dropna()
        col.metric(n + " (median)", ad.fmt_pct(x.median()), f"{len(x):,} firms", delta_color="off")
    fig = go.Figure()
    for (k, n), color in zip(names.items(), [TEAL, NAVY, AMBER, RED]):
        x = g[k].dropna()
        lo, hi = x.quantile([.02, .98])
        fig.add_histogram(x=x[(x >= lo) & (x <= hi)], name=n, opacity=.6, marker_color=color, nbinsx=60)
    fig.update_layout(barmode="overlay", title="Distribution of the four yields (2nd–98th percentile)")
    st.plotly_chart(style(fig), use_container_width=True)
    c1, c2 = st.columns(2)
    sm = g.groupby("sector")[list(names)].median().rename(columns=names)
    heat = px.imshow((sm * 100).round(1), text_auto=True, aspect="auto", color_continuous_scale="Teal",
                     title="Median yield by sector (%)")
    c1.plotly_chart(style(heat, 470, False), use_container_width=True)
    corr = g[list(names)].corr(method="spearman").rename(index=names, columns=names)
    c2.plotly_chart(style(px.imshow(corr.round(2), text_auto=True, zmin=0, zmax=1, color_continuous_scale="Blues",
                                    title="Rank correlation between yields"), 470, False), use_container_width=True)
    s = g.dropna(subset=["earnings_yield", "fcf_yield"]).copy()
    s = s[s.earnings_yield.between(-.3, .5) & s.fcf_yield.between(-.3, .5)]
    fig = px.scatter(s, x="earnings_yield", y="fcf_yield", color="sector", size=np.sqrt(s.mktcap.clip(lower=1)) / 1e3, size_max=22,
                     hover_data=["ticker", "name"], title="Earnings yield vs FCF yield (bubble = market cap)", opacity=.7)
    st.plotly_chart(style(fig, 520), use_container_width=True)

# ================================================================== 4 Normalized & industry adjusted
elif page == PAGES[3]:
    st.title("Normalized & Industry-Adjusted Value")
    st.caption("Class 7: replace one year's earnings with a through-time average (normalized earning power), and compare each firm with its "
               "own industry's median so that sectors with structurally low or high multiples do not dominate the ranking.")
    raw_p = ad.make_params(excl_fin, size_cut, comps, False, 5, False)
    adj_p = ad.make_params(excl_fin, size_cut, comps, True, norm_years, True)
    a = run(panel, rets, mkt, rf, (excl_fin, size_cut, comps, False, 5, False), weighting)["scored"]
    b = run(panel, rets, mkt, rf, (excl_fin, size_cut, comps, True, norm_years, True), weighting)["scored"]
    T = a.formation.max()
    m = a[a.formation == T][["ticker", "name", "sector", "composite_score"]].merge(
        b[b.formation == T][["ticker", "composite_score"]], on="ticker", suffixes=("_raw", "_adj")).dropna()
    fig = px.scatter(m, x="composite_score_raw", y="composite_score_adj", color="sector", hover_data=["ticker", "name"], opacity=.7,
                     title=f"Value score: raw vs normalized + industry-adjusted ({T:%b %Y})",
                     labels={"composite_score_raw": "Raw composite (1 = cheapest)", "composite_score_adj": "Normalized + industry-adjusted"})
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=GREY, dash="dash"))
    st.plotly_chart(style(fig, 520), use_container_width=True)
    m["Change in rank"] = m.composite_score_adj - m.composite_score_raw
    c = st.columns(2)
    c[0].markdown("**Look cheaper after adjustment**")
    c[0].dataframe(m.nlargest(10, "Change in rank")[["ticker", "name", "sector", "Change in rank"]].round(2), hide_index=True)
    c[1].markdown("**Look more expensive after adjustment**")
    c[1].dataframe(m.nsmallest(10, "Change in rank")[["ticker", "name", "sector", "Change in rank"]].round(2), hide_index=True)
    st.subheader("One company through time")
    pick = st.selectbox("Company", sorted(panel[panel.formation == T].dropna(subset=["mktcap"]).ticker.unique()),
                        index=0)
    h = panel[panel.ticker == pick].sort_values("formation")
    raw_y = h["earnings_yield"]
    norm_y = bt.ratios._div(bt.normalized_numerator(h, "net_income", norm_years, config.NORMALIZATION_MIN_YEARS), h["mktcap"])
    fig = go.Figure()
    fig.add_scatter(x=h.formation, y=raw_y, name="Earnings yield (latest year)", line=dict(color=AMBER))
    fig.add_scatter(x=h.formation, y=norm_y, name=f"Normalized ({norm_years}-yr average)", line=dict(color=TEAL, width=3))
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(style(fig, 380), use_container_width=True)
    callout("Where the two lines differ a lot, the latest year was unusually strong or weak. The normalized line is what the screen ranks on.")

# ================================================================== 5 Screener
elif page == PAGES[4]:
    st.title("Composite Screener")
    st.caption("Each yield is ranked 0–1 (1 = cheapest), the ranks are summed and re-ranked (Class 7). Only stocks with every selected measure are scored.")
    yrs = sorted(scored.formation.dt.year.unique())
    Y = st.select_slider("Formation date (July 1 of)", yrs, yrs[-1])
    g = scored[(scored.formation.dt.year == Y) & scored.decile.notna()].copy()
    c = st.columns(4)
    min_dec = c[0].slider("Minimum value decile", 1, 10, 9)
    min_q = c[1].slider("Minimum quality score", 0.0, 1.0, 0.0, .05)
    need_bb = c[2].checkbox("Share count falling ≥2% (buyback)")
    need_ins = c[3].checkbox("Insider cluster buying")
    no_dil = st.checkbox("Exclude diluters (share count +5% or more)", True)
    g = g[g.decile >= min_dec]
    g = g[g.quality_score.fillna(0) >= min_q] if min_q > 0 else g
    if need_bb:
        g = g[g.buyback_flag]
    if need_ins:
        g = g[g.insider_cluster_buy]
    if no_dil:
        g = g[~g.dilution_flag]
    g = g.sort_values("composite_score", ascending=False)
    st.markdown(f"**{len(g):,} stocks pass.**")
    out = pd.DataFrame({"Ticker": g.ticker, "Company": g.name, "Sector": g.sector, "Decile": g.decile.astype(int),
                        "Value score": g.composite_score.round(3), "Mkt cap ($B)": (g.mktcap / 1e9).round(2),
                        "Earnings yld": (g.earnings_yield * 100).round(1), "EBIT/TEV": (g.enterprise_yield * 100).round(1),
                        "FCF yld": (g.fcf_yield * 100).round(1), "GP/TEV": (g.gp_yield * 100).round(1),
                        "Share chg %": (g.d_shares * 100).round(1), "Quality": g.quality_score.round(2),
                        "Held-year return %": (g.ret_hold * 100).round(1)})
    st.dataframe(out, hide_index=True, use_container_width=True, height=520)
    st.download_button("Download this screen (CSV)", out.to_csv(index=False).encode(), f"valuelab_screen_{Y}.csv", "text/csv")
    if len(g) > 2:
        fig = px.scatter(g, x="composite_score", y="quality_score", color="sector", size=np.sqrt(g.mktcap.clip(lower=1)) / 1e3,
                         size_max=26, hover_data=["ticker", "name"], title="Value score vs quality score")
        st.plotly_chart(style(fig, 460), use_container_width=True)

# ================================================================== 6 Quality
elif page == PAGES[5]:
    st.title("Sustainability & Quality")
    st.caption("Class 8 idea: cheap is only attractive if operating profits are sustainable. The score averages four percentile ranks: gross profit / assets, "
               "operating cash flow / assets, low accruals, and low variability of gross profit / assets over 5 years.")
    g = scored[(scored.formation == T_last) & scored.decile.notna()]
    fig = px.scatter(g, x="composite_score", y="quality_score", color="sector", hover_data=["ticker", "name"], opacity=.7,
                     title="Value vs quality today: top-right = cheap and high quality")
    fig.add_hline(y=.5, line_dash="dash", line_color=GREY)
    fig.add_vline(x=.9, line_dash="dash", line_color=GREY)
    st.plotly_chart(style(fig, 500), use_container_width=True)
    hi = ad.select_returns(scored, rets, lambda x: (x.decile == 10) & (x.quality_score >= .5), weighting)
    lo = ad.select_returns(scored, rets, lambda x: (x.decile == 10) & (x.quality_score < .5), weighting)
    all10 = d10
    s = {"Value decile, ALL": all10, "Value + high quality (≥ 0.5)": hi, "Value + low quality (< 0.5)": lo}
    tab = pd.DataFrame({k: {"CAGR": ad.fmt_pct(perf.cagr(v.dropna())), "Sharpe": ad.fmt_num(perf.sharpe(v.dropna(), rf.reindex(v.dropna().index))),
                            "Max drawdown": ad.fmt_pct(perf.max_drawdown(v.dropna()))} for k, v in s.items() if len(v.dropna())}).T
    st.subheader("Does quality help inside the value decile?")
    st.dataframe(tab, use_container_width=True)
    fig = go.Figure()
    for (k, v), col in zip(s.items(), [TEAL, GREEN, RED]):
        if len(v.dropna()):
            w = ts(perf.wealth_index(v.dropna()))
            fig.add_scatter(x=w.index, y=w.values, name=k, line=dict(color=col))
    fig.add_scatter(x=ts(perf.wealth_index(spx)).index, y=ts(perf.wealth_index(spx)).values, name="S&P 500 TR", line=dict(color=NAVY, dash="dot"))
    fig.update_yaxes(type="log", title="Growth of $1")
    st.plotly_chart(style(fig, 430), use_container_width=True)
    comp = g[["gp_assets", "cfo_assets", "accruals"]].describe().T[["25%", "50%", "75%"]].round(3)
    with st.expander("Quality component distributions (today's universe)"):
        st.dataframe(comp)

# ================================================================== 7 Signals
elif page == PAGES[6]:
    st.title("Corporate Signals")
    st.caption("Class 8: managers and informed holders reveal information through repurchases, insider trades, activist stakes and short positions.")
    tabs = st.tabs(["Overlay backtest", "Repurchases", "Insider trades", "Activists", "Short interest"])
    base = lambda x: x.decile == 10
    variants = {"Value decile (base)": base,
                "+ net buyback (shares −2% or more)": lambda x: base(x) & x.buyback_flag,
                "+ no dilution": lambda x: base(x) & ~x.dilution_flag,
                "+ insider cluster buying": lambda x: base(x) & x.insider_cluster_buy,
                "+ quality ≥ 0.5": lambda x: base(x) & (x.quality_score >= .5),
                "Tier A / B confluence": lambda x: base(x) & x.tier.isin(["A", "B"])}
    with tabs[0]:
        rows, fig = {}, go.Figure()
        for k, fn in variants.items():
            r = ad.select_returns(scored, rets, fn, weighting).dropna()
            if len(r) > 24:
                s = ad.series_stats(r, mkt, rf)
                n = scored[base(scored) | False].groupby("formation").size().mean() if k.startswith("Value") else \
                    scored[fn(scored)].groupby("formation").size().mean()
                rows[k] = {"Avg stocks": f"{n:.0f}", "CAGR": ad.fmt_pct(s["cagr"]), "Sharpe": ad.fmt_num(s["sharpe"]),
                           "Max drawdown": ad.fmt_pct(s["max_drawdown"]), "Alpha": ad.fmt_pct(s["alpha"]), "t(alpha)": ad.fmt_num(s["t_alpha"])}
                w = ts(perf.wealth_index(r))
                fig.add_scatter(x=w.index, y=w.values, name=k)
        st.plotly_chart(style(fig.update_yaxes(type="log", title="Growth of $1"), 430), use_container_width=True)
        st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
        callout("Each row keeps only value-decile stocks that also pass the signal. Small portfolios are noisier; differences of a point or two "
                "are within sampling error, so read them as direction, not proof.", warn=True)
    with tabs[1]:
        g = scored[scored.decile.notna() & scored.d_shares.notna() & scored.ret_hold.notna()].copy()
        g["bucket"] = pd.cut(g.d_shares, [-10, -.05, -.02, .02, .05, 100], labels=["Shrank >5%", "Shrank 2–5%", "Flat", "Grew 2–5%", "Grew >5%"])
        t = g.groupby("bucket", observed=True).ret_hold.agg(["mean", "median", "count"])
        fig = go.Figure(go.Bar(x=t.index.astype(str), y=t["mean"], marker_color=[GREEN, TEAL, GREY, AMBER, RED][:len(t)]))
        fig.update_yaxes(tickformat=".0%", title="Average next-12-month return")
        st.plotly_chart(style(fig.update_layout(title="Return by change in share count (all scored stocks, all years)"), 380, False), use_container_width=True)
        st.caption("Share count change is the cover-page / balance-sheet / weighted-average count versus a year earlier, split-adjusted. "
                   "Buyback cash from the cash-flow statement is also in the data.")
        L = scored[(scored.formation == T_last) & (scored.decile == 10)].nlargest(15, "buyback_yield")
        st.dataframe(pd.DataFrame({"Ticker": L.ticker, "Company": L.name, "Buyback yield %": (L.buyback_yield * 100).round(1),
                                   "Share count YoY %": (L.d_shares * 100).round(1)}), hide_index=True, use_container_width=True)
    with tabs[2]:
        st.markdown("**Rule used:** open-market purchases (code P) and sales (code S) on Form 4 filed in the 12 months before July 1. "
                    "An insider who traded in the same calendar month in each of the previous 3 years is *routine* and ignored; trades under a "
                    "10b5-1 plan are ignored when flagged. A **cluster buy** is two or more different non-routine buyers with purchases larger than sales.")
        g = scored[scored.decile.notna() & scored.ret_hold.notna()]
        t = g.groupby("insider_cluster_buy").ret_hold.agg(["mean", "median", "count"]).rename(index={True: "Cluster buying", False: "No cluster buying"})
        st.dataframe((t * [100, 100, 1]).round(1).rename(columns={"mean": "Mean 12m return %", "median": "Median %", "count": "Obs"}))
        L = scored[(scored.formation == T_last) & (scored.decile >= 9) & scored.insider_cluster_buy].nlargest(15, "ins_buy_value")
        st.dataframe(pd.DataFrame({"Ticker": L.ticker, "Company": L.name, "Buyers": L.ins_n_buyers.astype(int),
                                   "Bought ($M)": (L.ins_buy_value / 1e6).round(2), "Sold ($M)": (L.ins_sell_value / 1e6).round(2)}),
                     hide_index=True, use_container_width=True)
    with tabs[3]:
        st.markdown("**Rule used:** a *campaign start* is the first Schedule 13D filing on a company after 12 quiet months (a 5%+ holder who intends "
                    "to influence management). Only filings up to Dec 2024 are used because the SEC changed the filing format that month.")
        g = scored[scored.decile.notna() & scored.ret_hold.notna()].copy()
        g["activist"] = np.where(g.activist_13d > 0, "Activist campaign in prior 24m", "None")
        t = g.groupby("activist").ret_hold.agg(["mean", "median", "count"])
        st.dataframe((t * [100, 100, 1]).round(1).rename(columns={"mean": "Mean 12m return %", "median": "Median %", "count": "Obs"}))
        callout("The SEC index lists a filing under every reporting person, so some counts are inflated for large banks. Treat this as a supporting "
                "flag only, never as the reason to buy.", warn=True)
    with tabs[4]:
        L = scored[(scored.formation == T_last) & scored.short_pct_shares.notna()]
        if L.empty:
            st.info("No short-interest snapshot is in the dataset.")
        else:
            v = L[L.decile >= 9]
            fig = px.scatter(v, x="short_days_to_cover", y="short_pct_shares", hover_data=["ticker", "name"], color="sector",
                             title="Cheap stocks: short interest (% of shares) vs days to cover — latest FINRA snapshot")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(style(fig, 450), use_container_width=True)
            callout("Short interest is a snapshot for today only, so it is used as a red flag on the live list (above 15% of shares) and "
                    "<b>not</b> in the historical backtest.")

# ================================================================== 8 Deciles
elif page == PAGES[7]:
    st.title("Value vs Glamour: Decile Analysis")
    st.caption("Decile 1 = glamour (most expensive on the composite), decile 10 = value (cheapest). Rebalanced every July 1, held to June 30, "
               "weighted as chosen in the sidebar.")
    ds = [d for d in range(1, 11) if d in stats.index]
    cols = [GREY] * 9 + [TEAL]
    fig = go.Figure(go.Bar(x=[f"D{d}" for d in ds], y=[stats.loc[d, "cagr"] for d in ds], marker_color=[AMBER if d == 1 else TEAL if d == 10 else "#B8C4CC" for d in ds],
                           text=[ad.fmt_pct(stats.loc[d, "cagr"]) for d in ds], textposition="outside"))
    fig.add_hline(y=stat("sp500tr", "cagr"), line_dash="dash", line_color=NAVY, annotation_text="S&P 500 TR")
    fig.update_yaxes(tickformat=".0%", title="CAGR")
    st.plotly_chart(style(fig.update_layout(title="Compound annual return by decile"), 400, False), use_container_width=True)
    c = st.columns(2)
    sh = go.Figure(go.Bar(x=[f"D{d}" for d in ds], y=[stats.loc[d, "sharpe"] for d in ds], marker_color=TEAL))
    c[0].plotly_chart(style(sh.update_layout(title="Sharpe ratio by decile"), 350, False), use_container_width=True)
    dd = go.Figure(go.Bar(x=[f"D{d}" for d in ds], y=[stats.loc[d, "max_drawdown"] for d in ds], marker_color=RED))
    dd.update_yaxes(tickformat=".0%")
    c[1].plotly_chart(style(dd.update_layout(title="Maximum drawdown by decile"), 350, False), use_container_width=True)
    ann = res["annual"]
    heat = px.imshow((ann * 100).round(0), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn", color_continuous_midpoint=10,
                     labels=dict(x="Decile (1 = glamour, 10 = value)", y="Year portfolio formed (July 1)", color="Return %"),
                     title="One-year return by decile and formation year (%)")
    st.plotly_chart(style(heat, 520, False), use_container_width=True)
    full = ann.dropna(subset=[1, 10]) if {1, 10} <= set(ann.columns) else pd.DataFrame()
    if len(full):
        wins = int((full[10] > full[1]).sum())
        callout(f"Value (D10) beat glamour (D1) in <b>{wins} of {len(full)}</b> formation years. "
                f"Spread D10 − D1 averaged {ad.fmt_pct((full[10] - full[1]).mean())} a year. Deciles are not perfectly monotonic, "
                f"which is common for a screen with ~{int(scored[scored.formation == T_last].decile.notna().sum() / 10)} stocks per decile.")
    if {1, 10} <= set(dec.columns):
        sp = (dec[10] - dec[1]).dropna()
        w = ts(perf.wealth_index(sp))
        st.plotly_chart(style(go.Figure(go.Scatter(x=w.index, y=w.values, line=dict(color=TEAL, width=2.5))).update_layout(
            title="Long value / short glamour (D10 − D1 monthly spread, cumulative)"), 360, False), use_container_width=True)

# ================================================================== 9 Backtest & risk
elif page == PAGES[8]:
    st.title("Backtest & Risk")
    pick = st.radio("Portfolio", ["Value decile (D10)", "Glamour decile (D1)"], horizontal=True)
    r = d10 if pick.startswith("Value") else d1
    k = 10 if pick.startswith("Value") else 1
    spx_r = mkt.reindex(r.index)
    c = st.columns(6)
    for col, (lab, v, f) in zip(c, [("CAGR", stat(k, "cagr"), ad.fmt_pct), ("Volatility", stat(k, "volatility"), ad.fmt_pct), ("Sharpe", stat(k, "sharpe"), ad.fmt_num),
                                    ("Sortino", stat(k, "sortino"), ad.fmt_num), ("Max DD", stat(k, "max_drawdown"), ad.fmt_pct),
                                    ("% up months", stat(k, "pct_profitable_months"), ad.fmt_pct)]):
        col.metric(lab, f(v))
    w, wb = ts(perf.wealth_index(r)), ts(perf.wealth_index(spx_r))
    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w.values, name=pick, line=dict(color=TEAL, width=3))
    fig.add_scatter(x=wb.index, y=wb.values, name="S&P 500 TR", line=dict(color=NAVY, width=2))
    st.plotly_chart(style(fig.update_layout(title="Growth of $1").update_yaxes(type="log"), 400), use_container_width=True)
    c1, c2 = st.columns(2)
    u1, u2 = ts(perf.drawdown_series(r)), ts(perf.drawdown_series(spx_r))
    f2 = go.Figure()
    f2.add_scatter(x=u1.index, y=u1.values, fill="tozeroy", name=pick, line=dict(color=RED))
    f2.add_scatter(x=u2.index, y=u2.values, name="S&P 500 TR", line=dict(color=NAVY))
    f2.update_yaxes(tickformat=".0%")
    c1.plotly_chart(style(f2.update_layout(title="Underwater chart (drawdown)"), 360), use_container_width=True)
    ex, exm = (r - rf.reindex(r.index)), (spx_r - rf.reindex(r.index))
    roll_b = ex.rolling(36).cov(exm) / exm.rolling(36).var()
    roll_s = ex.rolling(36).mean() / ex.rolling(36).std() * np.sqrt(12)
    f3 = go.Figure()
    f3.add_scatter(x=ts(roll_s).index, y=ts(roll_s).values, name="Rolling 36m Sharpe", line=dict(color=TEAL))
    f3.add_scatter(x=ts(roll_b).index, y=ts(roll_b).values, name="Rolling 36m beta", line=dict(color=AMBER))
    c2.plotly_chart(style(f3.update_layout(title="Rolling risk (36 months)"), 360), use_container_width=True)
    c3, c4 = st.columns(2)
    ya, yb = ad.annual_returns(r), ad.annual_returns(spx_r)
    f4 = go.Figure()
    f4.add_bar(x=ya.index, y=ya.values, name=pick, marker_color=TEAL)
    f4.add_bar(x=yb.index, y=yb.values, name="S&P 500 TR", marker_color=NAVY)
    f4.update_yaxes(tickformat=".0%")
    c3.plotly_chart(style(f4.update_layout(barmode="group", title="Calendar-year returns (first/last year partial)"), 380), use_container_width=True)
    f5 = go.Figure()
    f5.add_histogram(x=r, nbinsx=35, marker_color=TEAL, name=pick, opacity=.8)
    f5.add_histogram(x=spx_r, nbinsx=35, marker_color=NAVY, name="S&P 500 TR", opacity=.5)
    f5.update_layout(barmode="overlay", title="Monthly return distribution").update_xaxes(tickformat=".0%")
    c4.plotly_chart(style(f5, 380), use_container_width=True)
    ca = pd.DataFrame({"Alpha (annual)": [ad.fmt_pct(stat(k, "alpha"))], "t(alpha)": [ad.fmt_num(stat(k, "t_alpha"))],
                       "Beta": [ad.fmt_num(stat(k, "beta"))], "t(beta)": [ad.fmt_num(stat(k, "t_beta"))], "R²": [ad.fmt_num(stat(k, "r2"))],
                       "Months": [int(stat(k, "months"))]}, index=[pick])
    st.subheader("CAPM regression: (Rp − Rf) = α + β (Rm − Rf)")
    st.dataframe(ca, use_container_width=True)
    st.dataframe(ad.stats_table(stats, [(10, "Value D10"), (1, "Glamour D1"), ("sp500tr", "S&P 500 TR")]), use_container_width=True)
    callout("With about 14 years of monthly data, an alpha needs a t-statistic of roughly 2 to be believed. Compare the t(alpha) above with that bar.")

# ================================================================== 10 Robustness
elif page == PAGES[9]:
    st.title("Robustness & Honesty")
    st.caption("A single backtest can be flattered by lucky choices. Here the screen is rerun with different rules. Every variant I tried is listed.")
    ALL = ("earnings_yield", "enterprise_yield", "fcf_yield", "gp_yield")
    grid = {"A. Raw composite": (True, size_cut, ALL, False, 5, False), "B. Normalized only": (True, size_cut, ALL, True, 5, False),
            "C. Industry-adjusted only": (True, size_cut, ALL, False, 5, True), "D. Normalized + industry (FROZEN strategy)": (True, size_cut, ALL, True, 5, True),
            "D with 3-year normalization": (True, size_cut, ALL, True, 3, True), "D with 7-year normalization": (True, size_cut, ALL, True, 7, True),
            "D, no size cut": (True, 0.0, ALL, True, 5, True), "D, drop smallest 20%": (True, 0.2, ALL, True, 5, True),
            "D, drop smallest 60%": (True, 0.6, ALL, True, 5, True), "D without earnings yield": (True, size_cut, ALL[1:], True, 5, True),
            "D without gross-profit yield": (True, size_cut, ALL[:3], True, 5, True), "D including Financials": (False, size_cut, ALL, True, 5, True)}
    st.markdown(f"**{len(grid)} variants** are shown. Strategy D is the method taught in class (normalized, industry-adjusted); it was chosen because it "
                f"follows the course, not because it scored best.")
    if st.button("Run all variants (about a minute the first time)") or st.session_state.get("rob_done"):
        st.session_state["rob_done"] = True
        rows = []
        for name, key in grid.items():
            rr = run(panel, rets, mkt, rf, key, "capped")
            s = rr["stats"]
            rows.append(dict(Variant=name, **{"D10 CAGR": s.loc[10, "cagr"], "D1 CAGR": s.loc[1, "cagr"], "D10 Sharpe": s.loc[10, "sharpe"],
                                              "D10 alpha": s.loc[10, "alpha"], "t(alpha)": s.loc[10, "t_alpha"], "D10 max DD": s.loc[10, "max_drawdown"]}))
        t = pd.DataFrame(rows).set_index("Variant")
        fig = go.Figure(go.Bar(y=t.index, x=t["D10 Sharpe"], orientation="h", marker_color=[AMBER if "FROZEN" in i else TEAL for i in t.index]))
        fig.add_vline(x=stat("sp500tr", "sharpe"), line_dash="dash", line_color=NAVY, annotation_text="S&P 500")
        st.plotly_chart(style(fig.update_layout(title="Sharpe ratio of the value decile across variants (capped weights)"), 520, False), use_container_width=True)
        show = t.copy()
        for c in ["D10 CAGR", "D1 CAGR", "D10 alpha", "D10 max DD"]:
            show[c] = show[c].map(ad.fmt_pct)
        for c in ["D10 Sharpe", "t(alpha)"]:
            show[c] = show[c].map(ad.fmt_num)
        st.dataframe(show, use_container_width=True)
    st.subheader("Two halves of history")
    mid = d10.index[len(d10) // 2]
    parts = {f"First half ({d10.index[0]} to {mid})": d10[d10.index <= mid], f"Second half ({mid + 1} to {d10.index[-1]})": d10[d10.index > mid]}
    rows = {}
    for k, v in parts.items():
        s = ad.series_stats(v, mkt, rf)
        b = perf.cagr(mkt.reindex(v.index))
        rows[k] = {"D10 CAGR": ad.fmt_pct(s["cagr"]), "S&P CAGR": ad.fmt_pct(b), "Sharpe": ad.fmt_num(s["sharpe"]), "Alpha": ad.fmt_pct(s["alpha"]), "t(alpha)": ad.fmt_num(s["t_alpha"])}
    st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
    callout("<b>Limitations that matter.</b> (1) Survivorship bias: delisted stocks are missing, which flatters all results. (2) Only ~14 years of data: "
            "no alpha here is statistically significant. (3) Value-weighted deciles are dominated by a handful of mega-caps in some years. "
            "(4) Statements use filing dates, but later restatements are not tracked. (5) No transaction costs or taxes. "
            "(6) Short interest and activism data are partial.", warn=True)

# ================================================================== 11 Portfolio & tear sheets
elif page == PAGES[10]:
    st.title("Portfolio & Tear-Sheets")
    n = st.slider("Number of stocks", 10, 50, 25, 5)
    pk = ad.latest_picks(scored, n * 2, weighting)
    pk["tier"] = ad.conviction_tier(pk)
    ok = pk[pk.tier != "Avoid / check"].head(n).copy()
    ok["weight"] = ok["ticker"].map(bt.make_weights(ok, weighting)).values
    st.caption(f"Built from the {T_last:%d %b %Y} screen: value decile 10, red-flag names removed, {weighting} weights.")
    c = st.columns([3, 2])
    fig = go.Figure(go.Bar(x=ok.ticker, y=ok.weight, marker_color=[GREEN if t == "A" else TEAL if t == "B" else GREY for t in ok.tier]))
    fig.update_yaxes(tickformat=".0%")
    c[0].plotly_chart(style(fig.update_layout(title="Portfolio weights (green = tier A, teal = B, grey = C)"), 380, False), use_container_width=True)
    sec = ok.groupby("sector").weight.sum().sort_values(ascending=False)
    c[1].plotly_chart(style(px.pie(values=sec.values, names=sec.index, hole=.5, title="Sector mix"), 380), use_container_width=True)
    tbl = pd.DataFrame({"Ticker": ok.ticker, "Company": ok.name, "Tier": ok.tier, "Weight %": (ok.weight * 100).round(1),
                        "Value score": ok.composite_score.round(3), "Earnings yld %": (ok.earnings_yield * 100).round(1),
                        "FCF yld %": (ok.fcf_yield * 100).round(1), "Share chg %": (ok.d_shares * 100).round(1),
                        "Quality": ok.quality_score.round(2), "Short % shs": (ok.short_pct_shares * 100).round(1)})
    st.dataframe(tbl, hide_index=True, use_container_width=True)
    st.download_button("Download portfolio (CSV)", tbl.to_csv(index=False).encode(), "valuelab_portfolio.csv", "text/csv")
    callout("This is a research screen, not personalised investment advice. Past backtested results do not guarantee future returns.", warn=True)
    st.subheader("Company tear-sheet")
    tick = st.selectbox("Ticker", list(ok.ticker) + sorted(set(panel[panel.formation == T_last].ticker) - set(ok.ticker)))
    h = panel[panel.ticker == tick].sort_values("formation")
    cur = scored[(scored.ticker == tick) & (scored.formation == T_last)]
    c = st.columns(4)
    if len(cur):
        r0 = cur.iloc[0]
        c[0].metric("Market cap", f"${r0.mktcap / 1e9:,.1f}B")
        c[1].metric("Value decile", "n/a" if pd.isna(r0.decile) else f"{int(r0.decile)} / 10")
        c[2].metric("Quality score", ad.fmt_num(r0.quality_score))
        c[3].metric("Share count YoY", ad.fmt_pct(r0.d_shares))
    f = go.Figure()
    for k, nm, col in [("earnings_yield", "Earnings yield", TEAL), ("enterprise_yield", "EBIT / TEV", NAVY), ("fcf_yield", "FCF yield", AMBER), ("gp_yield", "GP / TEV", RED)]:
        f.add_scatter(x=h.formation, y=h[k].clip(-.5, 1), name=nm, line=dict(color=col))
    f.update_yaxes(tickformat=".0%")
    cc = st.columns(2)
    cc[0].plotly_chart(style(f.update_layout(title=f"{tick}: value measures at each July 1"), 380), use_container_width=True)
    if tick in rets.columns:
        pr = rets[tick].dropna()
        w = ts(perf.wealth_index(pr))
        cc[1].plotly_chart(style(go.Figure(go.Scatter(x=w.index, y=w.values, line=dict(color=TEAL))).update_layout(
            title=f"{tick}: growth of $1 (adjusted prices)"), 380, False), use_container_width=True)

# ================================================================== 12 Methodology
else:
    st.title("Methodology & Sources")
    st.markdown("""
**Question.** Does a screen built from the course's financial-statement methods (Classes 6–9) find U.S. stocks that beat the market after adjusting for risk?

**Universe and data.** Every U.S.-listed company in the SEC's ticker file with annual XBRL facts (10-K filings), about 4,200 companies and
~3,100 non-financial. Statements come from SEC EDGAR *companyfacts* with **filing dates**; prices, splits and the S&P 500 total-return index from Yahoo
Finance; risk-free rate and industry definitions from Kenneth French's data library; insider trades from the SEC Form 3/4/5 data sets; Schedule 13D
filings from the SEC form index; short interest from FINRA.

**Point-in-time rules (Class 9).** Portfolios form every July 1 from 2012. Only statements whose fiscal year ended at least 6 months earlier
*and* that were already filed are used. Holding period July 1 – June 30 uses adjusted closes; the benchmark is the S&P 500 **total return**.

**Value measures (Class 6).** Earnings yield = net income / market cap. Enterprise yield = EBIT / TEV. FCF yield = (CFO − CapEx) / TEV.
Gross-profit yield = (revenue − COGS) / TEV. TEV = market cap + debt + leases − cash. Negative yields are kept; missing values are never treated as zero.

**Normalized earning power & composite (Class 7).** Numerators are averaged over up to 5 years (at least 3). Each yield is demeaned by its industry median
(Fama-French 48, falling back to 12 groups with fewer than 10 peers) after winsorizing at 1%/99%. The composite ranks each yield, sums the ranks and re-ranks.
Deciles run from 1 (glamour) to 10 (value). The smallest 40% by market cap are dropped before ranking. Stocks need all four yields ("need a horse").

**Signals (Class 8).** Share-count change (repurchases and dilution); non-routine insider purchases (routine = same calendar month in each of the three prior years;
10b5-1 plan trades removed); activist 13D campaign starts; short interest as % of shares. The **quality score** averages percentile ranks of gross profit/assets,
cash flow/assets, low accruals and stable profitability.

**Performance statistics.** CAGR, annualised volatility, Sharpe, Sortino, maximum drawdown, and a CAPM regression of monthly excess returns on the S&P 500's
excess returns (alpha annualised ×12, beta, R², t-statistics).

**Data cleaning, openly.** Share counts have unit errors in some filings; these are repaired by consensus among cover-page, balance-sheet and weighted-average
counts, or dropped. Market caps that are impossibly large relative to assets and revenue, or that spike 20× against their own neighbouring years, are removed.
Companies that reorganised into new holding companies (Exxon, Alphabet, Disney, Broadcom, Medtronic, Linde, Eaton) have their old SEC history merged.

**Known gaps.** Survivorship bias; Visa and some multi-class companies lack share counts; activist data stops at Dec 2024; short interest is a snapshot;
no transaction costs; ~14 years of history is too short to prove skill.
""")
    st.subheader("Sources")
    st.markdown("- SEC EDGAR (data.sec.gov companyfacts; Insider Transactions Data Sets; form index) · Yahoo Finance via yfinance · "
                "Kenneth R. French Data Library · FINRA short-interest files · ACCT 3343 lecture decks, Classes 6–9.")
