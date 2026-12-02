"""Pages: Overview, Sales Analytics, Products."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from . import analytics as an
from . import chart_options as co
from . import charts as ch
from . import forecasting as fc
from . import state as S
from .context import Ctx, get_forecast
from .theme import (BLUE, GREEN, ORANGE, PINK, PURPLE, chip, insight_html, kpi_card, note, panel_title, show_df,
                    show_plot)


def goto(page: str):
    st.session_state["page"] = page


def need_data(ctx: Ctx) -> bool:
    if ctx.ok:
        return False
    if ctx.std is not None and ctx.std.error:
        note(f"<b>The active dataset cannot be analysed yet.</b> {html.escape(ctx.std.error)} "
             "Open <i>Data Upload</i> to fix the column mapping.", "bad")
    elif ctx.df is not None and len(ctx.df) == 0:
        note("No rows match the current filters. Widen the date range or clear the product / payment filters in the sidebar.", "warn")
    else:
        note("No dataset is loaded. Open <b>Data Upload</b> to add one.", "warn")
    return True


def forecast_unavailable(res: dict):
    note(f"<b>Forecasting is unavailable.</b> {html.escape(res.get('reason', ''))}<br>"
         f"<span class='muted'>How to fix: {html.escape(res.get('fix', ''))}</span>", "warn")


# =========================================================================== OVERVIEW
def view_overview(ctx: Ctx):
    if need_data(ctx):
        return
    df, full = ctx.df, ctx.full
    k = an.compute_kpis(df)
    monthly = an.monthly_series(df)
    daily_hist, res, _ = get_forecast(ctx)
    mf = None
    if res.get("available"):
        try:
            mf = fc.monthly_forecast(daily_hist, res, 3)
        except Exception:  # noqa: BLE001
            mf = None

    # ---- KPI row -------------------------------------------------------------------------------
    pg = an.period_growth(full, ctx.start, ctx.end) if ctx.period != "All data" else None
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sub = (f"{an.fmt_pct(pg)} vs previous period" if pg is not None else f"{k['days']} days · {ctx.start:%b %Y} – {ctx.end:%b %Y}")
        st.markdown(kpi_card("k1", "cart", "Total Sales", an.fmt_inr(k["total_sales"]), sub,
                             "" if pg is None else ("up" if pg >= 0 else "down")), unsafe_allow_html=True)
    with c2:
        if mf is not None and len(mf):
            r0 = mf.iloc[0]
            last_cm = monthly[monthly["complete"]].tail(1)
            g = an.safe_growth(r0["forecast_total"], float(last_cm["sales"].iloc[0])) if len(last_cm) and r0["actual_to_date"] == 0 else None
            sub = (f"{an.fmt_pct(g)} vs {last_cm['month_label'].iloc[0]}" if g is not None else "model forecast")
            st.markdown(kpi_card("k2", "calendar", f"Forecast {r0['month_label']}", an.fmt_inr(r0["forecast_total"]), sub,
                                 "" if g is None else ("up" if g >= 0 else "down")), unsafe_allow_html=True)
        else:
            st.markdown(kpi_card("k2", "calendar", "Forecast Next Month", "n/a", "not enough data"), unsafe_allow_html=True)
    with c3:
        if k["mom_growth"] is not None:
            st.markdown(kpi_card("k3", "trend", "Growth (MoM)", an.fmt_pct(k["mom_growth"]), k["mom_label"],
                                 "up" if k["mom_growth"] >= 0 else "down"), unsafe_allow_html=True)
        else:
            st.markdown(kpi_card("k3", "trend", "Growth (MoM)", "n/a", "needs 2 complete months"), unsafe_allow_html=True)
    with c4:
        tp = k["top_revenue_product"]
        if tp:
            st.markdown(kpi_card("k4", "star", "Top Product (revenue)", tp[0], f"{an.fmt_inr(tp[1])} · {tp[2]:.1f}% of sales", small=True),
                        unsafe_allow_html=True)
        else:
            st.markdown(kpi_card("k4", "star", "Top Product", "n/a", "no product column", small=True), unsafe_allow_html=True)

    st.write("")
    # ---- trend + insights ----------------------------------------------------------------------
    left, right = st.columns([2.1, 1])
    with left, st.container(border=True):
        panel_title("chart", "Sales Trend & Forecast", chip("Actual", "bad") + chip("Forecast", "warn"))
        if mf is not None:
            kind = co.pick("Chart type", ["Line with band", "Bars with error bars", "Area with band", "Table-style dots"], "ov_trend_kind", 0)
            ch_fig = (ch.monthly_trend(monthly, mf, 340) if kind == "Line with band"
                      else co.monthly_forecast_options(monthly, mf, kind, 340, res.get("interval_level", 0.8)))
        else:
            kind = co.pick("Chart type", co.TS_KINDS, "ov_trend_kind_nofc", 0)
            ch_fig = co.time_series(monthly["month_start"], monthly["sales"], kind, "Sales", "Sales (₹)", False, hollow_mask=list(~monthly["complete"]),
                                    height=340, tickformat="%b %Y")
        show_plot(ch_fig, key="ov_trend")
        if mf is None:
            forecast_unavailable(res) if not res.get("available") else None
    with right, st.container(border=True):
        panel_title("bulb", "Business Insights")
        items = build_insights(df, monthly, k, res, mf)
        st.markdown("".join(items), unsafe_allow_html=True)

    st.write("")
    b1, b2, b3 = st.columns([1.35, 1.1, 1])
    with b1, st.container(border=True):
        panel_title("scale", "Model Comparison", "hold-out test")
        if res.get("available"):
            m = res["metrics"]
            keep = ["Linear Regression (lags + calendar)", "Decision Tree (lags + calendar)",
                    "Random Forest (lags + calendar)", "Weekday average", "Training mean (baseline)"]
            sub = m[m["Model"].isin(keep) | m["Selected"]].copy()
            sub["Role"] = "Candidate"
            mkind = co.pick("Chart type", co.METRIC_KINDS, "ov_models_kind", 0)
            show_plot(co.model_metrics(sub, mkind, 330), key="ov_models")
            st.caption(f"Selected for forecasting: **{res['selected']}**. R² is on the right axis (≈0 means no better than the average).")
        else:
            forecast_unavailable(res)
    with b2, st.container(border=True):
        panel_title("box", "Top Products")
        pt = an.product_table(df)
        if pt is not None:
            top3 = pt.head(3)
            others = pt["revenue"].sum() - top3["revenue"].sum()
            labels = list(top3["product"]) + (["Others"] if others > 0 else [])
            vals = list(top3["revenue"]) + ([others] if others > 0 else [])
            pkind = co.pick("Chart type", co.CAT_KINDS, "ov_top_kind", 2)
            cA, cB = st.columns([1.1, 1])
            with cA:
                if pkind == "Donut":
                    show_plot(ch.donut(labels, vals, f"{top3['share_pct'].sum():.0f}%", "top 3 share", 250), key="ov_donut")
                else:
                    show_plot(co.category(labels, vals, pkind, "Revenue (₹)", True, 250), key="ov_donut")
            with cB:
                rows = "".join(f'<div style="display:flex;justify-content:space-between;gap:8px;padding:5px 0;font-size:.85rem">'
                               f'<span>{html.escape(str(r.product))}</span><b>{r.share_pct:.0f}%</b></div>' for r in top3.itertuples())
                st.markdown(rows, unsafe_allow_html=True)
        else:
            note("No product column in this dataset.", "warn")
    with b3:
        st.markdown('<div class="export-card"><div style="font-size:1.25rem;font-weight:700">Export Your Reports</div>'
                    '<div style="opacity:.9;margin:4px 0 12px 0;font-size:.92rem">Download CSV, PDF or Presentation</div></div>',
                    unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        e1.download_button("CSV", df.to_csv(index=False).encode(), "processed_sales.csv", "text/csv", key="ov_csv")
        e2.button("PDF", on_click=goto, args=("Reports",), key="ov_pdf")
        e3.button("PPT", on_click=goto, args=("Reports",), key="ov_ppt")


def build_insights(df, monthly, k, res, mf) -> list[str]:
    out = []
    cm = monthly[monthly["complete"]]
    label, g = an.trend_label(cm)
    if g is not None:
        out.append(insight_html("trend", "#1f9e7e", f"Sales are <b>{label}</b>: the last 3 complete months are {an.fmt_pct(g)} versus the 3 before."))
    else:
        out.append(insight_html("trend", "#1f9e7e", f"Sales trend: <b>{label}</b>."))
    tp = k["top_revenue_product"]
    if tp:
        out.append(insight_html("star", "#d9873a", f"<b>{html.escape(str(tp[0]))}</b> is the top revenue product ({tp[2]:.1f}% of sales)."))
    w = an.weekday_sales(df)
    if len(w) >= 5:
        best = w.loc[w["avg_daily_sales"].idxmax()]
        out.append(insight_html("calendar", "#6e6af0", f"The strongest weekday is <b>{best['weekday']}</b> (avg {an.fmt_inr(best['avg_daily_sales'])} per day)."))
    if mf is not None and len(mf):
        skill = float(res["metrics"].loc[res["metrics"]["Selected"], "MAE_vs_mean_baseline_pct"].iloc[0])
        caution = ("The model beats a plain average by only a small margin, so treat this as a guide." if skill < 5
                   else f"The model's hold-out error is {skill:.0f}% lower than a plain average.")
        out.append(insight_html("info", "#6e6af0", f"<b>{mf.iloc[0]['month_label']}</b> is forecast at <b>{an.fmt_inr(mf.iloc[0]['forecast_total'])}</b>. {caution}"))
    return out[:4]


# =========================================================================== ANALYTICS
def view_analytics(ctx: Ctx):
    if need_data(ctx):
        return
    df = ctx.df
    k = an.compute_kpis(df)
    st.markdown("### Sales Analytics")
    st.caption(f"{len(df):,} records · {ctx.start:%d %b %Y} – {ctx.end:%d %b %Y} · filters from the sidebar apply to every chart on this page")

    tiles = [("Total sales revenue", an.fmt_inr(k["total_sales"], compact=False), "sum of the sales column"),
             ("Total orders", f"{k['orders']:,}" if k["orders"] is not None else "n/a", "unique order/bill IDs" if k["orders"] is not None else "needs an order-ID column"),
             ("Units sold", f"{k['units']:,.0f}" if k["units"] is not None else "n/a", "mixed units (kg/pcs)" if k["units"] is not None else "needs a quantity column"),
             ("Average order value", an.fmt_inr(k["aov"], compact=False) if k["aov"] is not None else "n/a",
              "bill-level (lines summed first)" if k["aov"] is not None else "needs an order-ID column"),
             ("Avg daily sales", an.fmt_inr(k["avg_daily_sales"], compact=False), f"over {k['days']} days"),
             ("Avg monthly sales", an.fmt_inr(k["avg_monthly_sales"], compact=False), k["avg_monthly_basis"]),
             ("Best-selling product", k["best_selling_product"][0] if k["best_selling_product"] else "n/a",
              (f"{k['best_selling_product'][1]:,.0f} units/bills" if k["best_selling_product"] else "needs a product column")),
             ("Highest-revenue product", k["top_revenue_product"][0] if k["top_revenue_product"] else "n/a",
              an.fmt_inr(k["top_revenue_product"][1]) if k["top_revenue_product"] else "needs a product column"),
             ("Highest-sales month", k["best_month"][0] if k["best_month"] else "n/a", an.fmt_inr(k["best_month"][1]) if k["best_month"] else "no complete month"),
             ("Lowest-sales month", k["worst_month"][0] if k["worst_month"] else "n/a", an.fmt_inr(k["worst_month"][1]) if k["worst_month"] else "no complete month"),
             ("Growth (last 2 complete months)", an.fmt_pct(k["mom_growth"]) if k["mom_growth"] is not None else "n/a", k["mom_label"] or "needs 2 complete months")]
    for row in range(0, len(tiles), 4):
        cols = st.columns(4)
        for c, (lbl, val, sub) in zip(cols, tiles[row:row + 4]):
            with c, st.container(border=True):
                st.markdown(f"<div class='muted'>{html.escape(lbl)}</div><div style='font-size:1.45rem;font-weight:700;line-height:1.25'>{html.escape(str(val))}</div>"
                            f"<div class='muted'>{html.escape(sub)}</div>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Trends", "Time patterns", "Distribution & correlation", "Categories"])
    monthly = an.monthly_series(df)
    daily, info = an.daily_series(df, ctx.opts.get("missing_dates", "zero"))
    with t1:
        a, b = st.columns(2)
        with a, st.container(border=True):
            panel_title("chart", "Monthly sales trend")
            k_m, v_m = co.toolbar("an_month", co.TS_KINDS, 0)
            show_plot(co.time_series(monthly["month_start"], monthly["sales"], k_m, "Sales", "Sales (₹)", v_m, hollow_mask=list(~monthly["complete"]),
                                     height=330, tickformat="%b %Y"), key="an_month")
            st.caption("Hollow markers = partly covered month. Growth: " + (an.fmt_pct(k["mom_growth"]) if k["mom_growth"] is not None else "n/a"))
        with b, st.container(border=True):
            panel_title("trend", "Daily sales trend")
            k_d = co.pick("Chart type", co.DAILY_KINDS, "an_daily_kind", 0)
            show_plot(co.daily_options(daily, k_d, 7, 330), key="an_daily")
            if info.get("missing_days"):
                st.caption(f"{info['missing_days']} calendar days had no records and are treated as {info.get('mode')}.")
        with st.container(border=True):
            panel_title("calendar", "Yearly comparison")
            piv = an.yearly_comparison(df)
            if piv is None:
                note("Yearly comparison needs data from more than one calendar year; this selection covers only one.", "")
            else:
                k_y = co.pick("Chart type", co.MULTI_KINDS, "an_year_kind", 0)
                show_plot(co.multi_series(piv, k_y, "Sales (₹)"), key="an_year")
    with t2:
        a, b = st.columns(2)
        with a, st.container(border=True):
            panel_title("calendar", "Weekday-wise sales")
            w = an.weekday_sales(df)
            k_w = co.pick("Chart type", co.ORDERED_KINDS, "an_wd_kind", 0)
            show_plot(co.ordered(w["weekday"].str[:3], w["avg_daily_sales"].round(0), k_w, "Average daily sales (₹)"), key="an_wd")
            st.caption("Average daily revenue per weekday (total ÷ number of such days).")
        with b, st.container(border=True):
            panel_title("chart", "Hour-wise sales")
            h = an.hourly_sales(df)
            if h is None:
                note("Hour-wise analysis needs a time-of-day column (e.g. Bill_Time) – none is mapped.", "")
            else:
                k_h = co.pick("Chart type", co.ORDERED_KINDS, "an_hr_kind", 0)
                show_plot(co.ordered(h["hour"].astype(int).astype(str) + ":00", h["sales"].round(0), k_h, "Total sales (₹)", color=PURPLE), key="an_hr")
    with t3:
        a, b = st.columns(2)
        with a, st.container(border=True):
            panel_title("chart", "Daily sales distribution")
            k_h1 = co.pick("Chart type", co.DIST_KINDS, "an_hist1_kind", 0)
            show_plot(co.distribution(daily, "Daily sales (₹)", k_h1, 35), key="an_hist1")
        with b, st.container(border=True):
            panel_title("chart", "Line-amount distribution")
            k_h2 = co.pick("Chart type", co.DIST_KINDS, "an_hist2_kind", 0)
            show_plot(co.distribution(df["sales"], "Line amount (₹)", k_h2, 40), key="an_hist2")
        with st.container(border=True):
            panel_title("scale", "Correlation heatmap (day level)")
            dfeat = an.daily_features_frame(df)
            if len(dfeat) >= 8 and dfeat.shape[1] >= 3:
                k_c = co.pick("Chart type", co.CORR_KINDS, "an_corr_kind", 0)
                show_plot(co.corr_options(dfeat.corr(), k_c), key="an_corr")
                st.caption("Correlation ≠ causation. Computed on daily aggregates of the available numeric columns.")
            else:
                note("Not enough daily observations for a correlation heatmap.", "")
    with t4:
        cs = an.category_sales(df)
        if cs is None:
            note("No category column is mapped, so category-wise sales cannot be shown. "
                 "Add or map a 'Category' column in <i>Data Upload</i> to unlock this chart.", "")
        else:
            with st.container(border=True):
                panel_title("box", "Category-wise sales")
                k_cat = co.pick("Chart type", co.CAT_KINDS, "an_cat_kind", 0)
                show_plot(co.category(cs["category"], cs["sales"], k_cat, "Revenue (₹)"), key="an_cat")


# =========================================================================== PRODUCTS
def view_products(ctx: Ctx):
    if need_data(ctx):
        return
    df = ctx.df
    st.markdown("### Product Performance & Future Demand")
    pt = an.product_table(df)
    if pt is None:
        note("<b>This dataset has no product identifiers.</b> Product-level analysis and product forecasts are not possible. "
             "Add a product / item column (and map it in <i>Data Upload</i>) to enable them. No product figures have been invented.", "warn")
        return
    tab_hist, tab_fut = st.tabs(["Historical performance", "Future demand forecast"])
    with tab_hist:
        n = st.slider("Products to show", 5, min(30, len(pt)), min(10, len(pt)), key="prod_n")
        a, b = st.columns(2)
        with a, st.container(border=True):
            panel_title("star", f"Top {n} products by revenue")
            k_r = co.pick("Chart type", co.CAT_KINDS, "p_rev_kind", 0)
            show_plot(co.category(pt.head(n)["product"], pt.head(n)["revenue"], k_r, "Revenue (₹)", height=max(320, 28 * n)), key="p_rev")
        with b, st.container(border=True):
            if "units" in pt:
                panel_title("box", f"Top {n} products by units sold")
                u = pt.sort_values("units", ascending=False).head(n)
                k_u = co.pick("Chart type", co.CAT_KINDS, "p_units_kind", 0)
                show_plot(co.category(u["product"], u["units"], k_u, "Units (kg / pieces)", height=max(320, 28 * n), money=False, color=PURPLE), key="p_units")
            else:
                panel_title("box", "Units sold")
                note("No quantity column mapped – units cannot be shown.", "")
        with st.container(border=True):
            panel_title("chart", "Pareto: how concentrated is revenue?")
            k_p = co.pick("Chart type", co.PARETO_KINDS, "p_pareto_kind", 0)
            show_plot(co.pareto_options(pt, k_p), key="p_pareto")
            n80 = int((pt["cum_share_pct"] <= 80).sum() + 1)
            st.caption(f"{n80} of {len(pt)} products generate about 80% of revenue.")
        with st.container(border=True):
            panel_title("trend", "Product-wise monthly trend")
            piv = an.product_monthly(df)
            default = list(pt.head(3)["product"])
            sel = st.multiselect("Products", list(pt["product"]), default=default, key="p_trend_sel")
            if sel:
                k_t = co.pick("Chart type", co.MULTI_KINDS, "p_trend_kind", 0)
                show_plot(co.multi_series(piv[[c for c in sel if c in piv]], k_t, "Monthly sales (₹)", tickformat="%b %Y"), key="p_trend")
        with st.container(border=True):
            panel_title("trend", "Growth comparison (history, not a forecast)")
            from .products import growth_comparison
            g = growth_comparison(df, top_n=10)
            if g is None:
                note("Growth comparison needs at least 6 complete months.", "")
            else:
                k_g = co.pick("Chart type", co.GROWTH_KINDS, "p_growth_kind", 0)
                show_plot(co.growth_options(g, k_g), key="p_growth")
                g2 = g.rename(columns={"last_3m": "Last 3 months (₹)", "prev_3m": "Previous 3 months (₹)", "growth_pct": "Growth %"})
                show_df(g2.style.format({"Last 3 months (₹)": "{:,.0f}", "Previous 3 months (₹)": "{:,.0f}", "Growth %": "{:+.1f}"}, na_rep="n/a"))
        with st.container(border=True):
            panel_title("box", "Full product table")
            show_df(pt.style.format({"revenue": "{:,.0f}", "units": "{:,.1f}", "orders": "{:,.0f}", "share_pct": "{:.2f}", "cum_share_pct": "{:.1f}"}, na_rep="–"), height=320)
            st.download_button("Download product table (CSV)", pt.to_csv(index=False).encode(), "product_summary.csv", "text/csv", key="dl_prod_sum")
    with tab_fut:
        c1, c2 = st.columns([1, 1])
        months = c1.selectbox("Forecast horizon", [3, 6, 12], index=0, format_func=lambda m: f"Next {m} months", key="pf_months")
        basis = c2.radio("Forecast", ["Revenue", "Units"], horizontal=True, key="pf_basis") if "quantity" in df else "Revenue"
        res = S.cached_products(ctx.full if False else df, months, "sales" if basis == "Revenue" else "quantity")
        if not res.get("available"):
            forecast_unavailable(res)
            return
        for nline in res.get("notes", []):
            st.caption("ℹ " + nline)
        tab = res["table"]
        top_f = tab.dropna(subset=["forecast_total"]).iloc[0]
        top_h = pt.iloc[0] if basis == "Revenue" else pt.sort_values("units", ascending=False).iloc[0]
        a, b = st.columns(2)
        with a, st.container(border=True):
            st.markdown("<div class='muted'>Historical best performer (actual)</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:1.4rem;font-weight:700'>{html.escape(str(top_h['product']))}</div>", unsafe_allow_html=True)
        with b, st.container(border=True):
            st.markdown(f"<div class='muted'>Forecast top performer, {res['months'][0]} – {res['months'][-1]} (model forecast, not certain)</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='font-size:1.4rem;font-weight:700'>{html.escape(str(top_f['product']))}</div>", unsafe_allow_html=True)
        with st.container(border=True):
            panel_title("chart", f"Expected {basis.lower()} by product – next {months} months vs the last {months} months")
            k_pf = co.pick("Chart type", co.PRODUCT_FC_KINDS, "pf_kind", 0)
            show_plot(co.product_forecast_options(tab, k_pf, 10, 380, basis), key="pf_bars")
        with st.container(border=True):
            panel_title("box", "Product forecast table")
            show_t = tab.rename(columns={"history_total": "History total", "active_months": "Active months", "method": "Method",
                                         "backtest_mae": "Back-test MAE", "forecast_total": "Forecast total",
                                         "trailing_same_length": "Last same-length period", "change_vs_trailing_pct": "Change %",
                                         "confidence": "Confidence", "forecast_share_pct": "Forecast share %"})
            show_df(show_t.style.format({"History total": "{:,.0f}", "Back-test MAE": "{:,.0f}", "Forecast total": "{:,.0f}",
                                         "Last same-length period": "{:,.0f}", "Change %": "{:+.1f}", "Forecast share %": "{:.2f}"}, na_rep="–"), height=360)
            st.download_button("Download product forecast (CSV)", tab.to_csv(index=False).encode(), "product_forecast.csv", "text/csv", key="dl_prod_fc")
        note(f"Method: each product's monthly {basis.lower()} is back-tested on its last {res['backtest_months']} complete months with three simple "
             "methods (recent mean, long-run mean, damped trend); the best one is used. Products with sparse history are flagged "
             "'Low' and forecast with their long-run mean only; products active in fewer than 3 months are not forecast.", "")
