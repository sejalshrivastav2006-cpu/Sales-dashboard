"""Page: Product Performance Analysis (monthly pivot, heat-map, insights, forecast cards, stock, ABC, seasonality).

All numbers come from the loaded dataset. The next-month forecast re-uses ``products.forecast_products``
(the project's existing product forecaster); this page only presents it in plain language.
"""
from __future__ import annotations

import html
import io

import numpy as np
import pandas as pd
import streamlit as st

from . import chart_options as co
from . import charts as ch
from . import product_insights as pi
from . import products as pr
from . import state as S
from .analytics import fmt_inr
from .context import Ctx
from .theme import GREEN, ORANGE, RED, chip, insight_html, note, panel_title, show_plot
from .views_core import forecast_unavailable, need_data

RULE_DEFAULTS = {"pp_up": 5.0, "pp_down": 15.0, "pp_band": 5.0, "pp_stock_up": 10.0, "pp_stock_down": 10.0,
                 "pp_abc_a": 80, "pp_abc_ab": 95, "pp_season": 15.0}
CHART_KINDS = ["Line", "Bar (side by side)", "Stacked bar", "100% stacked bar", "Area (stacked)", "Area (100% share)", "Donut (share of total)", "Treemap (share of total)"]


# --------------------------------------------------------------------------- small helpers
def _df(data, cfg=None, height=None, hide_index=True):
    kw = {"hide_index": hide_index}
    if cfg:
        kw["column_config"] = cfg
    if height:
        kw["height"] = height
    try:
        st.dataframe(data, width="stretch", **kw)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kw)


def _excel_bytes(data: pd.DataFrame, sheet: str = "Sheet1") -> bytes | None:
    try:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            data.to_excel(w, sheet_name=sheet[:31])
        return buf.getvalue()
    except Exception:  # noqa: BLE001 - openpyxl missing or write problem: just hide the Excel button
        return None


def _rules() -> pi.Rules:
    ss = st.session_state
    g = lambda k: ss.get(k, RULE_DEFAULTS[k])  # noqa: E731
    return pi.Rules(up_pct=float(g("pp_up")), down_pct=float(g("pp_down")), stable_band_pct=float(g("pp_band")),
                    stock_up_pct=float(g("pp_stock_up")), stock_down_pct=float(g("pp_stock_down")),
                    abc_a=float(g("pp_abc_a")), abc_ab=max(float(g("pp_abc_ab")), float(g("pp_abc_a"))),
                    season_pct=float(g("pp_season")))


def _reset_filters(first: str, last: str, topn: int):
    ss = st.session_state
    ss["pp_products"], ss["pp_cat"] = [], []
    ss["pp_start"], ss["pp_end"], ss["pp_topn"] = first, last, topn


def _reset_rules():
    for k, v in RULE_DEFAULTS.items():
        st.session_state[k] = v


def _num(x, fmt="{:,.0f}", na="–"):
    return na if x is None or pd.isna(x) else fmt.format(x)


# --------------------------------------------------------------------------- page
def view_product_performance(ctx: Ctx):
    if need_data(ctx):
        return
    df = ctx.df
    if "product" not in df or df["product"].notna().sum() == 0:
        note("<b>This dataset has no product identifiers.</b> Product performance needs a product / item column "
             "(map it in <i>Data Upload</i>). No product figures have been invented.", "warn")
        return
    ss = st.session_state
    mt, gaps = pi.month_table(df)
    labels = list(mt["label"])
    order_all = list(df.groupby("product")["sales"].sum().sort_values(ascending=False).index)
    has_cat = "category" in df and df["category"].notna().any()

    st.caption("Sidebar filters (period, products, payment mode) apply here too. Everything below is calculated from your data - "
               "nothing is estimated unless it says *forecast*.")

    # ---- state hygiene (dataset or sidebar period may have changed since the last run) ------------------
    if ss.get("pp_start") not in labels:
        ss["pp_start"] = labels[0]
    if ss.get("pp_end") not in labels:
        ss["pp_end"] = labels[-1]
    ss["pp_products"] = [p for p in ss.get("pp_products", []) if p in order_all]
    nmax = max(1, min(30, len(order_all)))
    default_n = min(10, nmax)
    ss["pp_topn"] = int(min(max(ss.get("pp_topn", default_n), 1), nmax))

    # ---- filters ----------------------------------------------------------------------------------------
    with st.container(border=True):
        panel_title("box", "Filters")
        c1, c2, c3, c4 = st.columns([2.6, 1.2, 1.2, 1.5])
        c1.multiselect("Products", order_all, key="pp_products", placeholder="All products - showing the top N by sales",
                       help="Pick the products you want to look at. Leave empty to see the best-selling ones (Top N).")
        c2.selectbox("Start month", labels, key="pp_start")
        c3.selectbox("End month", labels, key="pp_end")
        if nmax > 1:
            c4.slider("Top N products", 1, nmax, key="pp_topn", help="Used when no product is picked.")
        cats = []
        r1, r2 = st.columns([3, 1])
        if has_cat:
            cats = r1.multiselect("Category", sorted(df["category"].dropna().unique()), key="pp_cat")
        r2.write("")
        r2.button("↺ Reset filters", on_click=_reset_filters, args=(labels[0], labels[-1], default_n), key="pp_reset")

    for _k, _v in RULE_DEFAULTS.items():
        ss.setdefault(_k, _v)
    with st.expander("Rules & thresholds (you can change these)", expanded=False):
        st.caption("These control the traffic lights, forecast wording, stock suggestions and ABC classes. Defaults are reasonable "
                   "starting points, not laws - adjust them to your shop.")
        a1, a2, a3, a4 = st.columns(4)
        a1.number_input("Favourable if trend ≥ +%", 0.0, 100.0, key="pp_up", step=1.0)
        a2.number_input("Concern if trend ≤ -%", 1.0, 100.0, key="pp_down", step=1.0)
        a3.number_input("'Stable' forecast band ±%", 0.0, 50.0, key="pp_band", step=1.0)
        a4.number_input("Increase stock if forecast ≥ +%", 0.0, 200.0, key="pp_stock_up", step=1.0)
        b1, b2, b3, b4 = st.columns(4)
        b1.number_input("Review stock if forecast ≤ -%", 0.0, 100.0, key="pp_stock_down", step=1.0)
        b2.number_input("ABC: class A up to (% of sales)", 50, 95, key="pp_abc_a", step=1)
        b3.number_input("ABC: class A+B up to (%)", 60, 100, key="pp_abc_ab", step=1)
        b4.number_input("Month 'above/below average' ±%", 5.0, 100.0, key="pp_season", step=5.0)
        st.button("Reset rules to defaults", on_click=_reset_rules, key="pp_reset_rules")
    rules = _rules()

    # ---- selection --------------------------------------------------------------------------------------
    i0, i1 = labels.index(ss["pp_start"]), labels.index(ss["pp_end"])
    if i0 > i1:
        note("The start month is after the end month, so the two were swapped.", "warn")
        i0, i1 = i1, i0
    rng = mt.iloc[i0:i1 + 1]
    periods = list(rng["period"])
    lab_rng = list(rng["label"])
    complete = set(rng.loc[rng["complete"], "period"])
    base = df[df["category"].isin(cats)] if (has_cat and cats) else df
    mat_all = pi.monthly_matrix(base, periods)
    if mat_all.empty or float(mat_all.values.sum()) <= 0:
        note("No sales match these filters. Widen the month range or clear the product / category filter.", "warn")
        return
    totals_all = mat_all.sum(axis=1).sort_values(ascending=False)
    grand = float(totals_all.sum())
    picked = ss["pp_products"]
    sel = picked if picked else list(totals_all.index[:ss["pp_topn"]])
    sel = sorted(sel, key=lambda p: -float(totals_all.get(p, 0.0)))
    mat = mat_all.reindex(sel).fillna(0.0)
    mat_disp = mat.copy()
    mat_disp.columns = lab_rng
    stats = pi.product_stats(mat, complete, grand)
    if gaps:
        st.caption("ℹ No data at all for: " + ", ".join(p.strftime("%b %Y") for p in gaps) + " (not filled in).")
    if not complete:
        note("The selected months are all only partly covered by the data, so month-to-month comparisons, best/worst months and "
             "trends are switched off. Choose a range that includes full months.", "warn")

    # ---- forecast (existing project forecaster, cached) --------------------------------------------------
    fres = S.cached_products(base, 1, "sales")
    cm_f = pr.complete_month_matrix(base)[0] if fres.get("available") else pd.DataFrame()
    ftab = pi.build_forecast_table(fres, cm_f, rules)
    abc_all = pi.abc_classify(totals_all, rules.abc_a, rules.abc_ab)

    # ---- statuses ---------------------------------------------------------------------------------------
    stat_col, stat_why = {}, {}
    for p in stats.index:
        fp = ftab.loc[p, "fc_pct"] if (ftab is not None and p in ftab.index) else np.nan
        stat_col[p], stat_why[p] = pi.product_status(stats.loc[p, "trend_pct"], fp, int(stats.loc[p, "active_months"]), rules)

    t1, t2, t3, t4 = st.tabs(["📅 Monthly sales", "💡 Insights & rankings", "🔮 Forecast & stock", "🏷 ABC & seasonality"])
    with t1:
        _tab_monthly(mat, mat_disp, lab_rng, ftab, i1 == len(mt) - 1 and bool(mt.iloc[-1]["complete"]))
    with t2:
        _tab_insights(mat, stats, complete, rules, totals_all, stat_col, stat_why)
    with t3:
        _tab_forecast(sel, stats, ftab, fres, abc_all, rules)
    with t4:
        _tab_abc_season(abc_all, sel, mat, complete, rules, rng)


# --------------------------------------------------------------------------- tab 1
def _tab_monthly(mat, mat_disp, lab_rng, ftab, can_overlay):
    with st.container(border=True):
        panel_title("calendar", "Product Performance Analysis - monthly sales table", chip(f"{len(mat_disp)} products", "info"))
        show_total = st.checkbox("Show total row", True, key="pp_totrow")
        disp = pi.with_totals(mat_disp, show_total)
        disp.index.name = "Product"
        _df(disp.style.format("{:,.0f}"), hide_index=False, height=min(520, 60 + 35 * len(disp)))
        st.caption("Amounts in ₹. A 0 means the product had no bills that month. * = a month the data covers only partly. "
                   "Only months that exist in your data are shown.")
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("⬇ CSV", disp.to_csv().encode(), "product_monthly_sales.csv", "text/csv", key="pp_dl_csv")
        xb = _excel_bytes(disp, "Monthly sales")
        if xb:
            d2.download_button("⬇ Excel", xb, "product_monthly_sales.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="pp_dl_xlsx")

    with st.container(border=True):
        panel_title("chart", "Monthly sales heat-map")
        mode = st.radio("Colour scale", ["Same scale for all products", "Each product against its own best and worst month"],
                        horizontal=True, key="pp_heatmode",
                        help="The first option shows which products are big. The second shows when each product sells best, even small ones.")
        show_plot(ch.product_heatmap(mat_disp, lab_rng, per_product=mode.startswith("Each")), key="pp_heat")
        st.caption("How to read it: **darker pink = higher sales, lighter = lower sales.** Hover over a box to see the exact amount.")

    with st.container(border=True):
        panel_title("trend", "Chart studio", chip("choose your chart", "info"))
        k1, k2, k3 = st.columns([1.4, 1, 1.4])
        kind = k1.selectbox("Chart type", CHART_KINDS, key="pp_kind")
        labels_on = k2.checkbox("Show values", False, key="pp_vals")
        ok_fc = ftab is not None and can_overlay and kind in ("Line", "Bar (side by side)")
        fc_on = k3.checkbox("Add next-month forecast", False, key="pp_fc_on", disabled=not ok_fc,
                            help="Diamond markers are forecasts, not actual sales. Available for Line and Bar charts when the range ends at the latest complete month.")
        if kind.startswith(("Donut", "Treemap")):
            tot = mat.sum(axis=1)
            top = tot.head(7)
            rest = float(tot.iloc[7:].sum())
            lab = list(top.index) + (["Others"] if rest > 0 else [])
            val = list(top.values) + ([rest] if rest > 0 else [])
            c = st.columns([1, 1])
            with c[0]:
                if kind.startswith("Donut"):
                    show_plot(ch.donut(lab, val, fmt_inr(float(tot.sum())), "total of products shown", 320), key="pp_donut")
                else:
                    show_plot(co.category(lab, val, "Treemap", height=320), key="pp_donut")
            with c[1]:
                share = pd.DataFrame({"Product": lab, "Sales (₹)": val})
                share["Share %"] = share["Sales (₹)"] / share["Sales (₹)"].sum() * 100
                _df(share.style.format({"Sales (₹)": "{:,.0f}", "Share %": "{:.1f}"}), height=300)
        else:
            shown = mat_disp.head(12)
            if len(mat_disp) > 12:
                st.caption("Showing the 12 highest-selling products so the chart stays readable. Pick fewer products to compare specific ones.")
            fc = {p: ftab.loc[p, "forecast"] for p in shown.index if ftab is not None and p in ftab.index} if (fc_on and ok_fc) else None
            show_plot(ch.product_month_chart(shown, lab_rng, kind, labels_on, fc, ftab.attrs.get("month") if fc else None), key="pp_month_chart")
            if fc:
                st.caption("◆ Diamonds = next-month forecast from the existing product forecaster (not actual sales).")
        st.caption("Tip: use the camera icon on any chart to download it as a PNG.")


# --------------------------------------------------------------------------- tab 2
def _tab_insights(mat, stats, complete, rules, totals_all, stat_col, stat_why):
    with st.container(border=True):
        panel_title("bulb", "Quick Business Insights", chip("auto-written from your data", "info"))
        items = pi.quick_insights(mat, stats, complete, rules)
        if items:
            st.markdown("".join(insight_html(i, c, html.escape(t)) for i, c, t in items[:8]), unsafe_allow_html=True)
            if len(items) > 8:
                with st.expander(f"Show {len(items) - 8} more insights"):
                    st.markdown("".join(insight_html(i, c, html.escape(t)) for i, c, t in items[8:]), unsafe_allow_html=True)
        else:
            note("Not enough data in this selection to write insights.", "")

    a, b = st.columns(2)
    n = min(5, len(totals_all))
    with a, st.container(border=True):
        panel_title("star", "Top 5 products by sales")
        t = totals_all.head(n)
        k5 = co.pick("Chart type", co.CAT_KINDS, "pp_top5_kind", 0)
        show_plot(co.category(t.index, t.values, k5, "Sales (₹)", height=300), key="pp_top5")
    with b, st.container(border=True):
        panel_title("alert", "Bottom 5 products by sales")
        t = totals_all.sort_values().head(n)
        kb = co.pick("Chart type", co.CAT_KINDS, "pp_bot5_kind", 0)
        show_plot(co.category(t.index, t.values, kb, "Sales (₹)", height=300, color="#9a7cf4"), key="pp_bot5")
    st.caption("Rankings cover every product in the selected months (not only the ones picked above).")

    with st.container(border=True):
        panel_title("trend", "Growth, status & best / worst months", "".join(
            chip(f"{pi.STATUS_LABEL[k]}: {sum(1 for v in stat_col.values() if v == k)}", {"green": "ok", "yellow": "warn", "red": "bad", "grey": "info"}[k])
            for k in ("green", "yellow", "red", "grey")))
        ll = stats["last_label"].dropna().iloc[0] if stats["last_label"].notna().any() else None
        pl = stats["prev_label"].dropna().iloc[0] if stats["prev_label"].notna().any() else None
        g = pd.DataFrame({
            "Product": stats.index,
            "Status": [pi.STATUS_LABEL[stat_col[p]] for p in stats.index],
            "Sales (₹)": stats["sales"].values,
            "Share of all sales %": stats["share_pct"].values,
            "Latest month (₹)": stats["last"].values,
            "Previous month (₹)": stats["prev"].values,
            "Month-on-month": [pi.arrow(x) for x in stats["mom_pct"]],
            "Last 3 vs previous 3 months": [pi.arrow(x) for x in stats["trend_pct"]],
            "Best month": stats["best_month"].fillna("Not enough data").values,
            "Worst month": stats["worst_month"].fillna("Not enough data").values,
            "Why this status": [stat_why[p] for p in stats.index],
        })
        cc = st.column_config
        cfg = {
            "Status": cc.TextColumn(help="Traffic light based on the product's own movement (not on how big or small its sales are)."),
            "Sales (₹)": cc.NumberColumn(format="%.0f", help="Total sales in the selected months."),
            "Share of all sales %": cc.NumberColumn(format="%.1f", help="This product's part of the sales of ALL products in the selected months."),
            "Latest month (₹)": cc.NumberColumn(format="%.0f", help="Last complete month in the selection."),
            "Previous month (₹)": cc.NumberColumn(format="%.0f"),
            "Month-on-month": cc.TextColumn(help="Green ▲ = sold more than the month before, red ▼ = sold less. 'Not enough data' = no earlier sales to compare with."),
            "Last 3 vs previous 3 months": cc.TextColumn(help="Smoother than month-on-month. Needs 6 complete months."),
            "Best month": cc.TextColumn(help="Month with this product's highest sales (complete months only)."),
            "Worst month": cc.TextColumn(help="Month with this product's lowest sales (complete months only)."),
        }
        _df(g, cfg, height=min(560, 60 + 36 * len(g)))
        if ll and pl:
            st.caption(f"Latest month = {ll}, previous month = {pl}.")
        st.caption(f"Status rules: 🔴 a signal is at or below -{rules.down_pct:.0f}% · 🟢 a signal is at or above +{rules.up_pct:.0f}% and none is a concern · "
                   "🟡 otherwise · ⚪ fewer than 3 active months. Signals = last 3 vs previous 3 months, and next-month forecast vs the last-3-month "
                   "average. A small product is never marked red just because it sells little.")


# --------------------------------------------------------------------------- tab 3
def _tab_forecast(sel, stats, ftab, fres, abc_all, rules):
    with st.container(border=True):
        month = ftab.attrs.get("month") if ftab is not None else ""
        panel_title("calendar", f"Next Month Sales Forecast{(' - ' + month) if month else ''}", chip("forecast, not a promise", "warn"))
        if ftab is None:
            forecast_unavailable(fres)
        else:
            rows = ftab.reindex([p for p in sel if p in ftab.index])
            have = rows[rows["forecast"].notna()]
            band = rules.stable_band_pct
            show = list(have.index[:6])
            for r0 in range(0, len(show), 3):
                cols = st.columns(3)
                for c, p in zip(cols, show[r0:r0 + 3]):
                    r = have.loc[p]
                    pct = r["fc_pct"]
                    colr = GREEN if (pd.notna(pct) and pct > band) else (RED if (pd.notna(pct) and pct < -band) else "#a9a5c9")
                    with c, st.container(border=True):
                        st.markdown(f"<div class='muted'>{html.escape(str(p))}</div>"
                                    f"<div style='font-size:1.5rem;font-weight:700'>{fmt_inr(r['forecast'])}</div>"
                                    f"<div style='color:{colr};font-weight:600'>{html.escape(r['trend'])}</div>", unsafe_allow_html=True)
                        st.caption(f"Last month: {fmt_inr(r['last_month'])} · Avg of last 3 months: {fmt_inr(r['avg_3m'])}")
                        st.caption(r["why"])
            if len(have) > 6:
                st.caption(f"Cards show the 6 highest-selling products; all {len(rows)} are in the table below.")
            tab = pd.DataFrame({
                "Product": rows.index, "Forecast (₹)": rows["forecast"].values, "Expected change": rows["trend"].values,
                "Last month (₹)": rows["last_month"].values, "Avg of last 3 months (₹)": rows["avg_3m"].values,
                "Confidence": rows["confidence"].values, "How it was estimated": rows["why"].values})
            with st.expander("All selected products - table", expanded=len(have) <= 6):
                _df(tab.style.format({"Forecast (₹)": "{:,.0f}", "Last month (₹)": "{:,.0f}", "Avg of last 3 months (₹)": "{:,.0f}"}, na_rep="–"),
                    height=min(480, 60 + 36 * len(tab)))
                st.download_button("⬇ Forecast table (CSV)", tab.to_csv(index=False).encode(), "next_month_product_forecast.csv", "text/csv", key="pp_dl_fc")
            note(f"<b>How this is made.</b> Each product has its own forecast from the project's existing product forecaster: it back-tests three simple "
                 f"methods on that product's last {fres.get('backtest_months', 'few')} complete months and uses the best one. "
                 "It only knows past monthly sales - not prices, offers, festivals or stock-outs. Products with sparse history are marked Low confidence; "
                 "products sold in fewer than 3 months get no forecast. These product forecasts are separate from the store-wide forecast, so their total "
                 "can differ from it.", "")

    with st.container(border=True):
        panel_title("box", "Inventory Recommendations", chip("preliminary", "warn"))
        note("<b>Preliminary, sales-based suggestions only.</b> This dataset has no current stock, supplier lead time or reorder level, so the app does not "
             "know what you actually have on the shelf. Treat these as a prompt to check, not an order to buy.", "warn")
        if ftab is None:
            st.caption("Suggestions need the next-month forecast, which is unavailable for this data.")
        else:
            rows = ftab.reindex([p for p in sel if p in ftab.index])
            cnt = rows["advice_kind"].value_counts()
            st.markdown(chip(f"Increase: {int(cnt.get('up', 0))}", "ok") + chip(f"Maintain: {int(cnt.get('keep', 0))}", "info") +
                        chip(f"Review: {int(cnt.get('review', 0))}", "bad") + chip(f"No suggestion: {int(cnt.get('na', 0))}", "warn"),
                        unsafe_allow_html=True)
            inv = pd.DataFrame({
                "Product": rows.index, "Suggestion": rows["advice"].values,
                "Forecast vs last-3-month average": [pi.arrow(x, 0) if pd.notna(x) else "Not enough data" for x in rows["fc_pct"]],
                "Forecast (₹)": rows["forecast"].values, "Confidence": rows["confidence"].values,
                "ABC class": [abc_all["abc"].get(p, "–") for p in rows.index]})
            _df(inv.style.format({"Forecast (₹)": "{:,.0f}"}, na_rep="–"), height=min(480, 60 + 36 * len(inv)))
            st.caption(f"Rules: increase if the forecast is ≥ +{rules.stock_up_pct:.0f}% above the last-3-month average, review if ≤ -{rules.stock_down_pct:.0f}% "
                       "below it, otherwise maintain. Low-confidence forecasts never trigger a change. Change the limits in *Rules & thresholds* above. "
                       "A-class products matter most for sales.")


# --------------------------------------------------------------------------- tab 4
def _tab_abc_season(abc_all, sel, mat, complete, rules, rng):
    with st.container(border=True):
        panel_title("scale", "ABC classification", chip(f"A ≤ {rules.abc_a:.0f}% · B ≤ {rules.abc_ab:.0f}%", "info"))
        if (abc_all["abc"] == "n/a").all():
            note("Total sales are zero in this selection, so ABC classes cannot be calculated.", "warn")
        else:
            summ = abc_all.groupby("abc").agg(products=("sales", "size"), sales=("sales", "sum"))
            summ["share"] = summ["sales"] / summ["sales"].sum() * 100
            c = st.columns(3)
            meaning = {"A": "your most important products", "B": "the middle group", "C": "the long tail"}
            for col, k in zip(c, ("A", "B", "C")):
                n = int(summ["products"].get(k, 0))
                sh = float(summ["share"].get(k, 0.0))
                with col, st.container(border=True):
                    st.markdown(f"<div class='muted'>Class {k} - {meaning[k]}</div><div style='font-size:1.4rem;font-weight:700'>{n} products</div>"
                                f"<div class='muted'>{sh:.0f}% of sales value</div>", unsafe_allow_html=True)
            k_abc = co.pick("Chart type", co.ABC_KINDS, "pp_abc_kind", 0)
            show_plot(co.abc_options(abc_all, rules.abc_a, rules.abc_ab, k_abc), key="pp_abc")
            st.caption("Products are sorted from best to weakest seller. **A** products together make the first "
                       f"{rules.abc_a:.0f}% of all sales, **B** the next {rules.abc_ab - rules.abc_a:.0f}%, **C** the rest. The classes come from "
                       "cumulative sales, not from a fixed '20% of products' rule, and cover every product in the selected months.")
            allp = st.checkbox("Show all products (not only the ones picked above)", False, key="pp_abc_all")
            t = abc_all if allp else abc_all.reindex([p for p in sel if p in abc_all.index])
            tb = t.reset_index().rename(columns={"product": "Product", "sales": "Sales (₹)", "share_pct": "Share %",
                                                 "cum_share_pct": "Cumulative share %", "abc": "Class"})
            _df(tb.style.format({"Sales (₹)": "{:,.0f}", "Share %": "{:.2f}", "Cumulative share %": "{:.1f}"}, na_rep="–"), height=360)
            st.download_button("⬇ ABC table (CSV)", tb.to_csv(index=False).encode(), "abc_classification.csv", "text/csv", key="pp_dl_abc")

    with st.container(border=True):
        panel_title("calendar", "Seasonal analysis", chip("possible patterns only", "warn"))
        seas = pi.seasonal_overall(mat.sum(axis=0), complete, rules)
        if seas is None:
            note("Seasonal analysis needs at least 2 complete months with sales in the selection.", "warn")
        else:
            k_se = co.pick("Chart type", co.SEASON_KINDS, "pp_season_kind", 0)
            show_plot(co.seasonal_options(seas["table"], rules.season_pct, k_se), key="pp_season_chart")
            st.caption("Month index: 100 = an average month for the products shown. Green = clearly above average, red = clearly below, "
                       f"purple = within ±{rules.season_pct:.0f}%.")
            hi = seas["table"].loc[seas["table"]["flag"] == "Above average", "month"].tolist()
            lo = seas["table"].loc[seas["table"]["flag"] == "Below average", "month"].tolist()
            if hi:
                st.markdown("**Stronger than average:** " + ", ".join(hi))
            if lo:
                st.markdown("**Weaker than average:** " + ", ".join(lo))
            if not seas["can_confirm"]:
                note(f"<b>Limitation:</b> the data covers only {seas['n']} complete months - less than two full years. A strong month may be a one-off, "
                     "so none of these months is called seasonal. To judge festivals or wedding seasons you need at least 24 months (the same month "
                     "high in two different years).", "warn")
            elif seas["repeated"]:
                note("<b>Possible seasonal pattern:</b> " + ", ".join(seas["repeated"]) + " were above average in two or more years. This is a pattern in the "
                     "numbers, not proof of what caused it.", "")
            else:
                note("No calendar month was above average in two or more different years, so there is no repeating pattern in this data.", "")

            pk = pi.product_peaks(mat, complete)
            if len(pk):
                with st.expander("Each product's strongest and weakest month (compared with its own average)"):
                    t = pk.rename(columns={"product": "Product", "peak_month": "Strongest month", "peak_index": "Strongest (× its average)",
                                           "low_month": "Weakest month", "low_index": "Weakest (× its average)", "avg_month": "Average month (₹)"})
                    _df(t.style.format({"Strongest (× its average)": "{:.2f}", "Weakest (× its average)": "{:.2f}", "Average month (₹)": "{:,.0f}"}), height=340)
                    st.caption("2.00 means that month sold twice the product's usual month. With under 24 months this shows peaks, not proven seasonality.")

            names = {p: p.strftime("%b %Y") for p in rng.loc[rng["complete"], "period"]}
            chosen = st.multiselect("Compare months you think were festival / wedding season (your own assumption)", list(names.values()), key="pp_fest",
                                    help="The app does not assume festival dates. Pick the months in which a festival or wedding season fell for your shop.")
            if chosen:
                fe = pi.festival_effect(mat.sum(axis=0), complete, [p for p, n in names.items() if n in chosen])
                if fe is None:
                    st.caption("Pick at least one month and leave at least two other complete months to compare with.")
                else:
                    up = fe["diff_pct"] >= 0
                    st.markdown(f"Average sales in the {fe['n_picked']} month(s) you picked were **{fmt_inr(fe['picked_avg'])}**, "
                                f"**{abs(fe['diff_pct']):.0f}% {'higher' if up else 'lower'}** than the other {fe['n_other']} months ({fmt_inr(fe['other_avg'])}). "
                                "This is only a comparison - it does not prove the festival caused the difference.")
