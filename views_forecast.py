"""Pages: Forecast, Model Lab, Reports, Project Info."""
from __future__ import annotations

import html
import json

import pandas as pd
import streamlit as st

from . import analytics as an
from . import chart_options as co
from . import charts as ch
from . import forecasting as fc
from . import reports
from . import state as S
from .context import Ctx, get_forecast
from .theme import chip, note, panel_title, show_df, show_plot
from .views_core import build_insights, forecast_unavailable, need_data


def _caveats(res):
    for w in res.get("warnings", []):
        note("⚠ " + html.escape(w), "warn")


# =========================================================================== FORECAST
def view_forecast(ctx: Ctx):
    if need_data(ctx):
        return
    st.markdown("### Future Sales Forecast")
    daily, res, info = get_forecast(ctx)
    if not res.get("available"):
        forecast_unavailable(res)
        return
    st.caption(f"Model: **{res['selected']}** ({res['selection_mode']} choice) · trained on {res['train_range'][0]:%d %b %Y} – {res['last_date']:%d %b %Y} "
               f"· evaluated on the hold-out {res['test_range'][0]:%d %b %Y} – {res['test_range'][1]:%d %b %Y} · "
               f"{int(res['interval_level'] * 100)}% prediction interval. Forecasts are model estimates, not guarantees.")
    _caveats(res)
    tm, td = st.tabs(["Monthly forecast", "Daily forecast"])
    with tm:
        months = st.select_slider("Forecast period", [1, 2, 3, 4, 5, 6, 9, 12], value=3, format_func=lambda m: f"Next {m} month{'s' if m > 1 else ''}", key="fc_months")
        if months > 3 and res["n_days"] < 365:
            note("Beyond ~3 months the forecast mostly repeats the learned weekly pattern and average level – treat long horizons as a rough guide.", "warn")
        mf = fc.monthly_forecast(daily, res, months)
        m_hist = an.monthly_series(ctx.full if False else _hist_df(ctx))
        a, b, c = st.columns(3)
        hi, lo = mf.loc[mf["forecast_total"].idxmax()], mf.loc[mf["forecast_total"].idxmin()]
        for col, (t, v, s2) in zip((a, b, c), (("Total forecast", an.fmt_inr(mf["forecast_total"].sum()), f"{months} month(s)"),
                                              ("Model's highest month", hi["month_label"], an.fmt_inr(hi["forecast_total"])),
                                              ("Model's lowest month", lo["month_label"], an.fmt_inr(lo["forecast_total"])))):
            with col, st.container(border=True):
                st.markdown(f"<div class='muted'>{t}</div><div style='font-size:1.6rem;font-weight:700'>{v}</div><div class='muted'>{s2}</div>", unsafe_allow_html=True)
        with st.container(border=True):
            panel_title("chart", "Historical monthly sales and forecast")
            k_mf = co.pick("Chart type", co.FC_KINDS, "fc_mbars_kind", 1)
            show_plot(co.monthly_forecast_options(m_hist, mf, k_mf, 360, res["interval_level"]), key="fc_mbars")
            st.caption("Error bars show the approximate prediction interval for the month's total (residual bootstrap; assumes errors are independent).")
        with st.container(border=True):
            panel_title("calendar", "Forecasted revenue table")
            t = mf.rename(columns={"month_label": "Month", "actual_to_date": "Actual so far", "forecast_days": "Forecast days",
                                   "forecast_remaining": "Forecast (remaining)", "forecast_total": "Month total", "lower": "Lower", "upper": "Upper",
                                   "mom_growth_pct": "MoM growth %"}).drop(columns=["month", "partial_actual"])
            show_df(t.style.format({"Actual so far": "{:,.0f}", "Forecast (remaining)": "{:,.0f}", "Month total": "{:,.0f}", "Lower": "{:,.0f}",
                                    "Upper": "{:,.0f}", "MoM growth %": "{:+.1f}"}, na_rep="n/a"))
            st.caption("MoM growth is 'n/a' when the previous month's sales are zero/negative or unavailable.")
            st.download_button("Download monthly forecast (CSV)", mf.drop(columns=["month"]).to_csv(index=False).encode(), "monthly_forecast.csv", "text/csv", key="dl_mf")
        with st.container(border=True):
            panel_title("scale", "Back-test: actual vs predicted months (hold-out period)")
            bt = fc.monthly_backtest(res)
            k_bt = co.pick("Chart type", co.BACKTEST_KINDS, "fc_bt_kind", 0)
            show_plot(co.backtest_options(bt, k_bt), key="fc_bt")
            show_df(bt[["month_label", "actual", "predicted", "days", "full_month", "error_pct"]].rename(columns={
                "month_label": "Month", "actual": "Actual", "predicted": "Predicted", "days": "Days in test", "full_month": "Full month", "error_pct": "Error %"}
            ).style.format({"Actual": "{:,.0f}", "Predicted": "{:,.0f}", "Error %": "{:+.1f}"}, na_rep="n/a"))
            st.caption("Months only partly inside the hold-out are marked – compare them with care.")
    with td:
        days = st.slider("Days to show", 7, 90, 30, key="fc_days")
        f = res["forecast"].head(days)
        with st.container(border=True):
            panel_title("trend", "Daily forecast")
            k_df = co.pick("Chart type", co.FC_KINDS, "fc_daily_kind", 0)
            show_plot(co.daily_forecast_options(daily, f, k_df, 60, 360, res["interval_level"]), key="fc_daily")
        t = f.rename(columns={"date": "Date", "forecast": "Forecast", "lower": "Lower", "upper": "Upper"}).copy()
        t["Date"] = t["Date"].dt.strftime("%a %d %b %Y")
        show_df(t.style.format({"Forecast": "{:,.0f}", "Lower": "{:,.0f}", "Upper": "{:,.0f}"}), height=300)
        st.download_button("Download daily forecast (CSV)", res["forecast"].to_csv(index=False).encode(), "daily_forecast.csv", "text/csv", key="dl_df")
        if days > res["n_test"]:
            st.caption(f"Reminder: the hold-out test covered {res['n_test']} days; longer horizons are less reliable.")


def _hist_df(ctx: Ctx):
    return an.apply_filters(ctx.full, None, None, ctx.products_sel or None, ctx.payments_sel or None)


# =========================================================================== MODEL LAB
def view_model_lab(ctx: Ctx):
    if need_data(ctx):
        return
    st.markdown("### Model Lab – evaluation")
    daily, res, _ = get_forecast(ctx)
    if not res.get("available"):
        forecast_unavailable(res)
        return
    _caveats(res)
    m = res["metrics"]
    sel = m[m["Selected"]].iloc[0]
    a, b, c, d = st.columns(4)
    for col, (t, v, s2) in zip((a, b, c, d), (("Selected model", res["selected"], res["selection_mode"]),
                                              ("MAE (hold-out)", an.fmt_inr(sel["MAE"], compact=False), "₹ per day"),
                                              ("RMSE (hold-out)", an.fmt_inr(sel["RMSE"], compact=False), "₹ per day"),
                                              ("R² (hold-out)", f"{sel['R2']:.2f}", "0 = same as predicting the average"))):
        with col, st.container(border=True):
            st.markdown(f"<div class='muted'>{t}</div><div style='font-size:1.3rem;font-weight:700;line-height:1.25'>{html.escape(str(v))}</div><div class='muted'>{s2}</div>", unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Comparison", "Actual vs predicted", "Residuals & features", "Method & checks"])
    with t1:
        with st.container(border=True):
            panel_title("scale", "All models on the hold-out test set")
            cols = ["Model", "Family", "Role", "MAE", "RMSE", "R2", "MAPE", "sMAPE", "CV_MAE", "MAE_one_step", "MAE_vs_mean_baseline_pct", "Selected"]
            tab = m[[c for c in cols if c in m]].rename(columns={"MAE_one_step": "MAE (one-step, uses actual lags)", "MAE_vs_mean_baseline_pct": "MAE vs mean baseline %",
                                                                  "CV_MAE": "CV MAE (train)", "MAPE": "MAPE %", "sMAPE": "sMAPE %"})
            fmt = {c: "{:,.0f}" for c in ("MAE", "RMSE", "CV MAE (train)", "MAE (one-step, uses actual lags)")}
            fmt.update({"R2": "{:.3f}", "MAPE %": "{:.1f}", "sMAPE %": "{:.1f}", "MAE vs mean baseline %": "{:+.1f}"})
            show_df(tab.style.format(fmt, na_rep="–"))
            st.caption("MAPE ignores days with zero actual sales. 'One-step' MAE (as in the original notebook) uses real previous-day sales and is therefore "
                       "optimistic for forecasting the future; the main MAE is multi-step. Benchmark-only models are never auto-selected.")
            k_mc = co.pick("Chart type", co.METRIC_KINDS, "ml_cmp_kind", 0)
            show_plot(co.model_metrics(m, k_mc, 340), key="ml_cmp")
            st.download_button("Download metrics (CSV)", m.to_csv(index=False).encode(), "model_metrics.csv", "text/csv", key="dl_metrics")
    with t2:
        cands = [x for x in m["Model"] if x in res["holdout"].columns]
        pick = st.multiselect("Models to plot", cands, default=[res["selected"]], key="ml_pick")
        tail = daily.loc[: res["train_range"][1]].iloc[-45:]
        k_av = co.pick("Chart type", co.AVP_KINDS, "ml_avp_kind", 0)
        show_plot(co.actual_vs_pred_options(res["holdout"], pick, k_av, tail, 400), key="ml_avp")
        if pick and k_av != "Scatter (actual vs predicted)":
            show_plot(ch.scatter_actual_pred(res["holdout"], pick[0]), key="ml_scatter")
    with t3:
        a, b = st.columns(2)
        with a, st.container(border=True):
            panel_title("alert", "Residuals of the selected model")
            k_rs = co.pick("Chart type", co.DIST_KINDS, "ml_res_kind", 0)
            show_plot(co.distribution(pd.Series(res["residuals"]), "Actual − predicted (₹/day)", k_rs, 25), key="ml_res")
            st.caption(f"Hold-out bias (mean actual − predicted): {res['bias']:+,.0f} ₹/day. Intervals use bias-centred residuals.")
        with b, st.container(border=True):
            panel_title("chart", f"Feature importance – {res['importance_model'] or 'n/a'}")
            if res["feature_importance"]:
                k_im = co.pick("Chart type", co.IMPORTANCE_KINDS, "ml_imp_kind", 0)
                show_plot(co.importance_options(res["feature_importance"], k_im), key="ml_imp")
                st.caption("Importance shows what the trees split on, not causal effects; when R² is near 0 treat it as weak evidence.")
            else:
                st.write("No tree model available for feature importance.")
    with t4:
        tr, te = res["train_range"], res["test_range"]
        checks = [("Chronological split (no shuffling)", tr[1] < te[0], f"train ends {tr[1]:%d %b %Y}, test starts {te[0]:%d %b %Y}"),
                  ("Lag features use only past days", True, "lag_1, lag_7 and rolling mean use shift(); recursive forecasting feeds back predictions, not actuals"),
                  ("Hold-out never used for training", True, f"models fitted on {res['n_train']} training days only; the final refit happens after evaluation"),
                  ("Model chosen without looking at the hold-out", res["cv_folds"] > 0 and res["selection_mode"] == "automatic",
                   f"{res['cv_folds']} rolling-origin CV folds of {res['cv_horizon']} days inside training" if res["cv_folds"] else "history too short for CV – selected on hold-out"),
                  ("Percentage errors handle zeros", True, f"{int(sel['MAPE_excluded_zero_days'])} zero-sales day(s) excluded from MAPE")]
        for name, ok, detail in checks:
            st.markdown(f"{chip('pass' if ok else 'note', 'ok' if ok else 'warn')} **{name}** – {html.escape(detail)}", unsafe_allow_html=True)
        st.markdown("""
**Why these models?** Simple baselines (mean, weekday average, moving average, seasonal naive) are always included so every ML model has to *earn* its place.
Exponential smoothing is added from 4 weeks of data, and regression models (Linear, Decision Tree, Random Forest – the handbook's trio) from about 8 weeks.
Month-of-year features are only used with ≥ 2 years of data.""")


# =========================================================================== REPORTS
def build_report_data(ctx: Ctx) -> dict:
    df = ctx.df
    daily, res, _ = get_forecast(ctx)
    mf = None
    if res.get("available"):
        try:
            mf = fc.monthly_forecast(daily, res, 6)
        except Exception:  # noqa: BLE001
            mf = None
    monthly = an.monthly_series(df)
    k = an.compute_kpis(df)
    pf = S.cached_products(df, 3, "sales") if "product" in df else None
    ins_html = build_insights(df, monthly, k, res if res.get("available") else {"metrics": pd.DataFrame()}, mf) if res.get("available") else []
    import re
    insights = [re.sub(r"<[^>]+>", "", i).strip() for i in ins_html]
    insights = [re.sub(r"\s+", " ", x) for x in insights]
    return {"dataset": ctx.rec["name"], "start": ctx.start, "end": ctx.end, "n_rows": len(df), "kpis": k, "monthly": monthly, "res": res, "mf": mf,
            "products": an.product_table(df), "product_fc": pf, "weekday": an.weekday_sales(df), "insights": insights,
            "steps": ctx.std.report.get("steps", []) if ctx.std else []}


def view_reports(ctx: Ctx):
    if need_data(ctx):
        return
    st.markdown("### Reports & Downloads")
    df = ctx.df
    daily, res, _ = get_forecast(ctx)
    st.markdown("#### Data & results (CSV / JSON)")
    c = st.columns(3)
    c[0].download_button("Processed dataset (CSV)", df.to_csv(index=False).encode(), "processed_sales.csv", "text/csv", key="r1")
    m = an.monthly_series(df)
    c[1].download_button("Monthly sales summary (CSV)", m.drop(columns=["month"]).to_csv(index=False).encode(), "monthly_sales_summary.csv", "text/csv", key="r2")
    d_, _i = an.daily_series(df)
    c[2].download_button("Daily sales summary (CSV)", d_.rename("sales").reset_index().to_csv(index=False).encode(), "daily_sales_summary.csv", "text/csv", key="r3")
    c = st.columns(3)
    if res.get("available"):
        mf = fc.monthly_forecast(daily, res, 12)
        c[0].download_button("Monthly forecast – 12 months (CSV)", mf.drop(columns=["month"]).to_csv(index=False).encode(), "monthly_forecast.csv", "text/csv", key="r4")
        c[1].download_button("Model metrics (CSV)", res["metrics"].to_csv(index=False).encode(), "model_metrics.csv", "text/csv", key="r5")
        meta = {"selected_model": res["selected"], "train_range": [str(x.date()) for x in res["train_range"]], "test_range": [str(x.date()) for x in res["test_range"]],
                "interval_level": res["interval_level"], "metrics": json.loads(res["metrics"].to_json(orient="records"))}
        c[2].download_button("Evaluation summary (JSON)", json.dumps(meta, indent=2).encode(), "evaluation.json", "application/json", key="r6")
    else:
        note("Forecast downloads are unavailable: " + html.escape(res.get("reason", "")), "warn")
    pf = S.cached_products(df, 3, "sales") if "product" in df else {"available": False}
    if pf.get("available"):
        st.download_button("Product forecast (CSV)", pf["table"].to_csv(index=False).encode(), "product_forecast.csv", "text/csv", key="r7")
    if st.session_state.extra_tables:
        with st.expander("Tables extracted from uploaded documents"):
            for nm, t in st.session_state.extra_tables.items():
                st.download_button(f"{nm} (CSV)", t.to_csv(index=False).encode(), f"{nm.replace(' :: ', '_').replace(' ', '_')}.csv", "text/csv", key=f"x-{nm}")

    st.markdown("#### Analysis report (PDF) and presentation (PowerPoint)")
    st.caption("Generated from the current dataset, filters and forecast settings. Click Generate again after changing them.")
    cache = st.session_state.report_cache
    a, b = st.columns(2)
    with a, st.container(border=True):
        panel_title("download", "PDF report")
        if st.button("Generate PDF report", key="gen_pdf", type="primary"):
            with st.spinner("Building PDF..."):
                try:
                    cache["pdf"] = reports.build_pdf(build_report_data(ctx))
                except Exception as e:  # noqa: BLE001
                    cache["pdf"] = None
                    note("PDF could not be generated: " + html.escape(f"{type(e).__name__}: {e}") + ". Check that 'reportlab' and 'matplotlib' are installed.", "bad")
        if cache.get("pdf"):
            st.download_button("⬇ Download PDF", cache["pdf"], "sales_analysis_report.pdf", "application/pdf", key="dl_pdf")
    with b, st.container(border=True):
        panel_title("download", "PowerPoint presentation")
        if st.button("Generate PowerPoint", key="gen_ppt", type="primary"):
            with st.spinner("Building slides..."):
                try:
                    cache["pptx"] = reports.build_pptx(build_report_data(ctx))
                except Exception as e:  # noqa: BLE001
                    cache["pptx"] = None
                    note("PowerPoint could not be generated: " + html.escape(f"{type(e).__name__}: {e}") + ". Check that 'python-pptx' is installed.", "bad")
        if cache.get("pptx"):
            st.download_button("⬇ Download PPTX", cache["pptx"], "sales_forecast_presentation.pptx",
                               "application/vnd.openxmlformats-officedocument.presentationml.presentation", key="dl_pptx")


# =========================================================================== PROJECT INFO
HANDBOOK_ROWS = [
    ("Dataset obtained and source described", "Complete", "Data card in the README; the 'Data type' line in sales.ipynb is still a placeholder - you must fill it in"),
    ("Cleaning, missing values, outliers, EDA", "Complete", "sales.ipynb + eda.ipynb; the app reproduces the cleaning (9,208 rows, ₹17,91,729.50)"),
    ("Trends & relevant features", "Complete", "Monthly/daily/weekday/hour charts, correlation heatmap, feature importance"),
    ("Train & compare Linear, Decision Tree, Random Forest", "Complete", "training.ipynb + Model Lab (plus baselines, ETS)"),
    ("Evaluate with MAE, RMSE, R²", "Complete", "Model Lab (also MAPE/sMAPE, CV MAE)"),
    ("Dashboard: trends and actual vs predicted", "Complete", "Overview, Sales Analytics, Model Lab"),
    ("Monthly forecasting (optional)", "Complete", "Forecast page"),
    ("Product-wise predictions (optional)", "Complete", "Products → Future demand"),
    ("Revenue trend / best product (optional)", "Complete", "Overview, Products"),
    ("Project report", "Partial", "PDF analysis report is generated; a written project report (problem, objectives, tools…) is still yours to complete"),
    ("GitHub repository with README", "Partial", "README.md and requirements.txt provided; you must push to GitHub"),
    ("Presentation 8-12 slides", "Complete", "Generated PPTX (11 slides) - review and edit it"),
    ("Demo video 3-5 min", "Missing", "Record it yourself"),
    ("AI tools declaration", "Partial", "docs/AI_TOOLS_DECLARATION.md is a draft - edit it to match what you used"),
]


def view_info(ctx: Ctx):
    st.markdown("### Project Information")
    st.markdown("**Handbook:** AI/ML Internship – Project 3: *Machine Learning-Based Sales Prediction* · Python · Pandas · Scikit-learn · Plotly · Streamlit")
    t = pd.DataFrame(HANDBOOK_ROWS, columns=["Requirement", "Status", "Where / note"])
    show_df(t, height=520)
    st.markdown("#### How the pieces fit")
    st.code("app.py → src/state.py (datasets, caching) → src/loaders.py (any file → tables) → src/prep.py (mapping, cleaning)\n"
            "      → src/analytics.py (KPIs) → src/forecasting.py (chronological split, models, intervals) → src/products.py\n"
            "      → src/views_*.py (pages) → src/reports.py (PDF / PPTX)", language="text")
    st.markdown("#### Responsible-use notes")
    st.markdown("- Forecasts are statistical estimates and can be wrong; they are not business or financial advice.\n"
                "- Model files (.pkl/.joblib) are never loaded because they can execute code; the app retrains from validated data.\n"
                "- Only upload data you are allowed to share; avoid personal customer data.")
