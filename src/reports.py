"""PDF and PowerPoint report generation. Every number comes from the live analysis (``rd`` dict)."""
from __future__ import annotations

import io
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import analytics as an  # noqa: E402

PINK, ORANGE, PURPLE = "#f2679f", "#f59b45", "#9a7cf4"


def limitations(rd: dict) -> list[str]:
    out = []
    res = rd.get("res")
    if res and res.get("available"):
        sel = res["metrics"].loc[res["metrics"]["Selected"]].iloc[0]
        out.append(f"Hold-out R² of the selected model ({res['selected']}) is {sel['R2']:.2f} and its MAE is "
                   f"{sel['MAE_vs_mean_baseline_pct']:+.1f}% versus a plain training-mean baseline: daily sales are mostly random day-to-day variation.")
        out.append(f"Only {res['n_days']} days of history were available; yearly seasonality (e.g. festivals) cannot be learned from less than two years.")
        out.append("Prediction intervals are approximate: they use the spread of hold-out errors and assume similar behaviour in the future.")
        out.extend(res.get("warnings", []))
    else:
        out.append("Forecasting was not available for this data: " + (res or {}).get("reason", "unknown reason"))
    out.append("Forecasts are estimates, not guarantees. External events (price changes, promotions, new competitors, weather) are not modelled.")
    out.append("Product forecasts are per-product statistical projections and may not add up to the total-sales forecast.")
    return out


def _fig_bytes(fig) -> bytes:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return b.getvalue()


def chart_monthly(rd) -> bytes | None:
    m = rd["monthly"]
    if m is None or m.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    full = m[m["complete"]]
    ax.plot(full["month_start"], full["sales"], "-o", color=PINK, lw=2.4, label="Actual")
    mf = rd.get("mf")
    if mf is not None and len(mf):
        ax.fill_between(mf["month"], mf["lower"], mf["upper"], color=ORANGE, alpha=.2, label="Prediction interval")
        xs = list(full["month_start"].tail(1)) + list(mf["month"])
        ys = list(full["sales"].tail(1)) + list(mf["forecast_total"])
        ax.plot(xs, ys, "--o", color=ORANGE, lw=2.4, label="Forecast")
    ax.set_ylabel("Monthly sales (₹)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e5:.1f}L"))
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    return _fig_bytes(fig)


def chart_actual_pred(rd) -> bytes | None:
    res = rd.get("res")
    if not res or not res.get("available"):
        return None
    h = res["holdout_selected"]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.plot(h["date"], h["actual"], color=PINK, lw=1.8, label="Actual")
    ax.plot(h["date"], h["predicted"], color=ORANGE, lw=1.8, label=f"Predicted ({res['selected']})")
    ax.set_ylabel("Daily sales (₹)")
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    return _fig_bytes(fig)


def chart_models(rd) -> bytes | None:
    res = rd.get("res")
    if not res or not res.get("available"):
        return None
    t = res["metrics"][res["metrics"]["Role"] == "Candidate"].sort_values("MAE")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(t))
    ax.barh(y - .2, t["MAE"], .4, color=PINK, label="MAE")
    ax.barh(y + .2, t["RMSE"], .4, color=ORANGE, label="RMSE")
    ax.set_yticks(y)
    ax.set_yticklabels(t["Model"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Error on hold-out (₹ per day)")
    ax.legend(frameon=False)
    ax.grid(alpha=.25, axis="x")
    return _fig_bytes(fig)


def chart_products(rd) -> bytes | None:
    pt = rd.get("products")
    if pt is None or pt.empty:
        return None
    t = pt.head(10).sort_values("revenue")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(t["product"], t["revenue"], color=PINK)
    ax.set_xlabel("Revenue (₹)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e5:.1f}L"))
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=.25, axis="x")
    return _fig_bytes(fig)


def chart_weekday(rd) -> bytes | None:
    w = rd.get("weekday")
    if w is None or w.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.bar(w["weekday"].str[:3], w["avg_daily_sales"], color=PURPLE)
    ax.set_ylabel("Avg daily sales (₹)")
    ax.grid(alpha=.25, axis="y")
    return _fig_bytes(fig)


# =========================================================================== PDF
def build_pdf(rd: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Sales Analysis & Forecast Report")
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#c2306b"), fontSize=22, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#2b2650"), fontSize=14, spaceBefore=12, spaceAfter=6)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
    SM = ParagraphStyle("SM", parent=B, fontSize=8, textColor=colors.HexColor("#555555"))
    RS = "Rs. "

    def money(x):
        return an.fmt_inr(x, compact=False).replace("₹", RS)

    def tbl(data, widths=None, header=True):
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        st = [("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#cccccc")),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f3fb")])]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2650")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(st))
        return t

    def img(b, w=16.5 * cm):
        if not b:
            return Spacer(1, 0)
        from PIL import Image as PI
        iw, ih = PI.open(io.BytesIO(b)).size
        return Image(io.BytesIO(b), width=w, height=w * ih / iw)

    k, res, mf = rd["kpis"], rd.get("res"), rd.get("mf")
    S = []
    S += [Paragraph("Sales Analysis &amp; Forecast Report", H1),
          Paragraph(f"Dataset: <b>{rd['dataset']}</b> &nbsp;|&nbsp; Period: {rd['start']:%d %b %Y} – {rd['end']:%d %b %Y} &nbsp;|&nbsp; "
                    f"Generated {date.today():%d %b %Y} by Sales Forecast Studio", SM), Spacer(1, 8)]
    S.append(Paragraph("1. Project summary", H2))
    S.append(Paragraph("This report analyses historical sales, evaluates forecasting models on a chronological hold-out period and projects future "
                       "monthly sales. All figures were computed from the uploaded data at generation time.", B))
    S.append(Paragraph("2. Data overview", H2))
    S.append(tbl([["Item", "Value"], ["Records analysed", f"{rd['n_rows']:,}"], ["Date range", f"{rd['start']:%d %b %Y} to {rd['end']:%d %b %Y}"],
                  ["Days", f"{k['days']}"], ["Products", f"{k['n_products']}" if k["n_products"] else "n/a"],
                  ["Processing steps", "; ".join(rd.get("steps", [])) or "none (no rows changed)"]], [4.5 * cm, 12 * cm]))
    S.append(Paragraph("3. Key performance indicators", H2))
    rows = [["KPI", "Value"], ["Total sales", money(k["total_sales"])], ["Average daily sales", money(k["avg_daily_sales"])],
            ["Average monthly sales (" + k["avg_monthly_basis"] + ")", money(k["avg_monthly_sales"])]]
    if k["orders"] is not None:
        rows += [["Total orders", f"{k['orders']:,}"], ["Average order value", money(k["aov"])]]
    if k["top_revenue_product"]:
        rows.append(["Highest-revenue product", f"{k['top_revenue_product'][0]} ({money(k['top_revenue_product'][1])})"])
    if k["best_month"]:
        rows += [["Highest-sales month", f"{k['best_month'][0]} ({money(k['best_month'][1])})"], ["Lowest-sales month", f"{k['worst_month'][0]} ({money(k['worst_month'][1])})"]]
    if k["mom_growth"] is not None:
        rows.append(["Growth (" + k["mom_label"] + ")", an.fmt_pct(k["mom_growth"])])
    S.append(tbl(rows, [7 * cm, 9.5 * cm]))
    S.append(Paragraph("4. Sales trend", H2))
    S.append(img(chart_monthly(rd)))
    S.append(img(chart_weekday(rd)))
    S.append(PageBreak())
    S.append(Paragraph("5. Forecasting methodology", H2))
    if res and res.get("available"):
        S.append(Paragraph(
            f"Daily revenue was aggregated on a continuous calendar ({res['n_days']} days). The data were split <b>chronologically</b>: training "
            f"{res['train_range'][0]:%d %b %Y} – {res['train_range'][1]:%d %b %Y} ({res['n_train']} days) and a hold-out test "
            f"{res['test_range'][0]:%d %b %Y} – {res['test_range'][1]:%d %b %Y} ({res['n_test']} days). Lag features use only previous days. "
            f"Candidate models were compared by rolling-origin cross-validation inside the training period ({res['cv_folds']} folds x {res['cv_horizon']} days); "
            f"hold-out predictions are multi-step so the model never sees test-period sales. The selected model (<b>{res['selected']}</b>, "
            f"{res['selection_mode']} choice) was retrained on all history for the forecast. Intervals ({int(res['interval_level'] * 100)}%) come from hold-out residuals.", B))
        S.append(Paragraph("6. Model evaluation (hold-out test)", H2))
        m = res["metrics"]
        data = [["Model", "MAE", "RMSE", "R2", "MAPE %", "CV MAE", "Role"]]
        for r in m.itertuples():
            data.append([r.Model + (" *" if r.Selected else ""), f"{r.MAE:,.0f}", f"{r.RMSE:,.0f}", f"{r.R2:.2f}", f"{r.MAPE:.1f}",
                         "-" if pd.isna(getattr(r, "CV_MAE", np.nan)) else f"{r.CV_MAE:,.0f}", r.Role])
        S.append(tbl(data, [6.2 * cm, 1.7 * cm, 1.7 * cm, 1.2 * cm, 1.6 * cm, 1.8 * cm, 2.6 * cm]))
        S.append(Paragraph("* selected model. MAPE excludes days with zero actual sales. Benchmark-only models are shown for context and are never auto-selected.", SM))
        S.append(img(chart_models(rd)))
        S.append(img(chart_actual_pred(rd)))
        S.append(Paragraph("7. Future sales forecast", H2))
        if mf is not None and len(mf):
            data = [["Month", "Forecast", f"Lower {int(res['interval_level'] * 100)}%", f"Upper {int(res['interval_level'] * 100)}%", "MoM growth"]]
            for r in mf.itertuples():
                data.append([r.month_label, money(r.forecast_total), money(r.lower), money(r.upper), an.fmt_pct(r.mom_growth_pct)])
            S.append(tbl(data, [3 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm, 2.5 * cm]))
            hi, lo = mf.loc[mf["forecast_total"].idxmax()], mf.loc[mf["forecast_total"].idxmin()]
            S.append(Paragraph(f"The model forecasts {hi['month_label']} as the highest and {lo['month_label']} as the lowest month in this horizon "
                               "(model output, not a certainty).", B))
    else:
        S.append(Paragraph("Forecasting was not available: " + (res or {}).get("reason", "unknown"), B))
    pf = rd.get("product_fc")
    if pf is not None and pf.get("available"):
        S.append(Paragraph("8. Product demand forecast", H2))
        t = pf["table"].dropna(subset=["forecast_total"]).head(10)
        data = [["Product", f"Forecast ({pf['months'][0]} - {pf['months'][-1]})", "Method", "Confidence"]]
        for r in t.itertuples():
            data.append([r.product, money(r.forecast_total), r.method, r.confidence])
        S.append(tbl(data, [6.5 * cm, 4.5 * cm, 2.8 * cm, 2.7 * cm]))
    S.append(img(chart_products(rd)))
    S.append(Paragraph("9. Insights", H2))
    for line in rd.get("insights", []):
        S.append(Paragraph("• " + line, B))
    S.append(Paragraph("10. Limitations", H2))
    for line in limitations(rd):
        S.append(Paragraph("• " + line, B))
    doc.build(S)
    return buf.getvalue()


# =========================================================================== PPTX
def build_pptx(rd: dict) -> bytes:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
    from pptx.util import Inches, Pt

    BG, CARD, TXT, MUT = RGBColor(0x0D, 0x0B, 0x1F), RGBColor(0x17, 0x14, 0x30), RGBColor(0xF3, 0xF1, 0xFF), RGBColor(0xA9, 0xA5, 0xC9)
    PK, OR = RGBColor(0xF2, 0x67, 0x9F), RGBColor(0xF5, 0x9B, 0x45)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    k, res, mf = rd["kpis"], rd.get("res"), rd.get("mf")

    def slide(title: str, sub: str | None = None):
        s = prs.slides.add_slide(blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = BG
        tb = s.shapes.add_textbox(Inches(.6), Inches(.35), Inches(12), Inches(.9))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, TXT
        if sub:
            q = tb.text_frame.add_paragraph()
            q.text = sub
            q.font.size, q.font.color.rgb = Pt(14), MUT
        return s

    def text(s, x, y, w, h, lines, size=16, color=TXT, bullet=True):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = ("• " if bullet else "") + ln
            p.font.size, p.font.color.rgb = Pt(size), color
            p.space_after = Pt(8)
        return tb

    def style_chart(ch, legend=True):
        ch.font.size = Pt(11)
        ch.font.color.rgb = TXT
        ch.has_legend = legend
        if legend:
            ch.legend.position = XL_LEGEND_POSITION.BOTTOM
            ch.legend.include_in_layout = False
            ch.legend.font.color.rgb = TXT

    # 1 title
    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    text(s, .8, 2.3, 11.5, 1.4, ["Sales Prediction Dashboard"], 48, TXT, False).text_frame.paragraphs[0].font.bold = True
    text(s, .8, 3.7, 11.5, 1, ["Analyze · Predict · Grow"], 24, PK, False)
    text(s, .8, 4.6, 11.5, 1, [f"{rd['dataset']}   |   {rd['start']:%d %b %Y} – {rd['end']:%d %b %Y}"], 14, MUT, False)
    # 2 objective
    s = slide("Project objective")
    text(s, .8, 1.6, 11.5, 4.5, ["Understand historical sales patterns of the store",
                                 "Train and compare regression models (Linear, Decision Tree, Random Forest) plus baselines on a chronological split",
                                 "Forecast future monthly sales and product demand with honest uncertainty",
                                 "Deliver an interactive Streamlit dashboard and exportable reports"], 20)
    # 3 dataset
    s = slide("Dataset overview")
    text(s, .8, 1.6, 6, 4.8, [f"Records: {rd['n_rows']:,}", f"Days covered: {k['days']}", f"Products: {k['n_products'] or 'n/a'}",
                              f"Orders: {k['orders']:,}" if k["orders"] is not None else "Orders: n/a",
                              f"Total sales: {an.fmt_inr(k['total_sales'], compact=False)}"], 20)
    text(s, 7, 1.6, 5.8, 4.8, ["Processing applied:"] + (rd.get("steps") or ["No rows were changed"]), 14, MUT)
    # 4 methodology
    s = slide("Methodology")
    if res and res.get("available"):
        text(s, .8, 1.6, 11.8, 5, [f"Continuous daily revenue series ({res['n_days']} days)",
                                   f"Chronological split: train {res['n_train']} days / test {res['n_test']} days (no shuffling)",
                                   "Features: weekday, weekend, day-of-month, month edges; lags use past days only",
                                   f"Model choice: rolling-origin cross-validation inside training ({res['cv_folds']} folds)",
                                   "Hold-out predictions are multi-step (no peeking at test-period sales)",
                                   f"Selected: {res['selected']}; retrained on all history; {int(res['interval_level'] * 100)}% intervals from residuals"], 18)
    else:
        text(s, .8, 1.6, 11.8, 4, ["Forecasting unavailable: " + (res or {}).get("reason", "")], 18)
    # 5 KPIs
    s = slide("Key performance indicators")
    kp = [("Total sales", an.fmt_inr(k["total_sales"])), ("Avg daily", an.fmt_inr(k["avg_daily_sales"])),
          ("Avg monthly", an.fmt_inr(k["avg_monthly_sales"])), ("Avg order value", an.fmt_inr(k["aov"]) if k["aov"] else "n/a"),
          ("Top product", k["top_revenue_product"][0] if k["top_revenue_product"] else "n/a"),
          ("MoM growth", an.fmt_pct(k["mom_growth"]))]
    for i, (a, b) in enumerate(kp):
        x, y = .8 + (i % 3) * 4.1, 1.8 + (i // 3) * 2.3
        box = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(3.8), Inches(1.9))
        box.fill.solid()
        box.fill.fore_color.rgb = CARD
        box.line.color.rgb = PK
        tf = box.text_frame
        tf.word_wrap = True
        tf.paragraphs[0].text = a
        tf.paragraphs[0].font.size, tf.paragraphs[0].font.color.rgb = Pt(14), MUT
        p = tf.add_paragraph()
        p.text = b
        p.font.size, p.font.bold, p.font.color.rgb = Pt(24), True, TXT
    # 6 monthly trend (native chart)
    s = slide("Monthly sales trend & forecast")
    m = rd["monthly"][rd["monthly"]["complete"]]
    cats = list(m["month_label"]) + (list(mf["month_label"]) if mf is not None else [])
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("Actual", list(m["sales"]) + ([None] * (len(mf) if mf is not None else 0)))
    if mf is not None:
        cd.add_series("Forecast", [None] * (len(m) - 1) + [float(m["sales"].iloc[-1])] + list(mf["forecast_total"]))
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(.7), Inches(1.5), Inches(12), Inches(5.3), cd)
    style_chart(gf.chart)
    for i, ser in enumerate(gf.chart.plots[0].series):
        ser.format.line.color.rgb = [PK, OR][i]
    gf.chart.value_axis.tick_labels.font.color.rgb = TXT
    gf.chart.category_axis.tick_labels.font.color.rgb = TXT
    # 7 products
    s = slide("Top products by revenue")
    pt = rd.get("products")
    if pt is not None and len(pt):
        t = pt.head(8).iloc[::-1]
        cd = CategoryChartData()
        cd.categories = list(t["product"])
        cd.add_series("Revenue (₹)", [float(v) for v in t["revenue"]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(.7), Inches(1.5), Inches(12), Inches(5.3), cd)
        style_chart(gf.chart, False)
        gf.chart.plots[0].series[0].format.fill.solid()
        gf.chart.plots[0].series[0].format.fill.fore_color.rgb = PK
        gf.chart.value_axis.tick_labels.font.color.rgb = TXT
        gf.chart.category_axis.tick_labels.font.color.rgb = TXT
    else:
        text(s, .8, 1.8, 11, 2, ["No product column in this dataset."], 18)
    # 8 model evaluation
    s = slide("Model evaluation (hold-out test)")
    if res and res.get("available"):
        t = res["metrics"][res["metrics"]["Role"] == "Candidate"].sort_values("MAE").head(8)
        cd = CategoryChartData()
        cd.categories = list(t["Model"])
        cd.add_series("MAE (₹)", [float(v) for v in t["MAE"]])
        cd.add_series("RMSE (₹)", [float(v) for v in t["RMSE"]])
        gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.5), Inches(1.4), Inches(8.3), Inches(5.6), cd)
        style_chart(gf.chart)
        gf.chart.plots[0].series[0].format.fill.solid()
        gf.chart.plots[0].series[0].format.fill.fore_color.rgb = PK
        gf.chart.plots[0].series[1].format.fill.solid()
        gf.chart.plots[0].series[1].format.fill.fore_color.rgb = OR
        gf.chart.category_axis.tick_labels.font.size = Pt(8)
        gf.chart.category_axis.tick_labels.font.color.rgb = TXT
        gf.chart.value_axis.tick_labels.font.color.rgb = TXT
        sel = res["metrics"].loc[res["metrics"]["Selected"]].iloc[0]
        text(s, 9.0, 1.6, 4, 5, [f"Selected: {res['selected']}", f"MAE {sel['MAE']:,.0f} · RMSE {sel['RMSE']:,.0f}", f"R² {sel['R2']:.2f}",
                                 f"MAE vs mean baseline: {sel['MAE_vs_mean_baseline_pct']:+.1f}%"], 14)
    # 9 forecast table
    s = slide("Forecast results")
    if mf is not None and len(mf):
        rows, cols = len(mf) + 1, 4
        tbl = s.shapes.add_table(rows, cols, Inches(.8), Inches(1.7), Inches(11.5), Inches(.5 * rows)).table
        for j, h in enumerate(["Month", "Forecast", "Lower", "Upper"]):
            tbl.cell(0, j).text = h
        for i, r in enumerate(mf.itertuples(), start=1):
            for j, v in enumerate([r.month_label, an.fmt_inr(r.forecast_total, compact=False), an.fmt_inr(r.lower, compact=False), an.fmt_inr(r.upper, compact=False)]):
                tbl.cell(i, j).text = v
        for r_ in tbl.rows:
            for c in r_.cells:
                for p in c.text_frame.paragraphs:
                    p.font.size = Pt(14)
    else:
        text(s, .8, 1.8, 11, 2, ["Forecast unavailable: " + (res or {}).get("reason", "")], 18)
    # 10 insights
    s = slide("Insights")
    text(s, .8, 1.6, 11.8, 5, rd.get("insights") or ["No insights available."], 18)
    # 11 limitations + conclusion
    s = slide("Limitations & conclusion")
    text(s, .8, 1.5, 11.8, 5.5, limitations(rd)[:6] + ["Conclusion: use forecasts as planning guides and re-train as new data arrives."], 14)
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()
