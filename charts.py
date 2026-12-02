"""Plotly figure builders (all take real data frames; nothing is hard-coded)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .analytics import WEEKDAYS
from .theme import BLUE, COLORWAY, GREEN, ORANGE, PINK, PURPLE, RED, style_fig

RUPEE = "₹"


def _band(fig, x, lo, hi, color="rgba(245,155,69,.18)", name="Prediction interval"):
    fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(hi) + list(lo)[::-1], fill="toself", fillcolor=color,
                             line=dict(width=0), hoverinfo="skip", name=name))


def monthly_trend(m: pd.DataFrame, fc: pd.DataFrame | None = None, height=360) -> go.Figure:
    """Actual monthly sales (+ optional forecast with interval). Partial months are drawn hollow."""
    fig = go.Figure()
    full = m[m["complete"]]
    part = m[~m["complete"]]
    fig.add_trace(go.Scatter(x=full["month_start"], y=full["sales"], mode="lines+markers", name="Actual sales",
                             line=dict(color=PINK, width=3), marker=dict(size=8, color=PINK, line=dict(color="#fff", width=1.5)),
                             hovertemplate="%{x|%b %Y}<br>Actual: ₹%{y:,.0f}<extra></extra>"))
    if len(part):
        fig.add_trace(go.Scatter(x=part["month_start"], y=part["sales"], mode="markers", name="Partial month (actual)",
                                 marker=dict(size=9, color="rgba(0,0,0,0)", line=dict(color=PINK, width=2)),
                                 hovertemplate="%{x|%b %Y} (partial)<br>₹%{y:,.0f}<extra></extra>"))
    if fc is not None and len(fc):
        _band(fig, fc["month"], fc["lower"], fc["upper"])
        anchor = full.tail(1)
        xs = list(anchor["month_start"]) + list(fc["month"])
        ys = list(anchor["sales"]) + list(fc["forecast_total"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="Forecast",
                                 line=dict(color=ORANGE, width=3, dash="dash"),
                                 marker=dict(size=8, color=ORANGE, line=dict(color="#fff", width=1.5)),
                                 hovertemplate="%{x|%b %Y}<br>Forecast: ₹%{y:,.0f}<extra></extra>"))
        fig.add_vline(x=(full["month_start"].max() if len(full) else m["month_start"].max()), line_dash="dot",
                      line_color="rgba(255,255,255,.45)")
    fig.update_yaxes(title=f"Sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s", rangemode="tozero")
    fig.update_xaxes(tickformat="%b %Y")
    return style_fig(fig, height)


def daily_trend(d: pd.Series, window: int = 7, height=340) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d.values, mode="lines", name="Daily sales",
                             line=dict(color="rgba(242,103,159,.55)", width=1.5),
                             hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f}<extra></extra>"))
    if len(d) >= window:
        fig.add_trace(go.Scatter(x=d.index, y=d.rolling(window).mean(), mode="lines", name=f"{window}-day average",
                                 line=dict(color=ORANGE, width=3)))
    fig.update_yaxes(title=f"Sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    return style_fig(fig, height)


def yearly_lines(piv: pd.DataFrame, height=340) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(piv.columns):
        fig.add_trace(go.Scatter(x=piv.index, y=piv[c], mode="lines+markers", name=str(c)))
    fig.update_xaxes(title="Month", dtick=1)
    fig.update_yaxes(title=f"Sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    return style_fig(fig, height)


def bar_h(df: pd.DataFrame, x: str, y: str, title_x: str, height=380, color=PINK, text_fmt=",.0f", prefix=RUPEE) -> go.Figure:
    d = df.sort_values(x)
    fig = go.Figure(go.Bar(x=d[x], y=d[y], orientation="h", marker=dict(color=color),
                           text=[f"{prefix}{v:{text_fmt}}" for v in d[x]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:,.0f}<extra></extra>"))
    fig.update_xaxes(title=title_x)
    fig.update_yaxes(title=None, automargin=True)
    return style_fig(fig, height, legend=False, margin=dict(l=10, r=60, t=10, b=10))


def bar_v(x, y, title_y: str, height=320, color=PINK, text=True, highlight_max=True) -> go.Figure:
    colors = [color] * len(y)
    if highlight_max and len(y):
        colors[int(np.nanargmax(np.asarray(y, float)))] = ORANGE
    fig = go.Figure(go.Bar(x=x, y=y, marker=dict(color=colors),
                           text=[f"{v:,.0f}" for v in y] if text else None, textposition="outside", cliponaxis=False))
    fig.update_yaxes(title=title_y, rangemode="tozero")
    return style_fig(fig, height, legend=False)


def donut(labels, values, center_text: str, sub_text: str = "", height=300) -> go.Figure:
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.68, sort=False,
                           marker=dict(colors=[PINK, ORANGE, PURPLE, "#4b4a6b", GREEN, BLUE], line=dict(color="#171430", width=3)),
                           textinfo="none", hovertemplate="%{label}<br>₹%{value:,.0f} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b style='font-size:26px'>{center_text}</b><br><span style='font-size:12px;color:#a9a5c9'>{sub_text}</span>",
                       x=0.5, y=0.5, showarrow=False)
    return style_fig(fig, height, legend=False, margin=dict(l=0, r=0, t=0, b=0))


def model_comparison(metrics: pd.DataFrame, height=320) -> go.Figure:
    """MAE & RMSE as bars (same ₹ unit) with R2 as markers on a secondary axis."""
    t = (metrics[metrics["Role"] == "Candidate"] if "Role" in metrics else metrics).copy()
    t["Model"] = (t["Model"].str.replace(" (lags + calendar)", " +lags", regex=False).str.replace(" (calendar)", " +cal", regex=False)
                  .str.replace("Linear Regression", "Linear Reg.", regex=False).str.replace(" (baseline)", "", regex=False)
                  .str.replace("Holt-Winters (weekly seasonality)", "Holt-Winters", regex=False))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=t["Model"], y=t["MAE"], name="MAE (₹)", marker_color=PINK), secondary_y=False)
    fig.add_trace(go.Bar(x=t["Model"], y=t["RMSE"], name="RMSE (₹)", marker_color=ORANGE), secondary_y=False)
    fig.add_trace(go.Scatter(x=t["Model"], y=t["R2"], name="R²", mode="markers",
                             marker=dict(size=13, color=PURPLE, symbol="diamond", line=dict(color="#fff", width=1.5))), secondary_y=True)
    fig.update_yaxes(title_text="Error (₹ per day)", secondary_y=False, tickformat="~s")
    fig.update_yaxes(title_text="R²", secondary_y=True, showgrid=False, zeroline=True)
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=-20)
    return style_fig(fig, height, margin=dict(l=10, r=10, t=30, b=10))


def actual_vs_pred(h: pd.DataFrame, models: list[str], height=380, train_tail: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    if train_tail is not None and len(train_tail):
        fig.add_trace(go.Scatter(x=train_tail.index, y=train_tail.values, name="Actual (training)", mode="lines",
                                 line=dict(color="rgba(255,255,255,.35)", width=1.5)))
    fig.add_trace(go.Scatter(x=h["date"], y=h["actual"], name="Actual (test)", mode="lines",
                             line=dict(color=PINK, width=3)))
    cols = [ORANGE, PURPLE, GREEN, BLUE, "#f7d154"]
    for i, m in enumerate(models):
        if m in h:
            fig.add_trace(go.Scatter(x=h["date"], y=h[m], name=m, mode="lines", line=dict(color=cols[i % len(cols)], width=2, dash="dot" if i else "solid")))
    fig.update_yaxes(title=f"Daily sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    return style_fig(fig, height)


def scatter_actual_pred(h: pd.DataFrame, col: str, height=340) -> go.Figure:
    lim = max(h["actual"].max(), h[col].max()) * 1.05
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["actual"], y=h[col], mode="markers", marker=dict(color=PINK, size=7, opacity=.75), name="Days"))
    fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color="#fff", dash="dash", width=1), name="Perfect prediction"))
    fig.update_xaxes(title="Actual (₹)", tickformat="~s")
    fig.update_yaxes(title="Predicted (₹)", tickformat="~s")
    return style_fig(fig, height)


def forecast_chart(hist: pd.Series, fc: pd.DataFrame, days_hist: int = 60, height=380, level: float = 0.8) -> go.Figure:
    fig = go.Figure()
    tail = hist.iloc[-days_hist:]
    fig.add_trace(go.Scatter(x=tail.index, y=tail.values, name="Actual", mode="lines", line=dict(color=PINK, width=2.5)))
    _band(fig, fc["date"], fc["lower"], fc["upper"], name=f"{int(level * 100)}% interval")
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], name="Forecast", mode="lines", line=dict(color=ORANGE, width=3, dash="dash")))
    fig.add_vline(x=hist.index[-1], line_dash="dot", line_color="rgba(255,255,255,.45)")
    fig.update_yaxes(title=f"Daily sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s", rangemode="tozero")
    return style_fig(fig, height)


def monthly_forecast_bars(m_hist: pd.DataFrame, mf: pd.DataFrame, height=380, level: float = 0.8) -> go.Figure:
    fig = go.Figure()
    full = m_hist[m_hist["complete"]].tail(12)
    fig.add_trace(go.Bar(x=full["month_start"], y=full["sales"], name="Historical (actual)", marker_color=PINK))
    fig.add_trace(go.Bar(x=mf["month"], y=mf["forecast_total"], name="Forecast", marker_color=ORANGE,
                         error_y=dict(type="data", symmetric=False, array=(mf["upper"] - mf["forecast_total"]).clip(lower=0),
                                      arrayminus=(mf["forecast_total"] - mf["lower"]).clip(lower=0), color="#fff", thickness=1.5),
                         hovertemplate="%{x|%b %Y}<br>Forecast ₹%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(title=f"Monthly sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    fig.update_xaxes(tickformat="%b %Y")
    fig.update_layout(barmode="group")
    return style_fig(fig, height)


def backtest_bars(bt: pd.DataFrame, height=320) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bt["month_label"], y=bt["actual"], name="Actual", marker_color=PINK))
    fig.add_trace(go.Bar(x=bt["month_label"], y=bt["predicted"], name="Predicted", marker_color=ORANGE))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=f"Sales ({RUPEE})", tickformat="~s", tickprefix=RUPEE)
    return style_fig(fig, height)


def histogram(x: pd.Series, title: str, nbins=40, height=300) -> go.Figure:
    fig = go.Figure(go.Histogram(x=x, nbinsx=nbins, marker=dict(color=PURPLE, line=dict(color="#171430", width=1))))
    fig.update_xaxes(title=title)
    fig.update_yaxes(title="Count")
    return style_fig(fig, height, legend=False)


def residual_hist(resid, height=300) -> go.Figure:
    fig = go.Figure(go.Histogram(x=resid, nbinsx=25, marker=dict(color=ORANGE, line=dict(color="#171430", width=1))))
    fig.add_vline(x=0, line_dash="dash", line_color="#fff")
    fig.update_xaxes(title="Actual − predicted (₹/day)")
    fig.update_yaxes(title="Days")
    return style_fig(fig, height, legend=False)


def heatmap(corr: pd.DataFrame, height=380) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#5aa9ff"], [0.5, "#1b1740"], [1, "#f2679f"]],
                               text=np.round(corr.values, 2), texttemplate="%{text}", hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, height, legend=False)


def missing_bars(q: pd.DataFrame, height=300) -> go.Figure:
    d = q.sort_values("missing_pct")
    fig = go.Figure(go.Bar(x=d["missing_pct"], y=d["column"], orientation="h", marker_color=ORANGE,
                           text=[f"{v:.1f}%" for v in d["missing_pct"]], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Missing values (%)", range=[0, max(5, d["missing_pct"].max() * 1.25)])
    return style_fig(fig, height, legend=False, margin=dict(l=10, r=50, t=10, b=10))


def boxplots(df: pd.DataFrame, cols: list[str], height=320) -> go.Figure:
    fig = make_subplots(rows=1, cols=len(cols), subplot_titles=cols)
    for i, c in enumerate(cols, start=1):
        fig.add_trace(go.Box(y=df[c], name=c, marker_color=[PINK, ORANGE, PURPLE][i % 3], boxpoints="outliers"), row=1, col=i)
    return style_fig(fig, height, legend=False)


def importance_bar(imp: dict, height=300) -> go.Figure:
    s = pd.Series(imp).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=PURPLE))
    fig.update_xaxes(title="Importance")
    return style_fig(fig, height, legend=False, margin=dict(l=10, r=10, t=10, b=10))


def product_forecast_bars(tab: pd.DataFrame, top=10, height=380) -> go.Figure:
    t = tab.dropna(subset=["forecast_total"]).head(top).copy()
    t = t.sort_values("forecast_total")
    fig = go.Figure()
    if "trailing_same_length" in t:
        fig.add_trace(go.Bar(y=t["product"], x=t["trailing_same_length"], orientation="h", name="Last same-length period (actual)", marker_color=PINK))
    fig.add_trace(go.Bar(y=t["product"], x=t["forecast_total"], orientation="h", name="Forecast", marker_color=ORANGE))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title=f"Revenue ({RUPEE})", tickformat="~s", tickprefix=RUPEE)
    fig.update_yaxes(automargin=True)
    return style_fig(fig, height)


def product_trend(piv: pd.DataFrame, products: list[str], height=340) -> go.Figure:
    fig = go.Figure()
    for p in products:
        if p in piv:
            fig.add_trace(go.Scatter(x=piv.index, y=piv[p], mode="lines+markers", name=p))
    fig.update_yaxes(title=f"Monthly sales ({RUPEE})", tickformat="~s", tickprefix=RUPEE)
    fig.update_xaxes(tickformat="%b %Y")
    return style_fig(fig, height)


def pareto(pt: pd.DataFrame, top=25, height=340) -> go.Figure:
    t = pt.head(top)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=t["product"], y=t["revenue"], name="Revenue", marker_color=PINK), secondary_y=False)
    fig.add_trace(go.Scatter(x=t["product"], y=t["cum_share_pct"], name="Cumulative share", mode="lines+markers",
                             line=dict(color=ORANGE, width=2.5)), secondary_y=True)
    fig.update_yaxes(title_text="Cumulative share (%)", range=[0, 105], secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Revenue (₹)", tickformat="~s", secondary_y=False)
    fig.update_xaxes(tickangle=-40)
    return style_fig(fig, height)


def weekday_chart(w: pd.DataFrame, height=320) -> go.Figure:
    return bar_v(w["weekday"].str[:3], w["avg_daily_sales"].round(0), "Average daily sales (₹)", height)


def hour_chart(h: pd.DataFrame, height=320) -> go.Figure:
    return bar_v(h["hour"].astype(str) + ":00", h["sales"].round(0), "Total sales (₹)", height, color=PURPLE)


# --------------------------------------------------------------------------- product performance
_HEAT_SCALE = [(0.0, "#fff1f6"), (0.35, "#f9a8c6"), (0.7, "#d6336c"), (1.0, "#5a0b2d")]   # light = low, dark = high


def product_heatmap(mat: pd.DataFrame, labels: list[str], per_product: bool = False, height: int | None = None) -> go.Figure:
    """Product (Y) x month (X) heat-map. Darker = higher sales. Hover shows the real rupee amount."""
    z = mat.values.astype(float)
    if per_product:                                    # colour each product against its own lowest / highest month
        lo, hi = z.min(axis=1, keepdims=True), z.max(axis=1, keepdims=True)
        zc = np.where(hi > lo, (z - lo) / np.where(hi > lo, hi - lo, 1), 0.0)
        cbar = dict(title="Within the product", tickvals=[0, 1], ticktext=["its lowest", "its highest"], len=0.9)
    else:
        zc = z
        cbar = dict(title="Sales (₹)", tickprefix=RUPEE, tickformat="~s", len=0.9)
    fig = go.Figure(go.Heatmap(
        z=zc, x=labels, y=list(mat.index), customdata=z, colorscale=_HEAT_SCALE, xgap=2, ygap=2, colorbar=cbar,
        hovertemplate="<b>%{y}</b><br>%{x}<br>Sales: ₹%{customdata:,.0f}<extra></extra>",
        texttemplate="%{customdata:~s}" if z.size <= 260 else None, textfont=dict(size=11)))
    fig.update_xaxes(type="category", side="top", categoryorder="array", categoryarray=labels)
    fig.update_yaxes(autorange="reversed", automargin=True, type="category")
    return style_fig(fig, height or max(320, 26 * len(mat) + 130), legend=False, margin=dict(l=10, r=10, t=40, b=10))


def product_month_chart(mat: pd.DataFrame, labels: list[str], kind: str = "Line", show_values: bool = False,
                        fc: dict | None = None, next_label: str | None = None, height: int = 380) -> go.Figure:
    """Monthly sales per product as Line / Bar / Stacked bar / Area. Optional next-month forecast markers
    (diamonds, labelled as forecast) for Line and Bar."""
    fig = go.Figure()
    for i, p in enumerate(mat.index):
        col = COLORWAY[i % len(COLORWAY)]
        y = mat.loc[p].values
        txt = dict(texttemplate="₹%{y:~s}", textposition="top center" if kind == "Line" else "outside") if show_values else {}
        if kind == "Line":
            fig.add_trace(go.Scatter(x=labels, y=y, mode="lines+markers" + ("+text" if show_values else ""), name=p,
                                     line=dict(color=col, width=2.5), marker=dict(size=7), legendgroup=p, **txt))
        elif kind == "Area (stacked)":
            fig.add_trace(go.Scatter(x=labels, y=y, mode="lines", name=p, stackgroup="one", line=dict(color=col, width=1.5), legendgroup=p))
        elif kind == "Area (100% share)":
            fig.add_trace(go.Scatter(x=labels, y=y, mode="lines", name=p, stackgroup="one", groupnorm="percent", line=dict(color=col, width=1.5), legendgroup=p))
        else:
            fig.add_trace(go.Bar(x=labels, y=y, name=p, marker_color=col, legendgroup=p, **txt))
        if fc and next_label and kind in ("Line", "Bar (side by side)") and p in fc and pd.notna(fc[p]):
            xs, ys = ([labels[-1], next_label], [y[-1], fc[p]]) if kind == "Line" else ([next_label], [fc[p]])
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers" if kind == "Line" else "markers", name=f"{p} (forecast)",
                                     legendgroup=p, line=dict(color=col, width=2, dash="dash"),
                                     marker=dict(size=11, symbol="diamond", color=col, line=dict(color="#fff", width=1.5)),
                                     hovertemplate="%{x}<br>Forecast: ₹%{y:,.0f}<extra>" + p + "</extra>"))
    fig.update_layout(barmode="stack" if kind in ("Stacked bar", "100% stacked bar") else "group",
                      barnorm="percent" if kind == "100% stacked bar" else None)
    cats = labels + ([next_label] if fc and next_label and kind in ("Line", "Bar (side by side)") else [])
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=cats)
    if kind in ("100% stacked bar", "Area (100% share)"):
        fig.update_yaxes(title="Share of the month's sales (%)", ticksuffix="%", tickformat=",.0f", rangemode="tozero")
    else:
        fig.update_yaxes(title=f"Monthly sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s", rangemode="tozero")
    return style_fig(fig, height)


def seasonal_index_chart(tab: pd.DataFrame, band_pct: float, height: int = 320) -> go.Figure:
    colors = [GREEN if f == "Above average" else (RED if f == "Below average" else PURPLE) for f in tab["flag"]]
    fig = go.Figure(go.Bar(x=tab["month"], y=tab["index"] * 100, marker_color=colors,
                           text=[f"{v * 100:.0f}" for v in tab["index"]], textposition="outside", cliponaxis=False,
                           customdata=tab["sales"], hovertemplate="%{x}<br>Index: %{y:.0f} (100 = average month)<br>Sales: ₹%{customdata:,.0f}<extra></extra>"))
    fig.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,.5)")
    fig.add_hrect(y0=100 - band_pct, y1=100 + band_pct, fillcolor="rgba(255,255,255,.05)", line_width=0)
    fig.update_yaxes(title="Month index (100 = average month)", rangemode="tozero")
    fig.update_xaxes(type="category")
    return style_fig(fig, height, legend=False)


def abc_chart(abc: pd.DataFrame, a: float, ab: float, height: int = 340) -> go.Figure:
    colmap = {"A": PINK, "B": ORANGE, "C": PURPLE}
    t = abc.head(40)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=t.index, y=t["sales"], marker_color=[colmap.get(c, PURPLE) for c in t["abc"]], name="Sales",
                         hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=t.index, y=t["cum_share_pct"], mode="lines+markers", name="Cumulative share",
                             line=dict(color="#fff", width=2), marker=dict(size=5)), secondary_y=True)
    fig.add_hline(y=a, line_dash="dot", line_color=PINK, secondary_y=True)
    fig.add_hline(y=ab, line_dash="dot", line_color=ORANGE, secondary_y=True)
    fig.update_yaxes(title_text="Cumulative share (%)", range=[0, 105], secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="Sales (₹)", tickformat="~s", secondary_y=False)
    fig.update_xaxes(tickangle=-40)
    return style_fig(fig, height, legend=False)
