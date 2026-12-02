"""Chart-type chooser used on every page.

Each helper takes real data plus a ``kind`` string and returns a Plotly figure, so any chart in the app
can offer several views of the SAME numbers. Nothing here changes the data - only how it is drawn.

Shapes covered
    time series   (month / day / hour on X)        -> TS_KINDS
    categories    (product / weekday / category)   -> CAT_KINDS
    distribution  (one list of numbers)            -> DIST_KINDS
    actual vs predicted (daily test period)        -> AVP_KINDS
    model metrics (one row per model)              -> METRIC_KINDS
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .theme import BLUE, COLORWAY, GREEN, ORANGE, PINK, PURPLE, RED, style_fig

RUPEE = "₹"

TS_KINDS = ["Line", "Line + markers", "Bar", "Area", "Step line", "Lollipop", "Bar + trend line"]
CAT_KINDS = ["Bar (horizontal)", "Bar (vertical)", "Donut", "Pie", "Treemap", "Lollipop", "Funnel", "Radar"]
CAT_KINDS_NO_SHARE = ["Bar (horizontal)", "Bar (vertical)", "Lollipop", "Radar"]   # when values are not parts of a whole
DIST_KINDS = ["Histogram", "Box plot", "Violin", "Cumulative (ECDF)", "Density curve"]
AVP_KINDS = ["Line", "Area", "Bars", "Scatter (actual vs predicted)", "Error over time"]
METRIC_KINDS = ["Grouped bars", "Horizontal bars", "Lollipop", "Radar", "Heat table"]
FC_KINDS = ["Line with band", "Bars with error bars", "Area with band", "Table-style dots"]


# ------------------------------------------------------------------------------------------------ UI
def pick(label: str, options: list[str], key: str, default: int = 0, col=None) -> str:
    """A compact 'Chart type' selector. ``col`` lets a page place it inside a column."""
    host = col if col is not None else st
    return host.selectbox(label, options, index=min(default, len(options) - 1), key=key)


def toolbar(key: str, options: list[str], default: int = 0, values_toggle: bool = True) -> tuple[str, bool]:
    """Chart type + 'Show values' checkbox on one row. Returns (kind, show_values)."""
    c1, c2, _ = st.columns([1.4, 1, 2.2])
    kind = pick("Chart type", options, f"{key}_kind", default, c1)
    show = c2.checkbox("Show values", False, key=f"{key}_vals") if values_toggle else False
    return kind, show


# ------------------------------------------------------------------------------------------------ helpers
def _fmt(v, money=True) -> str:
    try:
        return f"{RUPEE if money else ''}{float(v):,.0f}"
    except (TypeError, ValueError):
        return str(v)


def _short(v, money=True) -> str:
    """Compact label: 12.5k / 1.3L style numbers for chart text."""
    try:
        a = abs(float(v))
    except (TypeError, ValueError):
        return str(v)
    pre = RUPEE if money else ""
    if a >= 1e7:
        return f"{pre}{v / 1e7:.1f}Cr"
    if a >= 1e5:
        return f"{pre}{v / 1e5:.1f}L"
    if a >= 1e3:
        return f"{pre}{v / 1e3:.1f}k"
    return f"{pre}{v:,.0f}"


def _axis(fig, ytitle, money=True, tozero=True):
    fig.update_yaxes(title=ytitle, tickprefix=RUPEE if money else "", tickformat="~s", rangemode="tozero" if tozero else "normal")
    return fig


def _trend_y(x, y):
    """Straight-line fit over the points (index-based, so it works for dates and labels alike)."""
    yy = np.asarray(y, float)
    ok = ~np.isnan(yy)
    if ok.sum() < 3:
        return None
    t = np.arange(len(yy))
    a, b = np.polyfit(t[ok], yy[ok], 1)
    return a * t + b


# ------------------------------------------------------------------------------------------------ time series
def time_series(x, y, kind: str = "Line", name: str = "Sales", ytitle: str = "Sales (₹)", show_values: bool = False,
                color: str = PINK, height: int = 340, money: bool = True, tickformat: str | None = None,
                hollow_mask=None) -> go.Figure:
    """One series over time. ``hollow_mask`` (bool list) draws those points hollow (partial months)."""
    x = list(x)
    y = np.asarray(list(y), float)
    txt = [_short(v, money) for v in y] if show_values else None
    hover = "%{x}<br>" + name + ": " + (RUPEE if money else "") + "%{y:,.0f}<extra></extra>"
    fig = go.Figure()
    mode_txt = "+text" if show_values else ""
    tpos = "top center"
    if kind in ("Line", "Line + markers"):
        fig.add_trace(go.Scatter(x=x, y=y, mode=("lines+markers" if kind == "Line + markers" or len(x) <= 40 else "lines") + mode_txt, name=name,
                                 line=dict(color=color, width=3), marker=dict(size=7, color=color), text=txt, textposition=tpos, hovertemplate=hover))
    elif kind == "Bar":
        fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=color, text=txt, textposition="outside", cliponaxis=False, hovertemplate=hover))
    elif kind == "Area":
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines" + mode_txt, name=name, fill="tozeroy", fillcolor="rgba(242,103,159,.25)",
                                 line=dict(color=color, width=2.5), text=txt, textposition=tpos, hovertemplate=hover))
    elif kind == "Step line":
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines" + mode_txt, name=name, line=dict(color=color, width=3, shape="hv"),
                                 text=txt, textposition=tpos, hovertemplate=hover))
    elif kind == "Lollipop":
        xs, ys = [], []
        for a, b in zip(x, y):
            xs += [a, a, None]
            ys += [0, b, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(255,255,255,.35)", width=2), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers" + mode_txt, name=name, marker=dict(size=11, color=color, line=dict(color="#fff", width=1.5)),
                                 text=txt, textposition=tpos, hovertemplate=hover))
    elif kind == "Bar + trend line":
        fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=color, text=txt, textposition="outside", cliponaxis=False, hovertemplate=hover))
        ty = _trend_y(x, y)
        if ty is not None:
            fig.add_trace(go.Scatter(x=x, y=ty, mode="lines", name="Trend (straight-line fit)", line=dict(color=ORANGE, width=3, dash="dash"), hoverinfo="skip"))
    else:
        raise ValueError(f"Unknown time-series chart kind: {kind}")
    if hollow_mask is not None and any(hollow_mask) and kind not in ("Bar", "Bar + trend line"):
        hx = [a for a, m in zip(x, hollow_mask) if m]
        hy = [b for b, m in zip(y, hollow_mask) if m]
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="markers", name="Partial month", marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(color=color, width=2))))
    _axis(fig, ytitle, money)
    if tickformat:
        fig.update_xaxes(tickformat=tickformat)
    return style_fig(fig, height, legend=kind == "Bar + trend line" or bool(hollow_mask is not None and any(hollow_mask)))


def multi_series(piv: pd.DataFrame, kind: str = "Line", ytitle: str = "Sales (₹)", height: int = 340, money: bool = True,
                 tickformat: str | None = None, show_values: bool = False) -> go.Figure:
    """Several columns over a shared X index (yearly comparison, product trend...)."""
    fig = go.Figure()
    for i, c in enumerate(piv.columns):
        col = COLORWAY[i % len(COLORWAY)]
        y = piv[c].values
        txt = [_short(v, money) for v in y] if show_values else None
        if kind in ("Line", "Line + markers"):
            fig.add_trace(go.Scatter(x=piv.index, y=y, mode="lines+markers", name=str(c), line=dict(color=col, width=2.5), text=txt))
        elif kind == "Bar (grouped)":
            fig.add_trace(go.Bar(x=piv.index, y=y, name=str(c), marker_color=col, text=txt, textposition="outside"))
        elif kind == "Bar (stacked)":
            fig.add_trace(go.Bar(x=piv.index, y=y, name=str(c), marker_color=col))
        elif kind == "Area (stacked)":
            fig.add_trace(go.Scatter(x=piv.index, y=y, mode="lines", name=str(c), stackgroup="one", line=dict(color=col, width=1.5)))
        elif kind == "Area (100% share)":
            fig.add_trace(go.Scatter(x=piv.index, y=y, mode="lines", name=str(c), stackgroup="one", groupnorm="percent", line=dict(color=col, width=1.5)))
        elif kind == "Step line":
            fig.add_trace(go.Scatter(x=piv.index, y=y, mode="lines", name=str(c), line=dict(color=col, width=2.5, shape="hv")))
        else:
            raise ValueError(f"Unknown multi-series chart kind: {kind}")
    fig.update_layout(barmode="stack" if kind == "Bar (stacked)" else "group")
    _axis(fig, "Share of total (%)" if kind == "Area (100% share)" else ytitle, money and kind != "Area (100% share)")
    if tickformat:
        fig.update_xaxes(tickformat=tickformat)
    return style_fig(fig, height)


MULTI_KINDS = ["Line", "Bar (grouped)", "Bar (stacked)", "Area (stacked)", "Area (100% share)", "Step line"]


# ------------------------------------------------------------------------------------------------ categories
def category(labels, values, kind: str = "Bar (horizontal)", xtitle: str = "Revenue (₹)", show_values: bool = True,
             height: int = 380, money: bool = True, color: str = PINK, highlight_max: bool = False, share_whole: bool = True) -> go.Figure:
    """Labelled values -> bar / donut / pie / treemap / lollipop / funnel / radar."""
    labels = [str(l) for l in labels]
    vals = np.asarray(list(values), float)
    order = np.argsort(vals)[::-1] if kind in ("Donut", "Pie", "Treemap", "Funnel") else np.arange(len(vals))
    labels = [labels[i] for i in order]
    vals = vals[order]
    txt = [_short(v, money) for v in vals] if show_values else None
    pre = RUPEE if money else ""
    cols = [color] * len(vals)
    if highlight_max and len(vals) and not np.all(np.isnan(vals)):
        cols[int(np.nanargmax(vals))] = ORANGE
    fig = go.Figure()
    if kind == "Bar (horizontal)":
        o = np.argsort(vals)
        fig.add_trace(go.Bar(x=vals[o], y=[labels[i] for i in o], orientation="h", marker_color=[cols[i] for i in o],
                             text=[txt[i] for i in o] if txt else None, textposition="outside", cliponaxis=False,
                             hovertemplate="%{y}<br>" + pre + "%{x:,.0f}<extra></extra>"))
        fig.update_xaxes(title=xtitle, tickformat="~s")
        fig.update_yaxes(automargin=True, title=None)
        return style_fig(fig, height, legend=False, margin=dict(l=10, r=60, t=10, b=10))
    if kind == "Bar (vertical)":
        fig.add_trace(go.Bar(x=labels, y=vals, marker_color=cols, text=txt, textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}<br>" + pre + "%{y:,.0f}<extra></extra>"))
        fig.update_yaxes(title=xtitle, rangemode="tozero", tickformat="~s")
        fig.update_xaxes(tickangle=-35 if len(labels) > 6 else 0, type="category", categoryorder="array", categoryarray=labels)
        return style_fig(fig, height, legend=False)
    if kind in ("Donut", "Pie"):
        fig.add_trace(go.Pie(labels=labels, values=np.clip(vals, 0, None), hole=0.6 if kind == "Donut" else 0, sort=False,
                             marker=dict(colors=COLORWAY * 4, line=dict(color="#171430", width=2)),
                             textinfo="percent" if show_values else "none",
                             hovertemplate="%{label}<br>" + pre + "%{value:,.0f} (%{percent})<extra></extra>"))
        return style_fig(fig, height, legend=True, margin=dict(l=0, r=0, t=10, b=0))
    if kind == "Treemap":
        fig.add_trace(go.Treemap(labels=labels, parents=[""] * len(labels), values=np.clip(vals, 0, None),
                                 marker=dict(colors=(COLORWAY * 4)[: len(labels)]), textinfo="label+percent root" if show_values else "label",
                                 hovertemplate="%{label}<br>" + pre + "%{value:,.0f}<extra></extra>"))
        return style_fig(fig, height, legend=False, margin=dict(l=0, r=0, t=10, b=0))
    if kind == "Lollipop":
        o = np.argsort(vals)
        lab_o, val_o = [labels[i] for i in o], vals[o]
        xs, ys = [], []
        for l, v in zip(lab_o, val_o):
            xs += [0, v, None]
            ys += [l, l, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(255,255,255,.35)", width=2), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=val_o, y=lab_o, mode="markers" + ("+text" if show_values else ""), marker=dict(size=12, color=color, line=dict(color="#fff", width=1.5)),
                                 text=[_short(v, money) for v in val_o] if show_values else None, textposition="middle right",
                                 hovertemplate="%{y}<br>" + pre + "%{x:,.0f}<extra></extra>"))
        fig.update_xaxes(title=xtitle, tickformat="~s", rangemode="tozero")
        fig.update_yaxes(automargin=True, type="category", categoryorder="array", categoryarray=lab_o)
        return style_fig(fig, height, legend=False, margin=dict(l=10, r=60, t=10, b=10))
    if kind == "Funnel":
        fig.add_trace(go.Funnel(y=labels, x=np.clip(vals, 0, None), marker=dict(color=(COLORWAY * 4)[: len(labels)]),
                                textinfo="value+percent initial" if show_values else "none"))
        return style_fig(fig, height, legend=False, margin=dict(l=10, r=10, t=10, b=10))
    if kind == "Radar":
        if len(labels) < 3:
            return category(labels, vals, "Bar (vertical)", xtitle, show_values, height, money, color)
        fig.add_trace(go.Scatterpolar(r=list(vals) + [vals[0]], theta=labels + [labels[0]], fill="toself", fillcolor="rgba(242,103,159,.25)",
                                      line=dict(color=color, width=2.5), name="Value"))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor="rgba(255,255,255,.12)", tickformat="~s", rangemode="tozero"),
                                     angularaxis=dict(gridcolor="rgba(255,255,255,.12)")))
        return style_fig(fig, height, legend=False, margin=dict(l=40, r=40, t=30, b=30))
    raise ValueError(f"Unknown category chart kind: {kind}")


def pareto_options(pt: pd.DataFrame, kind: str, top: int = 25, height: int = 340) -> go.Figure:
    """Revenue concentration: Pareto (bars+line), Cumulative line, Treemap, Donut (top N + others)."""
    t = pt.head(top)
    if kind == "Pareto (bars + cumulative %)":
        from .charts import pareto
        return pareto(pt, top, height)
    if kind == "Cumulative share line":
        fig = go.Figure(go.Scatter(x=list(range(1, len(t) + 1)), y=t["cum_share_pct"], mode="lines+markers", line=dict(color=ORANGE, width=3),
                                   text=t["product"], hovertemplate="Top %{x}: %{text}<br>Cumulative %{y:.1f}%<extra></extra>"))
        fig.add_hline(y=80, line_dash="dot", line_color="rgba(255,255,255,.5)", annotation_text="80%")
        fig.update_xaxes(title="Number of products (best first)", dtick=1 if len(t) <= 20 else None)
        fig.update_yaxes(title="Cumulative share of revenue (%)", range=[0, 105])
        return style_fig(fig, height, legend=False)
    rest = float(pt["revenue"].sum() - t["revenue"].sum())
    labels = list(t["product"]) + (["Others"] if rest > 0 else [])
    vals = list(t["revenue"]) + ([rest] if rest > 0 else [])
    return category(labels, vals, "Treemap" if kind == "Treemap" else "Donut", height=height)


PARETO_KINDS = ["Pareto (bars + cumulative %)", "Cumulative share line", "Treemap", "Donut"]


# ------------------------------------------------------------------------------------------------ distribution
def distribution(x: pd.Series, title: str, kind: str = "Histogram", nbins: int = 40, height: int = 300) -> go.Figure:
    x = pd.Series(x).dropna().astype(float)
    fig = go.Figure()
    if kind == "Histogram":
        fig.add_trace(go.Histogram(x=x, nbinsx=nbins, marker=dict(color=PURPLE, line=dict(color="#171430", width=1))))
        fig.update_xaxes(title=title)
        fig.update_yaxes(title="Count")
    elif kind == "Box plot":
        fig.add_trace(go.Box(x=x, name="", marker_color=PINK, boxpoints="outliers", boxmean=True))
        fig.update_xaxes(title=title)
    elif kind == "Violin":
        fig.add_trace(go.Violin(x=x, name="", line_color=PINK, fillcolor="rgba(242,103,159,.25)", box_visible=True, meanline_visible=True))
        fig.update_xaxes(title=title)
    elif kind == "Cumulative (ECDF)":
        xs = np.sort(x.values)
        fig.add_trace(go.Scatter(x=xs, y=np.arange(1, len(xs) + 1) / max(len(xs), 1) * 100, mode="lines", line=dict(color=ORANGE, width=3, shape="hv")))
        fig.update_xaxes(title=title)
        fig.update_yaxes(title="% of values at or below", range=[0, 102])
    elif kind == "Density curve":
        if len(x) < 5 or x.nunique() < 2:          # a curve needs spread; otherwise show the plain histogram instead of an empty chart
            return distribution(x, title, "Histogram", nbins, height)
        from scipy.stats import gaussian_kde      # scikit-learn depends on scipy, so it is always present
        grid = np.linspace(x.min(), x.max(), 200)
        dens = gaussian_kde(x.values)(grid)
        fig.add_trace(go.Scatter(x=grid, y=dens, mode="lines", fill="tozeroy", fillcolor="rgba(110,106,240,.25)", line=dict(color=PURPLE, width=3)))
        fig.update_xaxes(title=title)
        fig.update_yaxes(title="Density")
    else:
        raise ValueError(f"Unknown distribution kind: {kind}")
    return style_fig(fig, height, legend=False)


# ------------------------------------------------------------------------------------------------ actual vs predicted
def actual_vs_pred_options(h: pd.DataFrame, models: list[str], kind: str, train_tail: pd.Series | None = None, height: int = 380) -> go.Figure:
    from .charts import actual_vs_pred, scatter_actual_pred
    if kind == "Line":
        return actual_vs_pred(h, models, height, train_tail)
    fig = go.Figure()
    cols = [ORANGE, PURPLE, GREEN, BLUE, "#f7d154"]
    if kind == "Area":
        fig.add_trace(go.Scatter(x=h["date"], y=h["actual"], name="Actual (test)", mode="lines", fill="tozeroy", fillcolor="rgba(242,103,159,.2)", line=dict(color=PINK, width=2.5)))
        for i, m in enumerate(models):
            if m in h:
                fig.add_trace(go.Scatter(x=h["date"], y=h[m], name=m, mode="lines", line=dict(color=cols[i % 5], width=2)))
    elif kind == "Bars":
        fig.add_trace(go.Bar(x=h["date"], y=h["actual"], name="Actual (test)", marker_color=PINK))
        for i, m in enumerate(models):
            if m in h:
                fig.add_trace(go.Bar(x=h["date"], y=h[m], name=m, marker_color=cols[i % 5]))
        fig.update_layout(barmode="group")
    elif kind == "Scatter (actual vs predicted)":
        if not models:
            return style_fig(fig, height)
        for i, m in enumerate(models):
            if m in h:
                fig.add_trace(go.Scatter(x=h["actual"], y=h[m], mode="markers", name=m, marker=dict(color=cols[i % 5], size=7, opacity=.75)))
        lim = float(max(h["actual"].max(), *(h[m].max() for m in models if m in h))) * 1.05
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect prediction", line=dict(color="#fff", dash="dash", width=1)))
        fig.update_xaxes(title="Actual (₹)", tickformat="~s")
        fig.update_yaxes(title="Predicted (₹)", tickformat="~s")
        return style_fig(fig, height)
    elif kind == "Error over time":
        for i, m in enumerate(models):
            if m in h:
                fig.add_trace(go.Bar(x=h["date"], y=h["actual"] - h[m], name=f"{m}: actual − predicted", marker_color=cols[i % 5]))
        fig.add_hline(y=0, line_color="#fff", line_dash="dash")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Error (₹/day)", tickformat="~s")
        return style_fig(fig, height)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    fig.update_yaxes(title=f"Daily sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    return style_fig(fig, height)


# ------------------------------------------------------------------------------------------------ model metrics
def _short_model(s: str) -> str:
    return (s.replace(" (lags + calendar)", " +lags").replace(" (calendar)", " +cal").replace("Linear Regression", "Linear Reg.")
             .replace(" (baseline)", "").replace("Holt-Winters (weekly seasonality)", "Holt-Winters"))


def model_metrics(metrics: pd.DataFrame, kind: str = "Grouped bars", height: int = 340) -> go.Figure:
    from .charts import model_comparison
    t = (metrics[metrics["Role"] == "Candidate"] if "Role" in metrics else metrics).copy()
    t["Model"] = t["Model"].map(_short_model)
    if kind == "Grouped bars":
        return model_comparison(metrics, height)
    fig = go.Figure()
    if kind == "Horizontal bars":
        fig.add_trace(go.Bar(y=t["Model"], x=t["MAE"], orientation="h", name="MAE (₹)", marker_color=PINK))
        fig.add_trace(go.Bar(y=t["Model"], x=t["RMSE"], orientation="h", name="RMSE (₹)", marker_color=ORANGE))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Error (₹ per day) - lower is better", tickformat="~s")
        fig.update_yaxes(automargin=True)
    elif kind == "Lollipop":
        s = t.sort_values("MAE", ascending=False)
        xs, ys = [], []
        for m, v in zip(s["Model"], s["MAE"]):
            xs += [0, v, None]
            ys += [m, m, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(255,255,255,.35)", width=2), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=s["MAE"], y=s["Model"], mode="markers+text", name="MAE", text=[f"₹{v:,.0f}" for v in s["MAE"]], textposition="middle right",
                                 marker=dict(size=12, color=PINK, line=dict(color="#fff", width=1.5))))
        fig.update_xaxes(title="MAE (₹ per day) - lower is better", tickformat="~s", rangemode="tozero")
        fig.update_yaxes(automargin=True, type="category", categoryorder="array", categoryarray=list(s["Model"]))
        return style_fig(fig, height, legend=False, margin=dict(l=10, r=60, t=10, b=10))
    elif kind == "Radar":
        if len(t) < 3:
            return model_comparison(metrics, height)
        # each metric scaled 0..1 where 1 = best (lowest error / highest R2) so the biggest shape is the best model
        def inv(s):
            r = s.max() - s.min()
            return (s.max() - s) / r if r > 0 else s * 0 + 1
        r2 = t["R2"]
        r2s = (r2 - r2.min()) / (r2.max() - r2.min()) if r2.max() > r2.min() else r2 * 0 + 1
        axes = ["Low MAE", "Low RMSE", "High R²"]
        for i, (_, row) in enumerate(t.iterrows()):
            vals = [inv(t["MAE"]).loc[row.name], inv(t["RMSE"]).loc[row.name], r2s.loc[row.name]]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=axes + axes[:1], name=row["Model"], fill="toself", opacity=.55,
                                          line=dict(color=COLORWAY[i % len(COLORWAY)])))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 1], gridcolor="rgba(255,255,255,.12)", showticklabels=False)))
        return style_fig(fig, height + 40)
    elif kind == "Heat table":
        cols = [c for c in ("MAE", "RMSE", "R2") if c in t]
        z = t[cols].copy()
        zn = z.copy()
        for c in cols:   # 1 = best in every column
            r = z[c].max() - z[c].min()
            zn[c] = ((z[c].max() - z[c]) / r if c != "R2" else (z[c] - z[c].min()) / r) if r > 0 else 1.0
        fig.add_trace(go.Heatmap(z=zn.values, x=cols, y=t["Model"], customdata=z.values, colorscale=[[0, "#3a1a44"], [1, "#f2679f"]], showscale=False,
                                 texttemplate="%{customdata:,.2f}", hovertemplate="%{y}<br>%{x}: %{customdata:,.3f}<extra></extra>", xgap=2, ygap=2))
        fig.update_yaxes(autorange="reversed", automargin=True)
        fig.update_xaxes(side="top")
        return style_fig(fig, max(260, 36 * len(t) + 90), legend=False)
    else:
        raise ValueError(f"Unknown metric kind: {kind}")
    return style_fig(fig, height)


# ------------------------------------------------------------------------------------------------ forecast views
def monthly_forecast_options(m_hist: pd.DataFrame, mf: pd.DataFrame, kind: str, height: int = 380, level: float = 0.8) -> go.Figure:
    from .charts import monthly_forecast_bars, monthly_trend
    if kind == "Bars with error bars":
        return monthly_forecast_bars(m_hist, mf, height, level)
    if kind in ("Line with band", "Area with band"):
        fig = monthly_trend(m_hist[m_hist["complete"]].tail(12), mf, height)
        if kind == "Area with band":
            for tr in fig.data:
                if getattr(tr, "name", "") == "Actual sales":
                    tr.update(fill="tozeroy", fillcolor="rgba(242,103,159,.18)")
        return fig
    # "Table-style dots": dumbbell between lower and upper with the forecast as a dot
    fig = go.Figure()
    xs = [m for m in mf["month"]]
    for x, lo, hi in zip(xs, mf["lower"], mf["upper"]):
        fig.add_trace(go.Scatter(x=[x, x], y=[lo, hi], mode="lines", line=dict(color="rgba(255,255,255,.5)", width=4), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xs, y=mf["forecast_total"], mode="markers+text", name="Forecast", text=[_short(v) for v in mf["forecast_total"]], textposition="middle right",
                             marker=dict(size=13, color=ORANGE, line=dict(color="#fff", width=1.5))))
    full = m_hist[m_hist["complete"]].tail(12)
    fig.add_trace(go.Scatter(x=full["month_start"], y=full["sales"], mode="markers", name="Actual", marker=dict(size=10, color=PINK)))
    fig.update_yaxes(title=f"Monthly sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    fig.update_xaxes(tickformat="%b %Y")
    return style_fig(fig, height)


def daily_forecast_options(hist: pd.Series, fc: pd.DataFrame, kind: str, days_hist: int = 60, height: int = 380, level: float = 0.8) -> go.Figure:
    from .charts import forecast_chart
    if kind in ("Line with band", "Table-style dots"):
        return forecast_chart(hist, fc, days_hist, height, level)
    tail = hist.iloc[-days_hist:]
    fig = go.Figure()
    if kind == "Bars with error bars":
        fig.add_trace(go.Bar(x=tail.index, y=tail.values, name="Actual", marker_color=PINK))
        fig.add_trace(go.Bar(x=fc["date"], y=fc["forecast"], name="Forecast", marker_color=ORANGE,
                             error_y=dict(type="data", symmetric=False, array=(fc["upper"] - fc["forecast"]).clip(lower=0),
                                          arrayminus=(fc["forecast"] - fc["lower"]).clip(lower=0), color="rgba(255,255,255,.7)", thickness=1)))
    else:  # Area with band
        fig.add_trace(go.Scatter(x=tail.index, y=tail.values, name="Actual", mode="lines", fill="tozeroy", fillcolor="rgba(242,103,159,.2)", line=dict(color=PINK, width=2)))
        fig.add_trace(go.Scatter(x=list(fc["date"]) + list(fc["date"])[::-1], y=list(fc["upper"]) + list(fc["lower"])[::-1], fill="toself",
                                 fillcolor="rgba(245,155,69,.18)", line=dict(width=0), hoverinfo="skip", name=f"{int(level * 100)}% interval"))
        fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], name="Forecast", mode="lines", line=dict(color=ORANGE, width=3, dash="dash")))
    fig.update_yaxes(title=f"Daily sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s", rangemode="tozero")
    return style_fig(fig, height)


def backtest_options(bt: pd.DataFrame, kind: str, height: int = 320) -> go.Figure:
    from .charts import backtest_bars
    if kind == "Grouped bars":
        return backtest_bars(bt, height)
    fig = go.Figure()
    if kind == "Lines":
        fig.add_trace(go.Scatter(x=bt["month_label"], y=bt["actual"], name="Actual", mode="lines+markers", line=dict(color=PINK, width=3)))
        fig.add_trace(go.Scatter(x=bt["month_label"], y=bt["predicted"], name="Predicted", mode="lines+markers", line=dict(color=ORANGE, width=3, dash="dash")))
    elif kind == "Error % bars":
        e = bt["error_pct"].astype(float)
        fig.add_trace(go.Bar(x=bt["month_label"], y=e, marker_color=[GREEN if abs(v) <= 10 else (ORANGE if abs(v) <= 25 else RED) for v in e],
                             text=[f"{v:+.1f}%" for v in e], textposition="outside", cliponaxis=False))
        fig.add_hline(y=0, line_color="#fff", line_dash="dash")
        fig.update_yaxes(title="Error % (predicted vs actual)")
        return style_fig(fig, height, legend=False)
    else:   # Scatter
        fig.add_trace(go.Scatter(x=bt["actual"], y=bt["predicted"], mode="markers+text", text=bt["month_label"], textposition="top center",
                                 marker=dict(size=12, color=PINK)))
        lim = float(max(bt["actual"].max(), bt["predicted"].max())) * 1.08
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color="#fff", dash="dash", width=1), name="Perfect"))
        fig.update_xaxes(title="Actual (₹)", tickformat="~s")
        fig.update_yaxes(title="Predicted (₹)", tickformat="~s")
        return style_fig(fig, height, legend=False)
    fig.update_yaxes(title=f"Sales ({RUPEE})", tickprefix=RUPEE, tickformat="~s")
    return style_fig(fig, height)


BACKTEST_KINDS = ["Grouped bars", "Lines", "Error % bars", "Scatter"]


# ------------------------------------------------------------------------------------------------ misc
def missing_options(q: pd.DataFrame, kind: str, height: int = 300) -> go.Figure:
    from .charts import missing_bars
    if kind == "Bars":
        return missing_bars(q, height)
    d = q.sort_values("missing_pct", ascending=False)
    cat_kind = {"Lollipop": "Lollipop", "Donut": "Donut", "Treemap": "Treemap"}[kind]
    d = d[d["missing_pct"] > 0] if (d["missing_pct"] > 0).any() else d
    return category(d["column"], d["missing_pct"], cat_kind, "Missing values (%)", True, height, money=False, color=ORANGE)


MISSING_KINDS = ["Bars", "Lollipop", "Donut", "Treemap"]


def importance_options(imp: dict, kind: str, height: int = 300) -> go.Figure:
    from .charts import importance_bar
    if kind == "Bars":
        return importance_bar(imp, height)
    s = pd.Series(imp).sort_values(ascending=False)
    return category(s.index, s.values, {"Lollipop": "Lollipop", "Donut": "Donut", "Radar": "Radar", "Treemap": "Treemap"}[kind],
                    "Importance", True, height, money=False, color=PURPLE)


IMPORTANCE_KINDS = ["Bars", "Lollipop", "Donut", "Treemap", "Radar"]


def corr_options(corr: pd.DataFrame, kind: str, height: int = 380) -> go.Figure:
    from .charts import heatmap
    if kind == "Heatmap":
        return heatmap(corr, height)
    # strongest pairs (ignoring the diagonal and mirrored duplicates)
    cols = list(corr.columns)
    rows = [(f"{cols[i]} × {cols[j]}", float(corr.iloc[i, j])) for i in range(len(cols)) for j in range(i + 1, len(cols)) if pd.notna(corr.iloc[i, j])]
    rows.sort(key=lambda r: abs(r[1]), reverse=True)
    rows = rows[:15]
    if not rows:
        return style_fig(go.Figure(), height)
    lab, val = zip(*rows)
    o = np.argsort(np.abs(val))
    fig = go.Figure(go.Bar(x=[val[i] for i in o], y=[lab[i] for i in o], orientation="h",
                           marker_color=[PINK if val[i] >= 0 else BLUE for i in o], text=[f"{val[i]:+.2f}" for i in o], textposition="outside", cliponaxis=False))
    fig.update_xaxes(title="Correlation (−1 … +1)", range=[-1.1, 1.1])
    fig.update_yaxes(automargin=True)
    return style_fig(fig, max(300, 26 * len(rows) + 80), legend=False, margin=dict(l=10, r=40, t=10, b=10))


CORR_KINDS = ["Heatmap", "Strongest pairs (bars)"]


# ------------------------------------------------------------------------------------------------ ordered categories (weekday / hour / month name)
ORDERED_KINDS = ["Bar (vertical)", "Line + markers", "Area", "Lollipop", "Radar", "Donut", "Bar (horizontal)"]


def ordered(labels, values, kind: str = "Bar (vertical)", ytitle: str = "Sales (₹)", show_values: bool = True, height: int = 320,
            money: bool = True, color: str = PINK) -> go.Figure:
    """Values with a natural order (Mon..Sun, 0..23h). Keeps that order for line/area/bar views."""
    labels = [str(l) for l in labels]
    if kind in ("Line + markers", "Area"):
        fig = time_series(labels, values, kind, "Value", ytitle, show_values, color, height, money)
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels)
        return fig
    return category(labels, values, kind, ytitle, show_values, height, money, color, highlight_max=(kind == "Bar (vertical)"))


# ------------------------------------------------------------------------------------------------ daily trend
DAILY_KINDS = ["Line + 7-day average", "Line", "Bars", "Area", "Weekly totals (bars)", "Calendar heat-map"]


def daily_options(d: pd.Series, kind: str, window: int = 7, height: int = 330) -> go.Figure:
    from .charts import daily_trend
    if kind == "Line + 7-day average":
        return daily_trend(d, window, height)
    if kind == "Line":
        return time_series(d.index, d.values, "Line", "Daily sales", "Sales (₹)", False, PINK, height, tickformat="%d %b")
    if kind == "Bars":
        return time_series(d.index, d.values, "Bar", "Daily sales", "Sales (₹)", False, PINK, height, tickformat="%d %b")
    if kind == "Area":
        return time_series(d.index, d.values, "Area", "Daily sales", "Sales (₹)", False, PINK, height, tickformat="%d %b")
    if kind == "Weekly totals (bars)":
        w = d.resample("W-SUN").sum()
        cnt = d.resample("W-SUN").count()
        fig = time_series(w.index, w.values, "Bar + trend line", "Weekly total", "Weekly sales (₹)", False, PINK, height, tickformat="%d %b")
        if len(cnt) and cnt.iloc[0] < 7:
            fig.update_layout(title=dict(text="First/last week may be partly covered", font=dict(size=11)))
        return fig
    # calendar heat-map: week (Y) x weekday (X)
    df = d.rename("v").to_frame()
    df["week"] = df.index.to_period("W-SUN").start_time
    df["dow"] = df.index.dayofweek
    piv = df.pivot_table(index="week", columns="dow", values="v", aggfunc="sum")
    piv = piv.reindex(columns=range(7))
    fig = go.Figure(go.Heatmap(z=piv.values, x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=[f"{w:%d %b}" for w in piv.index],
                               colorscale=[[0, "#fff1f6"], [0.35, "#f9a8c6"], [0.7, "#d6336c"], [1, "#5a0b2d"]], xgap=2, ygap=2,
                               hovertemplate="Week of %{y}<br>%{x}: ₹%{z:,.0f}<extra></extra>", colorbar=dict(title="₹", tickformat="~s")))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(side="top")
    return style_fig(fig, max(height, 18 * len(piv) + 100), legend=False)


# ------------------------------------------------------------------------------------------------ growth comparison (products)
GROWTH_KINDS = ["Grouped bars (last vs previous 3 months)", "Growth % bars", "Dumbbell", "Lollipop (growth %)"]


def growth_options(g: pd.DataFrame, kind: str, height: int = 360) -> go.Figure:
    d = g.copy()
    fig = go.Figure()
    if kind.startswith("Grouped"):
        d = d.sort_values("last_3m")
        fig.add_trace(go.Bar(y=d["product"], x=d["prev_3m"], orientation="h", name="Previous 3 months", marker_color=PURPLE))
        fig.add_trace(go.Bar(y=d["product"], x=d["last_3m"], orientation="h", name="Last 3 months", marker_color=PINK))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Sales (₹)", tickformat="~s", tickprefix=RUPEE)
        fig.update_yaxes(automargin=True)
    elif kind == "Dumbbell":
        d = d.sort_values("last_3m")
        for p, a, b in zip(d["product"], d["prev_3m"], d["last_3m"]):
            fig.add_trace(go.Scatter(x=[a, b], y=[p, p], mode="lines", line=dict(color="rgba(255,255,255,.4)", width=3), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=d["prev_3m"], y=d["product"], mode="markers", name="Previous 3 months", marker=dict(size=11, color=PURPLE)))
        fig.add_trace(go.Scatter(x=d["last_3m"], y=d["product"], mode="markers", name="Last 3 months", marker=dict(size=11, color=PINK)))
        fig.update_xaxes(title="Sales (₹)", tickformat="~s", tickprefix=RUPEE)
        fig.update_yaxes(automargin=True, type="category", categoryorder="array", categoryarray=list(d["product"]))
    else:
        d = d.dropna(subset=["growth_pct"]).sort_values("growth_pct")
        colors = [GREEN if v >= 0 else RED for v in d["growth_pct"]]
        if kind.startswith("Lollipop"):
            xs, ys = [], []
            for p, v in zip(d["product"], d["growth_pct"]):
                xs += [0, v, None]
                ys += [p, p, None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(255,255,255,.35)", width=2), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=d["growth_pct"], y=d["product"], mode="markers+text", marker=dict(size=12, color=colors, line=dict(color="#fff", width=1.5)),
                                     text=[f"{v:+.0f}%" for v in d["growth_pct"]], textposition="middle right", showlegend=False))
            fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(d["product"]))
        else:
            fig.add_trace(go.Bar(y=d["product"], x=d["growth_pct"], orientation="h", marker_color=colors,
                                 text=[f"{v:+.0f}%" for v in d["growth_pct"]], textposition="outside", cliponaxis=False))
        fig.add_vline(x=0, line_color="#fff", line_dash="dot")
        fig.update_xaxes(title="Growth (%)  -  history, not a forecast")
        fig.update_yaxes(automargin=True)
        return style_fig(fig, height, legend=False, margin=dict(l=10, r=50, t=10, b=10))
    return style_fig(fig, height)


# ------------------------------------------------------------------------------------------------ product forecast
PRODUCT_FC_KINDS = ["Grouped bars (forecast vs last period)", "Forecast bars only", "Change % bars", "Dumbbell", "Share of forecast (donut)", "Share of forecast (treemap)"]


def product_forecast_options(tab: pd.DataFrame, kind: str, top: int = 10, height: int = 380, basis: str = "Revenue") -> go.Figure:
    from .charts import product_forecast_bars
    t = tab.dropna(subset=["forecast_total"]).head(top).copy()
    money = basis == "Revenue"
    if kind.startswith("Grouped"):
        return product_forecast_bars(tab, top, height)
    if kind == "Forecast bars only":
        return category(t["product"], t["forecast_total"], "Bar (horizontal)", f"Forecast {basis.lower()}", True, height, money, ORANGE)
    if kind.startswith("Share") and "donut" in kind:
        return category(t["product"], t["forecast_total"], "Donut", height=height, money=money)
    if kind.startswith("Share"):
        return category(t["product"], t["forecast_total"], "Treemap", height=height, money=money)
    if "trailing_same_length" not in t:
        return category(t["product"], t["forecast_total"], "Bar (horizontal)", f"Forecast {basis.lower()}", True, height, money, ORANGE)
    fig = go.Figure()
    if kind == "Change % bars":
        d = t.dropna(subset=["change_vs_trailing_pct"]).sort_values("change_vs_trailing_pct")
        fig.add_trace(go.Bar(y=d["product"], x=d["change_vs_trailing_pct"], orientation="h", marker_color=[GREEN if v >= 0 else RED for v in d["change_vs_trailing_pct"]],
                             text=[f"{v:+.0f}%" for v in d["change_vs_trailing_pct"]], textposition="outside", cliponaxis=False))
        fig.add_vline(x=0, line_color="#fff", line_dash="dot")
        fig.update_xaxes(title="Forecast vs the last same-length period (%)")
        fig.update_yaxes(automargin=True)
        return style_fig(fig, height, legend=False, margin=dict(l=10, r=50, t=10, b=10))
    d = t.sort_values("forecast_total")     # Dumbbell
    for p, a, b in zip(d["product"], d["trailing_same_length"], d["forecast_total"]):
        fig.add_trace(go.Scatter(x=[a, b], y=[p, p], mode="lines", line=dict(color="rgba(255,255,255,.4)", width=3), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d["trailing_same_length"], y=d["product"], mode="markers", name="Last same-length period (actual)", marker=dict(size=11, color=PINK)))
    fig.add_trace(go.Scatter(x=d["forecast_total"], y=d["product"], mode="markers", name="Forecast", marker=dict(size=11, color=ORANGE, symbol="diamond")))
    fig.update_xaxes(title=f"{basis} ({RUPEE if money else 'units'})", tickformat="~s")
    fig.update_yaxes(automargin=True, type="category", categoryorder="array", categoryarray=list(d["product"]))
    return style_fig(fig, height)


# ------------------------------------------------------------------------------------------------ seasonality / ABC
SEASON_KINDS = ["Bars (vs average)", "Line (index)", "Radar", "Heat strip"]


def seasonal_options(tab: pd.DataFrame, band_pct: float, kind: str, height: int = 320) -> go.Figure:
    from .charts import seasonal_index_chart
    if kind.startswith("Bars"):
        return seasonal_index_chart(tab, band_pct, height)
    idx = (tab["index"] * 100).round(1)
    if kind.startswith("Line"):
        fig = go.Figure(go.Scatter(x=tab["month"], y=idx, mode="lines+markers+text", text=[f"{v:.0f}" for v in idx], textposition="top center",
                                   line=dict(color=PINK, width=3), marker=dict(size=9)))
        fig.add_hline(y=100, line_dash="dot", line_color="rgba(255,255,255,.5)")
        fig.add_hrect(y0=100 - band_pct, y1=100 + band_pct, fillcolor="rgba(255,255,255,.05)", line_width=0)
        fig.update_yaxes(title="Month index (100 = average month)")
        fig.update_xaxes(type="category")
        return style_fig(fig, height, legend=False)
    if kind == "Radar":
        return category(tab["month"], idx, "Radar", "Index", True, height + 40, money=False)
    fig = go.Figure(go.Heatmap(z=[list(idx)], x=list(tab["month"]), y=["Index"], colorscale=[[0, "#3a1a44"], [0.5, "#1b1740"], [1, "#f2679f"]], zmid=100,
                               texttemplate="%{z:.0f}", showscale=False, xgap=3))
    fig.update_xaxes(type="category")
    return style_fig(fig, 170, legend=False)


ABC_KINDS = ["Pareto bars (coloured A/B/C)", "Donut by class", "Treemap by class", "Bars by class"]


def abc_options(abc: pd.DataFrame, a: float, ab: float, kind: str, height: int = 340) -> go.Figure:
    from .charts import abc_chart
    if kind.startswith("Pareto"):
        return abc_chart(abc, a, ab, height)
    by = abc.groupby("abc")["sales"].sum().reindex(["A", "B", "C"]).dropna()
    n = abc.groupby("abc").size().reindex(by.index)
    labels = [f"Class {c} ({int(n[c])} products)" for c in by.index]
    if kind.startswith("Donut"):
        return category(labels, by.values, "Donut", height=height)
    if kind.startswith("Treemap"):
        return category(labels, by.values, "Treemap", height=height)
    return category(labels, by.values, "Bar (vertical)", "Sales (₹)", True, height)
