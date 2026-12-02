"""Product Performance Analysis - pure pandas logic (no Streamlit, so it can be unit-tested).

Design rules
* Nothing is invented: months that have no rows in the data are never added, missing growth
  (previous value zero / absent) is ``NaN`` and shown as "Not enough data".
* Month-based statistics use COMPLETE months only (same definition as ``analytics.monthly_series``).
* Product forecasts are NOT re-implemented here. ``products.forecast_products`` (existing code)
  produces them; this module only turns its output into plain-language trend / stock / status text.
* Every threshold lives in :class:`Rules`, so the UI can expose it and the user can change it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analytics import fmt_inr, safe_growth

NAN = float("nan")


# --------------------------------------------------------------------------- configurable rules
@dataclass
class Rules:
    # product status (traffic light)
    up_pct: float = 5.0            # signal >= +5 %  -> favourable
    down_pct: float = 15.0         # signal <= -15 % -> concern
    # next-month forecast wording
    stable_band_pct: float = 5.0   # |forecast vs recent average| below this -> "Stable"
    # inventory suggestions
    stock_up_pct: float = 10.0     # forecast >= +10 % over recent average -> consider increasing stock
    stock_down_pct: float = 10.0   # forecast <= -10 % under recent average -> review before next order
    # ABC (cumulative share of sales value)
    abc_a: float = 80.0
    abc_ab: float = 95.0
    # seasonality / unusual values
    season_pct: float = 15.0       # month index >= 115 % of the average month -> "above average"
    unusual_z: float = 2.0
    min_share_pct: float = 0.5     # ignore tiny products when hunting for risers / fallers / unusual months


METHOD_PLAIN = {
    "recent_mean": "Average of the last 3 months",
    "all_mean": "Average of all months",
    "damped_trend": "Recent level, with the trend continued gently",
    "none": "Not forecast",
}


def _g(curr, prev) -> float:
    """safe_growth that returns NaN instead of None."""
    v = safe_growth(curr, prev)
    return NAN if v is None else float(v)


# --------------------------------------------------------------------------- months & matrices
def month_table(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """One row per calendar month that actually HAS rows (never invents months).

    Columns: period, complete, name ('Oct 2025'), label ('Mar 2026*' when the month is only partly covered).
    Second return value: calendar months inside the covered span that have no rows at all (data gaps).
    """
    if df.empty:
        return pd.DataFrame(columns=["period", "complete", "name", "label"]), []
    lo, hi = df["date"].min().normalize(), df["date"].max().normalize()
    periods = sorted(df["date"].dt.to_period("M").unique())
    rows = []
    for p in periods:
        complete = bool(p.start_time >= lo and p.end_time.normalize() <= hi)
        rows.append({"period": p, "complete": complete, "name": p.strftime("%b %Y"),
                     "label": p.strftime("%b %Y") + ("" if complete else "*")})
    have = set(periods)
    gaps = [p for p in pd.period_range(periods[0], periods[-1], freq="M") if p not in have]
    return pd.DataFrame(rows), gaps


def monthly_matrix(df: pd.DataFrame, periods: list, value: str = "sales") -> pd.DataFrame:
    """Product x month matrix (columns = the given Periods, in that order). 0 = a product had no bills that month."""
    d = df[df["date"].dt.to_period("M").isin(periods)]
    if d.empty:
        return pd.DataFrame(columns=periods, dtype=float)
    d = d.assign(month=d["date"].dt.to_period("M"))
    m = d.pivot_table(index="product", columns="month", values=value, aggfunc="sum", fill_value=0.0)
    return m.reindex(columns=periods, fill_value=0.0).astype(float)


def with_totals(mat: pd.DataFrame, total_row: bool = True) -> pd.DataFrame:
    """Add a 'Total' column (and optionally a 'Total' row). Does not modify the input."""
    out = mat.copy()
    out["Total"] = out.sum(axis=1)
    if total_row and len(out):
        out.loc["Total (all shown)"] = out.sum(axis=0)
    return out


# --------------------------------------------------------------------------- per-product statistics
def product_stats(mat: pd.DataFrame, complete: set, grand_total: float | None) -> pd.DataFrame:
    """Per product: sales, share, best/worst month, last-vs-previous month, 3-vs-3 month trend.

    ``grand_total`` is the sales of ALL products in the period (so 'contribution' is not inflated
    when only a few products are selected). Month-based figures use complete months only.
    """
    cols = [c for c in mat.columns if c in complete]
    rows = []
    for p, r in mat.iterrows():
        total = float(r.sum())
        y = mat.loc[p, cols].astype(float).values if cols else np.array([])
        d = {"product": p, "sales": total,
             "share_pct": (total / grand_total * 100) if grand_total and grand_total > 0 else NAN,
             "active_months": int((y > 0).sum()), "n_complete": len(cols),
             "best_month": None, "best_value": NAN, "worst_month": None, "worst_value": NAN,
             "last_label": None, "prev_label": None, "last": NAN, "prev": NAN, "mom_pct": NAN, "trend_pct": NAN}
        if len(y) >= 2 and y.sum() > 0:
            hi, lo = int(np.argmax(y)), int(np.argmin(y))
            d.update(best_month=cols[hi].strftime("%b %Y"), best_value=float(y[hi]),
                     worst_month=cols[lo].strftime("%b %Y"), worst_value=float(y[lo]))
        if len(y) >= 2:
            d.update(last_label=cols[-1].strftime("%b %Y"), prev_label=cols[-2].strftime("%b %Y"),
                     last=float(y[-1]), prev=float(y[-2]), mom_pct=_g(y[-1], y[-2]))
        if len(y) >= 6:
            d["trend_pct"] = _g(y[-3:].sum(), y[-6:-3].sum())
        rows.append(d)
    if not rows:
        return pd.DataFrame(columns=["sales"]).rename_axis("product")
    return pd.DataFrame(rows).set_index("product")


def arrow(pct, digits: int = 1) -> str:
    """Plain-language growth indicator. NaN -> 'Not enough data'."""
    if pct is None or pd.isna(pct):
        return "Not enough data"
    if round(float(pct), digits) == 0:
        return f"► {0:.{digits}f}%"
    return f"🟢 ▲ {pct:+.{digits}f}%" if pct > 0 else f"🔴 ▼ {pct:+.{digits}f}%"


# --------------------------------------------------------------------------- traffic-light status
STATUS_LABEL = {"green": "🟢 Favourable", "yellow": "🟡 Monitor", "red": "🔴 Concern", "grey": "⚪ Not enough data"}


def product_status(trend_pct, fc_pct, active_months: int, rules: Rules) -> tuple[str, str]:
    """(colour, reason). Based on the product's OWN movement - never on how small its sales are.

    Signals: last-3-vs-previous-3 complete months, and next-month forecast vs the last-3-month average.
    red    = any signal <= -down_pct   (declined significantly / forecast points to a drop)
    green  = no red signal and any signal >= +up_pct
    yellow = everything else (stable, or mixed within the thresholds)
    grey   = fewer than 3 active months or no usable signal
    """
    if active_months < 3:
        return "grey", "Sold in fewer than 3 of the complete months analysed - too little history to judge."
    sig = []
    if trend_pct is not None and not pd.isna(trend_pct):
        sig.append(("last 3 months vs the 3 before", float(trend_pct)))
    if fc_pct is not None and not pd.isna(fc_pct):
        sig.append(("next-month forecast vs recent average", float(fc_pct)))
    if not sig:
        return "grey", "Not enough history for a trend or a forecast."
    worst = min(sig, key=lambda s: s[1])
    best = max(sig, key=lambda s: s[1])
    if worst[1] <= -rules.down_pct:
        return "red", f"{worst[0].capitalize()}: {worst[1]:+.0f}% (limit -{rules.down_pct:.0f}%)."
    if best[1] >= rules.up_pct:
        return "green", f"{best[0].capitalize()}: {best[1]:+.0f}%."
    return "yellow", "Sales are roughly stable - keep an eye on them."


# --------------------------------------------------------------------------- ABC classification
def abc_classify(totals: pd.Series, a: float = 80.0, ab: float = 95.0) -> pd.DataFrame:
    """ABC by cumulative share of sales value.

    Products are sorted by sales (highest first). A product is class A when the cumulative share
    BEFORE it is still under ``a`` % (so the product that crosses the line stays in A), class B while
    that share is under ``ab`` %, otherwise C. It is not "20 % of products = A".
    """
    t = pd.to_numeric(totals, errors="coerce").fillna(0.0).clip(lower=0.0)
    s = t.sort_values(ascending=False, kind="mergesort")
    out = pd.DataFrame({"sales": s})
    grand = float(s.sum())
    if grand <= 0:
        out["share_pct"], out["cum_share_pct"], out["abc"] = NAN, NAN, "n/a"
        return out.rename_axis("product")
    out["share_pct"] = s / grand * 100
    out["cum_share_pct"] = out["share_pct"].cumsum()
    before = out["cum_share_pct"] - out["share_pct"]
    out["abc"] = np.where(before < a - 1e-9, "A", np.where(before < ab - 1e-9, "B", "C"))
    return out.rename_axis("product")


# --------------------------------------------------------------------------- forecast -> plain language
def build_forecast_table(res: dict | None, cmat: pd.DataFrame, rules: Rules) -> pd.DataFrame | None:
    """Turn ``products.forecast_products(df, 1, 'sales')`` into a product table with trend + stock text.

    ``cmat`` is the complete-month matrix (months x products) from ``products.complete_month_matrix`` for the
    SAME data. The comparison baseline is the mean of the last 3 complete months. Returns None when the
    existing forecaster could not run (too little history) - nothing is fabricated in that case.
    """
    if not res or not res.get("available"):
        return None
    tab = res["table"].set_index("product")
    base3 = cmat.iloc[-3:].mean() if len(cmat) >= 3 else pd.Series(dtype=float)
    last = cmat.iloc[-1] if len(cmat) else pd.Series(dtype=float)
    rows = []
    for p, r in tab.iterrows():
        f = float(r["forecast_total"]) if pd.notna(r["forecast_total"]) else NAN
        b = float(base3.get(p, NAN))
        pct = _g(f, b) if not np.isnan(f) else NAN
        conf = str(r["confidence"])
        if np.isnan(f):
            trend = "Not forecast"
        elif np.isnan(pct):
            trend = "Not enough data"
        elif pct > rules.stable_band_pct:
            trend = f"▲ Up {pct:+.0f}%"
        elif pct < -rules.stable_band_pct:
            trend = f"▼ Down {pct:+.0f}%"
        else:
            trend = f"► Stable {pct:+.0f}%"
        method = METHOD_PLAIN.get(str(r["method"]), str(r["method"]))
        if np.isnan(f):
            why = "Sold in fewer than 3 months, so no forecast is made for this product."
        else:
            why = (f"{method} (chosen by back-testing on past months). Confidence: {conf}. "
                   f"Expected {fmt_inr(f)} vs {fmt_inr(b) if not np.isnan(b) else 'n/a'} average of the last 3 months.")
        advice, kind = stock_advice(f, pct, conf, rules)
        rows.append({"product": p, "forecast": f, "last_month": float(last.get(p, NAN)), "avg_3m": b, "fc_pct": pct,
                     "trend": trend, "method": method, "confidence": conf, "why": why,
                     "advice": advice, "advice_kind": kind})
    out = pd.DataFrame(rows).set_index("product")
    out.attrs["month"] = res["months"][0]
    out.attrs["backtest_months"] = res.get("backtest_months")
    return out


def stock_advice(forecast, fc_pct, confidence: str, rules: Rules) -> tuple[str, str]:
    """Sales-based stock suggestion + kind ('up' | 'keep' | 'review' | 'na'). Rules are in :class:`Rules`."""
    if forecast is None or pd.isna(forecast) or fc_pct is None or pd.isna(fc_pct):
        return "Not enough data for a suggestion.", "na"
    if str(confidence).startswith("Low"):
        return "Maintain current stock (history is too thin to suggest a change).", "keep"
    if fc_pct >= rules.stock_up_pct:
        return "Consider increasing stock.", "up"
    if fc_pct <= -rules.stock_down_pct:
        return "Review stock levels before placing the next order.", "review"
    return "Maintain current stock.", "keep"


# --------------------------------------------------------------------------- seasonality
def seasonal_overall(total_by_month: pd.Series, complete: set, rules: Rules) -> dict | None:
    """Month index = month sales / average complete-month sales. Repeats are checked only with >= 24 months."""
    s = total_by_month[[p for p in total_by_month.index if p in complete]].astype(float)
    n = len(s)
    if n < 2 or s.mean() <= 0:
        return None
    idx = s / s.mean()
    hi, lo = 1 + rules.season_pct / 100, 1 - rules.season_pct / 100
    flag = np.where(idx >= hi, "Above average", np.where(idx <= lo, "Below average", "Normal"))
    tab = pd.DataFrame({"month": [p.strftime("%b %Y") for p in s.index], "sales": s.values,
                        "index": idx.values, "flag": flag})
    repeated = []
    if n >= 24:
        cal = pd.DataFrame({"m": [p.month for p in s.index], "above": (idx >= hi).values, "year": [p.year for p in s.index]})
        for m, g in cal.groupby("m"):
            if g.loc[g["above"], "year"].nunique() >= 2:
                repeated.append(pd.Period(year=2000, month=int(m), freq="M").strftime("%B"))
    return {"table": tab, "n": n, "can_confirm": n >= 24, "repeated": repeated}


def product_peaks(mat: pd.DataFrame, complete: set) -> pd.DataFrame:
    """Strongest / weakest complete month per product relative to its own average (needs >= 6 complete months)."""
    cols = [c for c in mat.columns if c in complete]
    rows = []
    if len(cols) >= 6:
        for p, r in mat[cols].iterrows():
            y = r.values.astype(float)
            if y.mean() <= 0:
                continue
            i, j = int(np.argmax(y)), int(np.argmin(y))
            rows.append({"product": p, "peak_month": cols[i].strftime("%b %Y"), "peak_index": y[i] / y.mean(),
                         "low_month": cols[j].strftime("%b %Y"), "low_index": y[j] / y.mean(), "avg_month": float(y.mean())})
    return pd.DataFrame(rows, columns=["product", "peak_month", "peak_index", "low_month", "low_index", "avg_month"])


def festival_effect(total_by_month: pd.Series, complete: set, chosen: list) -> dict | None:
    """Average sales in months the USER marked as festival/wedding season vs the other complete months.
    A comparison only - it cannot prove the festival caused the difference."""
    s = total_by_month[[p for p in total_by_month.index if p in complete]].astype(float)
    pick = s[s.index.isin(chosen)]
    rest = s[~s.index.isin(chosen)]
    if len(pick) < 1 or len(rest) < 2 or rest.mean() <= 0:
        return None
    return {"picked_avg": float(pick.mean()), "other_avg": float(rest.mean()),
            "diff_pct": float((pick.mean() - rest.mean()) / rest.mean() * 100), "n_picked": len(pick), "n_other": len(rest)}


# --------------------------------------------------------------------------- quick business insights
def quick_insights(mat: pd.DataFrame, stats: pd.DataFrame, complete: set, rules: Rules) -> list[tuple[str, str, str]]:
    """Plain-language findings (icon, colour, text) computed ONLY from the given data. No HTML in the text."""
    GREEN, RED, ORANGE, PURPLE = "#1f9e7e", "#e5484d", "#d9873a", "#6e6af0"
    out: list[tuple[str, str, str]] = []
    if mat.empty or stats.empty or float(mat.values.sum()) <= 0:
        return out
    cols = [c for c in mat.columns if c in complete]
    sold = stats[stats["sales"] > 0].sort_values("sales", ascending=False)

    if len(sold):
        t = sold.iloc[0]
        share = f" ({t['share_pct']:.0f}% of all sales)" if pd.notna(t["share_pct"]) else ""
        out.append(("star", ORANGE, f"{sold.index[0]} is the highest-selling product: {fmt_inr(t['sales'])} in the selected months{share}."))
    if len(sold) >= 2:
        w = sold.iloc[-1]
        out.append(("box", PURPLE, f"{sold.index[-1]} is the lowest-selling of the products shown ({fmt_inr(w['sales'])})."))
    nz = int((stats["sales"] <= 0).sum())
    if nz:
        out.append(("info", PURPLE, f"{nz} of the selected product(s) had no sales in these months."))

    total_m = mat[cols].sum(axis=0) if cols else pd.Series(dtype=float)
    if len(total_m) >= 2:
        hi, lo = total_m.idxmax(), total_m.idxmin()
        out.append(("calendar", PURPLE, f"{hi.strftime('%B %Y')} was the strongest month ({fmt_inr(total_m[hi])}); "
                                        f"{lo.strftime('%B %Y')} was the weakest ({fmt_inr(total_m[lo])})."))
        g = _g(total_m.iloc[-1], total_m.iloc[-2])
        lab_l, lab_p = total_m.index[-1].strftime("%b %Y"), total_m.index[-2].strftime("%b %Y")
        if np.isnan(g):
            out.append(("info", PURPLE, f"There were no sales in {lab_p}, so growth for {lab_l} cannot be calculated."))
        else:
            out.append(("trend", GREEN if g >= 0 else RED,
                        f"Sales of the products shown {'rose' if g >= 0 else 'fell'} {abs(g):.1f}% in {lab_l} compared with {lab_p} "
                        f"({fmt_inr(total_m.iloc[-2])} to {fmt_inr(total_m.iloc[-1])})."))
    else:
        out.append(("info", PURPLE, "Only one complete month is available, so month-to-month comparisons are not possible yet."))

    for p in list(sold.index[:3]):
        r = stats.loc[p]
        if r["best_month"]:
            out.append(("star", ORANGE, f"{p} recorded its highest sales in {r['best_month']} at {fmt_inr(r['best_value'])}."))

    big = stats[(stats["share_pct"].fillna(0) >= rules.min_share_pct) & (stats["prev"] > 0)].dropna(subset=["mom_pct"])
    if len(big):
        up, dn = big.loc[big["mom_pct"].idxmax()], big.loc[big["mom_pct"].idxmin()]
        if up["mom_pct"] > 0:
            out.append(("trend", GREEN, f"{up.name} sales rose {up['mom_pct']:.0f}% in {up['last_label']} compared with {up['prev_label']} "
                                        f"({fmt_inr(up['prev'])} to {fmt_inr(up['last'])})."))
        if dn["mom_pct"] < 0:
            out.append(("trend", RED, f"{dn.name} sales fell {abs(dn['mom_pct']):.0f}% in {dn['last_label']} compared with {dn['prev_label']} "
                                      f"({fmt_inr(dn['prev'])} to {fmt_inr(dn['last'])})."))

    tr = stats["trend_pct"].dropna()
    if len(tr):
        rising, falling = int((tr >= rules.stable_band_pct).sum()), int((tr <= -rules.stable_band_pct).sum())
        out.append(("trend", PURPLE, f"Over the last 3 months vs the 3 before: {rising} product(s) are selling more, {falling} are selling less, "
                                     f"{len(tr) - rising - falling} are about the same."))

    if len(sold) >= 3 and sold["share_pct"].notna().all():
        out.append(("box", ORANGE, f"The top 3 of these products contribute {sold['share_pct'].head(3).sum():.0f}% of all sales."))

    if len(cols) >= 6:
        cand = []
        for p in stats.index[stats["share_pct"].fillna(0) >= rules.min_share_pct]:
            y = mat.loc[p, cols].astype(float).values
            if (y > 0).sum() < 6 or y.std() == 0:
                continue
            z = (y - y.mean()) / y.std()
            i = int(np.argmax(np.abs(z)))
            if abs(z[i]) >= rules.unusual_z:
                cand.append((abs(z[i]), p, cols[i].strftime("%b %Y"), y[i], y.mean()))
        for _, p, m, v, mean in sorted(cand, reverse=True)[:3]:
            diff = (v - mean) / mean * 100
            out.append(("alert", RED if diff < 0 else ORANGE,
                        f"Unusual: {p} sold {fmt_inr(v)} in {m}, {abs(diff):.0f}% {'above' if diff > 0 else 'below'} its usual month "
                        f"({fmt_inr(mean)}). Worth checking why."))
    return out
