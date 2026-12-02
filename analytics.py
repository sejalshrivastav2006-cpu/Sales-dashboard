"""KPIs and aggregations. All functions take the processed (standardised) DataFrame.

KPIs are only returned when the required columns exist (``None`` otherwise) so the
UI can say "not available" instead of inventing a number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# --------------------------------------------------------------------------- formatting
def fmt_inr(x, compact: bool = True, decimals: int = 1) -> str:
    """Indian currency formatting: 1,28,000 -> ₹1.3L ; 1.2 crore -> ₹1.2Cr."""
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(float(x))
    if compact:
        if a >= 1e7:
            return f"{sign}₹{a / 1e7:.{decimals}f}Cr"
        if a >= 1e5:
            return f"{sign}₹{a / 1e5:.{decimals}f}L"
    return f"{sign}₹{_indian_commas(round(a))}"


def _indian_commas(n: int) -> str:
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def safe_growth(curr, prev):
    """Percentage growth; None when the previous value is zero/negative/missing."""
    if curr is None or prev is None or pd.isna(curr) or pd.isna(prev) or prev <= 0:
        return None
    return float((curr - prev) / prev * 100.0)


def fmt_pct(x, signed: bool = True) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.1f}%" if signed else f"{x:.1f}%"


# --------------------------------------------------------------------------- time series
def daily_series(df: pd.DataFrame, missing: str = "zero") -> tuple[pd.Series, dict]:
    """Sum sales per calendar day on a continuous daily index.

    missing: 'zero' (no bills = no sales) | 'interpolate' | 'leave' (NaN).
    Returns (series, info) where info counts the days that had no records.
    """
    s = df.groupby("date")["sales"].sum().sort_index()
    if s.empty:
        return s, {"missing_days": 0, "days": 0}
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    missing_days = int(len(full) - len(s))
    s = s.reindex(full)
    if missing == "zero":
        s = s.fillna(0.0)
    elif missing == "interpolate":
        s = s.interpolate(limit_direction="both")
    s.index.name = "date"
    s.name = "sales"
    return s, {"missing_days": missing_days, "days": len(full), "mode": missing}


def monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue with a flag for months that are not fully covered by the data."""
    if df.empty:
        return pd.DataFrame(columns=["month", "sales", "days_covered", "complete"])
    d = df.copy()
    d["month"] = d["date"].dt.to_period("M")
    g = d.groupby("month").agg(sales=("sales", "sum"), days_covered=("date", "nunique")).reset_index()
    g["days_in_month"] = g["month"].dt.days_in_month
    lo, hi = df["date"].min(), df["date"].max()
    g["complete"] = [
        (m.start_time >= lo.normalize() and m.end_time.normalize() <= hi.normalize())
        for m in g["month"]
    ]
    g["month_start"] = g["month"].dt.to_timestamp()
    g["month_label"] = g["month_start"].dt.strftime("%b %Y")
    g["mom_growth_pct"] = [None] + [safe_growth(g["sales"].iloc[i], g["sales"].iloc[i - 1]) for i in range(1, len(g))]
    return g


def yearly_comparison(df: pd.DataFrame) -> pd.DataFrame | None:
    """Month-by-year pivot (only when data spans more than one calendar year)."""
    if df.empty or df["date"].dt.year.nunique() < 2:
        return None
    d = df.assign(year=df["date"].dt.year, month=df["date"].dt.month)
    return d.pivot_table(index="month", columns="year", values="sales", aggfunc="sum")


def weekday_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Average DAILY revenue per weekday (total / number of such days)."""
    d, _ = daily_series(df)
    t = d.reset_index()
    t["weekday"] = t["date"].dt.day_name()
    g = t.groupby("weekday")["sales"].agg(avg_daily_sales="mean", total_sales="sum", days="count").reindex(WEEKDAYS)
    return g.dropna(how="all").reset_index()


def hourly_sales(df: pd.DataFrame) -> pd.DataFrame | None:
    if "hour" not in df or df["hour"].notna().sum() == 0:
        return None
    g = df.dropna(subset=["hour"]).groupby(df["hour"].astype(int))["sales"].sum().reset_index()
    g.columns = ["hour", "sales"]
    return g


def category_sales(df: pd.DataFrame) -> pd.DataFrame | None:
    if "category" not in df or df["category"].notna().sum() == 0:
        return None
    return df.groupby("category")["sales"].sum().sort_values(ascending=False).reset_index()


def product_table(df: pd.DataFrame) -> pd.DataFrame | None:
    """Revenue, units, number of bills and revenue share per product."""
    if "product" not in df or df["product"].notna().sum() == 0:
        return None
    agg = {"revenue": ("sales", "sum")}
    if "quantity" in df:
        agg["units"] = ("quantity", "sum")
    if "order_id" in df:
        agg["orders"] = ("order_id", "nunique")
    t = df.groupby("product").agg(**agg).sort_values("revenue", ascending=False)
    t["share_pct"] = t["revenue"] / t["revenue"].sum() * 100 if t["revenue"].sum() else np.nan
    t["cum_share_pct"] = t["share_pct"].cumsum()
    return t.reset_index()


def product_monthly(df: pd.DataFrame, value: str = "sales") -> pd.DataFrame | None:
    if "product" not in df:
        return None
    d = df.assign(month=df["date"].dt.to_period("M").dt.to_timestamp())
    return d.pivot_table(index="month", columns="product", values=value, aggfunc="sum", fill_value=0.0)


def daily_features_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Day-level numeric frame for the correlation heatmap (only available columns)."""
    d = df.groupby("date").agg(Revenue=("sales", "sum"))
    if "order_id" in df:
        d["Bills"] = df.groupby("date")["order_id"].nunique()
    if "quantity" in df:
        d["Units"] = df.groupby("date")["quantity"].sum()
    d = d.reset_index()
    d["DayOfWeek"] = d["date"].dt.dayofweek
    d["IsWeekend"] = d["DayOfWeek"].isin([5, 6]).astype(int)
    d["DayOfMonth"] = d["date"].dt.day
    d["Month"] = d["date"].dt.month
    return d.drop(columns="date")


def outlier_summary(df: pd.DataFrame, k: float = 1.5) -> dict:
    out = {}
    def iqr_bounds(x):
        q1, q3 = x.quantile([0.25, 0.75])
        i = q3 - q1
        return q1 - k * i, q3 + k * i
    x = df["sales"].dropna()
    if len(x) >= 8:
        lo, hi = iqr_bounds(x)
        out["line"] = {"low": lo, "high": hi, "count": int(((x < lo) | (x > hi)).sum()), "n": len(x)}
    d, _ = daily_series(df)
    if len(d) >= 8:
        lo, hi = iqr_bounds(d)
        flagged = d[(d < lo) | (d > hi)]
        out["daily"] = {"low": lo, "high": hi, "count": len(flagged), "n": len(d), "days": flagged}
    return out


# --------------------------------------------------------------------------- KPIs
def compute_kpis(df: pd.DataFrame) -> dict:
    """Dynamic KPIs; unavailable ones are None."""
    k: dict = {}
    k["total_sales"] = float(df["sales"].sum())
    d, info = daily_series(df)
    k["days"] = len(d)
    k["avg_daily_sales"] = float(d.mean()) if len(d) else None
    m = monthly_series(df)
    cm = m[m["complete"]] if not m.empty else m
    k["avg_monthly_sales"] = float(cm["sales"].mean()) if len(cm) else (float(m["sales"].mean()) if len(m) else None)
    k["avg_monthly_basis"] = "complete months" if len(cm) else "all months (none complete)"

    # orders / AOV (bill-level: sum lines per bill first -> no double counting)
    if "order_id" in df and df["order_id"].notna().any():
        per_bill = df.groupby("order_id")["sales"].sum()
        k["orders"] = int(per_bill.shape[0])
        k["aov"] = float(per_bill.mean())
    else:
        k["orders"] = None
        k["aov"] = None
    k["units"] = float(df["quantity"].sum()) if "quantity" in df and df["quantity"].notna().any() else None

    pt = product_table(df)
    if pt is not None:
        k["top_revenue_product"] = (pt.iloc[0]["product"], float(pt.iloc[0]["revenue"]), float(pt.iloc[0]["share_pct"]))
        if "units" in pt:
            u = pt.sort_values("units", ascending=False).iloc[0]
            k["best_selling_product"] = (u["product"], float(u["units"]))
        elif "orders" in pt:
            u = pt.sort_values("orders", ascending=False).iloc[0]
            k["best_selling_product"] = (u["product"], float(u["orders"]))
        k["n_products"] = int(len(pt))
    else:
        k["top_revenue_product"] = None
        k["best_selling_product"] = None
        k["n_products"] = None

    if len(cm) >= 1:
        hi, lo = cm.loc[cm["sales"].idxmax()], cm.loc[cm["sales"].idxmin()]
        k["best_month"] = (hi["month_label"], float(hi["sales"]))
        k["worst_month"] = (lo["month_label"], float(lo["sales"]))
    else:
        k["best_month"] = k["worst_month"] = None
    # growth: last complete month vs the one before
    if len(cm) >= 2:
        k["mom_growth"] = safe_growth(cm["sales"].iloc[-1], cm["sales"].iloc[-2])
        k["mom_label"] = f"{cm['month_label'].iloc[-1]} vs {cm['month_label'].iloc[-2]}"
    else:
        k["mom_growth"], k["mom_label"] = None, None
    # growth: this period vs equally long previous period (needs history before the window)
    k["period_growth"] = None
    return k


def period_growth(full_df: pd.DataFrame, start, end) -> float | None:
    """Sales in [start,end] vs the immediately preceding window of equal length (uses unfiltered dates)."""
    span = (end - start).days + 1
    prev_start, prev_end = start - pd.Timedelta(days=span), start - pd.Timedelta(days=1)
    if full_df["date"].min() > prev_start:
        return None
    curr = full_df[(full_df["date"] >= start) & (full_df["date"] <= end)]["sales"].sum()
    prev = full_df[(full_df["date"] >= prev_start) & (full_df["date"] <= prev_end)]["sales"].sum()
    return safe_growth(curr, prev)


def trend_label(cm: pd.DataFrame) -> tuple[str, float | None]:
    """Compare the mean of the last 3 complete months with the 3 before (needs >= 6)."""
    if len(cm) < 6:
        return "insufficient history to call a trend", None
    last, prev = cm["sales"].iloc[-3:].mean(), cm["sales"].iloc[-6:-3].mean()
    g = safe_growth(last, prev)
    if g is None:
        return "no measurable trend", None
    if abs(g) < 3:
        return "roughly flat", g
    return ("trending upward" if g > 0 else "trending downward"), g


def apply_filters(df: pd.DataFrame, start=None, end=None, products=None, payments=None, categories=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["date"] <= pd.Timestamp(end)
    if products and "product" in df:
        m &= df["product"].isin(products)
    if payments and "payment" in df:
        m &= df["payment"].isin(payments)
    if categories and "category" in df:
        m &= df["category"].isin(categories)
    return df[m]
