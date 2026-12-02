"""Product-level monthly demand forecasting.

Per product we have at most ~12-24 monthly points, so heavy ML would simply overfit.
For each product we back-test three transparent methods on the most recent complete
months and use the one with the lowest MAE:

* ``recent_mean``   - mean of the last 3 complete months
* ``all_mean``      - mean of all complete months
* ``damped_trend``  - linear trend over all months, damped (50 %) and floored at 0

Products with too little history or mostly-zero months are flagged ``Low`` confidence
and use ``all_mean`` only. Nothing is forecast for products with < 3 active months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analytics import safe_growth

METHODS = ("recent_mean", "all_mean", "damped_trend")


def _predict(method: str, y: np.ndarray, h: int) -> np.ndarray:
    if method == "recent_mean":
        return np.full(h, y[-3:].mean())
    if method == "all_mean":
        return np.full(h, y.mean())
    x = np.arange(len(y))
    if len(y) < 3:
        return np.full(h, y.mean())
    slope, intercept = np.polyfit(x, y, 1)
    steps = np.arange(1, h + 1)
    pred = y[-3:].mean() + 0.5 * slope * steps       # damped: only half the slope is extrapolated
    return np.clip(pred, 0, None)


def complete_month_matrix(df: pd.DataFrame, value: str = "sales") -> tuple[pd.DataFrame, list]:
    """Product x month matrix of COMPLETE months only (+ notes about excluded partial months)."""
    notes = []
    lo, hi = df["date"].min().normalize(), df["date"].max().normalize()
    d = df.assign(month=df["date"].dt.to_period("M"))
    pivot = d.pivot_table(index="month", columns="product", values=value, aggfunc="sum", fill_value=0.0).sort_index()
    keep = []
    for m in pivot.index:
        full = m.start_time >= lo and m.end_time.normalize() <= hi
        if full:
            keep.append(m)
        else:
            notes.append(f"{m.strftime('%b %Y')} is only partly covered by the data and was excluded from product models.")
    return pivot.loc[keep], notes


def forecast_products(df: pd.DataFrame, months: int = 3, value: str = "sales", backtest_months: int = 3,
                      min_products_rows: int = 1) -> dict:
    """Forecast monthly revenue (or units) per product for the next ``months`` months.

    Returns {'available': bool, 'table': DataFrame, 'monthly': long DataFrame, 'notes': [...]}.
    """
    if "product" not in df or df["product"].notna().sum() == 0:
        return {"available": False, "reason": "No product column is mapped, so product-level forecasts cannot be made.",
                "fix": "Map a product/item column in the Data Upload page (or upload data that contains one)."}
    if value == "quantity" and "quantity" not in df:
        return {"available": False, "reason": "No quantity column is mapped.", "fix": "Map a quantity column or use revenue."}
    col = "sales" if value == "sales" else "quantity"
    mat, notes = complete_month_matrix(df, col)
    n_m = len(mat)
    if n_m < 6:
        return {"available": False,
                "reason": f"Only {n_m} complete month(s) of data; product forecasts need at least 6.",
                "fix": "Provide at least 6 (ideally 12+) months of product-level sales.", "notes": notes}
    last_m = mat.index[-1]
    fut = [last_m + i for i in range(1, months + 1)]
    bt = min(backtest_months, max(1, n_m // 4))
    rows, long = [], []
    for prod in mat.columns:
        y = mat[prod].values.astype(float)
        active = int((y > 0).sum())
        if active < 3:
            rows.append({"product": prod, "history_total": float(y.sum()), "active_months": active, "method": "none",
                         "backtest_mae": np.nan, "forecast_total": np.nan, "confidence": "Not forecast (<3 active months)"})
            continue
        low_conf = active < 6 or (y > 0).mean() < 0.6
        if low_conf:
            best, best_mae = "all_mean", np.nan
        else:
            tr, te = y[:-bt], y[-bt:]
            errs = {m: float(np.mean(np.abs(te - _predict(m, tr, bt)))) for m in METHODS}
            best = min(errs, key=errs.get)
            best_mae = errs[best]
        pred = _predict(best, y, months)
        trailing = y[-months:].sum() if n_m >= months else np.nan
        for m, v in zip(fut, pred):
            long.append({"month": m.to_timestamp(), "product": prod, "forecast": float(v)})
        rows.append({"product": prod, "history_total": float(y.sum()), "active_months": active, "method": best,
                     "backtest_mae": best_mae, "forecast_total": float(pred.sum()),
                     "trailing_same_length": float(trailing) if trailing == trailing else np.nan,
                     "change_vs_trailing_pct": safe_growth(pred.sum(), trailing) if trailing == trailing else None,
                     "confidence": "Low (sparse history)" if low_conf else "Medium"})
    tab = pd.DataFrame(rows)
    fcol = tab["forecast_total"]
    tab = tab.sort_values("forecast_total", ascending=False, na_position="last").reset_index(drop=True)
    tab["forecast_share_pct"] = tab["forecast_total"] / fcol.sum() * 100 if fcol.sum() else np.nan
    notes.append("Product forecasts are independent per product; their sum can differ from the total-sales forecast "
                 "because the two use different models.")
    return {"available": True, "table": tab, "monthly": pd.DataFrame(long), "notes": notes,
            "months": [m.strftime("%b %Y") for m in fut], "value": value, "n_history_months": n_m, "backtest_months": bt}


def growth_comparison(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame | None:
    """Last 3 complete months vs the 3 before, per product (historical growth, NOT a forecast)."""
    if "product" not in df:
        return None
    mat, _ = complete_month_matrix(df)
    if len(mat) < 6:
        return None
    last, prev = mat.iloc[-3:].sum(), mat.iloc[-6:-3].sum()
    t = pd.DataFrame({"product": mat.columns, "last_3m": last.values, "prev_3m": prev.values})
    t["growth_pct"] = [safe_growth(a, b) for a, b in zip(t["last_3m"], t["prev_3m"])]
    return t.sort_values("last_3m", ascending=False).head(top_n).reset_index(drop=True)
