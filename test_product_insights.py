"""Unit tests for the Product Performance logic. Run:  python -m pytest -q tests/test_product_insights.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import prep, products  # noqa: E402
from src import product_insights as pi  # noqa: E402
from src.loaders import load_file  # noqa: E402

R = pi.Rules()


@pytest.fixture(scope="module")
def sales():
    raw = load_file("kirana_sales_clean.csv", (ROOT / "data" / "kirana_sales_clean.csv").read_bytes()).tables["Data"]
    return prep.standardize(raw, prep.detect_columns(raw), prep.PrepOptions()).df


def _frame(rows):
    return pd.DataFrame(rows, columns=["date", "product", "sales"]).assign(date=lambda d: pd.to_datetime(d["date"]))


# ---------------------------------------------------------------- months / matrix
def test_month_table_never_invents_months():
    df = _frame([("2025-01-01", "A", 10), ("2025-01-31", "A", 5), ("2025-04-01", "A", 7), ("2025-04-30", "A", 1)])
    mt, gaps = pi.month_table(df)
    assert list(mt["name"]) == ["Jan 2025", "Apr 2025"]          # Feb/Mar are not added
    assert [g.strftime("%b") for g in gaps] == ["Feb", "Mar"]    # but reported as gaps
    assert mt["complete"].all()


def test_partial_months_are_flagged():
    df = _frame([("2025-01-10", "A", 1), ("2025-02-01", "A", 1), ("2025-02-28", "A", 1), ("2025-03-05", "A", 1)])
    mt, _ = pi.month_table(df)
    assert list(mt["complete"]) == [False, True, False]
    assert list(mt["label"]) == ["Jan 2025*", "Feb 2025", "Mar 2025*"]


def test_pivot_total_matches_data(sales):
    mt, _ = pi.month_table(sales)
    m = pi.monthly_matrix(sales, list(mt["period"]))
    assert m.shape == (sales["product"].nunique(), 12)
    assert abs(m.values.sum() - sales["sales"].sum()) < 0.01
    w = pi.with_totals(m)
    assert abs(w.loc["Total (all shown)", "Total"] - sales["sales"].sum()) < 0.01
    assert "Total" not in m.columns                              # input untouched


# ---------------------------------------------------------------- growth / stats
def test_zero_previous_month_is_not_a_percentage():
    assert np.isnan(pi._g(100, 0))
    assert pi.arrow(np.nan) == "Not enough data"
    assert pi.arrow(12.34).startswith("🟢 ▲ +12.3")
    assert pi.arrow(-8).startswith("🔴 ▼ -8.0")


def test_product_stats_handles_sparse_and_short_history():
    p = [pd.Period(f"2025-{m:02d}", "M") for m in range(1, 5)]
    mat = pd.DataFrame([[0, 0, 0, 50], [10, 20, 30, 40]], index=["new", "old"], columns=p)
    st = pi.product_stats(mat, set(p), grand_total=float(mat.values.sum()))
    assert np.isnan(st.loc["new", "mom_pct"])                        # previous month = 0 -> no percentage
    assert st.loc["old", "mom_pct"] == pytest.approx(33.333, abs=0.01)
    assert np.isnan(st.loc["old", "trend_pct"])                      # < 6 complete months
    assert st.loc["old", "best_month"] == "Apr 2025" and st.loc["old", "worst_month"] == "Jan 2025"
    assert st["share_pct"].sum() == pytest.approx(100)


# ---------------------------------------------------------------- ABC
def test_abc_uses_cumulative_share_not_20_percent_rule():
    s = pd.Series({"a": 50, "b": 30, "c": 10, "d": 5, "e": 5})
    out = pi.abc_classify(s, 80, 95)
    assert list(out["abc"]) == ["A", "A", "B", "B", "C"]
    assert out["cum_share_pct"].iloc[-1] == pytest.approx(100)


def test_abc_boundary_crossing_product_stays_in_A_and_zero_total():
    out = pi.abc_classify(pd.Series({"a": 90, "b": 10}), 80, 95)
    assert list(out["abc"]) == ["A", "B"]                            # 'a' alone crosses 80 -> still A
    z = pi.abc_classify(pd.Series({"a": 0, "b": np.nan}))
    assert (z["abc"] == "n/a").all()


# ---------------------------------------------------------------- status / stock
def test_status_is_relative_not_size_based():
    assert pi.product_status(-30, np.nan, 10, R)[0] == "red"
    assert pi.product_status(2, 1, 10, R)[0] == "yellow"             # small stable product is not red
    assert pi.product_status(12, 1, 10, R)[0] == "green"
    assert pi.product_status(12, -20, 10, R)[0] == "red"             # forecast concern wins
    assert pi.product_status(50, 50, 2, R)[0] == "grey"              # too few active months
    assert pi.product_status(np.nan, np.nan, 8, R)[0] == "grey"
    assert pi.product_status(-10, np.nan, 8, pi.Rules(down_pct=5))[0] == "red"   # configurable


def test_stock_advice_rules():
    assert pi.stock_advice(100, 15, "Medium", R)[1] == "up"
    assert pi.stock_advice(100, -12, "Medium", R)[1] == "review"
    assert pi.stock_advice(100, 3, "Medium", R)[0] == "Maintain current stock."
    assert pi.stock_advice(100, 50, "Low (sparse history)", R)[1] == "keep"   # low confidence never triggers change
    assert pi.stock_advice(np.nan, np.nan, "Medium", R)[1] == "na"


def test_forecast_table_none_when_forecaster_unavailable():
    assert pi.build_forecast_table({"available": False, "reason": "x"}, pd.DataFrame(), R) is None
    assert pi.build_forecast_table(None, pd.DataFrame(), R) is None


def test_forecast_table_reuses_existing_forecaster(sales):
    res = products.forecast_products(sales, 1, "sales")
    cm = products.complete_month_matrix(sales)[0]
    ft = pi.build_forecast_table(res, cm, R)
    top = res["table"].dropna(subset=["forecast_total"]).iloc[0]
    assert ft.loc[top["product"], "forecast"] == pytest.approx(top["forecast_total"])       # same numbers, not a new model
    assert ft.attrs["month"] == res["months"][0]
    unf = res["table"][res["table"]["forecast_total"].isna()]["product"]
    for p in unf:
        assert ft.loc[p, "trend"] == "Not forecast" and ft.loc[p, "advice_kind"] == "na"


# ---------------------------------------------------------------- seasonality / insights
def test_seasonal_limitation_and_repeat_detection():
    per12 = [pd.Period(f"2025-{m:02d}", "M") for m in range(1, 13)]
    s12 = pd.Series([100] * 12, index=per12, dtype=float)
    s12.iloc[9] = 300
    r = pi.seasonal_overall(s12, set(per12), R)
    assert r["can_confirm"] is False and r["repeated"] == []
    per24 = [pd.Period("2024-01", "M") + i for i in range(24)]
    s24 = pd.Series([100.0] * 24, index=per24)
    for i in (9, 21):                                               # Oct 2024 and Oct 2025 high
        s24.iloc[i] = 300
    r2 = pi.seasonal_overall(s24, set(per24), R)
    assert r2["can_confirm"] and r2["repeated"] == ["October"]
    assert pi.seasonal_overall(pd.Series([5.0], index=per12[:1]), set(per12), R) is None


def test_festival_effect_needs_enough_months():
    per = [pd.Period(f"2025-{m:02d}", "M") for m in range(1, 7)]
    s = pd.Series([10, 10, 10, 10, 30, 10], index=per, dtype=float)
    fe = pi.festival_effect(s, set(per), [per[4]])
    assert fe["diff_pct"] == pytest.approx(200.0)
    assert pi.festival_effect(s, set(per), []) is None
    assert pi.festival_effect(s, set(per), per[:5]) is None          # only 1 comparison month left


def test_insights_are_data_driven_and_safe(sales):
    mt, _ = pi.month_table(sales)
    per, comp = list(mt["period"]), set(mt["period"])
    mat = pi.monthly_matrix(sales, per)
    tot = mat.sum(axis=1).sort_values(ascending=False)
    sel = mat.reindex(list(tot.index[:10]))
    st = pi.product_stats(sel, comp, float(tot.sum()))
    txt = [t for _, _, t in pi.quick_insights(sel, st, comp, R)]
    assert txt[0].startswith(tot.index[0])                           # highest seller really is the top product
    assert any("strongest month" in t for t in txt)
    # empty / all-zero input -> no insights, no crash
    assert pi.quick_insights(sel * 0, st, comp, R) == []
    assert pi.quick_insights(sel.iloc[0:0], st.iloc[0:0], comp, R) == []
    # single complete month -> honest message instead of growth
    one = sel[[per[0]]]
    st1 = pi.product_stats(one, {per[0]}, float(one.values.sum()))
    assert any("Only one complete month" in t for _, _, t in pi.quick_insights(one, st1, {per[0]}, R))
