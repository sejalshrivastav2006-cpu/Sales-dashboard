"""Unit tests for the data-critical logic. Run:  python -m pytest -q tests/test_core.py"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import analytics as an  # noqa: E402
from src import forecasting as fc  # noqa: E402
from src import prep, products  # noqa: E402
from src.loaders import load_file  # noqa: E402


def _std(name):
    raw = load_file(name, (ROOT / "data" / name).read_bytes()).tables["Data"]
    return prep.standardize(raw, prep.detect_columns(raw), prep.PrepOptions(duplicates="drop"))


@pytest.fixture(scope="module")
def sales():
    return _std("kirana_sales_clean.csv").df


@pytest.fixture(scope="module")
def daily(sales):
    return an.daily_series(sales)[0]


def test_raw_export_reproduces_notebook_cleaning():
    r = _std("kirana_sales_raw.csv")
    assert r.report["rows_out"] == 9208            # notebook: 9,208 clean rows
    assert r.report["returns_rows"] == 40          # notebook: 40 returns separated
    assert r.report["duplicates_found"] == 221     # notebook: 221 duplicates
    assert abs(r.df["sales"].sum() - 1791729.5) < 0.01


def test_total_matches_source(sales):
    src = pd.read_csv(ROOT / "data" / "kirana_sales_clean.csv")
    assert abs(an.compute_kpis(sales)["total_sales"] - src["Sales_Amount"].sum()) < 0.01


def test_aov_is_bill_level_not_line_level(sales):
    k = an.compute_kpis(sales)
    per_bill = sales.groupby("order_id")["sales"].sum().mean()
    assert abs(k["aov"] - per_bill) < 1e-9
    assert k["orders"] == sales["order_id"].nunique()


def test_safe_growth():
    assert an.safe_growth(10, 0) is None
    assert an.safe_growth(10, -5) is None
    assert an.safe_growth(None, 5) is None
    assert an.safe_growth(110, 100) == pytest.approx(10.0)


def test_metrics_mape_ignores_zero_actuals():
    m = fc.compute_metrics([0, 100, 200], [10, 110, 190])
    assert m["MAPE_excluded_zero_days"] == 1
    assert m["MAPE"] == pytest.approx(np.mean([10 / 100, 10 / 200]) * 100)


def test_chronological_split_and_horizon_dates(daily):
    res = fc.run_pipeline(daily)
    assert res["available"]
    assert res["train_range"][1] < res["test_range"][0]
    assert res["forecast"]["date"].iloc[0] == daily.index[-1] + pd.Timedelta(days=1)
    assert res["forecast"]["date"].is_monotonic_increasing
    assert (res["forecast"]["forecast"] >= 0).all()
    assert (res["forecast"]["lower"] <= res["forecast"]["upper"]).all()


def test_no_leakage_from_test_period(daily):
    """Changing the test-period actuals must not change ANY model's hold-out predictions."""
    res = fc.run_pipeline(daily)
    d2 = daily.copy()
    d2.loc[res["test_range"][0]:] = np.random.default_rng(1).uniform(0, 20000, size=res["n_test"])
    res2 = fc.run_pipeline(d2)
    a, b = res["holdout"].drop(columns=["actual"]), res2["holdout"].drop(columns=["actual"])
    pd.testing.assert_frame_equal(a, b)


def test_monthly_forecast_covers_requested_months(daily):
    res = fc.run_pipeline(daily)
    mf = fc.monthly_forecast(daily, res, 6)
    assert len(mf) == 6
    assert mf["month"].iloc[0] == pd.Timestamp("2026-04-01")
    assert (mf["lower"] <= mf["forecast_total"] + 1e-6).all() and (mf["upper"] >= mf["forecast_total"] - 1e-6).all()
    assert mf["forecast_days"].tolist() == [30, 31, 30, 31, 31, 30]


def test_too_little_data_is_refused_not_faked(daily):
    r = fc.run_pipeline(daily.iloc[:20])
    assert r["available"] is False and "28" in r["reason"]


def test_flat_zero_series_is_refused():
    s = pd.Series(0.0, index=pd.date_range("2025-01-01", periods=100))
    assert fc.run_pipeline(s)["available"] is False


def test_product_forecast_needs_product_column(sales):
    r = products.forecast_products(sales.drop(columns=["product"]), 3)
    assert r["available"] is False and "product" in r["reason"].lower()


def test_product_forecast_values(sales):
    r = products.forecast_products(sales, 3)
    assert r["available"] and r["months"] == ["Apr 2026", "May 2026", "Jun 2026"]
    assert (r["table"]["forecast_total"].dropna() >= 0).all()


def test_no_sales_column_is_rejected():
    df = pd.DataFrame({"Date": ["2025-01-01", "2025-01-02"], "Note": ["a", "b"]})
    r = prep.standardize(df, {"date": "Date"})
    assert r.df is None and "sales" in r.error.lower()


def test_prose_document_does_not_create_dataset():
    import docx
    d = docx.Document(); d.add_paragraph("Sales were great and we plan to grow next year.")
    b = io.BytesIO(); d.save(b)
    ex = load_file("note.docx", b.getvalue())
    assert not ex.tables and ex.kind == "document"


def test_pickle_is_never_executed(tmp_path):
    import os, pickle
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))
    ex = load_file("m.pkl", pickle.dumps(Evil()))
    assert ex.errors and not marker.exists()


@pytest.mark.parametrize("name,data", [("a.csv", b""), ("a.xlsx", b"junk"), ("a.pdf", b"junk"), ("a.docx", b"junk"),
                                       ("a.pptx", b"junk"), ("a.json", b"{bad"), ("a.zip", b"x")])
def test_bad_files_give_errors_not_crashes(name, data):
    ex = load_file(name, data)
    assert ex.errors and not ex.tables
