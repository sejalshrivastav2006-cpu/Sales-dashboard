"""Unit tests: every chart type of every builder in src/chart_options.py works on small synthetic data
(including the shapes the bundled dataset does not trigger: missing values, categories, two datasets)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src import chart_options as co

rng = np.random.default_rng(1)
MONTHS = pd.date_range("2025-01-01", periods=10, freq="MS")
DAYS = pd.date_range("2025-01-01", periods=120, freq="D")
LABELS = [f"P{i}" for i in range(9)]


def _ok(fig):
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
    fig.to_dict()          # must serialise


@pytest.mark.parametrize("kind", co.TS_KINDS)
@pytest.mark.parametrize("vals", [True, False])
def test_time_series(kind, vals):
    mask = [False] * 9 + [True]
    _ok(co.time_series(MONTHS, rng.uniform(1e4, 9e4, 10), kind, show_values=vals, hollow_mask=mask, tickformat="%b %Y"))


@pytest.mark.parametrize("kind", co.MULTI_KINDS)
def test_multi_series(kind):
    piv = pd.DataFrame(rng.uniform(100, 900, (10, 3)), index=MONTHS, columns=["a", "b", "c"])
    _ok(co.multi_series(piv, kind, tickformat="%b %Y"))


@pytest.mark.parametrize("kind", co.CAT_KINDS)
@pytest.mark.parametrize("n", [2, 9])
def test_category(kind, n):
    _ok(co.category(LABELS[:n], rng.uniform(100, 900, n), kind))


@pytest.mark.parametrize("kind", co.ORDERED_KINDS)
def test_ordered(kind):
    _ok(co.ordered(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rng.uniform(10, 90, 7), kind))


@pytest.mark.parametrize("kind", co.DAILY_KINDS)
def test_daily(kind):
    _ok(co.daily_options(pd.Series(rng.uniform(1e3, 9e3, len(DAYS)), index=DAYS), kind))


@pytest.mark.parametrize("kind", co.DIST_KINDS)
def test_distribution(kind):
    _ok(co.distribution(pd.Series(rng.gamma(2, 500, 300)), "x", kind))
    _ok(co.distribution(pd.Series([5.0, 5.0, 5.0]), "x", kind))        # degenerate input must not crash


@pytest.mark.parametrize("kind", co.PARETO_KINDS)
def test_pareto(kind):
    r = np.sort(rng.uniform(100, 900, 30))[::-1]
    pt = pd.DataFrame({"product": [f"p{i}" for i in range(30)], "revenue": r, "cum_share_pct": r.cumsum() / r.sum() * 100})
    _ok(co.pareto_options(pt, kind))


@pytest.mark.parametrize("kind", co.GROWTH_KINDS)
def test_growth(kind):
    g = pd.DataFrame({"product": LABELS, "last_3m": rng.uniform(100, 900, 9), "prev_3m": rng.uniform(100, 900, 9)})
    g["growth_pct"] = (g.last_3m - g.prev_3m) / g.prev_3m * 100
    g.loc[2, "growth_pct"] = np.nan
    _ok(co.growth_options(g, kind))


@pytest.mark.parametrize("kind", co.PRODUCT_FC_KINDS)
@pytest.mark.parametrize("with_trailing", [True, False])
def test_product_forecast(kind, with_trailing):
    t = pd.DataFrame({"product": LABELS, "forecast_total": rng.uniform(100, 900, 9)})
    if with_trailing:
        t["trailing_same_length"] = rng.uniform(100, 900, 9)
        t["change_vs_trailing_pct"] = rng.uniform(-30, 30, 9)
    _ok(co.product_forecast_options(t, kind))


def _metrics():
    names = ["Linear Regression (lags + calendar)", "Decision Tree (lags + calendar)", "Random Forest (lags + calendar)", "Weekday average", "Training mean (baseline)"]
    return pd.DataFrame({"Model": names, "Role": "Candidate", "MAE": rng.uniform(900, 1500, 5), "RMSE": rng.uniform(1200, 2000, 5), "R2": rng.uniform(-.1, .2, 5)})


@pytest.mark.parametrize("kind", co.METRIC_KINDS)
def test_model_metrics(kind):
    _ok(co.model_metrics(_metrics(), kind))


@pytest.mark.parametrize("kind", co.AVP_KINDS)
def test_actual_vs_pred(kind):
    h = pd.DataFrame({"date": DAYS[:40], "actual": rng.uniform(1e3, 9e3, 40), "M1": rng.uniform(1e3, 9e3, 40), "M2": rng.uniform(1e3, 9e3, 40)})
    tail = pd.Series(rng.uniform(1e3, 9e3, 30), index=DAYS[:30])
    _ok(co.actual_vs_pred_options(h, ["M1", "M2"], kind, tail))
    co.actual_vs_pred_options(h, [], kind, None)       # nothing selected must not crash


@pytest.mark.parametrize("kind", co.FC_KINDS)
def test_forecast_views(kind):
    mh = pd.DataFrame({"month_start": MONTHS, "sales": rng.uniform(1e4, 9e4, 10), "complete": [True] * 10, "month_label": MONTHS.strftime("%b %Y")})
    fm = pd.date_range("2025-11-01", periods=3, freq="MS")
    mf = pd.DataFrame({"month": fm, "forecast_total": [5e4, 5.5e4, 6e4], "lower": [4e4, 4.2e4, 4.5e4], "upper": [6e4, 6.8e4, 7.5e4]})
    _ok(co.monthly_forecast_options(mh, mf, kind))
    fd = pd.date_range("2025-05-01", periods=20, freq="D")
    f = pd.DataFrame({"date": fd, "forecast": rng.uniform(2e3, 6e3, 20)})
    f["lower"], f["upper"] = f.forecast * .7, f.forecast * 1.3
    _ok(co.daily_forecast_options(pd.Series(rng.uniform(1e3, 9e3, 120), index=DAYS), f, kind))


@pytest.mark.parametrize("kind", co.BACKTEST_KINDS)
def test_backtest(kind):
    bt = pd.DataFrame({"month_label": ["Jan", "Feb", "Mar"], "actual": [5e4, 6e4, 5.5e4], "predicted": [5.2e4, 5.6e4, 6e4], "error_pct": [4.0, -6.7, 9.1]})
    _ok(co.backtest_options(bt, kind))


@pytest.mark.parametrize("kind", co.MISSING_KINDS)
@pytest.mark.parametrize("all_zero", [False, True])
def test_missing(kind, all_zero):
    q = pd.DataFrame({"column": ["a", "b", "c", "d"], "missing_pct": [0, 0, 0, 0] if all_zero else [0, 12.5, 3.0, 0]})
    _ok(co.missing_options(q, kind))


@pytest.mark.parametrize("kind", co.IMPORTANCE_KINDS)
def test_importance(kind):
    _ok(co.importance_options({"dow": .4, "lag_1": .3, "lag_7": .2, "month": .1}, kind))


@pytest.mark.parametrize("kind", co.CORR_KINDS)
def test_corr(kind):
    df = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    _ok(co.corr_options(df.corr(), kind))


@pytest.mark.parametrize("kind", co.SEASON_KINDS)
def test_seasonal(kind):
    tab = pd.DataFrame({"month": ["Jan", "Feb", "Mar", "Apr"], "index": [1.1, .9, 1.0, .95], "sales": [1e4, 9e3, 1e4, 9.5e3], "flag": ["Above average", "Below average", "Within range", "Within range"]})
    _ok(co.seasonal_options(tab, 15.0, kind))


@pytest.mark.parametrize("kind", co.ABC_KINDS)
def test_abc(kind):
    s = np.sort(rng.uniform(100, 900, 12))[::-1]
    abc = pd.DataFrame({"sales": s, "cum_share_pct": s.cumsum() / s.sum() * 100, "abc": ["A"] * 4 + ["B"] * 4 + ["C"] * 4}, index=[f"p{i}" for i in range(12)])
    _ok(co.abc_options(abc, 80, 95, kind))
