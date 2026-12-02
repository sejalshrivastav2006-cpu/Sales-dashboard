"""Leakage-safe daily sales forecasting + monthly aggregation.

Method summary
--------------
1. Daily revenue series on a continuous calendar (see analytics.daily_series).
2. Chronological split: the LAST ``test_frac`` of days is the untouched hold-out test set.
3. Candidate models are chosen from the amount of history (simple baselines always, ETS from
   4 weeks, tree/linear regressors from ~8 weeks). Lag features only ever use PAST days.
4. Model selection uses rolling-origin cross-validation INSIDE the training period (4-week
   horizon folds). The hold-out is then used once, for honest reporting.
5. Hold-out predictions are MULTI-STEP (recursive for lag models): the model never sees
   actual sales of the test period - exactly the situation of a real future forecast.
6. The selected model is retrained on all history and forecasts ``horizon_days`` ahead.
7. Prediction intervals come from the empirical hold-out residuals (approximate).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

HORIZON_MAX = 400          # days forecast once and sliced for any 1-12 month request
CV_HORIZON = 28            # days predicted in each rolling-origin fold
MIN_DAYS = 28              # below this no forecast is attempted
MIN_ML_TRAIN = 60          # below this only baselines / ETS are considered
BENCHMARK_ONLY = {"Naive (last day)", "Seasonal naive (same weekday last week)", "Moving average (7 days)"}


# --------------------------------------------------------------------------- metrics
def compute_metrics(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    mae = float(mean_absolute_error(a, p))
    rmse = float(np.sqrt(mean_squared_error(a, p)))
    r2 = float(r2_score(a, p)) if len(a) > 1 and np.var(a) > 0 else float("nan")
    nz = a != 0
    mape = float(np.mean(np.abs((a[nz] - p[nz]) / a[nz])) * 100) if nz.any() else float("nan")
    denom = np.abs(a) + np.abs(p)
    ok = denom > 0
    smape = float(np.mean(2 * np.abs(a[ok] - p[ok]) / denom[ok]) * 100) if ok.any() else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape, "sMAPE": smape,
            "MAPE_excluded_zero_days": int((~nz).sum())}


# --------------------------------------------------------------------------- features
def calendar_frame(idx: pd.DatetimeIndex, use_month: bool = False) -> pd.DataFrame:
    f = pd.DataFrame(index=idx)
    dow = idx.dayofweek
    for i in range(7):
        f[f"dow_{i}"] = (dow == i).astype(float)
    f["is_weekend"] = np.isin(dow, [5, 6]).astype(float)
    f["day_of_month"] = idx.day.astype(float)
    f["month_start"] = (idx.day <= 3).astype(float)
    f["month_end"] = (idx.day >= idx.days_in_month - 2).astype(float)
    if use_month:  # only with >= 2 years of history (otherwise it just memorises one year)
        f["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
        f["month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    return f


def _lag_row(hist) -> list:
    """Features from PAST values only: previous day, same weekday last week, 7-day mean."""
    return [hist[-1], hist[-7], float(np.mean(hist[-7:]))]


LAG_NAMES = ["lag_1", "lag_7", "rolling_mean_7"]


def build_training_matrix(y: pd.Series, use_lags: bool, use_month: bool):
    cal = calendar_frame(y.index, use_month)
    if not use_lags:
        return cal, y
    v = y.values
    lags = pd.DataFrame({"lag_1": pd.Series(v, index=y.index).shift(1),
                         "lag_7": pd.Series(v, index=y.index).shift(7),
                         "rolling_mean_7": pd.Series(v, index=y.index).shift(1).rolling(7).mean()})
    X = pd.concat([cal, lags], axis=1).dropna()
    return X, y.loc[X.index]


# --------------------------------------------------------------------------- model wrappers
class Baseline:
    family = "Baseline"

    def __init__(self, kind: str):
        self.kind = kind
        self.name = {"mean": "Training mean (baseline)", "naive": "Naive (last day)",
                     "snaive": "Seasonal naive (same weekday last week)", "ma7": "Moving average (7 days)",
                     "ma28": "Moving average (28 days)", "weekday": "Weekday average"}[kind]
        self.min_train = {"mean": 7, "naive": 2, "snaive": 7, "ma7": 7, "ma28": 28, "weekday": 14}[kind]

    def fit(self, y: pd.Series):
        self.y = y
        return self

    def forecast(self, h: int) -> np.ndarray:
        y, v = self.y, self.y.values
        dates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
        if self.kind == "mean":
            out = np.full(h, v.mean())
        elif self.kind == "naive":
            out = np.full(h, v[-1])
        elif self.kind == "ma7":
            out = np.full(h, v[-7:].mean())
        elif self.kind == "ma28":
            out = np.full(h, v[-28:].mean())
        elif self.kind == "snaive":
            last = v[-7:]
            out = np.array([last[(d - y.index[-7]).days % 7] for d in dates])
        else:  # weekday average
            m = y.groupby(y.index.dayofweek).mean()
            out = np.array([m.get(d.dayofweek, v.mean()) for d in dates])
        return np.clip(out, 0, None)


class ETSModel:
    family = "Exponential smoothing"
    name = "Holt-Winters (weekly seasonality)"
    min_train = 28

    def fit(self, y: pd.Series):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        self.y = y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ExponentialSmoothing(y.astype(float), trend=None, seasonal="add",
                                            seasonal_periods=7, initialization_method="estimated").fit()
        return self

    def forecast(self, h: int) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.clip(np.asarray(self.res.forecast(h)), 0, None)


class SKModel:
    """scikit-learn regressor on calendar features, optionally with lag features (recursive forecast)."""

    def __init__(self, name: str, factory, use_lags: bool, family: str):
        self.name, self.factory, self.use_lags, self.family = name, factory, use_lags, family
        self.min_train = MIN_ML_TRAIN

    def fit(self, y: pd.Series):
        self.y = y
        self.use_month = len(y) >= 730
        X, t = build_training_matrix(y, self.use_lags, self.use_month)
        self.cols = list(X.columns)
        self.est = self.factory().fit(X.values, t.values)
        return self

    def _predict_row(self, cal_row: np.ndarray, hist) -> float:
        x = list(cal_row) + (_lag_row(hist) if self.use_lags else [])
        return float(self.est.predict(np.asarray(x, float).reshape(1, -1))[0])

    def forecast(self, h: int) -> np.ndarray:
        dates = pd.date_range(self.y.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
        cal = calendar_frame(dates, self.use_month).values
        if not self.use_lags:
            return np.clip(self.est.predict(cal), 0, None)
        hist, out = list(self.y.values[-28:]), []
        for i in range(h):
            p = max(0.0, self._predict_row(cal[i], hist))
            out.append(p)
            hist.append(p)            # recursive: the model's own forecast becomes the next lag
        return np.array(out)

    def onestep(self, full: pd.Series, n_train: int) -> np.ndarray:
        """One-step-ahead predictions on the test block using ACTUAL previous days (notebook style)."""
        X, _ = build_training_matrix(full, self.use_lags, self.use_month)
        X = X.loc[full.index[n_train:]]
        return np.clip(self.est.predict(X.values), 0, None)

    def importances(self) -> dict | None:
        if hasattr(self.est, "feature_importances_"):
            return dict(zip(self.cols, map(float, self.est.feature_importances_)))
        if hasattr(self.est, "coef_"):
            return None
        return None


def build_candidates(n_train: int) -> list:
    """Choose candidate models from the history length (do NOT run everything blindly)."""
    c = [Baseline("mean")]
    if n_train >= 7:
        c += [Baseline("naive"), Baseline("snaive"), Baseline("ma7")]
    if n_train >= 14:
        c.append(Baseline("weekday"))
    if n_train >= 28:
        c += [Baseline("ma28"), ETSModel()]
    if n_train >= MIN_ML_TRAIN:
        c += [
            SKModel("Linear Regression (calendar)", LinearRegression, False, "Regression"),
            SKModel("Decision Tree (calendar)", lambda: DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=42), False, "Regression"),
            SKModel("Random Forest (calendar)", lambda: RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=5, random_state=42), False, "Regression"),
            SKModel("Linear Regression (lags + calendar)", LinearRegression, True, "Regression + lags"),
            SKModel("Decision Tree (lags + calendar)", lambda: DecisionTreeRegressor(max_depth=5, random_state=42), True, "Regression + lags"),
            SKModel("Random Forest (lags + calendar)", lambda: RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42), True, "Regression + lags"),
        ]
    return c


# --------------------------------------------------------------------------- cross-validation
def rolling_cv_mae(model_factory, train: pd.Series, h: int, n_folds: int) -> float:
    """Mean MAE over expanding-window folds placed at the END of the training data."""
    n, errs = len(train), []
    for k in range(n_folds, 0, -1):
        end = n - (k - 1) * h
        tr, te = train.iloc[: end - h], train.iloc[end - h: end]
        m = model_factory()
        if len(tr) < m.min_train:
            continue
        try:
            m.fit(tr)
            errs.append(mean_absolute_error(te.values, m.forecast(len(te))))
        except Exception:  # noqa: BLE001
            continue
    return float(np.mean(errs)) if errs else float("nan")


# --------------------------------------------------------------------------- pipeline
@dataclass
class ForecastConfig:
    test_frac: float = 0.2
    level: float = 0.8            # prediction-interval coverage
    select_by: str = "cv_mae"     # cv_mae | holdout_mae | holdout_rmse
    horizon_days: int = HORIZON_MAX
    force_model: str | None = None  # user override of the automatic choice


def _unavailable(reason: str, fix: str) -> dict:
    return {"available": False, "reason": reason, "fix": fix}


def run_pipeline(daily: pd.Series, cfg: ForecastConfig | None = None) -> dict:
    cfg = cfg or ForecastConfig()
    y = daily.astype(float)
    if y.isna().any():
        return _unavailable(f"The daily series has {int(y.isna().sum())} missing day(s) (missing-day mode is 'leave').",
                            "Choose 'fill with 0' or 'interpolate' for missing days in Data Quality.")
    n = len(y)
    if n < MIN_DAYS:
        return _unavailable(f"Only {n} days of history; at least {MIN_DAYS} days (about 4 weeks) are required.",
                            "Upload a longer sales history (ideally 6-12+ months) or widen the date filter.")
    if (y > 0).sum() < 14 or y.sum() <= 0:
        return _unavailable("There are too few days with sales to learn from.", "Check that the sales column is mapped correctly.")
    if y.nunique() < 5:
        return _unavailable("Daily sales barely vary, so a model cannot learn a pattern.", "Check the mapping or upload richer data.")

    n_test = int(round(n * cfg.test_frac))
    n_test = max(14, min(n_test, n // 2))
    n_train = n - n_test
    if n_train < 14:
        return _unavailable(f"After reserving {n_test} test days only {n_train} training days remain.", "Provide more history.")
    train, test = y.iloc[:n_train], y.iloc[n_train:]
    warns: list[str] = []

    cands = build_candidates(n_train)
    n_folds = 0
    if n_train >= MIN_ML_TRAIN + CV_HORIZON:
        n_folds = int(min(3, (n_train - MIN_ML_TRAIN) // CV_HORIZON))
    if n_folds == 0 and cfg.select_by == "cv_mae":
        warns.append("History is too short for rolling cross-validation; the model was selected on the hold-out set, "
                     "so its reported accuracy is slightly optimistic.")

    rows, hold, fitted = [], {}, {}
    for m in cands:
        try:
            m.fit(train)
            pred = m.forecast(len(test))
        except Exception as e:  # noqa: BLE001
            warns.append(f"{m.name} could not be trained ({str(e)[:60]}).")
            continue
        met = compute_metrics(test.values, pred)
        row = {"Model": m.name, "Family": m.family, **met}
        if isinstance(m, SKModel) and m.use_lags:
            row["MAE_one_step"] = float(mean_absolute_error(test.values, m.onestep(y, n_train)))
        if n_folds:
            row["CV_MAE"] = rolling_cv_mae(lambda m=m: _clone(m), train, CV_HORIZON, n_folds)
        rows.append(row)
        hold[m.name] = pred
        fitted[m.name] = m
    res = pd.DataFrame(rows)
    if res.empty:
        return _unavailable("No model could be trained on this data.", "Check the data quality warnings.")

    ref_mae = float(res.loc[res["Model"] == "Training mean (baseline)", "MAE"].iloc[0])
    res["MAE_vs_mean_baseline_pct"] = (1 - res["MAE"] / ref_mae) * 100
    key = {"cv_mae": "CV_MAE", "holdout_mae": "MAE", "holdout_rmse": "RMSE"}[cfg.select_by]
    if key == "CV_MAE" and ("CV_MAE" not in res or res["CV_MAE"].isna().all()):
        key = "MAE"
    # short-memory constant forecasts are benchmarks only: they depend on one lucky/unlucky recent
    # day and are not sensible for multi-week horizons, so they are never auto-selected.
    res["Role"] = np.where(res["Model"].isin(BENCHMARK_ONLY), "Benchmark only", "Candidate")
    pool = res[res["Role"] == "Candidate"]
    best_name = pool.sort_values(key).iloc[0]["Model"]
    mode = "automatic"
    if cfg.force_model and cfg.force_model in fitted:
        best_name, mode = cfg.force_model, "manual"
    res["Selected"] = res["Model"] == best_name
    res = res.sort_values(key).reset_index(drop=True)
    sel_pred = hold[best_name]
    resid = test.values - sel_pred
    bias = float(np.mean(resid))
    resid_c = resid - bias        # centred residuals -> interval width; bias is reported separately

    # refit on ALL history and forecast
    final = _clone(fitted[best_name])
    final.fit(y)
    fc = final.forecast(cfg.horizon_days)
    fdates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=cfg.horizon_days, freq="D")
    a = (1 - cfg.level) / 2
    qlo, qhi = np.quantile(resid_c, [a, 1 - a])
    fdf = pd.DataFrame({"date": fdates, "forecast": fc,
                        "lower": np.clip(fc + qlo, 0, None), "upper": np.clip(fc + qhi, 0, None)})

    imp = None
    for name in ("Random Forest (lags + calendar)", "Random Forest (calendar)"):
        if name in fitted:
            imp = fitted[name].importances()
            imp_model = name
            if best_name == name:
                break
    sel_metrics = res.loc[res["Selected"]].iloc[0].to_dict()
    if sel_metrics["MAE"] >= ref_mae * 0.97:
        warns.append("The selected model improves on the plain training-mean baseline by less than 3% on the hold-out "
                     "set. Daily sales in this data are dominated by random day-to-day variation, so individual daily "
                     "forecasts are weak. Monthly/period totals are more reliable than single days.")
    if sel_metrics.get("R2") is not None and not np.isnan(sel_metrics["R2"]) and sel_metrics["R2"] < 0.2:
        warns.append(f"Hold-out R2 is {sel_metrics['R2']:.2f}: the model explains little of the day-to-day variation.")
    if abs(bias) > 0.10 * float(test.mean()):
        warns.append(f"The model's hold-out bias is {bias:+,.0f} per day ({bias / test.mean() * 100:+.0f}% of average daily sales): "
                     "it systematically " + ("under" if bias > 0 else "over") + "-predicted the test period.")
    if len(test) < 28:
        warns.append(f"The hold-out set is only {len(test)} days - metrics are noisy.")
    if n < 365:
        warns.append(f"Only {n} days of history: yearly seasonality cannot be learned, so month-of-year effects are not modelled.")

    return {
        "available": True,
        "selected": best_name, "select_by": key, "metrics": res,
        "holdout": pd.DataFrame({"date": test.index, "actual": test.values,
                                 **{k: v for k, v in hold.items()}}),
        "holdout_selected": pd.DataFrame({"date": test.index, "actual": test.values, "predicted": sel_pred}),
        "forecast": fdf, "residuals": resid_c, "bias": bias, "selection_mode": mode, "interval_level": cfg.level,
        "train_range": (train.index[0], train.index[-1]), "test_range": (test.index[0], test.index[-1]),
        "n_train": n_train, "n_test": n_test, "n_days": n, "cv_folds": n_folds, "cv_horizon": CV_HORIZON,
        "reference_mae": ref_mae, "feature_importance": imp, "importance_model": imp_model if imp else None,
        "warnings": warns, "last_date": y.index[-1], "config": cfg,
    }


def _clone(m):
    """Fresh unfitted copy of a model wrapper."""
    if isinstance(m, Baseline):
        return Baseline(m.kind)
    if isinstance(m, ETSModel):
        return ETSModel()
    return SKModel(m.name, m.factory, m.use_lags, m.family)


# --------------------------------------------------------------------------- monthly aggregation
def monthly_forecast(daily_hist: pd.Series, result: dict, months: int, n_sim: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Aggregate the daily forecast into calendar months (the first month may be partly actual)."""
    fc = result["forecast"].set_index("date")["forecast"]
    resid = np.asarray(result["residuals"])
    lvl = result["interval_level"]
    last = daily_hist.index[-1]
    first_month = (last + pd.Timedelta(days=1)).to_period("M")
    month_list = [first_month + i for i in range(months)]
    end = month_list[-1].end_time.normalize()
    if end > fc.index[-1]:
        raise ValueError("Forecast horizon is shorter than the requested number of months.")
    rng = np.random.default_rng(seed)
    rows, prev_total = [], None
    # previous month total (for MoM growth of the first forecast month)
    pm = first_month - 1
    hm = daily_hist[(daily_hist.index.to_period("M") == pm)]
    if len(hm) and hm.index.max() >= pm.end_time.normalize():
        prev_total = float(hm.sum())
    for mth in month_list:
        f = fc[(fc.index.to_period("M") == mth)]
        a_part = daily_hist[(daily_hist.index.to_period("M") == mth)]
        actual_to_date = float(a_part.sum()) if len(a_part) else 0.0
        f_sum = float(f.sum())
        sims = rng.choice(resid, size=(n_sim, len(f)), replace=True).sum(axis=1) + f_sum
        lo, hi = np.quantile(sims, [(1 - lvl) / 2, 1 - (1 - lvl) / 2])
        total = actual_to_date + f_sum
        growth = None if (prev_total is None or prev_total <= 0) else (total - prev_total) / prev_total * 100
        rows.append({"month": mth.to_timestamp(), "month_label": mth.to_timestamp().strftime("%b %Y"),
                     "actual_to_date": actual_to_date, "forecast_days": len(f), "forecast_remaining": f_sum,
                     "forecast_total": total, "lower": actual_to_date + max(0.0, lo), "upper": actual_to_date + max(0.0, hi),
                     "mom_growth_pct": growth, "partial_actual": len(a_part) > 0})
        prev_total = total
    return pd.DataFrame(rows)


def monthly_backtest(result: dict) -> pd.DataFrame:
    """Hold-out predictions summed per month (actual vs predicted)."""
    h = result["holdout_selected"].copy()
    h["month"] = h["date"].dt.to_period("M")
    g = h.groupby("month").agg(actual=("actual", "sum"), predicted=("predicted", "sum"), days=("date", "count")).reset_index()
    g["days_in_month"] = g["month"].dt.days_in_month
    g["full_month"] = g["days"] == g["days_in_month"]
    g["error_pct"] = np.where(g["actual"] > 0, (g["predicted"] - g["actual"]) / g["actual"] * 100, np.nan)
    g["month_label"] = g["month"].dt.to_timestamp().dt.strftime("%b %Y")
    return g
