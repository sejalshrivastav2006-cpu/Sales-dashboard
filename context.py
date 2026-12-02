"""Per-run context shared by all pages (active dataset, filters, cached forecast access)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import streamlit as st

from . import analytics as an
from . import forecasting as fc
from . import state as S


@dataclass
class Ctx:
    rec: dict | None
    std: object | None                      # prep.StdResult
    full: pd.DataFrame | None               # processed data (all dates, all filters off)
    df: pd.DataFrame | None                 # processed data after sidebar filters
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    period: str = "All data"
    products_sel: list = field(default_factory=list)
    payments_sel: list = field(default_factory=list)
    opts: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.df is not None and len(self.df) > 0


def forecast_settings() -> dict:
    ss = st.session_state
    return {"level": float(ss.get("fc_level", 80)) / 100.0, "test_frac": float(ss.get("fc_test", 20)) / 100.0,
            "force_model": None if ss.get("fc_model", "Automatic (best by cross-validation)").startswith("Automatic") else ss.get("fc_model"),
            "train_on_range": bool(ss.get("fc_train_range", False))}


def get_forecast(ctx: Ctx):
    """Return (daily_history, pipeline_result, daily_info). Cached; retrains only when data/settings change."""
    s = forecast_settings()
    src = ctx.full
    # forecasting always sees product/payment filters; the date filter only if the user opted in
    src = an.apply_filters(src, ctx.start if s["train_on_range"] else None, ctx.end if s["train_on_range"] else None,
                           ctx.products_sel or None, ctx.payments_sel or None)
    if src.empty:
        return None, {"available": False, "reason": "No rows match the current filters.", "fix": "Relax the filters."}, {}
    daily, info = an.daily_series(src, ctx.opts.get("missing_dates", "zero"))
    cfg = {"test_frac": s["test_frac"], "level": s["level"], "select_by": "cv_mae", "horizon_days": fc.HORIZON_MAX,
           "force_model": s["force_model"]}
    res = S.cached_pipeline(daily, cfg)
    return daily, res, info
