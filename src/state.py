"""Session state, dataset registry and cached computations.

A *dataset record* is a plain dict::

    {"name", "source" ('bundled'|'upload'|'append'|'merge'), "fmt", "raw" (DataFrame, never modified),
     "mapping" (role->column), "opts" (PrepOptions as dict), "notes", "version" (int)}

The processed ("standardised") frame is always derived from ``raw`` + ``mapping`` + ``opts``
and cached, so changing any of them (or uploading new data) automatically invalidates stale
results (cache keys include the data itself).
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from . import analytics as an
from . import forecasting as fc
from . import products as pr
from . import prep
from .loaders import load_file

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FILE = ROOT / "data" / "kirana_sales_clean.csv"
SAMPLE_NAME = "kirana_sales_clean.csv (bundled sample)"


# --------------------------------------------------------------------------- cached heavy work
@st.cache_data(show_spinner=False, max_entries=20)
def cached_parse(name: str, data: bytes):
    return load_file(name, data)


@st.cache_data(show_spinner=False, max_entries=20)
def cached_standardize(raw: pd.DataFrame, mapping: dict, opts: dict):
    return prep.standardize(raw, mapping, prep.PrepOptions(**opts))


@st.cache_data(show_spinner="Training models on a chronological split...", max_entries=8)
def cached_pipeline(daily: pd.Series, cfg: dict):
    return fc.run_pipeline(daily, fc.ForecastConfig(**cfg))


@st.cache_data(show_spinner="Forecasting product demand...", max_entries=8)
def cached_products(df: pd.DataFrame, months: int, value: str):
    return pr.forecast_products(df, months, value)


@st.cache_data(show_spinner=False, max_entries=20)
def cached_quality(raw: pd.DataFrame, mapping: dict, dayfirst: bool):
    return prep.quality_report(raw, mapping, dayfirst)


# --------------------------------------------------------------------------- registry
def _bundled_record() -> dict:
    ex = load_file(SAMPLE_FILE.name, SAMPLE_FILE.read_bytes())
    raw = next(iter(ex.tables.values()))
    return {"name": SAMPLE_NAME, "source": "bundled", "fmt": "csv", "raw": raw,
            "mapping": prep.detect_columns(raw), "opts": asdict(prep.PrepOptions()), "notes": [], "version": 1}


def init_state():
    ss = st.session_state
    if "datasets" not in ss:
        rec = _bundled_record() if SAMPLE_FILE.exists() else None
        ss.datasets = {rec["name"]: rec} if rec else {}
        ss.active = rec["name"] if rec else None
        ss.extra_tables = {}        # tables extracted from documents (for download)
        ss.report_cache = {}


def datasets() -> dict:
    return st.session_state.datasets


def active_record() -> dict | None:
    ss = st.session_state
    return ss.datasets.get(ss.active) if ss.get("active") else None


def add_dataset(rec: dict, make_active: bool = True):
    st.session_state.datasets[rec["name"]] = rec
    if make_active:
        st.session_state.active = rec["name"]
    st.session_state.report_cache = {}


def remove_dataset(name: str):
    ss = st.session_state
    ss.datasets.pop(name, None)
    if ss.active == name:
        ss.active = next(iter(ss.datasets), None)
    ss.report_cache = {}


def unique_name(base: str) -> str:
    names = set(st.session_state.datasets)
    if base not in names:
        return base
    i = 2
    while f"{base} ({i})" in names:
        i += 1
    return f"{base} ({i})"


def processed(rec: dict) -> prep.StdResult:
    return cached_standardize(rec["raw"], rec["mapping"], rec["opts"])


def update_record(rec: dict, **kw):
    rec.update(kw)
    rec["version"] = rec.get("version", 1) + 1
    st.session_state.report_cache = {}


# --------------------------------------------------------------------------- filters
PERIODS = ["All data", "Last 12 months", "Last 6 months", "Last 3 months", "Last 30 days", "Custom range"]


def period_bounds(df: pd.DataFrame, period: str, custom=None):
    lo, hi = df["date"].min().normalize(), df["date"].max().normalize()
    if period == "Custom range" and custom and len(custom) == 2:
        return pd.Timestamp(custom[0]), pd.Timestamp(custom[1])
    offs = {"Last 12 months": pd.DateOffset(months=12), "Last 6 months": pd.DateOffset(months=6),
            "Last 3 months": pd.DateOffset(months=3), "Last 30 days": pd.Timedelta(days=30)}
    if period in offs:
        return max(lo, hi - offs[period] + pd.Timedelta(days=1)), hi
    return lo, hi
