"""Sales Forecast Studio - Streamlit entry point.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sales Forecast Studio", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

from src import analytics as an  # noqa: E402
from src import state as S  # noqa: E402
from src import theme as T  # noqa: E402
from src.context import Ctx  # noqa: E402
from src.views_core import view_analytics, view_overview, view_products  # noqa: E402
from src.views_product_perf import view_product_performance  # noqa: E402
from src.views_data import dataset_manager, view_quality, view_upload  # noqa: E402
from src.views_forecast import view_forecast, view_info, view_model_lab, view_reports  # noqa: E402

PAGES = ["Overview", "Data Upload", "Data Quality", "Sales Analytics", "Products", "Product Performance", "Forecast", "Model Lab", "Reports", "Project Info"]
ICONS = {"Overview": "🏠", "Data Upload": "☁️", "Data Quality": "🧹", "Sales Analytics": "📊", "Products": "📦", "Product Performance": "🛍️",
         "Forecast": "🔮", "Model Lab": "🧠", "Reports": "📄", "Project Info": "ℹ️"}
TITLES = {"Overview": ("Sales Prediction", "Dashboard"), "Data Upload": ("Data", "Upload"), "Data Quality": ("Data", "Quality"),
          "Sales Analytics": ("Sales", "Analytics"), "Products": ("Product", "Analysis"), "Product Performance": ("Product Performance", "Analysis"), "Forecast": ("Sales", "Forecast"),
          "Model Lab": ("Model", "Lab"), "Reports": ("Reports &", "Downloads"), "Project Info": ("Project", "Information")}

S.init_state()
T.inject_css()
rec = S.active_record()
std = S.processed(rec) if rec else None
full = std.df if std is not None else None

with st.sidebar:
    T.sidebar_brand()
    page = st.radio("Navigation", PAGES, format_func=lambda p: f"{ICONS[p]}  {p}", key="page", label_visibility="collapsed")
    st.write("")
    products_sel, payments_sel = [], []
    if full is not None and len(full):
        with st.expander("Filters", expanded=False):
            if "product" in full:
                products_sel = st.multiselect("Products", sorted(full["product"].dropna().unique()), key="f_products")
            if "payment" in full:
                payments_sel = st.multiselect("Payment mode", sorted(full["payment"].dropna().unique()), key="f_payments")
            if st.session_state.get("period") == "Custom range":
                lo, hi = full["date"].min().date(), full["date"].max().date()
                st.date_input("Custom dates", (lo, hi), min_value=lo, max_value=hi, key="f_custom")
    with st.expander("Forecast settings", expanded=False):
        st.slider("Hold-out test share (%)", 10, 40, 20, 5, key="fc_test", help="Last part of the history kept aside to test the models.")
        st.select_slider("Prediction interval (%)", [50, 80, 90, 95], value=80, key="fc_level")
        st.selectbox("Forecast model", ["Automatic (best by cross-validation)"] +
                     ["Linear Regression (calendar)", "Decision Tree (calendar)", "Random Forest (calendar)",
                      "Linear Regression (lags + calendar)", "Decision Tree (lags + calendar)", "Random Forest (lags + calendar)",
                      "Holt-Winters (weekly seasonality)", "Weekday average", "Moving average (28 days)", "Training mean (baseline)"], key="fc_model")
        st.checkbox("Train only on the selected date range", False, key="fc_train_range")
    T.sidebar_tagline()

# ---- header ------------------------------------------------------------------------------------
h1, h2, h3 = st.columns([5.2, 2.0, 1.2])
with h1:
    T.page_header(*TITLES[page], ["Analyze", "Predict", "Grow"])
with h2:
    st.write("")
    period = st.selectbox("Period", S.PERIODS, index=1, key="period", label_visibility="collapsed")
start = end = None
if full is not None and len(full):
    start, end = S.period_bounds(full, period, st.session_state.get("f_custom"))
df = None
if full is not None:
    df = an.apply_filters(full, start, end, products_sel or None, payments_sel or None)
with h3:
    st.write("")
    with st.popover("⬇ Export"):
        if df is not None and len(df):
            st.download_button("Filtered data (CSV)", df.to_csv(index=False).encode(), "sales_filtered.csv", "text/csv", key="hx_csv")
            m = an.monthly_series(df)
            st.download_button("Monthly summary (CSV)", m.drop(columns=["month"]).to_csv(index=False).encode(), "monthly_summary.csv", "text/csv", key="hx_m")
            st.caption("PDF and PowerPoint reports: open the Reports page.")
        else:
            st.caption("Load data first.")
st.write("")

ctx = Ctx(rec=rec, std=std, full=full, df=df, start=start, end=end, period=period, products_sel=products_sel,
          payments_sel=payments_sel, opts=(rec["opts"] if rec else {}))

if rec is not None and page not in ("Data Upload", "Data Quality", "Project Info", "Reports"):
    st.caption(f"Dataset: {rec['name']}")

if page == "Overview":
    view_overview(ctx)
elif page == "Data Upload":
    view_upload(ctx)
    st.divider()
    dataset_manager(ctx)
elif page == "Data Quality":
    view_quality(ctx)
elif page == "Sales Analytics":
    view_analytics(ctx)
elif page == "Products":
    view_products(ctx)
elif page == "Product Performance":
    view_product_performance(ctx)
elif page == "Forecast":
    view_forecast(ctx)
elif page == "Model Lab":
    view_model_lab(ctx)
elif page == "Reports":
    view_reports(ctx)
else:
    view_info(ctx)
