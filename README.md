# Sales Forecast Studio

A Streamlit dashboard for **sales analytics and future-sales prediction** (AI/ML Internship Handbook – *Project 3: Machine Learning-Based Sales Prediction*).
It was built from the existing notebooks in this repo (`notebooks/`) and a Kirana (grocery) store dataset, and it also works with other sales files you upload.

![Overview](docs/screenshots/overview.png)

## What it does
- **Uploads**: CSV, Excel (.xlsx/.xls), JSON, TXT, Parquet, PDF, PowerPoint, Word – tables are extracted, shown for inspection, and mapped to standard fields (date, sales, product, quantity…). Prose-only documents never become fake datasets. `.pkl/.joblib` files are *inspected but never loaded* (they can run code).
- **Cleaning** with a visible log (currency symbols, `500 gm → 0.5 kg`, mixed date formats, missing amounts filled from qty × rate, duplicates, returns, outliers). The original data is never modified.
- **Analytics**: KPIs, monthly/daily/yearly trends, weekday & hour patterns, product ranking, Pareto, correlation heat-map, missing values, outliers.
- **Forecasting**: chronological train/test split, baselines + Holt-Winters + Linear / Decision Tree / Random Forest, rolling cross-validation, honest hold-out metrics (MAE, RMSE, R², MAPE), monthly & daily forecasts with prediction intervals, product-wise demand forecasts.
- **Product Performance** (new page): product x month sales table with totals (CSV/Excel), colour heat-map, chart studio (line / bar / stacked / area / donut, optional next-month forecast markers), plain-language *Quick Business Insights*, top/bottom 5, growth arrows, best/worst month, contribution %, traffic-light status, next-month forecast cards, preliminary stock suggestions, ABC classes and a cautious seasonality view. All thresholds are editable in the page (*Rules & thresholds*).
- **Chart-type chooser on every page** (new): each chart has a *Chart type* dropdown, so the same numbers can be drawn in different ways (line, bar, area, step, lollipop, donut, pie, treemap, funnel, radar, histogram, box, violin, ECDF, density, heat-map, dumbbell, scatter...). See the table below.
- **Exports**: CSVs, JSON metrics, PDF report, PowerPoint deck (all generated from the live results).

## Run it
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501. The bundled `data/kirana_sales_clean.csv` loads automatically; use **Data Upload** to add your own.

## Project layout
```
app.py                 entry point (layout, navigation, filters)
src/loaders.py         file -> tables (all formats, safe error handling)
src/prep.py            column detection, cleaning, data-quality report
src/analytics.py       KPIs and aggregations
src/forecasting.py     leakage-safe daily forecasting + monthly aggregation
src/products.py        product-level monthly demand forecasts (reused by Product Performance)
src/product_insights.py  Product Performance logic: monthly matrix, insights, status, ABC, stock rules, seasonality (pure pandas)
src/views_product_perf.py  Product Performance page
src/chart_options.py   chart-type chooser: every chart kind for every data shape (one place to add new kinds)
src/charts.py, theme.py, state.py, context.py, views_*.py   UI
src/reports.py         PDF + PPTX generation
data/                  kirana_sales_raw.csv (original), kirana_sales_clean.csv, kirana_returns.csv, udhaar_*.csv
notebooks/             sales (cleaning), eda, training (original models), udhaar
tests/                 test_core.py (pytest), smoke_apptest.py
docs/                  REQUIREMENTS_AUDIT.md, AI_TOOLS_DECLARATION.md, DATA_CARD.md
```

## Read this before presenting the results
On this dataset day-to-day sales are mostly random. The best models explain only a few percent of daily variation (hold-out R² ≈ 0.0–0.1) and beat a plain average by about 2–8 % MAE.
The app reports that honestly and warns about it. **Monthly totals are far more predictable than single days.** The numbers in the reference mock-up image (R² 0.91–0.95, ₹12.8L, +12.6 %) are design placeholders, not results.

## Chart options per page
| Page | Chart | Options |
|---|---|---|
| Overview | Sales trend & forecast | Line+band, Bars+error bars, Area+band, Interval dots |
| | Model comparison | Grouped bars, Horizontal bars, Lollipop, Radar, Heat table |
| | Top products | Bar (h/v), Donut, Pie, Treemap, Lollipop, Funnel, Radar |
| Data Quality | Missing values | Bars, Lollipop, Donut, Treemap |
| | Outliers | Box, Violin, Histogram, ECDF, Density |
| | Compare two datasets | Line, Grouped bar, Stacked area, Step |
| Sales Analytics | Monthly trend | Line, Line+markers, Bar, Area, Step, Lollipop, Bar+trend line |
| | Daily trend | Line+7-day avg, Line, Bars, Area, Weekly totals, Calendar heat-map |
| | Yearly comparison, weekday, hour | Line, Grouped/Stacked bar, Stacked/100% area, Step · Bar, Line, Area, Lollipop, Radar, Donut |
| | Distributions | Histogram, Box, Violin, ECDF, Density |
| | Correlation | Heat-map, Strongest pairs (bars) |
| | Category-wise | Bar (h/v), Donut, Pie, Treemap, Lollipop, Funnel, Radar |
| Products | Top by revenue / units | same as Category-wise |
| | Pareto | Pareto, Cumulative line, Treemap, Donut |
| | Monthly trend | Line, Grouped/Stacked bar, Stacked/100% area, Step |
| | Growth comparison | Grouped bars, Growth % bars, Dumbbell, Lollipop |
| | Product forecast | Grouped bars, Forecast only, Change %, Dumbbell, Donut, Treemap |
| Product Performance | Chart studio | Line, Bar, Stacked, 100% stacked, Area, 100% area, Donut, Treemap |
| | Top 5 / Bottom 5, ABC, Seasonality | Category kinds · Pareto/Donut/Treemap/Bars · Bars/Line/Radar/Heat strip |
| Forecast | Monthly, Daily, Back-test | Line/Bars/Area with band, Dots · Grouped bars, Lines, Error %, Scatter |
| Model Lab | Comparison, Actual vs predicted, Residuals, Importance | Metric kinds · Line, Area, Bars, Scatter, Error over time · Distribution kinds · Bars, Lollipop, Donut, Treemap, Radar |

Pages without charts (Data Upload, Reports, Project Info) are unchanged. Choosing a different chart type never changes the data, only how it is drawn.

## Tests
```bash
pip install pytest
python -m pytest -q tests/                 # 151 tests (core, Product Performance, every chart type)
python tests/test_chart_sweep.py           # opens every page and selects every chart option (a few minutes)
python tests/smoke_apptest.py              # opens every page headlessly
```

## Product Performance - what it does and does not claim
- Months with no rows are never invented; a month the data only partly covers is marked `*` and left out of growth / best-worst-month / trend maths.
- A growth % is shown only when the previous value is above zero; otherwise the page says *Not enough data*.
- The next-month forecast is the existing `products.forecast_products` result (no new model, no retraining). Products sold in fewer than 3 months get no forecast; sparse ones are marked Low confidence.
- Stock suggestions are **preliminary and sales-based**: the dataset has no stock level, lead time or reorder point.
- Traffic lights look at a product's own trend and forecast, never at how small its sales are.
- Seasonality: with under 24 months nothing is called seasonal; festival months are chosen by the user, and the page only compares averages (not causation).

## Limitations
One year of data cannot reveal yearly seasonality (festivals). Duplicate detection across appended files compares product spellings, so spelling variants are not caught. Scanned PDFs need Tesseract for OCR. See `docs/REQUIREMENTS_AUDIT.md`.
