# Requirement verification (Handbook Project 3 + general submission rules)

Status = state of the ORIGINAL notebooks → state after the app. "Verified" = I ran it; see "How verified".

| # | Requirement | Handbook expectation | Existing implementation (notebooks) | Status before → after | How verified |
|---|---|---|---|---|---|
| 1 | Dataset + source described | Describe dataset source | `sales.ipynb` describes store, period, columns; the "Data type" line is an unfilled placeholder | Partial → Partial (you must fill it; `docs/DATA_CARD.md`) | read notebook |
| 2 | Data loading | Load historical sales | CSV via pandas | Complete → Complete (+ 8 more formats) | pytest, manual format tests |
| 3 | Missing values | Handle | 510 missing amounts recovered via qty × rate | Complete → Complete (app reproduces it) | `test_raw_export_reproduces_notebook_cleaning` |
| 4 | Duplicates | Detect/handle | 221 removed | Complete → Complete (user-selectable) | same test |
| 5 | Outliers | Handle/inspect | IQR inspected, kept | Complete → Complete (keep/cap/drop) | Data Quality page |
| 6 | Date/time features | Extract | day, weekend, month, day-of-month, hour | Complete → Complete | code |
| 7 | EDA, trends, features | EDA | `eda.ipynb` 8 charts | Complete → Complete (interactive) | AppTest all pages |
| 8 | ≥3 regression models | LR, DT, RF | `training.ipynb` | Complete → Complete (+ baselines, Holt-Winters) | pytest |
| 9 | Metrics | MAE, RMSE, R² | Reported | Complete → Complete (+MAPE, CV) | pytest |
| 10 | Train/test method | No leakage | Chronological 80/20 ✔, but evaluated one-step-ahead with *actual* lags, so it cannot forecast the future | Partial → Complete (multi-step, CV selection) | `test_no_leakage_from_test_period` |
| 11 | Future forecasting | (optional) monthly forecasting | **Missing** – notebooks never forecast beyond the test set | Missing → Complete | `test_monthly_forecast_covers_requested_months` |
| 12 | Product-wise predictions | (optional) | **Missing** (only historical ranking) | Missing → Complete | `test_product_forecast_values` |
| 13 | Best product | (optional) | Historical top 10 in EDA | Complete → Complete (+ forecast top product) | UI |
| 14 | Dashboard (trend + actual vs predicted) | Interactive dashboard | **Missing** | Missing → Complete | AppTest + screenshots |
| 15 | Report | Problem, objectives, method, results, limits | none yet (notebook text only) | Missing → Partial (PDF analysis report generated; written project report still yours) | PDF generated |
| 16 | GitHub repo + README | README, setup | none | Missing → Partial (files ready; push yourself) | — |
| 17 | Presentation 8–12 slides | Slides | none | Missing → Complete (11-slide PPTX; review/edit) | PPTX generated and re-read |
| 18 | Demo video 3–5 min | Recording | none | Missing → Missing | cannot be generated |
| 19 | AI tools declaration | List tools | none | Missing → Partial (draft) | — |
| 20 | File upload, error handling | (master prompt) | none | Missing → Complete | tests for empty/corrupt/protected/unsupported |

## Issues found in the existing work
1. **Model skill is near zero.** Notebook results: Linear R² 0.02, Decision Tree −0.77 (worse than a constant), Random Forest 0.04; MAE only ~4 % better than predicting the mean. Not a coding bug – daily sales are mostly noise – but it must be stated honestly in the report.
2. One-step-ahead evaluation (actual yesterday's sales as input) flatters lag models and cannot be used for a real forecast. The app reports multi-step errors and shows the one-step MAE separately.
3. `Month` as a feature with only 12 months can only memorise one year; the app uses month-of-year only with ≥ 2 years of data.
4. 221 "exact duplicates" were dropped; repeated identical lines within one bill can be genuine. Assumption should be documented.
5. The dataset-source placeholder is unfilled (handbook requires it).
6. The reference image's numbers (R² 0.91–0.95, ₹12.8L, +12.6 %, "Wireless Headphones") do not come from this data.

## Not verified / limitations
- Scanned-PDF OCR code path (needs Tesseract; the "OCR unavailable" message path was exercised only indirectly).
- Layout on small phone screens (checked on a desktop-width browser only).
- Google-Fonts (Poppins) loads only online; offline falls back to a system font.
- Streamlit versions other than the tested 1.67 / pandas 3.0 – the code avoids deprecated arguments, but newer releases may change CSS selectors for the sidebar.
