# Data card

| File | Rows | Description |
|---|---|---|
| `kirana_sales_raw.csv` | 9,469 | Original, untouched export: Kirana store, Lucknow, Apr 2025 – Mar 2026; 259 item spellings, mixed formats |
| `kirana_sales_clean.csv` | 9,208 | After cleaning (221 duplicates removed, 40 returns separated, formats fixed, 62 items) |
| `kirana_returns.csv` | 40 | Return lines (negative quantity) kept apart from sales |
| `udhaar_payments_*.csv` | 98 | Customer credit repayments – a different table, **not** used for sales forecasting |

**Source / data type – YOU MUST COMPLETE THIS.** The line in `notebooks/sales.ipynb` ("Data type: …") is still a placeholder.
Write truthfully whether the data is (a) exported from a real store's register or (b) synthetic/created for this project. The handbook requires the dataset source to be described.
