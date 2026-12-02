"""Column detection, validation, cleaning and data-quality reporting.

Design rules
------------
* The raw DataFrame is never modified. ``standardize`` returns a NEW frame.
* Every row that is dropped, filled or changed is counted in a report that the UI shows.
* Nothing is invented: if sales cannot be determined, the dataset is rejected with a reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROLES = ["date", "sales", "product", "quantity", "price", "order_id", "category", "time", "payment"]
ROLE_LABELS = {
    "date": "Date", "sales": "Sales amount (revenue)", "product": "Product / item",
    "quantity": "Quantity / units", "price": "Unit price / rate", "order_id": "Order / bill ID",
    "category": "Category", "time": "Time of day / hour", "payment": "Payment mode",
}
REQUIRED_ROLES = ["date"]  # sales may alternatively be computed from quantity x price

SYNONYMS = {
    "date": ["bill_date", "order_date", "invoice_date", "sale_date", "sales_date", "transaction_date",
             "date", "day", "timestamp", "datetime", "created_at", "purchase_date"],
    "sales": ["sales_amount", "net_sales", "total_sales", "sales", "revenue", "line_total", "total_amount",
              "amount", "total", "turnover", "net_amount", "value", "sale_amount"],
    "product": ["item", "product", "product_name", "item_name", "sku", "description", "particulars", "name"],
    "quantity": ["qty", "quantity", "units_sold", "units", "pcs", "count", "no_of_items"],
    "price": ["rate", "unit_price", "price", "mrp", "selling_price", "unit_cost"],
    "order_id": ["bill_no", "bill_id", "order_id", "invoice_no", "invoice_id", "invoice", "transaction_id",
                 "receipt_no", "order_no", "bill", "order"],
    "category": ["category", "department", "dept", "segment", "product_category", "group"],
    "time": ["bill_time", "time", "hour", "order_time"],
    "payment": ["payment_mode", "payment_method", "payment_type", "payment", "mode", "tender"],
}

CURRENCY_RE = re.compile(r"(₹|\$|€|£|rs\.?|inr|usd)", re.I)


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


# --------------------------------------------------------------------------- parsing helpers
def to_number(s: pd.Series) -> pd.Series:
    """Parse numbers that may contain currency symbols / thousands separators / (negatives)."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    t = s.astype("string").str.strip()
    neg = t.str.match(r"^\(.*\)$").fillna(False)
    t = t.str.replace(CURRENCY_RE, "", regex=True).str.replace(",", "", regex=False)
    t = t.str.replace(r"[()\s]", "", regex=True)
    out = pd.to_numeric(t, errors="coerce")
    out[neg] = -out[neg].abs()
    return out.astype(float)


def parse_quantity(s: pd.Series) -> tuple[pd.Series, int]:
    """Parse quantities like '2 pcs', '1.0 kg', '500 gm' (grams become kilograms).

    Returns (numeric series, number of gram values converted).
    """
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float), 0
    t = s.astype("string").str.lower().str.strip()
    is_g = t.str.contains(r"\d\s*(?:gm|gms|gram|grams|g)\b", regex=True).fillna(False)
    t = t.str.replace(r"(?:gms|gm|grams|gram|kgs|kg|pcs|pc|nos|no|units|unit|ltr|l)\b", "", regex=True)
    t = t.str.replace(",", "", regex=False).str.strip()
    out = pd.to_numeric(t, errors="coerce").astype(float)
    out[is_g] = out[is_g] / 1000.0
    return out, int(is_g.sum())


def parse_dates(series: pd.Series, dayfirst: bool = True) -> tuple[pd.Series, dict]:
    """Parse mixed date formats. Returns (datetime series, info dict)."""
    info = {"parsed": 0, "failed": 0, "ambiguous": 0, "dayfirst": dayfirst}
    if pd.api.types.is_datetime64_any_dtype(series):
        out = pd.to_datetime(series, errors="coerce")
    else:
        s = series.astype("string").str.strip()
        out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        iso = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").fillna(False)
        if iso.any():
            out[iso] = pd.to_datetime(s[iso], errors="coerce", format="mixed", dayfirst=False)
        rest = (~iso) & s.notna()
        if rest.any():
            out[rest] = pd.to_datetime(s[rest], errors="coerce", format="mixed", dayfirst=dayfirst)
            m = s[rest].str.extract(r"^(\d{1,2})[/-](\d{1,2})[/-]\d{2,4}")
            a, b = pd.to_numeric(m[0], errors="coerce"), pd.to_numeric(m[1], errors="coerce")
            info["ambiguous"] = int(((a <= 12) & (b <= 12) & (a != b)).sum())
    info["parsed"] = int(out.notna().sum())
    info["failed"] = int(out.isna().sum() - series.isna().sum())
    return out, info


def parse_hour(s: pd.Series) -> pd.Series:
    """Hour of day from a time string / datetime / integer hour."""
    if pd.api.types.is_numeric_dtype(s):
        h = pd.to_numeric(s, errors="coerce")
        return h.where((h >= 0) & (h <= 23))
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.hour.astype(float)
    t = pd.to_datetime(s.astype("string").str.strip(), errors="coerce", format="mixed")
    return t.dt.hour.astype(float)


def normalise_payment(s: pd.Series) -> pd.Series:
    low = s.astype("string").str.lower().str.strip()
    mapping = {"cash": "Cash", "upi": "UPI", "gpay": "UPI", "phonepe": "UPI", "paytm": "UPI", "qr": "UPI",
               "udhar": "Credit", "udhaar": "Credit", "khata": "Credit", "credit": "Credit",
               "card": "Card", "debit card": "Card", "credit card": "Card"}
    mapped = low.map(mapping)
    return mapped.fillna(s.astype("string").str.strip().str.title())


# --------------------------------------------------------------------------- column detection
def _share_numeric(s: pd.Series) -> float:
    if len(s) == 0:
        return 0.0
    return float(to_number(s.head(500)).notna().mean())


def _share_dates(s: pd.Series) -> float:
    if len(s) == 0:
        return 0.0
    try:
        d, _ = parse_dates(s.head(500))
        return float(d.notna().mean())
    except Exception:  # noqa: BLE001
        return 0.0


def detect_columns(df: pd.DataFrame) -> dict:
    """Suggest a role -> column mapping using names first, then content checks."""
    cols = list(df.columns)
    normed = {c: norm_name(c) for c in cols}
    taken: set = set()
    mapping: dict = {}

    def candidates(role):
        scored = []
        for c in cols:
            n = normed[c]
            syn = SYNONYMS[role]
            score = 0
            if n in syn:
                score = 100 - syn.index(n)  # earlier synonym = stronger
            else:
                for i, w in enumerate(syn):
                    if len(w) >= 4 and (w in n or n in w) and len(n) >= 4:
                        score = max(score, 40 - i)
            if score:
                scored.append((score, c))
        return [c for _, c in sorted(scored, key=lambda x: -x[0])]

    checks = {
        "date": lambda c: _share_dates(df[c]) >= 0.6,
        "sales": lambda c: _share_numeric(df[c]) >= 0.6,
        "quantity": lambda c: _share_numeric(df[c]) >= 0.5 or df[c].astype(str).str.contains(r"\d").mean() >= 0.5,
        "price": lambda c: _share_numeric(df[c]) >= 0.6,
        "time": lambda c: True,
    }
    for role in ["date", "sales", "product", "quantity", "price", "order_id", "category", "time", "payment"]:
        for c in candidates(role):
            if c in taken:
                continue
            ok = checks.get(role, lambda _c: True)(c)
            if role == "product" and pd.api.types.is_numeric_dtype(df[c]):
                ok = False
            if ok:
                mapping[role] = c
                taken.add(c)
                break
    return mapping


# --------------------------------------------------------------------------- quality report
def quality_report(df: pd.DataFrame, mapping: dict | None = None, dayfirst: bool = True) -> dict:
    """Describe the RAW data (no modification)."""
    rep = {"rows": len(df), "cols": df.shape[1], "warnings": []}
    rep["dtypes"] = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes],
                                  "non_null": df.notna().sum().values,
                                  "missing": df.isna().sum().values,
                                  "missing_pct": (df.isna().mean() * 100).round(2).values,
                                  "unique": [df[c].nunique(dropna=True) for c in df.columns]})
    rep["duplicates"] = int(df.duplicated().sum())
    if rep["duplicates"]:
        rep["warnings"].append(f"{rep['duplicates']:,} exact duplicate rows found (they are kept unless you choose to drop them).")
    miss_total = int(df.isna().sum().sum())
    if miss_total:
        rep["warnings"].append(f"{miss_total:,} missing cells across {int((df.isna().sum() > 0).sum())} column(s).")
    mapping = mapping or {}
    if "date" in mapping:
        d, info = parse_dates(df[mapping["date"]], dayfirst)
        rep["date_info"] = info
        if info["failed"]:
            rep["warnings"].append(f"{info['failed']:,} date value(s) could not be parsed and will be excluded.")
        if info["ambiguous"]:
            rep["warnings"].append(f"{info['ambiguous']:,} dates like 03/04/2025 are ambiguous (day-first vs month-first). "
                                   f"Currently interpreted as {'day-first' if dayfirst else 'month-first'}.")
        if d.notna().any():
            rep["date_range"] = (d.min(), d.max())
    if "sales" in mapping:
        n = to_number(df[mapping["sales"]])
        bad = int(n.isna().sum() - df[mapping["sales"]].isna().sum())
        rep["invalid_sales"] = bad
        if bad:
            rep["warnings"].append(f"{bad:,} non-numeric value(s) in the sales column.")
        if (n < 0).any():
            rep["warnings"].append(f"{int((n < 0).sum()):,} negative sales values (possible returns).")
    num = df.apply(to_number)
    num = num.loc[:, num.notna().mean() > 0.6]
    rep["numeric_summary"] = num.describe().T.round(2) if not num.empty else pd.DataFrame()
    return rep


# --------------------------------------------------------------------------- standardise
@dataclass
class PrepOptions:
    dayfirst: bool = True
    sales_source: str = "column_fill"      # column | column_fill | qty_x_price
    duplicates: str = "keep"               # keep | drop
    negatives: str = "returns"             # returns | keep | drop
    missing_sales: str = "drop"            # drop | zero
    outliers: str = "keep"                 # keep | cap | drop
    outlier_k: float = 1.5
    normalise_text: bool = True
    missing_dates: str = "zero"            # zero | interpolate | leave   (used when building daily series)


@dataclass
class StdResult:
    df: pd.DataFrame | None
    returns: pd.DataFrame
    report: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    error: str | None = None


def standardize(raw: pd.DataFrame, mapping: dict, opts: PrepOptions | None = None) -> StdResult:
    """Build the processed dataset from RAW + mapping. RAW is never touched."""
    opts = opts or PrepOptions()
    rep: dict = {"rows_in": len(raw), "steps": []}
    warns: list = []

    def log(msg):
        rep["steps"].append(msg)

    if "date" not in mapping or mapping["date"] not in raw.columns:
        return StdResult(None, pd.DataFrame(), rep, warns, "A date column is required. Map one in the column-mapping panel.")

    w = pd.DataFrame(index=raw.index)
    w["date"], dinfo = parse_dates(raw[mapping["date"]], opts.dayfirst)
    rep["dates"] = dinfo

    # quantity / price
    qty = price = None
    if mapping.get("quantity") in raw.columns:
        qty, n_g = parse_quantity(raw[mapping["quantity"]])
        w["quantity"] = qty
        if n_g:
            log(f"Converted {n_g:,} gram quantities to kg (e.g. 500 gm -> 0.5).")
    if mapping.get("price") in raw.columns:
        price = to_number(raw[mapping["price"]])
        w["price"] = price

    # sales amount
    col_sales = to_number(raw[mapping["sales"]]) if mapping.get("sales") in raw.columns else None
    calc = (qty * price) if (qty is not None and price is not None) else None
    src = opts.sales_source
    if src == "qty_x_price":
        if calc is None:
            return StdResult(None, pd.DataFrame(), rep, warns, "Sales = quantity x price needs both a quantity and a price column.")
        sales = calc
        log("Sales amount computed as quantity x price.")
    elif col_sales is None:
        if calc is None:
            return StdResult(None, pd.DataFrame(), rep, warns,
                             "No sales/revenue column is mapped and it cannot be computed (need quantity and price). "
                             "Forecasting is unavailable until a sales amount exists.")
        sales = calc
        log("No sales column mapped - using quantity x price.")
    else:
        sales = col_sales.copy()
        if src == "column_fill" and calc is not None:
            gap = sales.isna() & calc.notna()
            if gap.any():
                sales[gap] = calc[gap]
                log(f"Filled {int(gap.sum()):,} missing sales amounts using quantity x price.")
        if calc is not None:
            both = sales.notna() & calc.notna()
            mism = int(((sales[both] - calc[both]).abs() > 1).sum())
            rep["amount_mismatch"] = mism
            if mism:
                warns.append(f"{mism:,} rows where the sales amount differs from quantity x price by more than 1.")
    w["sales"] = sales
    # fill in quantity from amount/price when quantity is missing
    if qty is not None and price is not None:
        gap = w["quantity"].isna() & w["sales"].notna() & price.notna() & (price != 0)
        if gap.any():
            w.loc[gap, "quantity"] = (w.loc[gap, "sales"] / price[gap]).round(3)
            log(f"Derived {int(gap.sum()):,} missing quantities from amount / price.")

    # text / categorical columns
    for role in ("product", "category", "order_id", "payment"):
        c = mapping.get(role)
        if c in raw.columns:
            v = raw[c].astype("string")
            if role in ("product", "category") and opts.normalise_text:
                v = v.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
            elif role == "order_id":
                v = v.str.strip()
            if role == "payment":
                v = normalise_payment(raw[c])
            w[role] = v
    if mapping.get("time") in raw.columns:
        w["hour"] = parse_hour(raw[mapping["time"]])
    elif pd.api.types.is_datetime64_any_dtype(raw[mapping["date"]]) or (w["date"].dt.hour.fillna(0) > 0).any():
        w["hour"] = w["date"].dt.hour.astype(float)
    # keep original row number for traceability; duplicates are judged on ALL raw columns
    w["source_row"] = np.arange(len(raw)) + 2  # +2 = header line + 1-based

    # ---- drop invalid dates
    bad_date = w["date"].isna()
    if bad_date.any():
        log(f"Excluded {int(bad_date.sum()):,} rows with missing/unparseable dates.")
    w = w[~bad_date].copy()
    w["date"] = w["date"].dt.normalize()

    # ---- missing sales
    miss = w["sales"].isna()
    if miss.any():
        if opts.missing_sales == "zero":
            w.loc[miss, "sales"] = 0.0
            log(f"Set {int(miss.sum()):,} missing sales amounts to 0.")
        else:
            w = w[~miss]
            log(f"Dropped {int(miss.sum()):,} rows with no sales amount (not recoverable).")

    # ---- duplicates
    key_cols = [c for c in w.columns if c not in ("source_row",)]
    mapped_src = {v for v in mapping.values() if v in raw.columns}
    extra = raw.loc[w.index, [c for c in raw.columns if c not in mapped_src]].astype("string").fillna("")
    keys = pd.concat([w[key_cols].astype("string").fillna(""), extra.add_prefix("raw__")], axis=1)
    w["_dup"] = keys.duplicated().values
    dups = int(w["_dup"].sum())
    rep["duplicates_found"] = dups
    if dups and opts.duplicates == "drop":
        w = w[~w["_dup"]]
        log(f"Dropped {dups:,} exact duplicate rows.")
    elif dups:
        warns.append(f"{dups:,} duplicate rows kept (could double-count revenue). Choose 'drop' in Data Quality if they are errors.")

    # ---- negatives / returns
    neg = (w["sales"] < 0) | (w["quantity"] < 0 if "quantity" in w else False)
    returns = w[neg].copy()
    if neg.any():
        if opts.negatives == "returns":
            w = w[~neg]
            log(f"Separated {int(neg.sum()):,} return rows (negative amount/quantity) - excluded from sales.")
        elif opts.negatives == "drop":
            w = w[~neg]
            returns = returns.iloc[0:0]
            log(f"Dropped {int(neg.sum()):,} negative rows.")
        else:
            returns = returns.iloc[0:0]
            log(f"Kept {int(neg.sum()):,} negative rows (they reduce net sales).")

    # ---- outliers (flag always)
    if len(w) >= 8:
        q1, q3 = w["sales"].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - opts.outlier_k * iqr, q3 + opts.outlier_k * iqr
        flag = (w["sales"] < lo) | (w["sales"] > hi)
        w["is_outlier"] = flag
        rep["outliers"] = {"bounds": (float(lo), float(hi)), "count": int(flag.sum())}
        if opts.outliers == "drop" and flag.any():
            w = w[~flag]
            log(f"Dropped {int(flag.sum()):,} outlier rows outside [{lo:,.0f}, {hi:,.0f}].")
        elif opts.outliers == "cap" and flag.any():
            w["sales_original"] = w["sales"]
            w["sales"] = w["sales"].clip(lo, hi)
            log(f"Capped {int(flag.sum()):,} outlier amounts to [{lo:,.0f}, {hi:,.0f}] (original kept in 'sales_original').")
    else:
        w["is_outlier"] = False

    w = w.drop(columns="_dup").sort_values("date", kind="stable").reset_index(drop=True)
    returns = returns.drop(columns="_dup", errors="ignore")
    rep["rows_out"] = len(w)
    rep["returns_rows"] = len(returns)
    if w.empty:
        return StdResult(None, returns, rep, warns, "No usable rows remain after validation.")
    if "product" not in w:
        warns.append("No product column mapped - product-level analysis and product forecasts are unavailable.")
    return StdResult(w, returns, rep, warns, None)


# --------------------------------------------------------------------------- suitability
def assess_suitability(df: pd.DataFrame, mapping: dict) -> dict:
    """Is this table plausibly a sales table? Returns {'ok','level','messages'}."""
    msgs, level = [], "ok"
    if len(df) < 5:
        return {"ok": False, "level": "error", "messages": [f"Only {len(df)} row(s) - far too small for sales analysis."]}
    if "date" not in mapping:
        level = "error"
        msgs.append("No date-like column detected - time-based analysis and forecasting are impossible. Map a date column manually if one exists.")
    has_sales = "sales" in mapping or ("quantity" in mapping and "price" in mapping)
    if not has_sales:
        level = "error"
        msgs.append("No sales amount detected (and no quantity x price pair). Map a revenue/amount column.")
    if level != "error":
        d, _ = parse_dates(df[mapping["date"]])
        span = (d.max() - d.min()).days if d.notna().any() else 0
        if span < 60:
            level = "warn"
            msgs.append(f"Only {span} days of history - forecasting will be limited or unavailable (need roughly 8+ weeks).")
        if "product" not in mapping:
            msgs.append("No product column - product-level analysis will be unavailable.")
    return {"ok": level != "error", "level": level, "messages": msgs}


def check_compatibility(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Column/type compatibility check used before append/merge."""
    ca, cb = set(a.columns), set(b.columns)
    return {"common": sorted(ca & cb), "only_a": sorted(ca - cb), "only_b": sorted(cb - ca),
            "compatible_append": len(ca & cb) >= max(3, int(0.7 * min(len(ca), len(cb)))) if ca and cb else False}
