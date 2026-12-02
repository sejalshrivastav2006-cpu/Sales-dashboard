"""Pages: Data Upload (multi-format, mapping, append/merge/compare) and Data Quality & Preprocessing."""
from __future__ import annotations

import html
from dataclasses import asdict

import pandas as pd
import streamlit as st

from . import analytics as an
from . import charts as ch
from . import prep
from . import state as S
from .context import Ctx
from .loaders import SUPPORTED_EXTENSIONS
from . import chart_options as co
from .theme import chip, note, panel_title, show_df, show_plot

NONE = "— not available —"
IDENTITY = {"date": "date", "sales": "sales", "product": "product", "quantity": "quantity", "price": "price",
            "order_id": "order_id", "category": "category", "time": "hour", "payment": "payment"}


def mapping_editor(raw: pd.DataFrame, mapping: dict, key: str) -> dict:
    cols = [NONE] + list(raw.columns)
    out = {}
    grid = st.columns(3)
    for i, role in enumerate(prep.ROLES):
        cur = mapping.get(role)
        idx = cols.index(cur) if cur in cols else 0
        v = grid[i % 3].selectbox(prep.ROLE_LABELS[role], cols, index=idx, key=f"{key}-map-{role}")
        if v != NONE:
            out[role] = v
    return out


def opts_editor(opts: dict, key: str, full: bool = False) -> dict:
    o = dict(opts)
    a, b, c = st.columns(3)
    o["dayfirst"] = a.checkbox("Dates are day-first (31/12/2025)", o["dayfirst"], key=f"{key}-df")
    o["sales_source"] = b.selectbox("Sales amount from", ["column_fill", "column", "qty_x_price"],
                                    index=["column_fill", "column", "qty_x_price"].index(o["sales_source"]),
                                    format_func={"column_fill": "Column (fill gaps with qty × price)", "column": "Column only",
                                                 "qty_x_price": "Quantity × price"}.get, key=f"{key}-ss")
    o["missing_sales"] = c.selectbox("Rows with no sales amount", ["drop", "zero"], index=["drop", "zero"].index(o["missing_sales"]),
                                     format_func={"drop": "Drop them", "zero": "Treat as 0"}.get, key=f"{key}-ms")
    if full:
        d, e, f = st.columns(3)
        o["duplicates"] = d.selectbox("Exact duplicate rows", ["keep", "drop"], index=["keep", "drop"].index(o["duplicates"]),
                                      format_func={"keep": "Keep (flag only)", "drop": "Drop duplicates"}.get, key=f"{key}-du")
        o["negatives"] = e.selectbox("Negative amounts / returns", ["returns", "keep", "drop"], index=["returns", "keep", "drop"].index(o["negatives"]),
                                     format_func={"returns": "Separate as returns", "keep": "Keep (net sales)", "drop": "Drop"}.get, key=f"{key}-ng")
        o["outliers"] = f.selectbox("Outliers (IQR rule)", ["keep", "cap", "drop"], index=["keep", "cap", "drop"].index(o["outliers"]),
                                    format_func={"keep": "Keep (flag only)", "cap": "Cap to bounds", "drop": "Drop"}.get, key=f"{key}-ol")
        g, h, i = st.columns(3)
        o["outlier_k"] = g.number_input("IQR multiplier", 1.0, 5.0, float(o["outlier_k"]), 0.5, key=f"{key}-k")
        o["normalise_text"] = h.checkbox("Tidy product text (trim, Title Case)", o["normalise_text"], key=f"{key}-nt")
        o["missing_dates"] = i.selectbox("Calendar days with no records", ["zero", "interpolate", "leave"],
                                         index=["zero", "interpolate", "leave"].index(o["missing_dates"]),
                                         format_func={"zero": "Count as ₹0", "interpolate": "Interpolate", "leave": "Leave empty (blocks forecasting)"}.get,
                                         key=f"{key}-md")
    return o


# =========================================================================== UPLOAD
def view_upload(ctx: Ctx):
    st.markdown("### Data Upload")
    st.caption("Supported: " + ", ".join("." + e for e in SUPPORTED_EXTENSIONS) +
               ". Your original file is never modified; a separate processed copy is built from it.")
    files = st.file_uploader("Drop one or more files", type=SUPPORTED_EXTENSIONS, accept_multiple_files=True, key="uploader")
    for f in files or []:
        data = f.getvalue()
        ex = S.cached_parse(f.name, data)
        key = f"{f.name}-{len(data)}"
        badge = {"tabular": chip("tables found", "ok"), "document": chip("text only", "warn"), "model": chip("model file", "info"),
                 "error": chip("cannot read", "bad"), "empty": chip("empty", "bad")}.get(ex.kind, "")
        with st.expander(f"{f.name}  ·  {ex.fmt.upper()}  ·  {len(data) / 1024:,.1f} KB", expanded=True):
            st.markdown(badge, unsafe_allow_html=True)
            for e in ex.errors:
                note(html.escape(e), "bad")
            for w in ex.warnings:
                note(html.escape(w), "warn")
            for n in ex.notes:
                st.caption("ℹ " + n)
            if ex.kind == "model" and ex.model_report and ex.model_report.get("globals"):
                st.caption("Static inspection (nothing executed): " + ", ".join(ex.model_report["globals"][:12]))
            if ex.text and not ex.tables:
                with st.expander("Extracted text (read-only)"):
                    st.text(ex.text[:4000] + ("…" if len(ex.text) > 4000 else ""))
            if ex.tables:
                _import_panel(ctx, ex, key)


def _import_panel(ctx: Ctx, ex, key: str):
    names = list(ex.tables)
    tname = names[0] if len(names) == 1 else st.selectbox("This file contains several tables – choose one", names, key=f"{key}-tbl")
    raw = ex.tables[tname]
    st.session_state.extra_tables[f"{ex.filename} :: {tname}"] = raw
    st.markdown(f"**Extracted table:** {len(raw):,} rows × {raw.shape[1]} columns – please inspect before analysis")
    show_df(raw.head(100), height=230)
    if f"{key}-{tname}-m0" not in st.session_state:
        st.session_state[f"{key}-{tname}-m0"] = prep.detect_columns(raw)
    st.markdown("**Column mapping** (auto-detected – adjust if needed)")
    mapping = mapping_editor(raw, st.session_state[f"{key}-{tname}-m0"], f"{key}-{tname}")
    opts = opts_editor(asdict(prep.PrepOptions()), f"{key}-{tname}-o")
    suit = prep.assess_suitability(raw, mapping)
    for m in suit["messages"]:
        note(html.escape(m), "bad" if suit["level"] == "error" else "warn")
    if suit["ok"]:
        q = S.cached_quality(raw, mapping, opts["dayfirst"])
        for w in q["warnings"]:
            st.caption("⚠ " + w)
        res = S.cached_standardize(raw, mapping, opts)
        if res.error:
            note(html.escape(res.error), "bad")
            return
        for s in res.report["steps"]:
            st.caption("• " + s)
        st.caption(f"{res.report['rows_in']:,} rows in → {res.report['rows_out']:,} usable rows")
    else:
        return
    mode_opts = ["Add as a new dataset", "Replace the active dataset"]
    act = S.active_record()
    if act and S.processed(act).df is not None:
        mode_opts += ["Append to the active dataset", "Merge with the active dataset (join on keys)"]
    mode = st.radio("What should happen with this file?", mode_opts, key=f"{key}-{tname}-mode", horizontal=False)
    name = st.text_input("Dataset name", f"{ex.filename}" + (f" – {tname}" if len(names) > 1 else ""), key=f"{key}-{tname}-nm")
    extra = {}
    if mode.startswith("Append") or mode.startswith("Merge"):
        extra = _combine_controls(act, res, mode, f"{key}-{tname}")
    if st.button("Load into dashboard", type="primary", key=f"{key}-{tname}-go"):
        _load(raw, mapping, opts, res, ex, name, mode, act, extra)


def _combine_controls(act: dict, new_res, mode: str, key: str) -> dict:
    old = S.processed(act).df
    new = new_res.df
    comp = prep.check_compatibility(old, new)
    ov = (max(old["date"].min(), new["date"].min()), min(old["date"].max(), new["date"].max()))
    extra = {}
    if mode.startswith("Append"):
        roles_old = {c for c in ("product", "quantity", "order_id", "category") if c in old}
        roles_new = {c for c in ("product", "quantity", "order_id", "category") if c in new}
        if roles_old != roles_new:
            note("Column sets differ (" + ", ".join(sorted(roles_old ^ roles_new)) + "). Missing columns will be empty for the other file's rows.", "warn")
        if ov[0] <= ov[1]:
            note(f"The two files overlap in time ({ov[0]:%d %b %Y} – {ov[1]:%d %b %Y}). Check this is intended.", "warn")
        keys = [c for c in ("date", "order_id", "product", "quantity", "sales") if c in old and c in new]
        dup = pd.merge(new[keys].drop_duplicates(), old[keys].drop_duplicates(), on=keys).shape[0]
        extra["drop_dups"] = False
        if dup:
            extra["drop_dups"] = st.checkbox(f"Drop {dup:,} rows of the new file that already exist in the active dataset", True, key=f"{key}-dd")
        extra["keys"] = keys
    else:
        cand = [c for c in ("date", "order_id", "product", "category") if c in old and c in new]
        keys = st.multiselect("Join keys", cand, default=[c for c in cand if c == "product"] or cand[:1], key=f"{key}-jk")
        extra["keys"] = keys
        if keys:
            dup = int(new.duplicated(subset=keys).sum())
            if dup:
                note(f"The new file has {dup:,} repeated key combinations; merging would multiply rows and <b>double-count revenue</b>. "
                     "Choose more specific keys or aggregate the file first.", "bad")
                extra["blocked"] = True
    return extra


def _load(raw, mapping, opts, res, ex, name, mode, act, extra):
    if mode.startswith("Add") or mode.startswith("Replace"):
        if mode.startswith("Replace") and act:
            S.remove_dataset(act["name"])
        rec = {"name": S.unique_name(name), "source": "upload", "fmt": ex.fmt, "raw": raw, "mapping": mapping, "opts": opts,
               "notes": ex.notes, "version": 1}
        S.add_dataset(rec)
        st.success(f"Loaded '{rec['name']}'. All pages now use it.")
        return
    old = S.processed(act).df
    new = res.df
    if mode.startswith("Append"):
        if extra.get("drop_dups"):
            k = extra["keys"]
            m = new.merge(old[k].drop_duplicates(), on=k, how="left", indicator=True)
            new = m[m["_merge"] == "left_only"].drop(columns="_merge")
        comb = pd.concat([old, new], ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
        label = f"{act['name']} + {name}"
    else:
        if extra.get("blocked") or not extra.get("keys"):
            st.error("Pick safe join keys first (see the message above).")
            return
        right = new.drop(columns=[c for c in ("source_row", "is_outlier", "sales", "date") if c in new and c not in extra["keys"]])
        comb = old.merge(right, on=extra["keys"], how="left", suffixes=("", "_new"))
        if len(comb) != len(old):
            st.error("Merge would change the row count – aborted to protect revenue totals.")
            return
        label = f"{act['name']} ⨝ {name}"
    comb = comb.drop(columns=[c for c in ("source_row", "is_outlier") if c in comb])
    mp = {r: c for r, c in IDENTITY.items() if c in comb.columns}
    o = asdict(prep.PrepOptions(sales_source="column", duplicates="keep", negatives="keep"))
    rec = {"name": S.unique_name(label), "source": "append" if mode.startswith("Append") else "merge", "fmt": "combined",
           "raw": comb, "mapping": mp, "opts": o, "notes": ["Combined dataset stored in standardised form; originals are kept."], "version": 1}
    S.add_dataset(rec)
    st.success(f"Created '{rec['name']}' ({len(comb):,} rows) and made it active. The original datasets are still available.")


def dataset_manager(ctx: Ctx):
    ds = S.datasets()
    st.markdown("### Datasets in this session")
    if not ds:
        note("No dataset loaded yet.", "warn")
        return
    for nm, rec in list(ds.items()):
        r = S.processed(rec)
        c1, c2, c3, c4 = st.columns([4, 2, 1.2, 1.2])
        c1.markdown(f"**{html.escape(nm)}**" + ("  " + chip("active", "ok") if nm == st.session_state.active else ""), unsafe_allow_html=True)
        c2.caption(f"{rec['source']} · {len(rec['raw']):,} raw rows → {0 if r.df is None else len(r.df):,} usable")
        if nm != st.session_state.active and c3.button("Use", key=f"use-{nm}"):
            st.session_state.active = nm
            st.rerun()
        if c4.button("Remove", key=f"rm-{nm}"):
            S.remove_dataset(nm)
            st.rerun()
    ok = [n for n, r in ds.items() if S.processed(r).df is not None]
    if len(ok) >= 2:
        st.markdown("#### Compare two datasets")
        a, b = st.columns(2)
        n1 = a.selectbox("Dataset A", ok, 0, key="cmp_a")
        n2 = b.selectbox("Dataset B", ok, 1, key="cmp_b")
        if n1 != n2:
            A, B = S.processed(ds[n1]).df, S.processed(ds[n2]).df
            cmp = pd.concat({n1[:40]: an.monthly_series(A).set_index("month_start")["sales"],
                             n2[:40]: an.monthly_series(B).set_index("month_start")["sales"]}, axis=1).sort_index()
            k_cmp = co.pick("Chart type", ["Line", "Bar (grouped)", "Area (stacked)", "Step line"], "cmp_kind", 0)
            show_plot(co.multi_series(cmp.fillna(0), k_cmp, "Monthly sales (₹)", 330, tickformat="%b %Y"), key="cmp_chart")
            kk = pd.DataFrame({"Metric": ["Total sales", "Records", "From", "To"],
                               n1[:30]: [an.fmt_inr(A.sales.sum()), f"{len(A):,}", f"{A.date.min():%d %b %Y}", f"{A.date.max():%d %b %Y}"],
                               n2[:30]: [an.fmt_inr(B.sales.sum()), f"{len(B):,}", f"{B.date.min():%d %b %Y}", f"{B.date.max():%d %b %Y}"]})
            show_df(kk)
            if A.date.max() < B.date.min() or B.date.max() < A.date.min():
                st.caption("The datasets cover different periods; compare totals with care.")


# =========================================================================== QUALITY
def view_quality(ctx: Ctx):
    rec = ctx.rec
    st.markdown("### Data Quality & Preprocessing")
    if rec is None:
        note("No dataset loaded.", "warn")
        return
    raw = rec["raw"]
    st.caption(f"Active dataset: **{rec['name']}** · original data is preserved; everything below is derived from it.")
    with st.expander("Column mapping & preprocessing options", expanded=ctx.std is None or ctx.std.error is not None):
        mp = mapping_editor(raw, rec["mapping"], f"q{rec['name']}")
        op = opts_editor(rec["opts"], f"q{rec['name']}", full=True)
        if st.button("Apply and reprocess", type="primary", key="q_apply"):
            S.update_record(rec, mapping=mp, opts=op)
            st.rerun()
    q = S.cached_quality(raw, rec["mapping"], rec["opts"]["dayfirst"])
    std = ctx.std
    a, b, c, d = st.columns(4)
    for col, (lbl, val) in zip((a, b, c, d), (("Original rows", f"{q['rows']:,}"), ("Columns", q["cols"]),
                                              ("Duplicate rows (raw)", f"{q['duplicates']:,}"),
                                              ("Usable rows after processing", "—" if std is None or std.df is None else f"{len(std.df):,}"))):
        with col, st.container(border=True):
            st.markdown(f"<div class='muted'>{lbl}</div><div style='font-size:1.6rem;font-weight:700'>{val}</div>", unsafe_allow_html=True)
    if q["warnings"]:
        note("<b>Data quality warnings</b><br>" + "<br>".join("• " + html.escape(w) for w in q["warnings"]), "warn")
    else:
        note("No data quality warnings on the raw data.", "ok")
    if std is not None:
        if std.error:
            note(html.escape(std.error), "bad")
        else:
            for w in std.warnings:
                st.caption("⚠ " + w)
    t1, t2, t3, t4 = st.tabs(["Overview", "Missing values", "Outliers", "Processing log"])
    with t1:
        di = q.get("date_info")
        if di:
            st.markdown(f"**Date parsing:** {di['parsed']:,} parsed · {di['failed']:,} failed · {di['ambiguous']:,} ambiguous "
                        f"({'day-first' if di['dayfirst'] else 'month-first'})" + (f" · range {q['date_range'][0]:%d %b %Y} – {q['date_range'][1]:%d %b %Y}" if "date_range" in q else ""))
        show_df(q["dtypes"], height=300)
        if not q["numeric_summary"].empty:
            st.markdown("**Numeric summary**")
            show_df(q["numeric_summary"].reset_index().rename(columns={"index": "column"}), height=240)
        st.markdown("**Raw data preview**")
        show_df(raw.head(50), height=250)
    with t2:
        with st.container(border=True):
            panel_title("alert", "Missing-value analysis (raw data)")
            if q["dtypes"]["missing"].sum() == 0:
                st.write("No missing values.")
            else:
                k_ms = co.pick("Chart type", co.MISSING_KINDS, "q_miss_kind", 0)
                show_plot(co.missing_options(q["dtypes"][["column", "missing_pct"]], k_ms), key="q_miss")
    with t3:
        if std is None or std.df is None:
            note("Outlier analysis needs a valid processed dataset.", "")
        else:
            o = an.outlier_summary(std.df, rec["opts"]["outlier_k"])
            if "line" in o:
                st.markdown(f"**Line amounts:** {o['line']['count']:,} of {o['line']['n']:,} outside [{o['line']['low']:,.0f}, {o['line']['high']:,.0f}] "
                            "(flagged, not removed unless you choose so). Large lines are often legitimate big-ticket items.")
            if "daily" in o:
                st.markdown(f"**Daily totals:** {o['daily']['count']} unusual day(s) outside [{o['daily']['low']:,.0f}, {o['daily']['high']:,.0f}]")
                if o["daily"]["count"]:
                    show_df(o["daily"]["days"].rename("sales").reset_index(), height=180)
            with st.container(border=True):
                daily, _ = an.daily_series(std.df)
                import pandas as _pd
                bx = _pd.DataFrame({"Line amount": std.df["sales"].reset_index(drop=True)})
                bx2 = _pd.DataFrame({"Daily total": daily.reset_index(drop=True)})
                k_bx = co.pick("Chart type", ["Box plot", "Violin", "Histogram", "Cumulative (ECDF)", "Density curve"], "q_box_kind", 0)
                cb1, cb2 = st.columns(2)
                with cb1:
                    st.caption("Line amount")
                    show_plot(co.distribution(bx["Line amount"], "Line amount (₹)", k_bx, 40, 300), key="q_box1")
                with cb2:
                    st.caption("Daily total")
                    show_plot(co.distribution(bx2["Daily total"], "Daily total (₹)", k_bx, 30, 300), key="q_box2")
    with t4:
        if std is not None and std.report:
            r = std.report
            st.markdown(f"**{r.get('rows_in', 0):,}** raw rows → **{r.get('rows_out', 0):,}** processed rows")
            for s in r.get("steps", []):
                st.markdown("• " + s)
            if not r.get("steps"):
                st.write("No rows were changed.")
            if r.get("duplicates_found") and rec["opts"]["duplicates"] == "keep":
                st.caption(f"{r['duplicates_found']:,} duplicate rows were found and kept.")
            if r.get("amount_mismatch"):
                st.caption(f"{r['amount_mismatch']:,} rows have amount ≠ quantity × price.")
            if std.returns is not None and len(std.returns):
                st.markdown(f"**Separated returns:** {len(std.returns):,} rows")
                show_df(std.returns.head(100), height=200)
                st.download_button("Download returns (CSV)", std.returns.to_csv(index=False).encode(), "returns.csv", "text/csv", key="dl_ret")
    if std is not None and std.df is not None:
        st.download_button("⬇ Download processed dataset (CSV)", std.df.to_csv(index=False).encode(), "processed_sales.csv", "text/csv", key="dl_proc")
