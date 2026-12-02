"""File ingestion: detect format, extract tables/text, never fabricate data.

Every loader returns an :class:`Extracted` object. Loaders never raise for
"normal" problems (corrupt / empty / protected files); they put a readable
message in ``Extracted.errors`` instead so the UI can show it.
"""
from __future__ import annotations

import csv
import io
import json
import pickletools
import re
from dataclasses import dataclass, field

import pandas as pd

SUPPORTED_EXTENSIONS = [
    "csv", "xlsx", "xls", "json", "txt", "pdf", "pptx", "docx",
    "parquet", "pkl", "joblib",
]

OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy Office / encrypted OOXML container

DANGEROUS_PICKLE_NAMES = {
    "os", "posix", "nt", "subprocess", "builtins", "__builtin__", "eval", "exec",
    "system", "popen", "__import__", "socket", "shutil", "pty", "commands",
    "importlib", "runpy", "webbrowser", "ctypes",
}


@dataclass
class Extracted:
    filename: str
    fmt: str
    tables: dict = field(default_factory=dict)      # name -> DataFrame
    text: str = ""                                  # free text found in the file
    notes: list = field(default_factory=list)       # informational messages
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    kind: str = "tabular"                           # tabular | document | model | empty | error
    model_report: dict | None = None

    @property
    def ok(self) -> bool:
        return not self.errors and bool(self.tables)


# --------------------------------------------------------------------------- helpers
def _ext(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def _unique_columns(cols) -> list:
    seen, out = {}, []
    for i, c in enumerate(cols):
        c = "" if c is None else str(c).strip()
        if not c or c.lower() in ("nan", "none"):
            c = f"column_{i + 1}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        out.append(c)
    return out


def _looks_numeric(v) -> bool:
    s = re.sub(r"[₹$€£,\s]|Rs\.?|INR", "", str(v), flags=re.I)
    try:
        float(s)
        return True
    except ValueError:
        return False


def rows_to_frame(rows: list) -> pd.DataFrame | None:
    """Turn rows extracted from a PDF/PPT/DOCX table into a DataFrame.

    The first row is treated as the header when most of its cells are non-numeric
    text. Empty rows/columns are dropped. Returns None when nothing usable remains.
    """
    rows = [[("" if c is None else str(c).strip()) for c in r] for r in rows if r]
    rows = [r for r in rows if any(c for c in r)]
    if len(rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    first = rows[0]
    filled = [c for c in first if c]
    non_numeric = sum(1 for c in filled if not _looks_numeric(c))
    has_header = bool(filled) and non_numeric >= max(1, int(0.6 * len(filled)))
    if has_header:
        df = pd.DataFrame(rows[1:], columns=_unique_columns(first))
    else:
        df = pd.DataFrame(rows, columns=_unique_columns([None] * width))
    df = df.replace("", pd.NA).dropna(how="all").dropna(axis=1, how="all")
    return df.reset_index(drop=True) if not df.empty else None


def try_delimited_text(text: str) -> pd.DataFrame | None:
    """Conservatively parse delimited lines found in TXT/DOCX/PDF text.

    Succeeds only when >=80 % of the lines split into the same number (>=2) of
    fields with a consistent delimiter. Otherwise returns None - prose is never
    turned into a fake table.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    sample = "\n".join(lines[:50])
    try:
        delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return None
    parsed = list(csv.reader(lines, delimiter=delim))
    counts = pd.Series([len(r) for r in parsed])
    mode = int(counts.mode().iloc[0])
    if mode < 2 or (counts == mode).mean() < 0.8:
        return None
    parsed = [r for r in parsed if len(r) == mode]
    return rows_to_frame(parsed)


# --------------------------------------------------------------------------- loaders
def _load_csv(data: bytes, out: Extracted):
    if not data.strip():
        out.errors.append("The file is empty.")
        return
    last_err = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str,
                             keep_default_na=False, na_values=[""])
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
        if enc != "utf-8-sig":
            out.notes.append(f"Decoded using {enc} encoding.")
        if df.empty:
            out.errors.append("The CSV has a header but no data rows.")
            return
        out.tables["Data"] = df
        return
    out.errors.append(f"Could not parse this file as CSV/delimited text ({last_err}).")


def _load_excel(data: bytes, out: Extracted, ext: str):
    if data[:8] == OLE_MAGIC and ext == "xlsx":
        out.errors.append("This .xlsx file is password-protected/encrypted. Remove the password in Excel and upload again.")
        return
    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=object,
                               engine="xlrd" if ext == "xls" else "openpyxl")
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "encrypt" in msg.lower() or "password" in msg.lower():
            out.errors.append("This workbook is password-protected. Remove the password and upload again.")
        else:
            out.errors.append(f"Could not read the Excel file ({msg[:200]}). It may be corrupted.")
        return
    for sn, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            out.notes.append(f"Sheet '{sn}' is empty and was skipped.")
            continue
        df.columns = _unique_columns(df.columns)
        out.tables[str(sn)] = df.reset_index(drop=True)
    if not out.tables:
        out.errors.append("The workbook contains no non-empty sheets.")


def _load_json(data: bytes, out: Extracted):
    try:
        text = data.decode("utf-8-sig")
        obj = json.loads(text)
    except Exception as e:  # noqa: BLE001
        try:
            obj = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            out.notes.append("Parsed as JSON Lines.")
        except Exception:  # noqa: BLE001
            out.errors.append(f"Invalid JSON ({str(e)[:150]}).")
            return

    def to_df(o):
        if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
            return pd.json_normalize(o)
        if isinstance(o, dict) and o and all(isinstance(v, list) for v in o.values()):
            try:
                return pd.DataFrame(o)
            except ValueError:
                return None
        return None

    df = to_df(obj)
    if df is not None:
        out.tables["Data"] = df
    elif isinstance(obj, dict):
        for k, v in obj.items():
            d = to_df(v)
            if d is not None and not d.empty:
                out.tables[str(k)] = d
    if not out.tables:
        out.errors.append("The JSON does not contain a table of records (expected a list of objects "
                          "or an object of equal-length lists).")


def _load_parquet(data: bytes, out: Extracted):
    try:
        out.tables["Data"] = pd.read_parquet(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        out.errors.append(f"Could not read the Parquet file ({str(e)[:200]}). Is 'pyarrow' installed?")


def _load_txt(data: bytes, out: Extracted):
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or not text.strip():
        out.errors.append("The text file is empty or unreadable.")
        return
    out.text = text
    df = try_delimited_text(text)
    if df is not None:
        out.tables["Parsed text table"] = df
        out.notes.append("Delimited rows were detected in the text and converted to a table - please verify them.")
    else:
        out.kind = "document"
        out.notes.append("No consistent table structure found. The text is shown for reading only; "
                         "no sales dataset was created from it.")


def _load_pdf(data: bytes, out: Extracted):
    try:
        import pdfplumber
    except ImportError:
        out.errors.append("PDF support needs the 'pdfplumber' package (pip install pdfplumber).")
        return
    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        if "Password" in type(e).__name__ or "encrypt" in str(e).lower():
            out.errors.append("This PDF is password-protected. Remove the password and upload again.")
        else:
            out.errors.append(f"Could not open the PDF ({str(e)[:150]}). It may be corrupted.")
        return
    texts, pages_without_text = [], 0
    with pdf:
        n_pages = len(pdf.pages)
        if n_pages == 0:
            out.errors.append("The PDF has no pages.")
            return
        for pno, page in enumerate(pdf.pages, start=1):
            t = ""
            try:
                t = page.extract_text() or ""
                for ti, tbl in enumerate(page.extract_tables() or [], start=1):
                    df = rows_to_frame(tbl)
                    if df is not None:
                        out.tables[f"Page {pno} - table {ti}"] = df
            except Exception as e:  # noqa: BLE001
                out.warnings.append(f"Page {pno} could not be fully read ({str(e)[:80]}).")
            if not t.strip():
                pages_without_text += 1
            texts.append(t)
    out.text = "\n".join(texts)
    if not out.text.strip() and not out.tables:
        out.kind = "document"
        out.warnings.append("No selectable text was found - this looks like a scanned/image PDF. OCR is required.")
        _try_ocr_pdf(data, out)
        return
    if pages_without_text:
        out.warnings.append(f"{pages_without_text} of {n_pages} page(s) have no selectable text (possibly scanned images).")
    if not out.tables:
        df = try_delimited_text(out.text)
        if df is not None:
            out.tables["Parsed text table"] = df
            out.notes.append("No ruled tables were found; delimited text lines were converted instead - please verify.")
        else:
            out.kind = "document"
            out.notes.append("The PDF contains text but no extractable tables. No dataset was created.")


def _try_ocr_pdf(data: bytes, out: Extracted):
    """OCR only when pytesseract + the tesseract binary + a PDF rasteriser are available."""
    try:
        import pypdfium2 as pdfium
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception:  # noqa: BLE001
        out.notes.append("OCR is not available here. Install Tesseract OCR and 'pytesseract' to read scanned PDFs.")
        return
    try:
        pdf = pdfium.PdfDocument(data)
        parts = []
        for i in range(min(len(pdf), 10)):
            parts.append(pytesseract.image_to_string(pdf[i].render(scale=2).to_pil()))
        out.text = "\n".join(parts)
        out.notes.append("Text was recovered with OCR (first 10 pages) and may contain errors.")
        df = try_delimited_text(out.text)
        if df is not None:
            out.tables["OCR table (verify!)"] = df
            out.kind = "tabular"
    except Exception as e:  # noqa: BLE001
        out.warnings.append(f"OCR failed ({str(e)[:100]}).")


def _load_pptx(data: bytes, out: Extracted):
    if data[:8] == OLE_MAGIC:
        out.errors.append("This PowerPoint file is password-protected/encrypted. Remove the password and upload again.")
        return
    try:
        from pptx import Presentation
        prs = Presentation(io.BytesIO(data))
    except ImportError:
        out.errors.append("PowerPoint support needs 'python-pptx' (pip install python-pptx).")
        return
    except Exception as e:  # noqa: BLE001
        out.errors.append(f"Could not open the PowerPoint file ({str(e)[:150]}). It may be corrupted.")
        return
    texts, pictures = [], [0]

    def walk(shapes, sno):
        for sh in shapes:
            if sh.shape_type == 13:  # picture
                pictures[0] += 1
            if sh.shape_type == 6:  # group
                walk(sh.shapes, sno)
                continue
            if sh.has_text_frame and sh.text_frame.text.strip():
                texts.append(sh.text_frame.text.strip())
            if getattr(sh, "has_table", False) and sh.has_table:
                df = rows_to_frame([[c.text for c in r.cells] for r in sh.table.rows])
                if df is not None:
                    n = len([k for k in out.tables if k.startswith(f"Slide {sno} - table")]) + 1
                    out.tables[f"Slide {sno} - table {n}"] = df
            if getattr(sh, "has_chart", False) and sh.has_chart:
                try:
                    plot = sh.chart.plots[0]
                    d = {"category": [str(c) for c in plot.categories]}
                    for s in plot.series:
                        d[s.name] = list(s.values)
                    out.tables[f"Slide {sno} - chart data"] = pd.DataFrame(d)
                except Exception:  # noqa: BLE001
                    out.warnings.append(f"A chart on slide {sno} could not be read.")

    for i, slide in enumerate(prs.slides, start=1):
        walk(slide.shapes, i)
    out.text = "\n".join(texts)
    if pictures[0]:
        out.warnings.append(f"{pictures[0]} picture(s) found. Text inside images is not read - OCR would be required.")
    if not out.tables:
        df = try_delimited_text(out.text)
        if df is not None:
            out.tables["Parsed text table"] = df
        elif not out.text.strip():
            out.kind = "empty"
            out.errors.append("The presentation contains no readable text, tables or chart data.")
        else:
            out.kind = "document"
            out.notes.append("The presentation contains text but no tables or chart data. No dataset was created.")


def _load_docx(data: bytes, out: Extracted):
    if data[:8] == OLE_MAGIC:
        out.errors.append("This Word file is password-protected/encrypted or in the old .doc format. Save it as .docx without a password.")
        return
    try:
        import docx
        d = docx.Document(io.BytesIO(data))
    except ImportError:
        out.errors.append("Word support needs 'python-docx' (pip install python-docx).")
        return
    except Exception as e:  # noqa: BLE001
        out.errors.append(f"Could not open the Word file ({str(e)[:150]}). It may be corrupted.")
        return
    for i, t in enumerate(d.tables, start=1):
        df = rows_to_frame([[c.text for c in r.cells] for r in t.rows])
        if df is not None:
            out.tables[f"Table {i}"] = df
    out.text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    n_pics = len(d.inline_shapes)
    if n_pics:
        out.warnings.append(f"{n_pics} embedded picture(s) found - text inside images is not read (OCR needed).")
    if not out.tables:
        df = try_delimited_text(out.text)
        if df is not None:
            out.tables["Parsed text table"] = df
        elif not out.text.strip():
            out.errors.append("The Word document is empty.")
        else:
            out.kind = "document"
            out.notes.append("The document contains text but no tables. No dataset was created.")


def inspect_pickle_safely(data: bytes) -> dict:
    """Statically list what a pickle would import - WITHOUT executing it."""
    rep = {"loaded": False, "globals": [], "dangerous": [], "inspectable": True}
    try:
        strings, globs = [], set()
        for op, arg, _ in pickletools.genops(data):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"):
                strings.append(str(arg))
            elif op.name == "GLOBAL":
                globs.add(str(arg).replace(" ", "."))
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                globs.add(f"{strings[-2]}.{strings[-1]}")
        rep["globals"] = sorted(globs)
        for g in rep["globals"]:
            if g.split(".")[0] in DANGEROUS_PICKLE_NAMES or g.split(".")[-1] in {"eval", "exec", "system", "popen", "__import__"}:
                rep["dangerous"].append(g)
    except Exception:  # noqa: BLE001
        rep["inspectable"] = False
    return rep


def _load_model(data: bytes, out: Extracted):
    out.kind = "model"
    rep = inspect_pickle_safely(data)
    out.model_report = rep
    out.notes.append("Model files are NEVER loaded or executed by this app (pickle/joblib can run arbitrary code).")
    if not rep["inspectable"]:
        out.warnings.append("The file could not be statically inspected (it may be compressed or not a pickle). It was not loaded.")
    elif rep["dangerous"]:
        out.errors.append("This file references dangerous callables: " + ", ".join(rep["dangerous"][:6]) +
                          ". Do NOT open it. It was not loaded.")
    else:
        libs = sorted({g.split(".")[0] for g in rep["globals"]})
        out.notes.append("Static inspection found these libraries: " + (", ".join(libs) if libs else "none") +
                         ". The model was not loaded - the app retrains from your validated data instead.")


# --------------------------------------------------------------------------- public API
def load_file(name: str, data: bytes) -> Extracted:
    ext = _ext(name)
    out = Extracted(filename=name, fmt=ext or "unknown")
    if not data:
        out.errors.append("The file is empty (0 bytes).")
        out.kind = "error"
        return out
    try:
        if ext == "csv":
            _load_csv(data, out)
        elif ext in ("xlsx", "xls"):
            _load_excel(data, out, ext)
        elif ext == "json":
            _load_json(data, out)
        elif ext == "parquet":
            _load_parquet(data, out)
        elif ext == "txt":
            _load_txt(data, out)
        elif ext == "pdf":
            _load_pdf(data, out)
        elif ext == "pptx":
            _load_pptx(data, out)
        elif ext == "docx":
            _load_docx(data, out)
        elif ext in ("pkl", "pickle", "joblib"):
            _load_model(data, out)
        else:
            out.errors.append(f"Unsupported file type '.{ext}'. Supported: " + ", ".join(SUPPORTED_EXTENSIONS) + ".")
    except Exception as e:  # noqa: BLE001  (last-resort guard: the UI must never crash)
        out.errors.append(f"Unexpected error while reading the file: {type(e).__name__}: {str(e)[:150]}")
    if out.errors and out.kind != "model":
        out.kind = "error"
    for k in list(out.tables):
        if out.tables[k] is None or out.tables[k].empty:
            del out.tables[k]
    if out.kind == "tabular" and not out.tables and not out.errors:
        out.kind = "empty"
    return out
