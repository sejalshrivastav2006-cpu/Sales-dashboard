"""Every page, every chart-type option: select it in the real app and make sure nothing crashes.

Run:  python tests/test_chart_sweep.py          (takes a few minutes; it opens each page once per option)
"""
import os
import sys

from streamlit.testing.v1 import AppTest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "..", "app.py")
PAGES = ["Overview", "Data Quality", "Sales Analytics", "Products", "Product Performance", "Forecast", "Model Lab"]


def fresh(page):
    at = AppTest.from_file(APP, default_timeout=240)
    at.session_state["page"] = page
    at.run()
    return at


def kind_boxes(at):
    return [sb for sb in at.selectbox if sb.key and (sb.key.endswith("_kind") or sb.key in ("pp_kind",))]


def main():
    bad, total = 0, 0
    for page in PAGES:
        base = fresh(page)
        errs = [str(e.value)[:200] for e in base.exception]
        boxes = kind_boxes(base)
        print(f"{page:20s} chart pickers found: {len(boxes)}  (initial exceptions: {len(errs)})")
        bad += len(errs)
        at = base
        for sb in boxes:
            key, opts = sb.key, list(sb.options)
            for opt in opts:
                total += 1
                at = fresh(page)
                box = next((b for b in at.selectbox if b.key == key), None)
                if box is None:
                    continue
                box.select(opt)
                at.run()
                ex = [str(e.value)[:250] for e in at.exception]
                if ex:
                    bad += 1
                    print(f"   FAIL  {key} -> {opt!r}: {ex[0]}")
    print(f"\n{total} chart-option combinations tried, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
