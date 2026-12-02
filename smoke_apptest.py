"""Run every page headlessly with Streamlit's AppTest and fail on any exception."""
import sys
from streamlit.testing.v1 import AppTest

PAGES = ["Overview", "Data Upload", "Data Quality", "Sales Analytics", "Products", "Product Performance", "Forecast", "Model Lab", "Reports", "Project Info"]
bad = 0
for p in PAGES:
    at = AppTest.from_file("../app.py", default_timeout=180)
    at.session_state["page"] = p
    at.run()
    errs = [str(e.value)[:300] for e in at.exception]
    print(f"{p:16s} exceptions={len(errs)}")
    for e in errs:
        print("   ", e)
    bad += len(errs)
sys.exit(1 if bad else 0)
