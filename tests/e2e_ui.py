"""Browser test against a running app (default http://localhost:8501).

    streamlit run app.py --server.headless true &
    python tests/e2e_ui.py [base_url] [--chrome /path/to/chrome]

Uploads the messy sample export, maps it, checks every page in that session,
verifies the downloaded CSVs, removes the upload, rejects a daily file and
checks the dark theme. Exits non-zero on the first failure.
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import pandas as pd
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = next((a for a in sys.argv[1:] if a.startswith("http")), "http://localhost:8501")
CHROME = sys.argv[sys.argv.index("--chrome") + 1] if "--chrome" in sys.argv else None
results: list[str] = []


def ok(msg: str) -> None:
    results.append(msg)
    print("PASS", msg, flush=True)


def settle(page: Page) -> None:
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=90_000)
    page.wait_for_timeout(800)
    for _ in range(120):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0 and \
                page.locator('[data-testid="stSpinner"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(800)
    assert page.locator('[data-testid="stException"]').count() == 0, "Python exception shown on page"


def nav(page: Page, title: str) -> None:
    page.locator('[data-testid="stSidebarNav"]').get_by_role("link", name=title).click()
    settle(page)


def download(page: Page, label: str) -> pd.DataFrame:
    with page.expect_download() as d:
        page.get_by_role("button", name=label).click()
    path = d.value.path()
    return pd.read_csv(path)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"]) if CHROME \
            else p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1400, "height": 1000}, accept_downloads=True)
        page = ctx.new_page()

        page.goto(BASE)
        settle(page)
        expect(page.get_by_text("Where your revenue comes from")).to_be_visible()
        expect(page.get_by_text("Synthetic demonstration data").first).to_be_visible()
        expect(page.get_by_text("Holdout forecast error")).to_be_visible()
        ok("demo overview loads with KPIs")

        # ---- upload the messy export and map it
        nav(page, "Data & Upload")
        page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files(
            str(ROOT / "sample_data" / "messy_export.csv"))
        settle(page)
        expect(page.get_by_text("Delimiter detected: ';'.")).to_be_visible()
        expect(page.get_by_text("Ready: 156 weeks, 5 channels, 2 controls")).to_be_visible()
        expect(page.get_by_text("Rows were not in date order")).to_be_visible()
        ok("messy semicolon export is read, mapped and validated")
        page.get_by_role("button", name="Use this data").click()
        settle(page)
        expect(page.get_by_text("In use this session: messy_export.csv")).to_be_visible()
        expect(page.locator('[data-testid="stSidebar"]').get_by_text("Uploaded: messy_export.csv")).to_be_visible()
        ok("upload becomes the active data source")

        nav(page, "Mix Overview")
        expect(page.get_by_text("Your uploaded data · this session only").first).to_be_visible()
        ok("overview re-fits on the uploaded data")

        nav(page, "Channel Performance")
        summary = download(page, "⬇️ Channel summary (CSV)")
        assert list(summary["channel"]) == ["Paid Search", "Paid Social", "Online Video", "Display", "Email"], summary
        assert (summary["roas_low"] <= summary["roas"] + 1e-9).all()
        weekly = download(page, "⬇️ Weekly decomposition (CSV)")
        assert len(weekly) == 156
        parts = weekly["base"] + weekly.filter(like="media_").sum(axis=1)
        assert (parts - weekly["fitted_revenue"]).abs().max() < 1.0
        ok("channel summary and weekly decomposition downloads are consistent")

        nav(page, "Response Curves")
        expect(page.get_by_text("At current spend")).to_be_visible()
        assert page.locator('[data-testid="stPlotlyChart"]').count() == 5
        ok("five response curves render")

        nav(page, "Budget Optimizer")
        plan = download(page, "⬇️ Optimised plan (CSV)")
        assert abs(plan["optimised_weekly"].sum() - plan["current_weekly"].sum()) < 1.0
        assert len(plan) == 5
        ok("optimised plan keeps the budget")

        nav(page, "Scenario Planner")
        page.get_by_role("button", name="💾 Save scenario").click()
        settle(page)
        saved = download(page, "⬇️ Saved scenarios (CSV)")
        assert len(saved) == 1 and saved.loc[0, "scenario"] == "Scenario 1"
        ok("scenario saved and exported")

        nav(page, "Model Diagnostics")
        expect(page.get_by_role("heading", name="Residuals")).to_be_visible()
        expect(page.get_by_text("Forecast from training weeks only")).to_be_visible()
        assert page.get_by_text("Against the known truth").count() == 0, "truth table must be demo-only"
        ok("diagnostics render; truth check hidden for uploads")

        nav(page, "Methodology & Limitations")
        expect(page.get_by_text("Correlation, not causation.")).to_be_visible()
        ok("methodology page renders")

        # ---- remove upload
        nav(page, "Data & Upload")
        page.get_by_role("button", name="🗑 Remove uploaded data").click()
        settle(page)
        expect(page.get_by_text("Synthetic demonstration data").first).to_be_visible()
        assert page.locator('[data-testid="stSidebar"]').get_by_text("Uploaded:").count() == 0
        ok("removing the upload returns to the demo")

        # ---- daily data is rejected
        demo = pd.read_csv(ROOT / "sample_data" / "weekly_marketing_demo.csv")
        demo["week"] = pd.date_range("2024-01-01", periods=len(demo), freq="D").strftime("%Y-%m-%d")
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            demo.to_csv(f, index=False)
        page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files(f.name)
        settle(page)
        expect(page.get_by_text("The model expects weekly data")).to_be_visible()
        ok("daily data is rejected with a clear message")

        # ---- dark theme
        dark = browser.new_context(viewport={"width": 1400, "height": 1000}, color_scheme="dark")
        dp = dark.new_page()
        dp.goto(BASE)
        settle(dp)
        bg = dp.evaluate("getComputedStyle(document.querySelector('[data-testid=\"stApp\"]')).backgroundColor")
        assert bg.replace(" ", "") in ("rgb(20,18,28)",), bg
        ok(f"dark theme applies ({bg})")
        browser.close()
    print(f"\n{len(results)} checks passed")


if __name__ == "__main__":
    main()
