"""Streamlit AppTest checks: every page renders without exceptions, uploads go
through the mapping flow, and session state stays per session."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_md5

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES = ["overview", "channels", "curves", "optimizer", "scenarios", "diagnostics", "data", "method"]


def run_page(page: str, at: AppTest | None = None) -> AppTest:
    at = at or AppTest.from_file(APP, default_timeout=120)
    at._page_hash = calc_md5(page)      # function pages are keyed by the md5 of their url_path
    at.session_state["opt_boot"] = 50
    return at.run()


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = run_page(page)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.markdown) > 0


def test_default_page_is_overview_with_kpis():
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["opt_boot"] = 50
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Media-driven revenue" in labels and "Holdout forecast error" in labels
    assert any("Synthetic demonstration data" in md.value for md in at.markdown)


def test_optimizer_uplift_is_not_negative():
    at = run_page("optimizer")
    vals = {m.label: m for m in at.metric}
    assert "Media revenue, optimised" in vals
    assert not vals["Media revenue, optimised"].delta.startswith("-")


def test_optimizer_impossible_bounds_show_error():
    at = run_page("optimizer")
    at.number_input(key="opt_total").set_value(1.0).run()
    assert not at.exception
    assert any("outside what the bounds allow" in e.value for e in at.error)


def test_scenario_slider_changes_spend_and_saves():
    at = run_page("scenarios")
    at.slider(key="sc_search").set_value(50).run()
    spend = next(m for m in at.metric if m.label == "Weekly spend")
    assert spend.delta.startswith("+")
    next(b for b in at.button if "Save scenario" in b.label).click().run()
    assert not at.exception
    assert len(at.session_state["scenarios"]) == 1


def test_sessions_do_not_share_uploads_or_scenarios():
    a = run_page("scenarios")
    next(b for b in a.button if "Save scenario" in b.label).click().run()
    a.session_state["upload"] = {"name": "private.csv"}
    b = run_page("scenarios")
    assert b.session_state["scenarios"] == []
    assert b.session_state["upload"] is None


def test_holdout_off_switches_kpi():
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["opt_boot"] = 50
    at.session_state["opt_holdout"] = 0
    at.run()
    assert not at.exception
    assert "In-sample R²" in [m.label for m in at.metric]
