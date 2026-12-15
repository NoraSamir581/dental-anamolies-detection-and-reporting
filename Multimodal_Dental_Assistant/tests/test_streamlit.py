"""Streamlit application startup, navigation and empty-state tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

import config

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
SHIM_PATH = Path(config.PROJECT_PARENT) / "streamlit_app.py"


def test_root_entry_point_shim_delegates_to_the_app():
    """Streamlit Cloud falls back to a root streamlit_app.py; it must exist and point home."""
    assert SHIM_PATH.exists(), f"missing root entry point: {SHIM_PATH}"
    body = SHIM_PATH.read_text(encoding="utf-8")
    assert "Multimodal_Dental_Assistant" in body
    assert "runpy.run_path" in body


def run_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    return at


def test_app_startup_without_exception():
    at = run_app()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["nav"] == "Dashboard"


def test_navigation_exposes_all_seven_sections():
    at = run_app()
    radio = at.sidebar.radio[0]
    assert list(radio.options) == list(config.NAV_SECTIONS)


@pytest.mark.parametrize("page", list(config.NAV_SECTIONS))
def test_every_page_renders(page):
    at = run_app()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["nav"] == page


def test_dashboard_shows_model_status():
    at = run_app()
    markdown = " ".join(m.value for m in at.markdown)
    assert "Multimodal Dental Assistant" in markdown
    assert "Vision model" in markdown
    assert "Language model" in markdown
    assert "Decision-level" in markdown


def test_empty_states_for_analysis_pages():
    at = run_app()
    at.sidebar.radio[0].set_value("CV Analysis").run()
    text = " ".join(m.value for m in at.markdown)
    assert "No photographs in this session" in text

    at.sidebar.radio[0].set_value("NLP Analysis").run()
    text = " ".join(m.value for m in at.markdown)
    assert "No clinical note in this session" in text

    at.sidebar.radio[0].set_value("Final Report").run()
    text = " ".join(m.value for m in at.markdown)
    assert "No analysis to report" in text


def test_patient_input_renders_uploader_and_validation():
    at = run_app()
    at.sidebar.radio[0].set_value("Patient Input").run()
    assert not at.exception
    assert at.file_uploader
    text = " ".join(m.value for m in at.markdown)
    assert "Patient reference" in text
    assert "Clinical note" in text


def test_technical_page_reports_real_paths():
    at = run_app()
    at.sidebar.radio[0].set_value("Technical Information").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert str(config.PROJECT_ROOT) in text
