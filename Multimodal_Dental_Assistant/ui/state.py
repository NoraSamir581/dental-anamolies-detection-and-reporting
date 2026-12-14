"""Session-state helpers shared by every page.

The app keeps the current patient inputs and the cached modality outputs in
``st.session_state`` so navigating between sections never re-runs a model.
Saving new inputs invalidates the derived analyses.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Optional

import streamlit as st

import config
from cv.cv_adapter import get_cv_service
from nlp.nlp_adapter import get_nlp_service
from nlp.preprocessing import INPUT_COLS
from multimodal.pipeline import get_pipeline
from utils.io import utc_now


def _empty_structured() -> dict[str, str]:
    return {col: "" for col in INPUT_COLS}


def init_state() -> None:
    defaults = {
        "nav": config.NAV_SECTIONS[0],
        "patient_ref": "",
        "note": "",
        "note_mode": "Free-text note",
        "structured": _empty_structured(),
        "images": [],
        "inputs_signature": None,
        "analysis_id": None,
        "analysis_created_utc": None,
        "cv_result": None,
        "nlp_result": None,
        "result": None,
        "report_bundle": None,
        "status_snapshot": None,
        "weights_report": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def goto(page: str) -> None:
    """Navigate on the next rerun (safe: applied before the radio is created)."""
    if page not in config.NAV_SECTIONS:
        return
    st.session_state["_pending_nav"] = page
    st.rerun()


def apply_pending_nav() -> None:
    pending = st.session_state.get("_pending_nav")
    if pending in config.NAV_SECTIONS:
        st.session_state["nav"] = pending
    if "_pending_nav" in st.session_state:
        del st.session_state["_pending_nav"]


# --------------------------------------------------------------------------- inputs
def structured_payload() -> Optional[dict]:
    if st.session_state.get("note_mode") != "Structured sections":
        return None
    data = st.session_state.get("structured") or {}
    if any(str(v or "").strip() for v in data.values()):
        return dict(data)
    return None


def note_text() -> str:
    return st.session_state.get("note") or ""


def image_bytes() -> list[bytes]:
    return [item["bytes"] for item in st.session_state.get("images", [])]


def has_images() -> bool:
    return bool(st.session_state.get("images"))


def has_note() -> bool:
    return bool(note_text().strip()) or structured_payload() is not None


def _signature(patient_ref: str, images: list[dict], note: str, mode: str,
               structured: Optional[dict]) -> str:
    h = hashlib.sha256()
    h.update((patient_ref or "").encode("utf-8"))
    for item in images:
        h.update(item.get("sha256", "").encode("ascii"))
        h.update(b"\x00")
    h.update((note or "").encode("utf-8"))
    h.update(b"\x00")
    h.update(mode.encode("utf-8"))
    h.update(b"\x00")
    h.update(json.dumps(structured or {}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def save_inputs(patient_ref: str, images: list[dict], note: str, mode: str,
                structured: Optional[dict]) -> bool:
    """Persist validated inputs. Returns True when the derived analyses were reset."""
    signature = _signature(patient_ref, images, note, mode, structured)
    changed = signature != st.session_state.get("inputs_signature")
    st.session_state["patient_ref"] = (patient_ref or "").strip()
    st.session_state["images"] = images
    st.session_state["note"] = note or ""
    st.session_state["note_mode"] = mode
    st.session_state["structured"] = dict(structured or _empty_structured())
    st.session_state["inputs_signature"] = signature
    if changed:
        st.session_state["analysis_id"] = f"DX-{uuid.uuid4().hex[:10].upper()}"
        st.session_state["analysis_created_utc"] = utc_now()
        reset_analysis()
    return changed


def reset_analysis() -> None:
    for key in ("cv_result", "nlp_result", "result", "report_bundle"):
        st.session_state[key] = None


def clear_patient() -> None:
    st.session_state["patient_ref"] = ""
    st.session_state["images"] = []
    st.session_state["note"] = ""
    st.session_state["note_mode"] = "Free-text note"
    st.session_state["structured"] = _empty_structured()
    st.session_state["inputs_signature"] = _signature("", [], "", "Free-text note", None)
    st.session_state["analysis_id"] = None
    st.session_state["analysis_created_utc"] = None
    reset_analysis()


# --------------------------------------------------------------------------- models
def run_cv(force: bool = False, explain: bool = True) -> Optional[dict]:
    if not has_images():
        return None
    if not force and st.session_state.get("cv_result"):
        return st.session_state["cv_result"]
    result = get_cv_service().analyze(image_bytes(), explain=explain)
    st.session_state["cv_result"] = result
    st.session_state["result"] = None
    st.session_state["report_bundle"] = None
    return result


def run_nlp(force: bool = False) -> Optional[dict]:
    if not has_note():
        return None
    if not force and st.session_state.get("nlp_result"):
        return st.session_state["nlp_result"]
    result = get_nlp_service().predict(note_text(), structured=structured_payload())
    st.session_state["nlp_result"] = result
    st.session_state["result"] = None
    st.session_state["report_bundle"] = None
    return result


def compose_result() -> Optional[dict]:
    """Fuse the cached modality outputs, running any supplied-but-missing modality."""
    if not has_images() and not has_note():
        return None
    cv_result = st.session_state.get("cv_result")
    nlp_result = st.session_state.get("nlp_result")
    images = image_bytes() if (has_images() and cv_result is None) else None
    result = get_pipeline().run(
        images=images,
        clinical_note=note_text(),
        structured=structured_payload(),
        patient_ref=st.session_state.get("patient_ref", ""),
        explain=True,
        cv_result=cv_result,
        nlp_result=nlp_result,
        analysis_id=st.session_state.get("analysis_id") or "",
        created_utc=st.session_state.get("analysis_created_utc") or "",
    )
    if cv_result is None and result.get("cv"):
        st.session_state["cv_result"] = result["cv"]
    if nlp_result is None and result.get("nlp"):
        st.session_state["nlp_result"] = result["nlp"]
    st.session_state["result"] = result
    return result


def status_snapshot(refresh: bool = False) -> dict:
    if refresh or not st.session_state.get("status_snapshot"):
        st.session_state["status_snapshot"] = get_pipeline().status()
    return st.session_state["status_snapshot"]


def refresh_status() -> dict:
    retry_weights()
    get_cv_service()._status_cache = None
    get_nlp_service().refresh()
    st.session_state["status_snapshot"] = None
    return status_snapshot(refresh=True)


# --------------------------------------------------------------------------- weights
@st.cache_resource(show_spinner=False)
def _weights_bootstrap() -> dict:
    """Fetch the language-model checkpoint once per running container."""
    from utils.weights import WeightsUnavailable, ensure_nlp_weights

    try:
        return ensure_nlp_weights()
    except WeightsUnavailable as exc:
        return {"status": "unavailable", "detail": str(exc)}
    except Exception as exc:  # never let the bootstrap take the app down
        return {"status": "unavailable", "detail": f"{type(exc).__name__}: {exc}"}


def bootstrap_weights() -> dict:
    """Return the cached bootstrap report, downloading only when needed."""
    from utils.weights import weights_path

    if weights_path().exists():
        report = _weights_bootstrap()
    else:
        with st.spinner(
            "Preparing the language model (one-time download, about 209 MB)…"
        ):
            report = _weights_bootstrap()
    st.session_state["weights_report"] = report
    return report


def retry_weights() -> dict:
    _weights_bootstrap.clear()
    return bootstrap_weights()


def weights_report() -> dict:
    return st.session_state.get("weights_report") or {}
