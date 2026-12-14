"""Populated-state Streamlit tests.

The empty-state tests prove the pages render before any analysis exists. These
tests seed a realistic session (real test photograph, real note text and the
exact adapter output contract) and render every analysis page with data, which
exercises the tables, charts, Grad-CAM block, fusion cards and PDF builder.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import config

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
PHOTO = config.TESTS_ASSETS / "code_photo_1.jpg"


def _heatmap_png() -> bytes:
    image = Image.new("RGB", (224, 224), (120, 60, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _cv_result(data: bytes) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    scores = [
        {"label": "Dental Caries", "label_key": "dental_caries", "score": 0.81,
         "decision_threshold": 0.55, "above_threshold": True, "reliability": "weak",
         "reportable": True},
        {"label": "Gingivitis", "label_key": "gingivitis", "score": 0.77,
         "decision_threshold": 0.69, "above_threshold": True, "reliability": "good",
         "reportable": True},
        {"label": "Class II Malocclusion", "label_key": "class_ii_malocclusion", "score": 0.31,
         "decision_threshold": 0.38, "above_threshold": False, "reliability": "acceptable",
         "reportable": True},
    ]
    findings = []
    for item in scores[:2]:
        findings.append({
            "label": item["label"], "label_key": item["label_key"], "score": item["score"],
            "score_type": "uncalibrated_model_score",
            "decision_threshold": item["decision_threshold"], "above_threshold": True,
            "evidence_source": "image", "finding_type": "model_positive_label",
            "reliability": item["reliability"],
            "model_performance": {"test_auroc": 0.66 if item["label_key"] == "dental_caries" else 0.93},
        })
    return {
        "status": "ok", "unit": "single image", "findings": findings,
        "label_scores": scores,
        "inputs": [{
            "index": 0, "valid": True, "format": "JPEG", "width": 335, "height": 255,
            "file_size_bytes": len(data), "sha256": sha,
            "quality": {"flags": ["many_overexposed_pixels"], "labels": ["Many overexposed pixels"],
                        "metrics": {}, "status": "ok"},
            "scope": {"within_scope": True, "assessment": "colour_photograph",
                      "message": "Colour photograph: within the verified training distribution."},
            "errors": [],
        }],
        "quality": {"flags": ["many_overexposed_pixels"], "labels": ["Many overexposed pixels"],
                    "metrics": {}, "status": "ok"},
        "scope": {"within_scope": True, "assessment": "colour_photograph",
                  "message": "Colour photograph: within the verified training distribution."},
        "warnings": ["image_quality_flags_present: model scores may be less reliable"],
        "limitations": ["Image labels are checkup-level keywords inherited by photographs."],
        "disclaimer": config.DISCLAIMER,
        "model": {"backbone": "resnet18", "available": True},
        "explanation": {
            "method": "Grad-CAM on ResNet18 layer4",
            "target_label": "Dental Caries",
            "heatmap_png": _heatmap_png(),
            "interpretation_note": "Highlights influential regions. It is not a lesion segmentation.",
            "evidence_summary": "Model score 0.810 for Dental Caries.",
        },
        "usable_for_fusion": True,
        "error": None,
        "module_version": "cv-test",
        "processed_utc": "2026-12-13T00:00:00+00:00",
    }


def _nlp_result() -> dict:
    scores = [
        {"label": "caries", "label_display": "Dental caries", "score": 0.84,
         "decision_threshold": 0.60, "margin": 0.24, "above_threshold": True,
         "reliability": "acceptable", "score_type": "model_sigmoid_score"},
        {"label": "periodontal", "label_display": "Periodontal disease", "score": 0.79,
         "decision_threshold": 0.74, "margin": 0.05, "above_threshold": True,
         "reliability": "good", "score_type": "model_sigmoid_score"},
        {"label": "malocclusion", "label_display": "Malocclusion", "score": 0.30,
         "decision_threshold": 0.50, "margin": -0.20, "above_threshold": False,
         "reliability": "good", "score_type": "model_sigmoid_score"},
    ]
    findings = [{
        "label": item["label"], "label_display": item["label_display"], "score": item["score"],
        "score_type": "model_sigmoid_score", "decision_threshold": item["decision_threshold"],
        "above_threshold": True, "evidence_source": "clinical_note",
        "finding_type": "model_positive_label", "reliability": item["reliability"],
        "model_performance": {"test_f1": 0.82},
    } for item in scores[:2]]
    return {
        "status": "ok", "module_version": "nlp-test", "input_mode": "free_text",
        "raw_text": "sec_chief_complaint Pain in tooth 46.",
        "model_text": "secchiefcomplaint pain in tooth",
        "findings": findings, "label_scores": scores,
        "top_labels": [{"label": "caries", "label_display": "Dental caries", "score": 0.84}],
        "supporting": {
            "source": "rule_based_support",
            "note": "Keyword rules are supporting information, not BiomedBERT predictions.",
            "symptoms": [{"symptom": "pain", "matched_text": "pain in tooth 46"}],
            "negated_symptoms": [{"symptom": "swelling", "matched_text": "no swelling"}],
            "tooth_numbers": [{"tooth": 46, "notation": "FDI", "context": "tooth 46"}],
            "label_mentions": [{"label": "caries", "label_display": "Dental caries",
                                "matched_text": "deep caries", "negated": False,
                                "source": "rule_based_support"}],
            "negated_label_mentions": [],
        },
        "warnings": [], "limitations": ["Scores are not calibrated probabilities."],
        "disclaimer": config.DISCLAIMER,
    }


@pytest.fixture(scope="module")
def seeded_app() -> AppTest:
    data = PHOTO.read_bytes()
    at = AppTest.from_file(APP_PATH, default_timeout=240)
    at.session_state["images"] = [{
        "name": PHOTO.name, "bytes": data, "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(), "format": "JPEG",
        "width": 335, "height": 255,
    }]
    at.session_state["note"] = (
        "The patient reports pain in the lower right molar for two weeks. Examination shows "
        "deep caries on tooth 46 and gingival bleeding. No swelling."
    )
    at.session_state["note_mode"] = "Free-text note"
    at.session_state["structured"] = {}
    at.session_state["patient_ref"] = "DEMO-UI-001"
    at.session_state["inputs_signature"] = "seeded"
    at.session_state["analysis_id"] = "DX-UITEST001"
    at.session_state["analysis_created_utc"] = "2026-12-13T00:00:00+00:00"
    at.session_state["cv_result"] = _cv_result(data)
    at.session_state["nlp_result"] = _nlp_result()
    at.run()
    return at


def _goto(at: AppTest, page: str) -> str:
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [str(e) for e in at.exception]
    return " ".join(m.value for m in at.markdown)


def test_cv_page_renders_findings_and_gradcam(seeded_app):
    text = _goto(seeded_app, "CV Analysis")
    assert "Detected findings" in text
    assert "Dental Caries" in text
    assert "Grad-CAM" in text


def test_nlp_page_renders_scores_and_support(seeded_app):
    text = _goto(seeded_app, "NLP Analysis")
    assert "Model findings" in text
    assert "BiomedBERT" in text
    assert "Supporting rule-based extraction" in text


def test_multimodal_page_renders_corroborated_family(seeded_app):
    text = _goto(seeded_app, "Multimodal Analysis")
    assert "Integrated findings" in text
    assert "Dental caries" in text
    assert "Supported by both modalities" in text


def test_final_report_page_builds_pdf(seeded_app):
    text = _goto(seeded_app, "Final Report")
    assert "Patient reference" in text
    assert "DEMO-UI-001" in text
    assert "Integrated findings" in text
    buttons = [b.label for b in seeded_app.get("download_button")]
    assert "Download PDF report" in buttons
    assert "Download JSON" in buttons
    assert "Download Markdown" in buttons


def test_dashboard_shows_current_analysis(seeded_app):
    text = _goto(seeded_app, "Dashboard")
    assert "Current analysis" in text
    assert "DX-UITEST001" in text
