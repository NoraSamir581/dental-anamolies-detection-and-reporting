"""Report construction, JSON/Markdown export and PDF generation tests."""
from __future__ import annotations

import json

from multimodal.fusion import fuse
from report.pdf_generator import build_pdf
from report.report_generator import (build_report, report_to_json, report_to_markdown,
                                     save_report_bundle)


def _cv():
    return {
        "status": "ok", "unit": "single image", "module_version": "cv-test",
        "findings": [{
            "label": "Dental Caries", "label_key": "dental_caries", "score": 0.71,
            "score_type": "uncalibrated_model_score", "decision_threshold": 0.55,
            "reliability": "weak", "evidence_source": "image",
            "model_performance": {"test_auroc": 0.656},
        }],
        "label_scores": [{"label": "Dental Caries", "score": 0.71, "decision_threshold": 0.55}],
        "model": {"backbone": "resnet18", "available": True},
        "quality": {"flags": ["dark"], "labels": ["Underexposed image"], "status": "ok"},
        "scope": {"within_scope": True, "message": "in scope"},
        "warnings": [], "limitations": ["CV limitation one."], "explanation": None,
    }


def _nlp():
    return {
        "status": "ok", "module_version": "nlp-test", "input_mode": "free_text",
        "model_text": "secchiefcomplaint pain",
        "findings": [{
            "label": "caries", "label_display": "Dental caries", "score": 0.83,
            "score_type": "model_sigmoid_score", "decision_threshold": 0.6,
            "reliability": "acceptable", "evidence_source": "clinical_note",
            "model_performance": {"test_f1": 0.82},
        }],
        "label_scores": [{"label": "caries", "score": 0.83, "decision_threshold": 0.6}],
        "top_labels": [{"label": "caries", "label_display": "Dental caries", "score": 0.83}],
        "supporting": {
            "source": "rule_based_support",
            "note": "rule note",
            "symptoms": [{"symptom": "pain", "matched_text": "pain"}],
            "negated_symptoms": [],
            "tooth_numbers": [{"tooth": 46, "notation": "FDI", "context": "tooth 46"}],
            "label_mentions": [{"label": "caries", "label_display": "Dental caries",
                                "matched_text": "deep caries", "source": "rule_based_support"}],
            "negated_label_mentions": [],
        },
        "warnings": [], "limitations": ["NLP limitation one."],
    }


def _result():
    cv, nlp = _cv(), _nlp()
    fusion = fuse(cv, nlp)
    return {
        "analysis_id": "DX-REPORTTEST",
        "created_utc": "2026-12-13T00:00:00+00:00",
        "patient_ref": "DEMO-042",
        "inputs": {
            "n_images": 1,
            "image_metadata": [{"index": 0, "valid": True, "format": "JPEG", "width": 335,
                                "height": 255, "file_size_bytes": 26456, "sha256": "a" * 64}],
            "note_chars": 120,
            "input_mode": "free_text",
            "structured_sections_used": [],
        },
        "cv": cv, "nlp": nlp, "fusion": fusion, "status": fusion["status"],
        "processing": {"cv_seconds": 1.0, "nlp_seconds": 0.2, "fusion_seconds": 0.0,
                       "total_seconds": 1.3, "cv_unit": "single image"},
    }


def test_build_report_contains_evidence_attribution():
    report = build_report(_result())
    assert report["meta"]["patient_ref"] == "DEMO-042"
    assert report["meta"]["analysis_id"] == "DX-REPORTTEST"
    assert report["visual_findings"][0]["evidence"] == "image model"
    assert report["clinical_findings"][0]["evidence"] == "BiomedBERT note model"
    assert report["shared_findings"] == ["Dental caries"]
    assert report["tooth_numbers"][0]["tooth"] == 46
    assert report["symptoms"][0]["symptom"] == "pain"


def test_integrated_findings_have_status_labels():
    report = build_report(_result())
    item = report["integrated_findings"][0]
    assert item["status"] == "corroborated"
    assert item["status_label"] == "Supported by both modalities"
    assert item["image_evidence"][0]["label"] == "Dental Caries"
    assert item["note_evidence"][0]["label"] == "Dental caries"
    assert item["explanation"]


def test_possible_anomalies_exclude_discordant_findings():
    report = build_report(_result())
    assert all("Discordant" not in item["status"] for item in report["possible_anomalies"])


def test_confidence_policy_never_invents_a_combined_score():
    report = build_report(_result())
    assert report["confidence_information"]["combined_score"] is None
    assert "No numeric multimodal confidence" in report["confidence_information"]["policy"]


def test_limitations_are_deduplicated_and_include_disclaimer():
    report = build_report(_result())
    assert len(report["limitations"]) == len(set(report["limitations"]))
    assert "not diagnoses" in report["disclaimer"]


def test_json_export_is_valid_and_complete():
    report = build_report(_result())
    payload = json.loads(report_to_json(report))
    for key in ("meta", "input_summary", "visual_findings", "clinical_findings",
                "integrated_findings", "fusion", "cv_results", "nlp_results",
                "limitations", "disclaimer"):
        assert key in payload
    assert payload["meta"]["patient_ref"] == "DEMO-042"


def test_json_export_excludes_binary_heatmap_payload():
    result = _result()
    result["cv"]["explanation"] = {
        "method": "Grad-CAM on ResNet18 layer4",
        "target_label": "Dental Caries",
        "heatmap_png": b"\x89PNG\r\n\x1a\nbinary",
        "heatmap_overlay_png_base64": "aGVsbG8=",
        "interpretation_note": "Not a segmentation.",
    }
    payload = json.loads(report_to_json(build_report(result)))
    explanation = payload["cv_results"]["explanation"]
    assert "heatmap_png" not in explanation
    assert "heatmap_overlay_png_base64" not in explanation
    assert explanation["heatmap_available"] is True
    assert explanation["target_label"] == "Dental Caries"


def test_markdown_export_has_all_sections():
    report = build_report(_result())
    text = report_to_markdown(report)
    for heading in ("Input summary", "Visual findings", "Clinical findings",
                    "Supporting rule-based information", "Integrated multimodal findings",
                    "Fusion explanation", "Limitations"):
        assert heading in text
    assert "DEMO-042" in text
    assert "Dental Caries" in text


def test_pdf_export_is_a_real_pdf():
    pdf = build_pdf(build_report(_result()))
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 3000
    assert b"%%EOF" in pdf[-1024:]


def test_save_report_bundle_writes_three_files(tmp_path):
    bundle = save_report_bundle(_result(), out_dir=tmp_path)
    from pathlib import Path
    for key in ("json_path", "markdown_path", "pdf_path"):
        path = Path(bundle[key])
        assert path.exists() and path.stat().st_size > 0
    assert json.loads(Path(bundle["json_path"]).read_text(encoding="utf-8"))["meta"]["patient_ref"] == "DEMO-042"
    assert Path(bundle["pdf_path"]).read_bytes().startswith(b"%PDF")


def test_report_without_findings_states_no_evidence():
    result = _result()
    result["cv"]["findings"] = []
    result["nlp"]["findings"] = []
    result["fusion"] = fuse(result["cv"], result["nlp"])
    report = build_report(result)
    text = report_to_markdown(report)
    assert "No visual finding crossed" in text
    assert "No clinical label crossed" in text
    assert report["integrated_findings"] == []
