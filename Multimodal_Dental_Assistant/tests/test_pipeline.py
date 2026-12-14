"""End-to-end pipeline tests with real images and (when exported) the real NLP model."""
from __future__ import annotations

import pytest

from conftest import REAL_NOTE, requires_nlp
from multimodal.pipeline import MultimodalPipeline
from report.report_generator import build_report


def test_pipeline_status(cv_service, nlp_service):
    pipeline = MultimodalPipeline(cv_service=cv_service, nlp_service=nlp_service)
    status = pipeline.status()
    assert status["cv"]["image_level"]["available"] is True
    assert status["multimodal"]["cv_available"] is True
    assert status["multimodal"]["combined_confidence"] is False
    assert status["multimodal"]["fusion_method"] == "decision-level label-family mapping"


def test_image_only_pipeline(cv_service, nlp_service, sample_image):
    pipeline = MultimodalPipeline(cv_service=cv_service, nlp_service=nlp_service)
    result = pipeline.run(images=[sample_image], clinical_note="", explain=False)
    assert result["analysis_id"].startswith("DX-")
    assert result["cv"]["status"] == "ok"
    assert result["nlp"] is None
    assert result["fusion"]["status"] in {"ok", "review_required", "no_positive_findings"}
    assert result["inputs"]["n_images"] == 1
    assert result["inputs"]["image_sha256"]
    assert "cv_seconds" in result["processing"]
    # A healthy note is never fabricated when no note was supplied.
    assert result["inputs"]["note_chars"] == 0


def test_invalid_image_does_not_crash_pipeline(cv_service, nlp_service):
    pipeline = MultimodalPipeline(cv_service=cv_service, nlp_service=nlp_service)
    result = pipeline.run(images=[b"not an image"], clinical_note="", explain=False)
    assert result["cv"]["status"] in {"invalid_input", "inference_failed"}
    assert result["fusion"]["status"] == "no_evidence"


@requires_nlp
def test_note_only_pipeline(cv_service, nlp_service):
    pipeline = MultimodalPipeline(cv_service=cv_service, nlp_service=nlp_service)
    result = pipeline.run(images=[], clinical_note=REAL_NOTE, patient_ref="NOTE-ONLY")
    assert result["nlp"]["status"] == "ok"
    assert len(result["nlp"]["label_scores"]) == 11
    expected = {s["label"] for s in result["nlp"]["label_scores"] if s["above_threshold"]}
    assert {f["label"] for f in result["nlp"]["findings"]} == expected
    assert result["cv"] is None
    assert bool(result["fusion"]["integrated_findings"]) == bool(result["nlp"]["findings"])
    assert result["cv"] is None
    assert result["patient_ref"] == "NOTE-ONLY"
    assert result["fusion"]["counts"]["image_only"] == 0
    assert result["inputs"]["note_chars"] == len(REAL_NOTE)


@requires_nlp
def test_full_multimodal_pipeline(cv_service, nlp_service, sample_image):
    pipeline = MultimodalPipeline(cv_service=cv_service, nlp_service=nlp_service)
    result = pipeline.run(images=[sample_image], clinical_note=REAL_NOTE,
                          patient_ref="DEMO-001", explain=False)
    assert result["cv"]["status"] == "ok"
    assert result["nlp"]["status"] == "ok"
    assert result["fusion"]["method"] == "decision_level_label_family_mapping"
    assert result["status"] in {"ok", "review_required", "no_positive_findings"}
    assert set(result["processing"]) >= {"cv_seconds", "nlp_seconds", "fusion_seconds", "total_seconds"}

    report = build_report(result)
    assert report["meta"]["patient_ref"] == "DEMO-001"
    assert report["input_summary"]["n_images"] == 1
    assert report["input_summary"]["note_present"] is True
    assert report["visual_findings"] or report["clinical_findings"]


@requires_nlp
def test_pipeline_reuses_supplied_modality_results(cv_service, nlp_service, cv_result):
    nlp_result = nlp_service.predict(REAL_NOTE)
    pipeline = MultimodalPipeline(cv_service=cv_service, nlp_service=nlp_service)
    result = pipeline.run(clinical_note=REAL_NOTE, cv_result=cv_result,
                          nlp_result=nlp_result, explain=False)
    assert result["cv"] is cv_result
    assert result["nlp"] is nlp_result
    assert result["inputs"]["n_images"] == 1
    assert result["inputs"]["note_chars"] == len(REAL_NOTE)
    assert result["inputs"]["input_mode"] == nlp_result["input_mode"]
    assert "cv_seconds" not in result["processing"]
    assert "nlp_seconds" not in result["processing"]
