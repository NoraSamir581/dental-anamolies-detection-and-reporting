"""Decision-level fusion tests with controlled model outputs."""
from __future__ import annotations

import pytest

from cv import preprocessing as cvp
from multimodal.fusion import fuse
from multimodal.label_mapping import CV_LABEL_TO_FAMILY, FAMILIES, NLP_LABEL_TO_FAMILY, mapping_table
from nlp.preprocessing import LABELS as NLP_LABELS


def cv_item(label, key, score=0.8, threshold=0.5):
    return {
        "label": label, "label_key": key, "score": score,
        "score_type": "uncalibrated_model_score", "decision_threshold": threshold,
        "reliability": "acceptable", "evidence_source": "image",
        "model_performance": {"test_auroc": 0.9},
    }


def nlp_item(label, score=0.8, threshold=0.5):
    return {
        "label": label, "label_display": label.replace("_", " ").title(), "score": score,
        "score_type": "model_sigmoid_score", "decision_threshold": threshold,
        "reliability": "good", "evidence_source": "clinical_note",
        "model_performance": {"test_f1": 0.8},
    }


def cv_output(findings):
    return {"status": "ok", "unit": "single image", "findings": findings,
            "label_scores": [], "warnings": [], "error": None, "inputs": []}


def nlp_output(findings, negations=None):
    return {"status": "ok", "findings": findings, "label_scores": [], "warnings": [],
            "error": None,
            "supporting": {"negated_label_mentions": negations or []}}


def family(fusion, key):
    for item in fusion["integrated_findings"]:
        if item["family"] == key:
            return item
    return None


def test_corroborated_requires_both_modalities():
    result = fuse(cv_output([cv_item("Dental Caries", "dental_caries")]),
                  nlp_output([nlp_item("caries")]))
    assert result["status"] == "ok"
    fam = family(result, "dental_caries")
    assert fam["status"] == "corroborated"
    assert fam["has_both_modalities"] is True
    assert result["counts"]["corroborated"] == 1
    assert result["counts"]["integrated_families"] == 1


def test_image_only_and_note_only_are_preserved():
    image_only = fuse(cv_output([cv_item("Pulpitis", "pulpitis")]), nlp_output([]))
    assert family(image_only, "pulpal_disease")["status"] == "image_only"
    assert image_only["counts"]["note_only"] == 0

    note_only = fuse(cv_output([]), nlp_output([nlp_item("caries")]))
    assert family(note_only, "dental_caries")["status"] == "note_only"
    assert note_only["counts"]["image_only"] == 0


def test_explicit_negation_makes_family_discordant():
    result = fuse(
        cv_output([cv_item("Pulpitis", "pulpitis")]),
        nlp_output([nlp_item("pulp_disease")],
                   negations=[{"label": "pulp_disease", "family": "pulpal_disease",
                               "matched_text": "no pulpitis"}]),
    )
    fam = family(result, "pulpal_disease")
    assert fam["status"] == "discordant"
    assert fam["conflicts"]
    assert result["status"] == "review_required"
    assert result["counts"]["discordant"] == 1


def test_mutually_exclusive_cv_subtypes_are_flagged():
    result = fuse(
        cv_output([cv_item("Class II Malocclusion", "class_ii_malocclusion"),
                   cv_item("Class III Malocclusion", "class_iii_malocclusion")]),
        nlp_output([]),
    )
    fam = family(result, "malocclusion")
    assert fam["status"] == "discordant"
    assert any(c["type"] == "mutually_exclusive_cv_subtypes" for c in fam["conflicts"])


def test_missing_modalities():
    empty = fuse(None, None)
    assert empty["status"] == "no_evidence"
    assert empty["integrated_findings"] == []
    assert empty["modalities"]["cv"]["available"] is False
    assert empty["modalities"]["nlp"]["available"] is False

    invalid_cv = {"status": "invalid_input", "findings": [], "error": {"message": "bad image"}}
    only_note = fuse(invalid_cv, nlp_output([nlp_item("caries")]))
    assert only_note["modalities"]["cv"]["available"] is False
    assert only_note["modalities"]["cv"]["reason"] == "bad image"
    assert family(only_note, "dental_caries")["status"] == "note_only"


def test_no_double_counting():
    result = fuse(
        cv_output([cv_item("Gingivitis", "gingivitis"), cv_item("Periodontitis", "periodontitis")]),
        nlp_output([nlp_item("periodontal")]),
    )
    fam = family(result, "periodontal_disease")
    assert fam["status"] == "corroborated"
    assert fam["evidence_count"] == 3
    assert result["counts"]["corroborated"] == 1
    assert result["counts"]["cv_findings"] == 2
    assert result["counts"]["nlp_findings"] == 1


def test_no_combined_confidence_is_produced():
    result = fuse(cv_output([cv_item("Dental Caries", "dental_caries")]),
                  nlp_output([nlp_item("caries")]))
    assert result["confidence_policy"].startswith("No numeric multimodal confidence")
    assert "combined_confidence" not in result
    fam = family(result, "dental_caries")
    assert "confidence" not in fam
    assert fam["image_findings"][0]["score"] == 0.8
    assert fam["note_findings"][0]["score"] == 0.8


def test_every_model_label_maps_to_a_family():
    import config
    from utils.io import read_json
    cfg = read_json(config.CV_ARTIFACT_DIR / config.CV_IMAGE_CONFIG, {}) or {}
    for label in cfg.get("labels", []):
        assert cvp.normalize_label_key(label) in CV_LABEL_TO_FAMILY, label
    for label in NLP_LABELS:
        assert label in NLP_LABEL_TO_FAMILY, label
    keys = [f.key for f in FAMILIES]
    assert len(keys) == len(set(keys))
    assert len(mapping_table()) == len(FAMILIES)


def test_fusion_reports_family_level_mapping_rationale():
    result = fuse(cv_output([cv_item("Gingivitis", "gingivitis")]),
                  nlp_output([nlp_item("periodontal")]))
    fam = family(result, "periodontal_disease")
    assert "family-level" in fam["mapping_rationale"].lower()
    assert "family-level" in fam["explanation"].lower()


def test_note_model_silence_is_not_negative():
    result = fuse(cv_output([cv_item("Dental Caries", "dental_caries")]), nlp_output([]))
    fam = family(result, "dental_caries")
    assert fam["status"] == "image_only"
    assert "not evidence of absence" in fam["explanation"]


def test_empty_positive_sets_is_not_an_error():
    result = fuse(cv_output([]), nlp_output([]))
    assert result["status"] == "no_positive_findings"
    assert result["integrated_findings"] == []
