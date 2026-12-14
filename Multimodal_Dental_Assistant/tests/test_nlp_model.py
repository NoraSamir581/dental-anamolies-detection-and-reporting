"""BiomedBERT loading, inference, label alignment and threshold tests.

These tests are skipped with an explicit reason until the NLP artifact is exported.
"""
from __future__ import annotations

import math

import pytest

from nlp.nlp_adapter import NLPModel
from nlp.preprocessing import LABELS

from conftest import REAL_NOTE, REAL_STRUCTURED_NOTE

_READY = NLPModel().status()["available"]
pytestmark = pytest.mark.skipif(
    not _READY,
    reason="BiomedBERT artifact is not exported yet (run python -m nlp.training --force)",
)


def test_status_reports_exported_artifact(nlp_service):
    status = nlp_service.status()
    assert status["available"] is True
    assert status["config_exists"] is True
    assert status["weights_exists"] is True
    assert status["tokenizer_present"] is True
    assert len(status["weights_sha256"]) == 64
    assert status["num_labels"] == len(LABELS)


def test_label_order_is_alphabetical_and_aligned(nlp_service):
    labels = nlp_service.labels
    assert labels == sorted(labels)
    assert set(labels) == set(LABELS)
    assert set(nlp_service.thresholds) == set(labels)
    assert all(0.0 < t < 1.0 for t in nlp_service.thresholds.values())


def test_model_loads_once(nlp_service):
    nlp_service._ensure_loaded()
    assert nlp_service._model is not None
    assert nlp_service._tokenizer is not None
    assert nlp_service._device in {"cuda", "cpu"}


def test_predict_returns_aligned_scores(nlp_service):
    result = nlp_service.predict(REAL_NOTE)
    assert result["status"] == "ok"
    assert result["input_mode"] == "free_text"
    assert len(result["label_scores"]) == len(nlp_service.labels)
    scores = [s["score"] for s in result["label_scores"]]
    assert scores == sorted(scores, reverse=True)
    for item in result["label_scores"]:
        assert 0.0 <= item["score"] <= 1.0
        assert math.isclose(item["margin"], item["score"] - item["decision_threshold"], abs_tol=1e-4)
        assert item["above_threshold"] == (item["score"] >= item["decision_threshold"])
        assert item["label"] in nlp_service.labels


def test_thresholds_are_applied_to_findings(nlp_service):
    result = nlp_service.predict(REAL_NOTE)
    by_label = {s["label"]: s for s in result["label_scores"]}
    for finding in result["findings"]:
        score = by_label[finding["label"]]
        assert score["above_threshold"] is True
        assert finding["score"] >= finding["decision_threshold"]
    expected = {label for label, s in by_label.items() if s["above_threshold"]}
    assert {f["label"] for f in result["findings"]} == expected


def test_structured_input_mode(nlp_service):
    result = nlp_service.predict("", structured=REAL_STRUCTURED_NOTE)
    assert result["status"] == "ok"
    assert result["input_mode"] == "structured"
    assert "sec_examination" in result["raw_text"]
    assert len(result["label_scores"]) == len(LABELS)


def test_empty_note_is_rejected(nlp_service):
    result = nlp_service.predict("")
    assert result["status"] == "invalid_input"
    assert result["error"]["code"] == "empty_note"
    assert result["findings"] == []
    assert "usable_for_fusion" not in result or result["usable_for_fusion"] is False


def test_note_without_alphabetic_content_is_rejected(nlp_service):
    result = nlp_service.predict("12345 #$% 67890")
    assert result["status"] == "invalid_input"
    assert result["error"]["code"] == "no_usable_text_after_cleaning"


def test_inference_is_deterministic(nlp_service):
    first = nlp_service.predict(REAL_NOTE)
    second = nlp_service.predict(REAL_NOTE)
    a = {s["label"]: s["score"] for s in first["label_scores"]}
    b = {s["label"]: s["score"] for s in second["label_scores"]}
    assert a == b


def test_supporting_information_is_separate(nlp_service):
    result = nlp_service.predict(REAL_NOTE)
    support = result["supporting"]
    assert support["source"] == "rule_based_support"
    assert "not BiomedBERT predictions" in support["note"]
    assert support["tooth_numbers"]
    assert all(m["label"] in LABELS for m in support["label_mentions"])


def test_scores_are_not_calibrated_probabilities(nlp_service):
    result = nlp_service.predict(REAL_NOTE)
    assert all(s["score_type"] == "model_sigmoid_score" for s in result["findings"])
    assert "not calibrated" in " ".join(result["limitations"]).lower()
