"""Convenience inference functions for the NLP model."""
from __future__ import annotations

from .nlp_adapter import NLPModel, get_nlp_service


def analyze_note(clinical_note: str, structured: dict | None = None,
                 service: NLPModel | None = None) -> dict:
    return (service or get_nlp_service()).predict(clinical_note, structured=structured)
