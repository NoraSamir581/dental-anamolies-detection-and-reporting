"""Convenience inference functions (no Streamlit dependency)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .cv_adapter import CVService, get_cv_service


def analyze_image(image: bytes | Path | str, explain: bool = True,
                  service: CVService | None = None) -> dict:
    return (service or get_cv_service()).analyze([image], explain=explain)


def analyze_visit(images: Sequence[bytes | Path | str], explain: bool = True,
                  service: CVService | None = None) -> dict:
    return (service or get_cv_service()).analyze(list(images), explain=explain)
