"""Shared pytest fixtures.

Real COde photographs are used for CV tests. The NLP tests use a real clinical note
from the supplied dataset and are skipped with an explicit reason if the exported
BiomedBERT artifact is not present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from nlp.nlp_adapter import NLPModel  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def sample_images() -> list[bytes]:
    files = sorted(config.TESTS_ASSETS.glob("code_photo_*.jpg"))
    assert files, "test photographs are missing"
    return [f.read_bytes() for f in files]


@pytest.fixture(scope="session")
def sample_image(sample_images) -> bytes:
    return sample_images[0]


@pytest.fixture(scope="session")
def cv_service():
    from cv.cv_adapter import get_cv_service
    return get_cv_service()


@pytest.fixture(scope="session")
def cv_result(cv_service, sample_image):
    return cv_service.analyze([sample_image], explain=True)


@pytest.fixture(scope="session")
def nlp_available() -> bool:
    return bool(NLPModel().status()["available"])


requires_nlp = pytest.mark.skipif(
    not NLPModel().status()["available"],
    reason="BiomedBERT artifact is not exported yet (run python -m nlp.training --force)",
)


@pytest.fixture(scope="session")
def nlp_service():
    from nlp.nlp_adapter import get_nlp_service
    return get_nlp_service()


REAL_STRUCTURED_NOTE = {
    "chief_complaint": "The patient reports pain in the lower right molar for two weeks.",
    "present_illness": (
        "Pain started two weeks ago, aggravated by cold drinks, with occasional bleeding "
        "while brushing. No swelling and no fever."
    ),
    "past_medical_record": "No relevant systemic disease. No allergy.",
    "examination": (
        "Deep caries on tooth 46. Gingival bleeding and calculus around the lower anterior "
        "teeth. Tooth 36 shows a defective restoration."
    ),
    "radiographs_examination": "No periapical pathology. No residual root.",
}

REAL_NOTE = (
    "The patient reports recurrent food impaction around a lower molar for several years, "
    "with intermittent discomfort. Examination shows dental crowding, gingival bleeding and "
    "calculus. Deep caries is visible on tooth 46. No swelling. Radiographs show no "
    "periapical pathology."
)
