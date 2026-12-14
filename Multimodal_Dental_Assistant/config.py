"""Central configuration for the Multimodal Dental Assistant.

Every path is resolved inside the project tree. The Hugging Face cache is redirected
into ``E:\\Dental_Project\\.cache`` so model downloads do not leak into the user profile.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_PARENT = PROJECT_ROOT.parent
ORIGINAL_PROJECT = PROJECT_PARENT / "Original_Project"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CV_ARTIFACT_DIR = ARTIFACTS_DIR / "cv"
NLP_ARTIFACT_DIR = ARTIFACTS_DIR / "nlp"
MULTIMODAL_ARTIFACT_DIR = ARTIFACTS_DIR / "multimodal"
REPORTS_DIR = PROJECT_ROOT / "reports"
TESTS_ASSETS = PROJECT_ROOT / "tests" / "assets"
CACHE_DIR = PROJECT_PARENT / ".cache"

for _d in (ARTIFACTS_DIR, CV_ARTIFACT_DIR, NLP_ARTIFACT_DIR, MULTIMODAL_ARTIFACT_DIR,
           REPORTS_DIR, CACHE_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        # A read-only checkout must not stop the import; the affected feature
        # reports the problem instead of the whole app failing to start.
        pass

# Keep every Hugging Face download inside the permitted project directory.
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------------
# Application identity
# ---------------------------------------------------------------------------
APP_NAME = "Dentivue"
APP_SUBTITLE = "Multimodal Dental Assistant"
APP_VERSION = "1.0.0"
DISCLAIMER = (
    "AI-assisted review aid for professional and educational use only. Outputs are "
    "possible-finding summaries from research prototypes, not diagnoses, and must not be "
    "used to make treatment decisions."
)

# ---------------------------------------------------------------------------
# CV contract
# ---------------------------------------------------------------------------
CV_IMAGE_MODEL = "dental_image_model_resnet18.pt"
CV_IMAGE_CONFIG = "dental_image_model_config.json"
CV_VISIT_MODEL = "dental_visit_model_resnet18.pt"
CV_VISIT_CONFIG = "dental_visit_model_config.json"
CV_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
CV_MAX_IMAGES = 8
CV_MAX_UPLOAD_MB = 20

# ---------------------------------------------------------------------------
# NLP contract
# ---------------------------------------------------------------------------
NLP_MODEL_DIR = NLP_ARTIFACT_DIR / "model"
NLP_CONFIG_PATH = NLP_ARTIFACT_DIR / "nlp_config.json"
NLP_METRICS_PATH = NLP_ARTIFACT_DIR / "metrics.json"
NLP_HISTORY_PATH = NLP_ARTIFACT_DIR / "training_history.json"
NLP_BASE_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
NLP_MAX_LEN = 512
NLP_THRESHOLD_GRID = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))  # 0.10 .. 0.90

# The float16 export of the classifier is 209 MB, above GitHub's 100 MB tracked-file
# limit, so it is published as a GitHub Release asset and downloaded once at start-up.
# `DENTIVUE_NLP_WEIGHTS_URL` overrides the source (used by the test-suite).
NLP_WEIGHTS_FILE = "model.safetensors"
NLP_WEIGHTS_URL = os.environ.get(
    "DENTIVUE_NLP_WEIGHTS_URL",
    "https://github.com/omaralboghdady/dental-anamolies-detection-and-reporting/"
    "releases/download/nlp-model-v1/model.safetensors",
)
NLP_WEIGHTS_SHA256 = "9bf0d24dfa8733349a15d4a71731878c6e610699065f5ef1d89d729110472b67"
NLP_WEIGHTS_BYTES = 219004814
NLP_WEIGHTS_FLOAT16 = True

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
NAV_SECTIONS = (
    "Dashboard",
    "Patient Input",
    "CV Analysis",
    "NLP Analysis",
    "Multimodal Analysis",
    "Final Report",
    "Technical Information",
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
