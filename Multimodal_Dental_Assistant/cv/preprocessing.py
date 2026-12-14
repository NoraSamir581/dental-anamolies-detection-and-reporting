"""Thin, tested wrapper around the original CV preprocessing contract.

Nothing in this file changes the original preprocessing: it imports the vendored module
and exposes the exact functions plus a few presentation helpers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import original_dental_cv_module as cv

# Re-export the original contract -------------------------------------------------
ImageRejected = cv.ImageRejected
load_image = cv.load_image
compute_quality = cv.compute_quality
assess_input_scope = cv.assess_input_scope
downscale = cv.downscale
letterbox = cv.letterbox
to_tensor = cv.to_tensor
normalize_label_key = cv.normalize_label_key
PREPROCESSING = cv.PREPROCESSING
ALLOWED_FORMATS = cv.ALLOWED_FORMATS
MIN_SIDE_PX = cv.MIN_SIDE_PX
MAX_UPLOAD_BYTES = cv.MAX_UPLOAD_BYTES
SCORE_TYPE = cv.SCORE_TYPE

QUALITY_FLAG_TEXT = {
    "low_sharpness": "Low sharpness / possible blur",
    "dark": "Underexposed image",
    "bright": "Overexposed image",
    "low_contrast": "Low contrast",
    "many_underexposed_pixels": "Many underexposed pixels",
    "many_overexposed_pixels": "Many overexposed pixels",
    "low_resolution": "Low resolution",
}


def load_bytes(data: bytes):
    """Decode and validate raw bytes exactly like the original training pipeline."""
    return load_image(data)


def validate_upload(filename: str, size_bytes: int) -> list[str]:
    """Cheap pre-decode checks used by the UI before the full PIL validation."""
    errors: list[str] = []
    if not filename:
        errors.append("The file has no name.")
        return errors
    if Path(filename).suffix.lower() not in (".jpg", ".jpeg", ".png"):
        errors.append("Unsupported format. Only JPEG and PNG colour photographs are accepted.")
    if size_bytes <= 0:
        errors.append("The file is empty.")
    elif size_bytes > MAX_UPLOAD_BYTES:
        errors.append(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    return errors


def quality_summary(quality: Optional[dict]) -> dict:
    """Human-readable view of an original ``compute_quality`` result."""
    if not quality:
        return {"flags": [], "labels": [], "metrics": {}, "status": "not_evaluated"}
    factors = list(quality.get("flags", []))
    return {
        "flags": factors,
        "labels": [QUALITY_FLAG_TEXT.get(f, f.replace("_", " ").capitalize()) for f in factors],
        "metrics": quality.get("metrics", {}),
        "status": quality.get("flags_status", "not_evaluated"),
        "thresholds_source": quality.get("thresholds_source"),
    }


def scope_summary(scope: Optional[dict]) -> dict:
    if not scope:
        return {"assessment": "unknown", "within_scope": None, "message": "Input scope not assessed."}
    within = bool(scope.get("within_scope"))
    if within:
        msg = "Colour photograph inside the verified training distribution."
    else:
        msg = ("Greyscale-like image (possible radiograph). The CV model was trained on colour "
               "photographs only, so no visual findings are produced for this image.")
    return {
        "assessment": scope.get("assessed_type", "unknown"),
        "within_scope": within,
        "message": msg,
        "rule": scope.get("rule"),
        "supported_modalities": scope.get("supported_modalities", []),
    }


def describe_contract() -> dict:
    return {
        "decode": "PIL, EXIF orientation, RGB",
        "allowed_formats": list(ALLOWED_FORMATS),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "min_side_px": MIN_SIDE_PX,
        "preprocessing": PREPROCESSING,
        "score_type": SCORE_TYPE,
    }
