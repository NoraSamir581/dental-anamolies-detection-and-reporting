"""Cached CV service used by the multimodal pipeline and the Streamlit app."""
from __future__ import annotations

import base64
import threading
from pathlib import Path
from typing import Iterable, Optional, Sequence

import config
from utils.io import read_json, sha256_file, utc_now

from . import original_dental_cv_module as cv
from .preprocessing import quality_summary, scope_summary


class CVError(RuntimeError):
    pass


class CVService:
    """Loads both trained checkpoints once and analyses one image or a visit."""

    def __init__(self, artifact_dir: str | Path = config.CV_ARTIFACT_DIR):
        self.artifact_dir = Path(artifact_dir)
        self._image_analyzer: Optional[cv.CVAnalyzer] = None
        self._visit_analyzer: Optional[cv.CVVisitAnalyzer] = None
        self._lock = threading.Lock()
        self._status_cache: Optional[dict] = None

    # ------------------------------------------------------------------ status
    @property
    def image_analyzer(self) -> cv.CVAnalyzer:
        with self._lock:
            if self._image_analyzer is None:
                self._image_analyzer = cv.CVAnalyzer(self.artifact_dir)
            return self._image_analyzer

    @property
    def visit_analyzer(self) -> cv.CVVisitAnalyzer:
        with self._lock:
            if self._visit_analyzer is None:
                self._visit_analyzer = cv.CVVisitAnalyzer(self.artifact_dir)
            return self._visit_analyzer

    def status(self) -> dict:
        if self._status_cache is not None:
            return self._status_cache
        image_cfg = read_json(self.artifact_dir / config.CV_IMAGE_CONFIG, {}) or {}
        visit_cfg = read_json(self.artifact_dir / config.CV_VISIT_CONFIG, {}) or {}
        image_weights = self.artifact_dir / config.CV_IMAGE_MODEL
        visit_weights = self.artifact_dir / config.CV_VISIT_MODEL
        status = {
            "artifact_dir": str(self.artifact_dir),
            "image_level": {
                "available": bool(image_cfg.get("model_available")) and image_weights.exists(),
                "weights": image_weights.name,
                "weights_exists": image_weights.exists(),
                "weights_bytes": image_weights.stat().st_size if image_weights.exists() else None,
                "weights_sha256": sha256_file(image_weights) if image_weights.exists() else None,
                "backbone": image_cfg.get("backbone"),
                "labels": image_cfg.get("labels", []),
                "module_version": image_cfg.get("module_version"),
                "created_utc": image_cfg.get("created_utc"),
                "dataset": image_cfg.get("dataset", {}),
                "environment": image_cfg.get("environment", {}),
            },
            "visit_level": {
                "available": bool(visit_cfg.get("model_available")) and visit_weights.exists(),
                "weights": visit_weights.name,
                "weights_exists": visit_weights.exists(),
                "weights_bytes": visit_weights.stat().st_size if visit_weights.exists() else None,
                "weights_sha256": sha256_file(visit_weights) if visit_weights.exists() else None,
                "backbone": visit_cfg.get("backbone"),
                "labels": visit_cfg.get("labels", []),
                "pooling": visit_cfg.get("pooling"),
                "max_images_per_visit": visit_cfg.get("max_images_per_visit"),
                "created_utc": visit_cfg.get("created_utc"),
            },
            "labels": image_cfg.get("labels", []),
            "input_scope": image_cfg.get("input_scope", {}),
            "preprocessing": image_cfg.get("preprocessing", cv.PREPROCESSING),
            "score_type": cv.SCORE_TYPE,
            "disclaimer": cv.DISCLAIMER,
            "limitations": cv.LIMITATIONS,
            "loaded": self._image_analyzer is not None or self._visit_analyzer is not None,
        }
        self._status_cache = status
        return status

    # ---------------------------------------------------------------- analysis
    def analyze(
        self,
        images: Sequence[bytes | Path | str],
        explain: bool = True,
    ) -> dict:
        """Analyse one image with the image model, or 2-8 images with the visit model."""
        if not images:
            return self._error("no_images", "No image was supplied.")
        if len(images) > config.CV_MAX_IMAGES:
            return self._error(
                "too_many_images",
                f"At most {config.CV_MAX_IMAGES} images can be analysed in one visit.",
            )

        try:
            if len(images) == 1:
                raw = self.image_analyzer.analyze(self._as_bytes(images[0]), explain=explain)
                unit = "single image"
            else:
                raw = self.visit_analyzer.analyze_visit([self._as_bytes(i) for i in images], explain=explain)
                unit = "checkup (multi-image visit)"
            return self._normalise(raw, unit)
        except Exception as exc:  # defensive: never crash the UI
            return self._error(
                "inference_failed",
                f"CV inference failed ({type(exc).__name__}). Check the checkpoint and image format.",
            )

    def predict_bytes(self, data: bytes, explain: bool = False) -> dict:
        return self.analyze([data], explain=explain)

    # ------------------------------------------------------------------ helper
    @staticmethod
    def _as_bytes(item: bytes | Path | str) -> bytes:
        if isinstance(item, (bytes, bytearray)):
            return bytes(item)
        return Path(item).read_bytes()

    @staticmethod
    def _error(code: str, message: str) -> dict:
        return {
            "status": "invalid_input",
            "unit": None,
            "error": {"code": code, "message": message},
            "findings": [],
            "label_scores": [],
            "inputs": [],
            "warnings": [message],
            "limitations": [],
            "disclaimer": cv.DISCLAIMER,
            "model": {},
            "explanation": None,
            "usable_for_fusion": False,
        }

    def _normalise(self, raw: dict, unit: str) -> dict:
        findings = list(raw.get("findings", []))
        label_scores = list(raw.get("label_scores", []))

        if unit == "single image":
            info = raw.get("image_input") or {}
            inputs = [{
                "index": 0,
                "valid": bool(info.get("valid")),
                "format": info.get("format"),
                "width": info.get("original_width"),
                "height": info.get("original_height"),
                "file_size_bytes": info.get("file_size_bytes"),
                "sha256": info.get("sha256"),
                "quality": quality_summary(raw.get("image_quality")),
                "scope": scope_summary(raw.get("input_scope")),
                "errors": info.get("errors", []),
            }]
            quality = quality_summary(raw.get("image_quality"))
            scope = scope_summary(raw.get("input_scope"))
        else:
            quality = {"flags": [], "labels": [], "metrics": {}, "status": "per_image"}
            scope = scope_summary(raw.get("input_scope"))
            inputs = []
            for im in raw.get("images", []):
                inputs.append({
                    "index": im.get("index"),
                    "valid": bool(im.get("valid")),
                    "format": (im.get("image_input") or {}).get("format"),
                    "width": (im.get("image_input") or {}).get("original_width"),
                    "height": (im.get("image_input") or {}).get("original_height"),
                    "file_size_bytes": (im.get("image_input") or {}).get("file_size_bytes"),
                    "sha256": (im.get("image_input") or {}).get("sha256"),
                    "quality": quality_summary(im.get("image_quality")),
                    "scope": scope_summary(im.get("input_scope")),
                    "errors": im.get("errors", []),
                })

        explanation = raw.get("explanation")
        if explanation and explanation.get("heatmap_overlay_png_base64"):
            try:
                explanation = dict(explanation)
                explanation["heatmap_png"] = base64.b64decode(explanation["heatmap_overlay_png_base64"])
            except Exception:
                explanation = dict(explanation)
        usable = bool(raw.get("status") == "ok" and scope.get("within_scope") is not False)
        result = {
            "status": raw.get("status", "ok"),
            "unit": unit,
            "findings": findings,
            "label_scores": label_scores,
            "inputs": inputs,
            "quality": quality,
            "scope": scope,
            "warnings": list(raw.get("warnings", [])),
            "limitations": list(raw.get("limitations", [])),
            "disclaimer": raw.get("disclaimer", cv.DISCLAIMER),
            "model": raw.get("model_status", {}),
            "explanation": explanation,
            "usable_for_fusion": usable,
            "error": None,
            "module_version": raw.get("module_version"),
            "processed_utc": utc_now(),
        }
        if raw.get("status") != "ok" and result["error"] is None:
            errors = []
            for item in inputs:
                errors.extend(item.get("errors") or [])
            message = "; ".join(errors) or "; ".join(result["warnings"])
            result["error"] = {
                "code": raw.get("status", "error"),
                "message": message or "The image could not be analysed.",
            }
        return result


_SERVICE: Optional[CVService] = None
_SERVICE_LOCK = threading.Lock()


def get_cv_service() -> CVService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = CVService()
        return _SERVICE
