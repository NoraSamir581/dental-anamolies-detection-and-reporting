"""End-to-end orchestration: image(s) + note → CV + NLP → fusion."""
from __future__ import annotations

import time
import uuid
from typing import Optional, Sequence

import config
from cv.cv_adapter import CVService, get_cv_service
from nlp.nlp_adapter import NLPModel, get_nlp_service
from utils.io import utc_now

from .fusion import fuse


class MultimodalPipeline:
    def __init__(self, cv_service: Optional[CVService] = None, nlp_service: Optional[NLPModel] = None):
        self._cv = cv_service
        self._nlp = nlp_service

    @property
    def cv(self) -> CVService:
        if self._cv is None:
            self._cv = get_cv_service()
        return self._cv

    @property
    def nlp(self) -> NLPModel:
        if self._nlp is None:
            self._nlp = get_nlp_service()
        return self._nlp

    def status(self) -> dict:
        cv_status = self.cv.status()
        nlp_status = self.nlp.status()
        return {
            "cv": cv_status,
            "nlp": nlp_status,
            "multimodal": {
                "available": bool(cv_status["image_level"]["available"] and nlp_status["available"]),
                "cv_available": bool(cv_status["image_level"]["available"]),
                "nlp_available": bool(nlp_status["available"]),
                "fusion_method": "decision-level label-family mapping",
                "combined_confidence": False,
            },
        }

    def run(
        self,
        images: Optional[Sequence[bytes | str]] = None,
        clinical_note: str = "",
        structured: Optional[dict] = None,
        patient_ref: str = "",
        explain: bool = True,
        cv_result: Optional[dict] = None,
        nlp_result: Optional[dict] = None,
        analysis_id: str = "",
        created_utc: str = "",
    ) -> dict:
        t0 = time.time()
        images = list(images or [])
        timings = {}

        if cv_result is None:
            if images:
                t = time.time()
                cv_result = self.cv.analyze(images, explain=explain)
                timings["cv_seconds"] = round(time.time() - t, 2)
            else:
                cv_result = None
        if nlp_result is None:
            if (clinical_note or "").strip() or (structured and any(str(v).strip() for v in structured.values() if v)):
                t = time.time()
                nlp_result = self.nlp.predict(clinical_note, structured=structured)
                timings["nlp_seconds"] = round(time.time() - t, 2)
            else:
                nlp_result = None
        t = time.time()
        fusion = fuse(cv_result, nlp_result)
        timings["fusion_seconds"] = round(time.time() - t, 3)

        cv_inputs = (cv_result or {}).get("inputs", [])
        n_images = len(images) if images else len(cv_inputs)
        if (clinical_note or "").strip():
            note_chars = len(clinical_note)
        elif structured:
            note_chars = sum(len(str(v or "")) for v in structured.values())
        else:
            note_chars = 0
        result = {
            "analysis_id": analysis_id or f"DX-{uuid.uuid4().hex[:10].upper()}",
            "created_utc": created_utc or utc_now(),
            "app_version": config.APP_VERSION,
            "patient_ref": (patient_ref or "").strip() or "Not provided",
            "inputs": {
                "n_images": n_images,
                "image_sha256": [i.get("sha256") for i in cv_inputs if i.get("sha256")],
                "image_metadata": [
                    {k: i.get(k) for k in ("index", "valid", "format", "width", "height",
                                            "file_size_bytes", "sha256")}
                    for i in cv_inputs
                ],
                "note_chars": note_chars,
                "structured_sections_used": sorted(
                    [k for k, v in (structured or {}).items() if str(v or "").strip()]
                ),
                "input_mode": (nlp_result or {}).get("input_mode"),
            },
            "cv": cv_result,
            "nlp": nlp_result,
            "fusion": fusion,
            "processing": {
                **timings,
                "total_seconds": round(time.time() - t0, 2),
                "cv_unit": (cv_result or {}).get("unit"),
                "score_types": {
                    "cv": (cv_result or {}).get("model", {}).get("backbone"),
                    "nlp": (nlp_result or {}).get("module_version"),
                },
            },
            "status": fusion.get("status"),
        }
        return result


_PIPELINE: Optional[MultimodalPipeline] = None


def get_pipeline() -> MultimodalPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = MultimodalPipeline()
    return _PIPELINE
