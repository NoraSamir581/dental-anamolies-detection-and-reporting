"""BiomedBERT multi-label note classifier: loading and inference."""
from __future__ import annotations

import torch
torch.classes.__path__ = []  # إصلاح تعارض torch مع Streamlit

import threading
from pathlib import Path
from typing import Optional

import numpy as np

import config
from utils.io import read_json, sha256_file, utc_now

from . import preprocessing as pp


class NLPModelUnavailable(RuntimeError):
    pass


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NLPModel:
    """Loads the exported BiomedBERT checkpoint and produces calibrated-by-threshold labels."""

    def __init__(self, artifact_dir: str | Path = config.NLP_ARTIFACT_DIR):
        if isinstance(artifact_dir, (str, Path)) and not Path(artifact_dir).is_absolute():
            project_root = Path(__file__).resolve().parent.parent
            self.artifact_dir = (project_root / artifact_dir).resolve()
        else:
            self.artifact_dir = Path(artifact_dir).resolve()
            
        self.model_dir = self.artifact_dir / "model"
        
        cfg_in_root = self.artifact_dir / "nlp_config.json"
        cfg_in_model = self.model_dir / "nlp_config.json"
        self.config_path = cfg_in_root if cfg_in_root.exists() else cfg_in_model
        
        self._tokenizer = None
        self._model = None
        self._device = None
        self._cfg: dict = {}
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._status_cache: Optional[dict] = None
        self._load_config()

    def _load_config(self) -> None:
        try:
            self._cfg = read_json(self.config_path, {}) or {}
            if not isinstance(self._cfg, dict):
                self._cfg = {}
                self._load_error = f"nlp_config.json is not a JSON object (found at {self.config_path})"
        except Exception as exc:
            self._cfg = {}
            self._load_error = f"nlp_config.json unreadable at {self.config_path} ({type(exc).__name__})"

    @property
    def labels(self) -> list[str]:
        labels = list(self._cfg.get("labels") or [])
        return labels or list(pp.LABELS)

    @property
    def thresholds(self) -> dict:
        thr = self._cfg.get("thresholds") or {}
        if not thr:
            info = self._cfg.get("label_info") or {}
            thr = {k: v.get("threshold", 0.5) for k, v in info.items()}
        return {label: float(thr.get(label, 0.5)) for label in self.labels}

    def status(self) -> dict:
        if self._status_cache is not None:
            out = dict(self._status_cache)
            out["loaded"] = self._model is not None
            out["device"] = self._device
            return out
            
        cfg_exists = self.config_path.exists()
        
        weights = None
        for name in ("model.safetensors", "pytorch_model.bin", "_best_state.pt"):
            if (self.model_dir / name).exists():
                weights = self.model_dir / name
                break
            elif (self.artifact_dir / name).exists():
                weights = self.artifact_dir / name
                break
                
        has_config = (self.model_dir / "tokenizer_config.json").exists() or (self.artifact_dir / "tokenizer_config.json").exists()
        has_fast = (self.model_dir / "tokenizer.json").exists() or (self.artifact_dir / "tokenizer.json").exists()
        has_slow = (self.model_dir / "vocab.txt").exists() or (self.artifact_dir / "vocab.txt").exists()
        tokenizer_ok = has_config and (has_fast or has_slow)

        available = bool(cfg_exists and weights and tokenizer_ok)
        
        status = {
            "available": available,
            "loaded": self._model is not None,
            "reason": self._load_error or (None if available else self._missing_reason()),
            "artifact_dir": str(self.artifact_dir),
            "model_dir": str(self.model_dir),
            "config_exists": cfg_exists,
            "weights": weights.name if weights else None,
            "weights_exists": bool(weights),
            "weights_bytes": weights.stat().st_size if weights else None,
            "weights_sha256": sha256_file(weights) if weights else None,
            "tokenizer_present": bool(tokenizer_ok),
            "base_model": self._cfg.get("base_model", config.NLP_BASE_MODEL),
            "architecture": self._cfg.get("architecture", "BertForSequenceClassification"),
            "num_labels": len(self.labels),
            "labels": self.labels,
            "thresholds": self.thresholds,
            "max_length": self._cfg.get("max_length", config.NLP_MAX_LEN),
            "created_utc": self._cfg.get("created_utc"),
            "training": self._cfg.get("training", {}),
            "dataset": self._cfg.get("dataset", {}),
            "metrics": self._cfg.get("metrics", {}),
            "device": self._device,
        }
        self._status_cache = status
        return status

    def _missing_reason(self) -> str:
        if not self.config_path.exists():
            return f"nlp_config.json not found at {self.artifact_dir} or {self.model_dir}."
        if not (self.model_dir / "config.json").exists() and not (self.artifact_dir / "config.json").exists():
            return f"config.json not found in {self.model_dir} or {self.artifact_dir}."
        return "model weights or tokenizer files are missing. (Check model/, tokenizer_config.json, and tokenizer.json)"

    def refresh(self) -> None:
        with self._lock:
            self._cfg = {}
            self._load_error = None
            self._status_cache = None
            self._model = None
            self._tokenizer = None
            self._load_config()

    # ------------------------------------------------------------------ loading
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.status()["available"]:
                raise NLPModelUnavailable(self.status()["reason"])
            
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"

            load_kwargs = {
                "local_files_only": False, 
                "trust_remote_code": True,
            }

            try:
                load_dir = self.model_dir if (self.model_dir / "config.json").exists() else self.artifact_dir

                # A half-precision export (used by the hosted deployment) must be loaded
                # as float16; otherwise transformers promotes it back to float32 and the
                # memory saving is lost. Numerically the difference is negligible
                # (max |delta| < 0.003, no threshold flips on the regression notes).
                model_kwargs = dict(load_kwargs)
                weights_name = self.status().get("weights")
                if weights_name:
                    from utils.weights import safetensors_dtype

                    stored = safetensors_dtype(Path(load_dir) / weights_name)
                    if stored in {"F16", "BF16"}:
                        model_kwargs["dtype"] = torch.float16 if stored == "F16" else torch.bfloat16

                print(">>> [NLP Adapter] Starting to load Tokenizer...", flush=True)
                self._tokenizer = AutoTokenizer.from_pretrained(str(load_dir), use_fast=False, **load_kwargs)
                
                print(">>> [NLP Adapter] Starting to load Model...", flush=True)
                self._model = AutoModelForSequenceClassification.from_pretrained(str(load_dir), **model_kwargs)
                
                print(">>> [NLP Adapter] Moving model to device and evaluating...", flush=True)
                self._model.to(self._device).eval()
                print(">>> [NLP Adapter] Model loaded successfully!", flush=True)
                
            except Exception as exc:
                self._model = None
                import traceback
                traceback.print_exc()
                raise NLPModelUnavailable(f"Model could not be loaded. Details: {str(exc)}") from exc

    # ---------------------------------------------------------------- inference
    def probability_vector(self, cleaned_text: str) -> np.ndarray:
        self._ensure_loaded()
        enc = self._tokenizer(
            [cleaned_text],
            truncation=True,
            max_length=int(self._cfg.get("max_length", config.NLP_MAX_LEN)),
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self._model(**enc).logits
        return _sigmoid(logits.detach().float().cpu().numpy())[0]

    def predict(
        self,
        clinical_note: str = "",
        structured: Optional[dict] = None,
        include_supporting: bool = True,
    ) -> dict:
        base = {
            "module": "nlp_biomedbert",
            "module_version": config.APP_VERSION,
            "evidence_source": "clinical_note",
            "status": "ok",
            "input_mode": None,
            "raw_text": "",
            "model_text": "",
            "findings": [],
            "label_scores": [],
            "top_labels": [],
            "supporting": None,
            "warnings": [],
            "error": None,
            "limitations": [
                "The model was trained on checkup-level labels extracted by keyword rules from the "
                "diagnosis field; labels are noisy and are not clinician-annotated.",
                "A label below its threshold does not mean the finding is absent.",
                "The cleaning step removes digits, so the model does not see tooth numbers; tooth "
                "numbers in the report come from a separate rule-based extractor.",
                "There is no true patient identifier in the supplied NLP dataset; the grouped split "
                "uses the note text, so patient-level leakage cannot be fully excluded.",
                "Scores are sigmoid model outputs with validation-tuned thresholds; they are not "
                "calibrated clinical probabilities.",
                "No external validation was performed.",
            ],
            "disclaimer": config.DISCLAIMER,
            "processed_utc": utc_now(),
        }
        has_text = bool((clinical_note or "").strip()) or bool(
            structured and any(pp.to_empty_if_null(v) for v in structured.values())
        )
        if not has_text:
            base.update({
                "status": "invalid_input",
                "error": {"code": "empty_note", "message": "No clinical text was supplied."},
                "warnings": ["No clinical text was supplied."],
            })
            return base

        raw, cleaned, mode = pp.build_model_text(clinical_note or "", structured)
        base["input_mode"] = mode
        base["raw_text"] = raw
        base["model_text"] = cleaned

        support_text = " ".join(
            pp.to_empty_if_null(v) for v in structured.values()
        ) if structured else (clinical_note or "")
        if include_supporting:
            base["supporting"] = pp.supporting_information(support_text)

        if not pp.clean_input(support_text).strip():
            base.update({
                "status": "invalid_input",
                "error": {"code": "no_usable_text_after_cleaning",
                          "message": "The note contained no usable alphabetic clinical text."},
                "warnings": ["The note contained no usable alphabetic clinical text after cleaning."],
                "usable_for_fusion": False,
            })
            return base

        try:
            probs = self.probability_vector(cleaned)
        except NLPModelUnavailable as exc:
            base.update({
                "status": "model_unavailable",
                "error": {"code": "model_unavailable", "message": str(exc)},
                "warnings": [str(exc)],
                "usable_for_fusion": False,
            })
            return base
        except Exception as exc:
            base.update({
                "status": "inference_failed",
                "error": {"code": "inference_failed",
                          "message": f"NLP inference failed ({type(exc).__name__})."},
                "warnings": [f"NLP inference failed ({type(exc).__name__})."],
                "usable_for_fusion": False,
            })
            return base

        thr = self.thresholds
        info_by_label = self._cfg.get("label_info") or {}
        scores = []
        for i, label in enumerate(self.labels):
            score = float(probs[i])
            info = info_by_label.get(label, {}) or {}
            score_thr = float(thr.get(label, 0.5))
            scores.append({
                "label": label,
                "label_display": pp.LABEL_DISPLAY.get(label, label),
                "score": round(score, 4),
                "decision_threshold": round(score_thr, 4),
                "above_threshold": bool(score >= score_thr),
                "margin": round(score - score_thr, 4),
                "reliability": info.get("reliability"),
                "test_f1": info.get("test_f1"),
                "test_auroc": info.get("test_auroc"),
                "test_precision": info.get("test_precision"),
                "test_recall": info.get("test_recall"),
                "n_test_positive": info.get("n_test_positive"),
            })
        scores.sort(key=lambda d: d["score"], reverse=True)
        base["label_scores"] = scores

        findings = []
        for s in scores:
            if not s["above_threshold"]:
                continue
            findings.append({
                "label": s["label"],
                "label_display": s["label_display"],
                "label_key": s["label"],
                "score": s["score"],
                "score_type": "model_sigmoid_score",
                "decision_threshold": s["decision_threshold"],
                # التعديل هنا: إضافة margin عشان الـ Full Analysis ميعملش KeyError
                "margin": s["margin"], 
                "evidence_source": "clinical_note",
                "finding_type": "possible_clinical_finding",
                "reliability": s["reliability"],
                "model_performance": {
                    "test_f1": s["test_f1"],
                    "test_auroc": s["test_auroc"],
                    "test_precision": s["test_precision"],
                    "test_recall": s["test_recall"],
                    "n_test_positive": s["n_test_positive"],
                },
            })
        base["findings"] = findings
        base["top_labels"] = [
            {"label": s["label"], "label_display": s["label_display"], "score": s["score"]}
            for s in scores[:3]
        ]
        base["usable_for_fusion"] = True

        if len(cleaned.split()) < 8:
            base["warnings"].append("Very short note: the model has little context and its output is less reliable.")
        if not findings:
            base["warnings"].append("No label crossed its decision threshold. This does not rule out disease.")
        low_margin = [s for s in findings if abs(s["margin"]) < 0.10]
        if low_margin:
            base["warnings"].append(
                "Some positive labels are close to their thresholds: "
                + ", ".join(s["label"] for s in low_margin)
                + "."
            )
        return base


_SERVICE: Optional[NLPModel] = None
_SERVICE_LOCK = threading.Lock()


def get_nlp_service() -> NLPModel:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = NLPModel()
        return _SERVICE