"""CV training / artifact verification.

The CV experiment is already trained and evaluated in the original project. Retraining is
intentionally NOT performed here (it would require the 963 MB COde image archive and a GPU
session, and would produce new numbers that are not comparable with the audited artifacts).

This module provides:
- ``verify_artifacts``: integrity + loadability + label-threshold consistency checks.
- ``retraining_guide``: the exact steps/commands to reproduce the original CV experiment
  from ``dental_cv.ipynb``, for documentation.

Run:
    python -m cv.training --verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from utils.io import read_json, sha256_file

from .cv_adapter import CVService


def verify_artifacts(artifact_dir: str | Path = config.CV_ARTIFACT_DIR) -> dict:
    service = CVService(artifact_dir)
    status = service.status()
    checks = {
        "image_config": (Path(artifact_dir) / config.CV_IMAGE_CONFIG).exists(),
        "image_weights": (Path(artifact_dir) / config.CV_IMAGE_MODEL).exists(),
        "visit_config": (Path(artifact_dir) / config.CV_VISIT_CONFIG).exists(),
        "visit_weights": (Path(artifact_dir) / config.CV_VISIT_MODEL).exists(),
    }
    loadable = {"image_level": False, "visit_level": False}
    errors = []
    try:
        loadable["image_level"] = service.image_analyzer.model is not None
        if not loadable["image_level"]:
            errors.append(service.image_analyzer.unavailable_reason or "image model unavailable")
    except Exception as exc:
        errors.append(f"image model failed to load: {type(exc).__name__}: {exc}")
    try:
        loadable["visit_level"] = service.visit_analyzer.model is not None
        if not loadable["visit_level"]:
            errors.append(service.visit_analyzer.unavailable_reason or "visit model unavailable")
    except Exception as exc:
        errors.append(f"visit model failed to load: {type(exc).__name__}: {exc}")

    thresholds_ok = {}
    for cfg_name, key in ((config.CV_IMAGE_CONFIG, "image_level"), (config.CV_VISIT_CONFIG, "visit_level")):
        cfg = read_json(Path(artifact_dir) / cfg_name, {}) or {}
        labels = cfg.get("labels", [])
        info = cfg.get("label_info", {})
        thresholds_ok[key] = all(lbl in info and info[lbl].get("threshold") is not None for lbl in labels)

    return {
        "artifact_dir": str(artifact_dir),
        "checks": checks,
        "all_files_present": all(checks.values()),
        "loadable": loadable,
        "thresholds_complete": thresholds_ok,
        "status": status,
        "errors": errors,
        "hashes": {
            name: sha256_file(Path(artifact_dir) / name)
            for name in (config.CV_IMAGE_MODEL, config.CV_VISIT_MODEL)
            if (Path(artifact_dir) / name).exists()
        },
    }


def retraining_guide() -> str:
    return (
        "The original CV experiment is preserved at Original_Project/dental_cv.ipynb.\n"
        "It downloads COde-Dataset.zip from https://huggingface.co/datasets/zirak-ai/COde,\n"
        "builds duplicate-aware patient-group folds (14,3,3)/20, trains both ResNet18 models\n"
        "on a GPU, tunes per-label thresholds on validation and writes the two checkpoints now\n"
        "vendored in artifacts/cv/. To reproduce it: run the notebook top-to-bottom in Colab/Kaggle\n"
        "with a T4 GPU and internet enabled. Do not replace the delivered checkpoints unless the\n"
        "new run is re-evaluated on the same held-out test split."
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify (or document retraining of) the CV artifacts.")
    parser.add_argument("--verify", action="store_true", help="verify the vendored artifacts")
    parser.add_argument("--guide", action="store_true", help="print the retraining guide")
    args = parser.parse_args(argv)
    if args.guide or not args.verify:
        print(retraining_guide())
    if args.verify:
        report = verify_artifacts()
        print(json.dumps({k: v for k, v in report.items() if k != "status"}, indent=2))
        return 0 if report["all_files_present"] and all(report["loadable"].values()) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
