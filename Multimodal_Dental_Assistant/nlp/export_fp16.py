"""Export a float16 copy of the trained classifier for memory-constrained hosting.

    python -m nlp.export_fp16 [--source DIR] [--out DIR]

The float32 checkpoint produced by ``python -m nlp.training`` stays untouched. The
export is byte-stable (same tokenizer, same config.json) and is what the hosted
deployment downloads; see ``DEPLOY.md``.

Parity with the float32 model is checked on a small battery of clinical notes and
printed, so an accidental change in the classifier cannot slip through unnoticed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import config
from utils.io import sha256_file

NOTES = [
    "Deep caries on tooth 46 with gingival bleeding and calculus around lower anterior teeth.",
    "The patient reports pain in the lower right molar for two weeks. No swelling and no fever.",
    "Malocclusion class II division 1 with increased overjet and crowded upper incisors.",
    "Generalized chronic periodontitis with calculus and generalized bone loss.",
    "Missing teeth 36 and 46, previously extracted due to caries.",
    "Discoloration of upper central incisors after trauma.",
    "Root canal treatment done on tooth 26 with defective restoration.",
    "Residual root of tooth 47 with no periapical pathology.",
    "Impacted lower third molar 38, mesioangular, no symptoms.",
    "Developmental anomaly: dens evaginatus on lower premolars.",
    "No relevant systemic disease. No allergy. Patient reports occasional bleeding while brushing.",
    "Tooth 36 shows a defective restoration and secondary caries; pulp vitality test positive.",
]


def export(source: Path, out: Path) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(source), use_fast=False)
    tokenizer.save_pretrained(str(out))

    model = AutoModelForSequenceClassification.from_pretrained(str(source))
    model.eval()
    reference = AutoModelForSequenceClassification.from_pretrained(str(source))
    reference.eval()
    model.half()
    model.save_pretrained(str(out), safe_serialization=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if (source / name).exists():
            shutil.copy(source / name, out / name)

    thresholds = json.loads(Path(config.NLP_CONFIG_PATH).read_text(encoding="utf-8"))["thresholds"]
    labels = list(thresholds)
    encoded = tokenizer(NOTES, truncation=True, max_length=config.NLP_MAX_LEN,
                        padding=True, return_tensors="pt")

    def scores(m) -> "np.ndarray":
        with torch.inference_mode():
            return torch.sigmoid(m(**encoded).logits.float()).numpy()

    weights = out / "model.safetensors"
    return {
        "out": str(out),
        "weights": str(weights),
        "bytes": weights.stat().st_size,
        "sha256": sha256_file(weights),
        "float32_scores": scores(reference),
        "float16_scores": scores(AutoModelForSequenceClassification.from_pretrained(str(out),
                                                                                 dtype=torch.float16)),
        "labels": labels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a float16 copy of the NLP checkpoint.")
    parser.add_argument("--source", default=str(config.NLP_MODEL_DIR))
    parser.add_argument("--out", default=str(config.ARTIFACTS_DIR / "nlp" / "model_fp16"))
    args = parser.parse_args(argv)

    source = Path(args.source)
    if not (source / "model.safetensors").exists():
        print(f"No float32 checkpoint found at {source}/model.safetensors", file=sys.stderr)
        return 2

    report = export(source, Path(args.out))
    import numpy as np

    thresholds = json.loads(Path(config.NLP_CONFIG_PATH).read_text(encoding="utf-8"))["thresholds"]
    labels = report["labels"]
    p32 = np.asarray(report["float32_scores"])
    p16 = np.asarray(report["float16_scores"])
    delta = np.abs(p16 - p32)
    flips = int(sum(
        (p32[i, j] >= thresholds[labels[j]]) != (p16[i, j] >= thresholds[labels[j]])
        for i in range(p32.shape[0])
        for j in range(len(labels))
    ))
    print(f"wrote   {report['weights']}")
    print(f"bytes   {report['bytes']}")
    print(f"sha256  {report['sha256']}")
    print(f"max |delta| {delta.max():.6f}   mean |delta| {delta.mean():.6f}")
    print(f"threshold flips {flips} / {p32.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
