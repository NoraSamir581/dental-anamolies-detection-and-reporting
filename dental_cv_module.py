"""
dental_cv_module.py -- CV-01 image-analysis baseline for the Multimodal Dental Assistant.

Scope (from A1/A2): image validation, preprocessing, image-quality checks, a
transfer-learned lightweight CNN (ResNet18) over a *verified* label set, and a
visual explanation. It does NOT do NLP, tooth numbering, or evidence fusion.

The same functions are used by the Colab notebook (training) and by the FastAPI
backend (inference), so preprocessing cannot drift between the two.

The artifact filenames are prefixed (dental_image_model_* / dental_visit_model_*) so this
package cannot collide with anyone else's files in the shared repository.

Every score is an *uncalibrated model score*, never a probability or a
"confidence", and nothing here is a diagnosis.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODULE_VERSION = "cv-baseline-0.5.0"  # 0.5.0: self-describing checkpoints + predict(); 0.4.0 added the reliability flag; 0.3.0 the visit model

# ---- input contract --------------------------------------------------------
ALLOWED_FORMATS = ("JPEG", "PNG")        # DICOM is NOT supported (A1: only if verified)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_SIDE_PX = 64
Image.MAX_IMAGE_PIXELS = 100_000_000     # decompression-bomb guard

# ---- preprocessing contract (identical for training and inference) ---------
CACHE_SIDE = 256                          # longest side after downscaling
IMG_SIZE = 224                            # model input (letterboxed square)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_COLOR = tuple(int(round(m * 255)) for m in IMAGENET_MEAN)  # ~0 after normalisation
QUALITY_WORK_SIDE = 512

PREPROCESSING = {
    "decode": "PIL; EXIF orientation applied; converted to RGB",
    "downscale_longest_side_px": CACHE_SIDE,
    "resize": f"aspect-preserving letterbox to {IMG_SIZE}x{IMG_SIZE} (no cropping)",
    "pad_color_rgb": list(PAD_COLOR),
    "normalize": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
    "tensor_shape": [3, IMG_SIZE, IMG_SIZE],
}

SCORE_TYPE = "uncalibrated_model_score"

# ---- input-scope contract (A1: no interpretation of unsupported modalities) --
# The only image type with verified data behind it is the colour intraoral/perioral photograph.
# `looks_grayscale` (mean channel difference) is NOT used for this: on the supplied photographs it is
# fooled by black backgrounds (2 colour tooth-on-black shots are flagged). `chroma_p95` (95th percentile
# of the RGB spread over lit pixels, luminance >= 20) is robust to that: lowest value over all 8,319
# supplied photographs = 14, a genuinely greyscale JPEG = ~0. The cut-off sits between the two. It is a
# heuristic, not a modality classifier, and it could not be validated on real radiographs (none supplied).
DEFAULT_SUPPORTED_MODALITIES = ("photograph",)
GRAYSCALE_CHROMA_P95_MAX = 6.0

DISCLAIMER = (
    "AI-assisted review aid for professional use only. This output is a possible-finding "
    "summary from an educational prototype. It is not a diagnosis, has no demonstrated clinical "
    "accuracy, and must not be used to make treatment decisions."
)

LIMITATIONS = [
    "Training labels are checkup-level keywords extracted from the dentist's text note and "
    "inherited by every image of that checkup; there are no lesion-level or image-level annotations.",
    "A missing label means 'not mentioned in the note', not 'healthy'. The model has no 'no finding' class.",
    "Scores are uncalibrated outputs of a neural network, not probabilities or confidence values; "
    "decision thresholds were chosen on a validation split.",
    "The heat-map shows image regions that influenced the model score. It is not a lesion "
    "segmentation or a tooth localisation and was not validated against clinician annotations.",
    "Evaluated only on a held-out split of one dataset (COde); no external validation. "
    "Performance on other devices, populations or image types is unknown.",
    "No tooth numbering and no use of the clinical note: this module reports image evidence only.",
    "Only colour photographs were available for training/evaluation. Radiographs / greyscale images are "
    "outside the verified data distribution: they get quality checks but no findings (see input_scope).",
    "The photograph set contains byte-identical images filed under several checkups and patient IDs, and "
    "mixed view types (intraoral, perioral with skin, lab shots). The evaluation split keeps duplicate-linked "
    "patients together, but any residual near-duplicates cannot be excluded.",
]


class ImageRejected(ValueError):
    """Raised when an input image fails validation. The message is a stable error code."""


# ===========================================================================
# 1. Loading / validation
# ===========================================================================
def load_image(source) -> tuple[Image.Image, dict]:
    """Validate and decode an image (bytes or path) into an RGB PIL image.

    Raises ImageRejected(code) for empty / oversized / unsupported / undecodable input.
    """
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
    if len(data) == 0:
        raise ImageRejected("empty_file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageRejected("file_too_large")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        if fmt not in ALLOWED_FORMATS:
            raise ImageRejected(f"unsupported_format:{fmt}")
        w0, h0 = img.size
        if min(w0, h0) < MIN_SIDE_PX:
            raise ImageRejected("image_too_small")
        if fmt == "JPEG":  # fast DCT-domain downscale; stays >= 2x the quality work size
            img.draft("RGB", (2 * QUALITY_WORK_SIDE, 2 * QUALITY_WORK_SIDE))
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img.load()
    except ImageRejected:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ImageRejected("undecodable_image") from exc
    info = {
        "valid": True,
        "format": fmt,
        "original_width": int(w0),
        "original_height": int(h0),
        "file_size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "errors": [],
    }
    return img, info


# ===========================================================================
# 2. Image-quality checks (deterministic, no learning)
# ===========================================================================
def flags_from_metrics(metrics: dict, thresholds: Optional[dict]) -> tuple[list, str, Optional[str]]:
    """Apply dataset-relative thresholds to one image's metrics -> (flags, status, source)."""
    flags: list[str] = []
    group = "grayscale" if metrics["looks_grayscale"] else "colour"
    thr = (thresholds or {}).get(group)
    if not thr:
        return flags, "not_evaluated_thresholds_missing", None
    if metrics["laplacian_var"] < thr["laplacian_var_p05"]:
        flags.append("low_sharpness")
    if metrics["brightness_mean"] < thr["brightness_p05"]:
        flags.append("dark")
    if metrics["brightness_mean"] > thr["brightness_p95"]:
        flags.append("bright")
    if metrics["contrast_std"] < thr["contrast_p05"]:
        flags.append("low_contrast")
    if metrics["frac_dark"] > thr["frac_dark_p95"]:
        flags.append("many_underexposed_pixels")
    if metrics["frac_bright"] > thr["frac_bright_p95"]:
        flags.append("many_overexposed_pixels")
    if metrics["min_side_px"] < thr["min_side_p05"]:
        flags.append("low_resolution")
    return flags, "evaluated", thresholds.get("source")


def compute_quality(img: Image.Image, thresholds: Optional[dict] = None,
                    original_size: Optional[tuple[int, int]] = None) -> dict:
    """Return raw quality metrics and (if thresholds exist) data-relative flags.

    Flags are *relative to the dataset the thresholds were derived from*; they are
    heuristics, not a clinical image-quality standard.
    """
    work = img
    longest = max(img.size)
    if longest > QUALITY_WORK_SIDE:
        s = QUALITY_WORK_SIDE / longest
        work = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
    rgb = np.asarray(work, dtype=np.float32)
    gray = np.asarray(work.convert("L"), dtype=np.float32)

    lap = (-4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    chan_diff = float((np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])).mean() / 2.0)
    spread = rgb.max(axis=-1) - rgb.min(axis=-1)
    lit = gray >= 20.0                    # colourfulness is judged on lit pixels only: black backgrounds must not dilute it
    chroma_p95 = float(np.percentile(spread[lit], 95)) if lit.any() else 0.0
    min_side = int(min(original_size) if original_size else min(img.size))
    metrics = {
        "laplacian_var": round(float(lap.var()), 4),
        "brightness_mean": round(float(gray.mean()), 4),
        "contrast_std": round(float(gray.std()), 4),
        "frac_dark": round(float((gray <= 10).mean()), 4),
        "frac_bright": round(float((gray >= 245).mean()), 4),
        "mean_channel_diff": round(chan_diff, 4),
        "looks_grayscale": bool(chan_diff < 2.0),
        "chroma_p95": round(chroma_p95, 4),
        "min_side_px": min_side,
    }
    flags, status, source = flags_from_metrics(metrics, thresholds)
    return {"metrics": metrics, "flags": flags, "flags_status": status, "thresholds_source": source}


def derive_quality_thresholds(df) -> dict:
    """Percentile thresholds from a DataFrame of per-image quality metrics (TRAIN split only)."""
    out: dict[str, Any] = {
        "source": "5th/95th percentiles of the training split, per image group; "
                  "relative to this dataset, not a clinical quality standard",
    }
    for name, mask in (("grayscale", df["looks_grayscale"].astype(bool)), ("colour", ~df["looks_grayscale"].astype(bool))):
        g = df[mask]
        if len(g) < 50:
            continue
        out[name] = {
            "n_images": int(len(g)),
            "laplacian_var_p05": float(g["laplacian_var"].quantile(0.05)),
            "brightness_p05": float(g["brightness_mean"].quantile(0.05)),
            "brightness_p95": float(g["brightness_mean"].quantile(0.95)),
            "contrast_p05": float(g["contrast_std"].quantile(0.05)),
            "frac_dark_p95": float(g["frac_dark"].quantile(0.95)),
            "frac_bright_p95": float(g["frac_bright"].quantile(0.95)),
            "min_side_p05": float(g["min_side_px"].quantile(0.05)),
        }
    return out


def normalize_label_key(label: str) -> str:
    """Stable machine key for a label ('Dental Caries' -> 'dental_caries').

    NLP/fusion may compare note terms to image labels ONLY through this key (exact equality after the
    same normalisation); this module never guesses synonyms.
    """
    return re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")


def assess_input_scope(metrics: dict, scope_cfg: Optional[dict] = None) -> dict:
    """Is this image inside the verified data distribution (colour photographs only, by default)?

    Uses `chroma_p95` (see GRAYSCALE_CHROMA_P95_MAX). Radiographs are supported only if the exported
    config lists "radiograph" in supported_modalities, which requires radiographs to have been verified.
    """
    cfg = scope_cfg or {}
    supported = list(cfg.get("supported_modalities") or DEFAULT_SUPPORTED_MODALITIES)
    cut = float(cfg.get("grayscale_chroma_p95_max", GRAYSCALE_CHROMA_P95_MAX))
    chroma = metrics.get("chroma_p95")
    if chroma is None:
        return {"supported_modalities": supported, "assessed_type": "unknown", "within_scope": True,
                "rule": "chroma_p95 unavailable; scope not assessed"}
    grey = float(chroma) < cut
    assessed = "greyscale_image" if grey else "colour_photograph"
    within = ("radiograph" in supported) if grey else ("photograph" in supported)
    return {
        "supported_modalities": supported,
        "assessed_type": assessed,
        "within_scope": bool(within),
        "rule": f"greyscale-like if 95th-percentile RGB spread < {cut:g} (heuristic; not a modality classifier)",
    }


def fusion_payload(result: dict) -> dict:
    """Reduce an analyze() result to the strictly image-only evidence the NLP/fusion layer may use.

    Guarantees (FUS-01: no invented findings or confidence values): every item is a model output copied
    verbatim; `tooth_reference`, `localisation` and `severity` are always None because the image module
    does not produce them; no probability/confidence field exists.
    """
    scope = result.get("image_input") or {}
    in_scope = (result.get("input_scope") or {}).get("within_scope", False)
    usable = bool(result.get("status") == "ok" and scope.get("valid") and in_scope)
    items = []
    for f in result.get("findings", []):
        items.append({
            "label": f["label"],
            "label_key": normalize_label_key(f["label"]),
            "score": f["score"],
            "score_type": f["score_type"],
            "decision_threshold": f["decision_threshold"],
            "evidence_source": "image",
            "finding_type": f["finding_type"],
            "tooth_reference": None,
            "localisation": None,
            "severity": None,
            "model_performance": f.get("model_performance", {}),
        })
    reason = None
    if result.get("status") != "ok":
        reason = result.get("status")
    elif not in_scope:
        reason = "input_outside_verified_scope"
    return {
        "evidence_source": "image",
        "module": result.get("module"),
        "module_version": result.get("module_version"),
        "status": result.get("status"),
        "usable_for_fusion": usable,
        "not_usable_reason": None if usable else reason,
        "image_findings": items if usable else [],
        "n_labels_scored": len(result.get("label_scores", [])),
        "image_quality_flags": (result.get("image_quality") or {}).get("flags", []),
        "warnings": result.get("warnings", []),
        "limitations": result.get("limitations", []),
        "disclaimer": result.get("disclaimer"),
    }


# ===========================================================================
# 3. Model preprocessing
# ===========================================================================
def downscale(img: Image.Image, side: int = CACHE_SIDE) -> Image.Image:
    """Shrink so the longest side is <= side (never upscales)."""
    if max(img.size) <= side:
        return img.copy()
    s = side / max(img.size)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)


def letterbox(img: Image.Image, size: int = IMG_SIZE) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Aspect-preserving resize onto a square canvas. Returns (canvas, (ox, oy, nw, nh))."""
    s = size / max(img.size)
    nw, nh = max(1, round(img.width * s)), max(1, round(img.height * s))
    canvas = Image.new("RGB", (size, size), PAD_COLOR)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), (ox, oy))
    return canvas, (ox, oy, nw, nh)


def to_tensor(canvas: Image.Image):
    import torch
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


# ===========================================================================
# 4. Model + explanation
# ===========================================================================
def build_model(num_labels: int, pretrained: bool = True):
    import torch.nn as nn
    import torchvision
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_labels)
    return model


def grad_cam(model, x, class_idx: int) -> np.ndarray:
    """Grad-CAM on ResNet18 layer4. Returns a [0,1] map at the input resolution (H, W)."""
    import torch
    import torch.nn.functional as F
    store: dict[str, Any] = {}

    def fwd_hook(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = model.layer4.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            xin = x.clone().requires_grad_(True)
            logits = model(xin)
            logits[0, class_idx].backward()
    finally:
        handle.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy()


def heatmap_overlay_b64(img: Image.Image, cam: np.ndarray, geometry: tuple[int, int, int, int],
                        max_side: int = 512) -> str:
    """Overlay the cam (cropped to the un-padded region) on the original image; PNG, base64."""
    ox, oy, nw, nh = geometry
    cam = cam[oy:oy + nh, ox:ox + nw]
    s = min(1.0, max_side / max(img.size))
    ow, oh = max(1, round(img.width * s)), max(1, round(img.height * s))
    base = np.asarray(img.resize((ow, oh), Image.BILINEAR), dtype=np.float32)
    c = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((ow, oh), Image.BILINEAR),
                   dtype=np.float32) / 255.0
    heat = np.stack([np.clip(3 * c, 0, 1), np.clip(3 * c - 1, 0, 1), np.clip(3 * c - 2, 0, 1)], -1) * 255
    a = (0.55 * c)[..., None]
    out = (base * (1 - a) + heat * a).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ===========================================================================
# 5. Checkpoints: one self-describing file per model
# ===========================================================================
# dental_image_model_resnet18.pt holds the weights AND what is needed to interpret them: class names, input size,
# normalisation, the per-label decision thresholds and the metrics behind them. The file therefore
# says what it is on its own; dental_image_model_config.json adds the dataset and environment provenance.

def save_checkpoint(path, model, labels, thresholds, label_info=None, backbone: str = "resnet18",
                    input_size: int = IMG_SIZE, normalization: Optional[dict] = None,
                    extra: Optional[dict] = None) -> Path:
    """Write dental_image_model_resnet18.pt: state_dict + classes + input size + normalization + thresholds."""
    import torch
    payload = {
        "format": "cv-checkpoint",
        "module_version": MODULE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": backbone,
        "classes": list(labels),
        "input_size": int(input_size),
        "normalization": normalization or {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "preprocessing": PREPROCESSING,
        "thresholds": {str(k): (None if v is None else float(v)) for k, v in (thresholds or {}).items()},
        "label_info": label_info or {},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_checkpoint(path, map_location: str = "cpu"):
    """Read a checkpoint written by save_checkpoint, or a bare state_dict.

    Returns (state_dict, meta). meta is empty when the file is a bare state_dict.
    """
    import torch
    obj = torch.load(Path(path), map_location=map_location)
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        meta = {k: v for k, v in obj.items() if k != "state_dict"}
        return obj["state_dict"], meta
    return obj, {}


# ===========================================================================
# 6. Analyzer used by the FastAPI backend
# ===========================================================================
class CVAnalyzer:
    """Loads artifacts written by the notebook and analyses one image per call.

    Artifact dir contains: dental_image_model_config.json (always), dental_image_model_resnet18.pt (only if a model was trained).
    If the model is missing the analyzer still validates the image and reports quality,
    with status="model_unavailable" -- the explicitly-labelled fallback required by A1.
    """

    def __init__(self, artifact_dir: str | Path, device: Optional[str] = None):
        self.dir = Path(artifact_dir)
        cfg_path = self.dir / "dental_image_model_config.json"
        self.cfg: dict = {}
        self.labels: list[str] = []
        self.model = None
        self.device = "cpu"
        self.unavailable_reason: Optional[str] = None
        self.checkpoint: dict = {}
        weights = self.dir / "dental_image_model_resnet18.pt"
        if not cfg_path.exists():
            self.unavailable_reason = "dental_image_model_config.json not found in artifact directory"
            return
        try:
            self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(self.cfg, dict):
                raise ValueError("config root is not an object")
        except (OSError, ValueError) as exc:        # JSONDecodeError is a ValueError
            self.cfg = {}
            self.unavailable_reason = f"dental_image_model_config.json unreadable ({type(exc).__name__})"
            return
        self.labels = list(self.cfg.get("labels", []))
        if not self.cfg.get("model_available"):
            self.unavailable_reason = self.cfg.get("unavailable_reason") or "no trained model was exported"
        elif not self.labels:
            self.unavailable_reason = "config declares a model but lists no labels"
        elif not weights.exists():
            self.unavailable_reason = "dental_image_model_resnet18.pt not found in artifact directory"
        else:
            try:
                import torch
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                model = build_model(len(self.labels), pretrained=False)
                state, self.checkpoint = load_checkpoint(weights, map_location="cpu")
                model.load_state_dict(state)
                if not self.cfg.get("label_info"):
                    # a self-describing checkpoint carries its own thresholds; the config can stay thin
                    self.cfg["label_info"] = self.checkpoint.get("label_info") or {
                        k: {"threshold": v} for k, v in (self.checkpoint.get("thresholds") or {}).items()}
                self.model = model.to(self.device).eval()
            except Exception as exc:                # torch missing, corrupt/mismatched weights, ...
                self.model = None
                self.unavailable_reason = f"model could not be loaded ({type(exc).__name__})"

    # -- helpers ------------------------------------------------------------
    def model_status(self) -> dict:
        return {
            "available": self.model is not None,
            "reason": self.unavailable_reason,
            "backbone": self.cfg.get("backbone") or self.checkpoint.get("backbone"),
            "labels": self.labels,
            "checkpoint": ({k: self.checkpoint.get(k) for k in
                            ("format", "module_version", "created_utc", "backbone", "input_size")}
                           if self.checkpoint else None),
        }

    def _base(self) -> dict:
        return {
            "module": "cv_baseline",
            "module_version": MODULE_VERSION,
            "evidence_source": "image",
            "status": "ok",
            "image_input": None,
            "image_quality": None,
            "input_scope": None,
            "preprocessing": self.cfg.get("preprocessing") or PREPROCESSING,
            "model_status": self.model_status(),
            "findings": [],
            "label_scores": [],
            "explanation": None,
            "warnings": [],
            "limitations": LIMITATIONS,
            "disclaimer": DISCLAIMER,
        }

    def reject(self, code: str) -> dict:
        """Standard invalid-input result (same body shape as a normal result)."""
        out = self._base()
        out["status"] = "invalid_input"
        out["image_input"] = {"valid": False, "errors": [code]}
        return out

    # -- main entry ---------------------------------------------------------
    def analyze(self, data: bytes, explain: bool = True) -> dict:
        out = self._base()
        try:
            img, info = load_image(data)
        except ImageRejected as exc:
            return self.reject(str(exc))
        out["image_input"] = info
        out["image_quality"] = compute_quality(
            img, self.cfg.get("quality_thresholds"),
            original_size=(info["original_width"], info["original_height"]))
        if out["image_quality"]["flags"]:
            out["warnings"].append("image_quality_flags_present: model scores may be less reliable")
        scope = assess_input_scope(out["image_quality"]["metrics"], self.cfg.get("input_scope"))
        out["input_scope"] = scope
        if self.model is None:
            out["status"] = "model_unavailable"
            out["warnings"].append("no image classifier available: only input validation and quality checks were run")
            if not scope["within_scope"]:
                out["warnings"].append("input_outside_verified_scope: image looks greyscale (possible radiograph); "
                                       "only colour photographs have verified data")
            return out
        if not scope["within_scope"]:
            out["warnings"].append("input_outside_verified_scope: image looks greyscale (possible radiograph) but the "
                                   "classifier was built from colour photographs only; no findings were produced")
            return out

        tr = self.cfg.get("training", {})
        if tr.get("debug_subset") or "random init" in str(self.cfg.get("backbone")):
            out["warnings"].append("model was exported from a debug / non-pretrained run: for plumbing tests only, never for review")

        import torch
        small = downscale(img, CACHE_SIDE)
        canvas, geom = letterbox(small)
        x = to_tensor(canvas).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x))[0].cpu().numpy()

        info_by_label = self.cfg.get("label_info", {})
        scores = []
        for i, label in enumerate(self.labels):
            li = info_by_label.get(label, {})
            thr = li.get("threshold")
            scores.append({
                "label": label,
                "label_key": normalize_label_key(label),
                "score": round(float(probs[i]), 4),
                "decision_threshold": None if thr is None else round(float(thr), 4),
                "above_threshold": bool(thr is not None and probs[i] >= thr),
                "reportable": bool(li.get("reportable", False)),
                "reliability": li.get("reliability"),
            })
        scores.sort(key=lambda d: d["score"], reverse=True)
        out["label_scores"] = scores

        for s in scores:
            if not (s["above_threshold"] and s["reportable"]):
                continue
            li = info_by_label[s["label"]]
            out["findings"].append({
                "label": s["label"],
                "label_key": normalize_label_key(s["label"]),
                "score": s["score"],
                "score_type": SCORE_TYPE,
                "decision_threshold": s["decision_threshold"],
                "threshold_source": li.get("threshold_source", "validation split"),
                "evidence_source": "image",
                "finding_type": "possible_visual_finding",
                "reliability": li.get("reliability"),
                "model_performance": {
                    "evaluated_on": "held-out test split (COde; patients linked by shared images kept together)",
                    "test_auroc": li.get("test_auroc"),
                    "test_auroc_ci95": li.get("test_auroc_ci95"),
                    "test_ap": li.get("test_ap"),
                    "test_prevalence": li.get("test_prevalence"),
                    "n_test_positive_images": li.get("n_test_pos_images"),
                },
            })

        if explain and out["findings"]:
            top = out["findings"][0]
            idx = self.labels.index(top["label"])
            cam = grad_cam(self.model, x, idx)
            mp = top["model_performance"]
            perf = ""
            if mp.get("test_auroc") is not None:
                ci = mp.get("test_auroc_ci95")
                ci_txt = f" (95% CI {ci[0]:.2f}-{ci[1]:.2f})" if ci else ""
                perf = (f" On the held-out test split this label reached AUROC {mp['test_auroc']:.2f}{ci_txt} "
                        f"with {mp.get('n_test_positive_images')} positive images.")
            out["explanation"] = {
                "method": "Grad-CAM on ResNet18 layer4",
                "target_label": top["label"],
                "heatmap_overlay_png_base64": heatmap_overlay_b64(img, cam, geom),
                "interpretation_note": ("Highlights image regions that increased the model score for this label. "
                                        "It is not a lesion segmentation or tooth localisation."),
                "evidence_summary": (f"Model score {top['score']:.2f} for '{top['label']}' is at or above the "
                                     f"validation-derived decision threshold {top['decision_threshold']:.2f}. "
                                     f"The score is uncalibrated and is not a probability." + perf),
            }
        return out

# ===========================================================================
# 7. Visit-level (multi-image) model
#    Merged in from the team's pipeline notebook (Dental_Full_Pipeline_Final_2.ipynb):
#    one visit = up to VISIT_MAX_IMAGES photographs, shared encoder, mean+max pooling.
#    The single-image path above is unchanged; this is an additional unit of prediction,
#    because the COde labels are checkup(visit)-level in the first place.
# ===========================================================================
VISIT_MODULE_VERSION = "cv-visit-0.1.0"
VISIT_MAX_IMAGES = 8


def build_visit_model(num_labels: int, pretrained: bool = True):
    """ResNet18 encoder over up to VISIT_MAX_IMAGES letterboxed photos + mean/max pooled head."""
    import torch
    import torch.nn as nn
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    enc = torchvision.models.resnet18(weights=weights)
    feat = enc.fc.in_features
    enc.fc = nn.Identity()

    class VisitPoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = enc
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat * 2, num_labels))

        def forward(self, images, mask):
            b, n, c, h, w = images.shape
            f = self.encoder(images[mask])            # padding is never fed to BatchNorm
            feats = torch.zeros(b, n, f.shape[-1], device=images.device, dtype=f.dtype)
            feats[mask] = f
            keep = mask.unsqueeze(-1)
            mean_f = (feats * keep).sum(1) / keep.sum(1).clamp(min=1)
            max_f = feats.masked_fill(~keep, -1e4).max(1).values
            return self.head(torch.cat([mean_f, max_f], dim=1))

    return VisitPoolNet()


def pad_visit(tensors: list):
    """Stack N image tensors into (1,N,3,H,W) + mask. One visit per call (batch of 1)."""
    import torch
    n = len(tensors)
    out = torch.zeros(1, n, *tensors[0].shape)
    mask = torch.zeros(1, n, dtype=torch.bool)
    for i, t in enumerate(tensors):
        out[0, i] = t
        mask[0, i] = True
    return out, mask


def visit_grad_cam(model, images, mask, class_idx: int, position: int = 0) -> np.ndarray:
    """Grad-CAM for one photo of a visit batch (images (1,N,3,H,W), mask (1,N)).

    The pooled head is mean+max over photos, so the gradient of the pooled logit still
    flows into every photo's layer4 activations; the map returned is for `position` only.
    """
    import torch
    import torch.nn.functional as F

    store: dict = {}

    def hook(_m, _i, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = model.encoder.layer4.register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(images, mask)
            logits[0, class_idx].backward()
    finally:
        handle.remove()
    row = int(mask[0, :position].sum().item())        # position inside the compacted valid batch
    w = store["g"][row].mean(dim=(1, 2), keepdim=True)
    cam = F.relu((w * store["a"][row]).sum(0, keepdim=True)).unsqueeze(0)
    cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy()


class CVVisitAnalyzer:
    """Visit-level counterpart of CVAnalyzer: one call = one checkup (1..8 photographs).

    Artifacts: dental_visit_model_config.json (always) and dental_visit_model_resnet18.pt (only if trained).
    Scores come from the same preprocessing as the single-image path; per-photo scores are
    the pooled head applied to a one-photo visit, so photo and visit scores are comparable.
    """

    def __init__(self, artifact_dir: str | Path, device: Optional[str] = None):
        self.dir = Path(artifact_dir)
        cfg_path = self.dir / "dental_visit_model_config.json"
        self.cfg: dict = {}
        self.labels: list[str] = []
        self.model = None
        self.device = "cpu"
        self.unavailable_reason: Optional[str] = None
        self.checkpoint: dict = {}
        weights = self.dir / "dental_visit_model_resnet18.pt"
        if not cfg_path.exists():
            self.unavailable_reason = "dental_visit_model_config.json not found in artifact directory"
            return
        try:
            self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(self.cfg, dict):
                raise ValueError("config root is not an object")
        except (OSError, ValueError) as exc:
            self.cfg = {}
            self.unavailable_reason = f"dental_visit_model_config.json unreadable ({type(exc).__name__})"
            return
        self.labels = list(self.cfg.get("labels", []))
        if not self.cfg.get("model_available"):
            self.unavailable_reason = self.cfg.get("unavailable_reason") or "no trained visit model was exported"
        elif not self.labels:
            self.unavailable_reason = "config declares a model but lists no labels"
        elif not weights.exists():
            self.unavailable_reason = "dental_visit_model_resnet18.pt not found in artifact directory"
        else:
            try:
                import torch
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                model = build_visit_model(len(self.labels), pretrained=False)
                state, self.checkpoint = load_checkpoint(weights, map_location="cpu")
                model.load_state_dict(state)
                if not self.cfg.get("label_info"):
                    self.cfg["label_info"] = self.checkpoint.get("label_info") or {
                        k: {"threshold": v} for k, v in (self.checkpoint.get("thresholds") or {}).items()}
                self.model = model.to(self.device).eval()
            except Exception as exc:
                self.model = None
                self.unavailable_reason = f"visit model could not be loaded ({type(exc).__name__})"

    def model_status(self) -> dict:
        return {"available": self.model is not None, "reason": self.unavailable_reason,
                "backbone": self.cfg.get("backbone"), "labels": self.labels,
                "pooling": self.cfg.get("pooling"), "max_images_per_visit": self.cfg.get("max_images_per_visit")}

    def _base(self) -> dict:
        return {
            "module": "cv_visit",
            "module_version": VISIT_MODULE_VERSION,
            "evidence_source": "image",
            "unit": "checkup (visit)",
            "status": "ok",
            "visit_input": None,
            "images": [],
            "input_scope": None,
            "preprocessing": self.cfg.get("preprocessing") or PREPROCESSING,
            "model_status": self.model_status(),
            "findings": [],
            "label_scores": [],
            "explanation": None,
            "warnings": [],
            "limitations": LIMITATIONS + [
                "Visit scores pool up to %d photographs with mean+max. Which photographs a visit "
                "contains changes the score, so a partial upload is not the same input as the full visit."
                % int(self.cfg.get("max_images_per_visit") or VISIT_MAX_IMAGES)],
            "disclaimer": DISCLAIMER,
        }

    def analyze_visit(self, images: list, explain: bool = True) -> dict:
        out = self._base()
        if not images:
            out["status"] = "invalid_input"
            out["visit_input"] = {"valid": False, "errors": ["no_images"]}
            return out
        cap = int(self.cfg.get("max_images_per_visit") or VISIT_MAX_IMAGES)
        if len(images) > cap:
            out["warnings"].append(f"only the first {cap} images of {len(images)} were used (visit cap)")
            images = images[:cap]

        tensors, kept = [], []
        for i, data in enumerate(images):
            try:
                img, info = load_image(data)
            except ImageRejected as exc:
                out["images"].append({"index": i, "valid": False, "errors": [str(exc)]})
                continue
            q = compute_quality(img, self.cfg.get("quality_thresholds"),
                                original_size=(info["original_width"], info["original_height"]))
            scope = assess_input_scope(q["metrics"], self.cfg.get("input_scope"))
            out["images"].append({"index": i, "valid": True, "image_input": info, "image_quality": q, "input_scope": scope})
            if not scope["within_scope"]:
                continue
            small = downscale(img, CACHE_SIDE)
            canvas, geom = letterbox(small)
            tensors.append((to_tensor(canvas), img, geom))
            kept.append(len(out["images"]) - 1)

        out["visit_input"] = {"valid": bool(tensors), "n_supplied": len(images), "n_used": len(tensors),
                              "errors": [] if tensors else ["no_usable_image"]}
        if not tensors:
            out["status"] = "invalid_input" if not out["images"] else "model_unavailable"
            out["warnings"].append("no image was both decodable and inside the verified scope (colour photographs)")
            return out
        if len(tensors) < len(images):
            out["warnings"].append(f"{len(images) - len(tensors)} image(s) were dropped (invalid or outside scope)")

        if self.model is None:
            out["status"] = "model_unavailable"
            out["warnings"].append("no visit classifier available: only input validation and quality checks were run")
            return out

        tr = self.cfg.get("training", {})
        if tr.get("debug_subset") or "random init" in str(self.cfg.get("backbone")):
            out["warnings"].append("visit model was exported from a debug / non-pretrained run: plumbing tests only")

        import torch
        batch, mask = pad_visit([t[0] for t in tensors])
        batch, mask = batch.to(self.device), mask.to(self.device)
        with torch.no_grad():
            pooled = torch.sigmoid(self.model(batch, mask))[0].cpu().numpy()
            per_image = []
            for t, _, _ in tensors:
                b1, m1 = pad_visit([t])
                per_image.append(torch.sigmoid(self.model(b1.to(self.device), m1.to(self.device)))[0].cpu().numpy())

        info_by_label = self.cfg.get("label_info", {})
        scores = []
        for i, label in enumerate(self.labels):
            li = info_by_label.get(label, {})
            thr = li.get("threshold")
            scores.append({
                "label": label,
                "label_key": normalize_label_key(label),
                "score": round(float(pooled[i]), 4),
                "per_image_scores": [round(float(p[i]), 4) for p in per_image],
                "decision_threshold": None if thr is None else round(float(thr), 4),
                "above_threshold": bool(thr is not None and pooled[i] >= thr),
                "reportable": bool(li.get("reportable", False)),
                "reliability": li.get("reliability"),
            })
        scores.sort(key=lambda d: d["score"], reverse=True)
        out["label_scores"] = scores

        for s in scores:
            if not (s["above_threshold"] and s["reportable"]):
                continue
            li = info_by_label[s["label"]]
            out["findings"].append({
                "label": s["label"], "label_key": s["label_key"], "score": s["score"],
                "score_type": SCORE_TYPE, "unit": "checkup (visit)",
                "decision_threshold": s["decision_threshold"],
                "threshold_source": li.get("threshold_source", "validation split"),
                "evidence_source": "image", "finding_type": "possible_visual_finding",
                "reliability": li.get("reliability"),
                "model_performance": {
                    "evaluated_on": "held-out test split, visit level (COde; duplicate-linked patients kept together)",
                    "test_auroc": li.get("test_auroc"), "test_auroc_ci95": li.get("test_auroc_ci95"),
                    "test_ap": li.get("test_ap"), "test_prevalence": li.get("test_prevalence"),
                    "n_test_positive_visits": li.get("n_test_pos_visits"),
                },
            })

        if explain and out["findings"]:
            top = out["findings"][0]
            idx = self.labels.index(top["label"])
            best = int(np.argmax([p[idx] for p in per_image]))
            cam = visit_grad_cam(self.model, batch, mask, idx, position=best)
            img = tensors[best][1]
            geom = tensors[best][2]
            out["explanation"] = {
                "method": "Grad-CAM on the shared ResNet18 layer4, photo with the highest score for the top label",
                "target_label": top["label"],
                "image_index_in_visit": kept[best],
                "heatmap_overlay_png_base64": heatmap_overlay_b64(img, cam, geom),
                "interpretation_note": ("Highlights regions that increased the score of this photo for this label. "
                                        "It is not a lesion segmentation or a tooth localisation."),
            }
        return out

# ===========================================================================
# 8. One-call entry point
# ===========================================================================
def predict(image, artifact_dir: str | Path = ".", device: Optional[str] = None,
            explain: bool = False, min_confidence: Optional[float] = None) -> dict:
    """Load dental_image_model_resnet18.pt + dental_image_model_config.json from `artifact_dir` and return findings with confidence.

    `image` is a path or raw bytes. Each finding carries the model score as `confidence` (an
    uncalibrated score, not a probability), the validation-derived threshold it crossed, and the
    label's reliability. `label_scores` lists every label, including those below their threshold.
    """
    analyzer = CVAnalyzer(artifact_dir, device=device)
    data = bytes(image) if isinstance(image, (bytes, bytearray)) else Path(image).read_bytes()
    result = analyzer.analyze(data, explain=explain)
    findings = []
    for f in result.get("findings", []):
        perf = f.get("model_performance") or {}
        findings.append({
            "label": f["label"],
            "confidence": f["score"],
            "confidence_type": SCORE_TYPE,
            "threshold": f.get("decision_threshold"),
            "reliability": f.get("reliability"),
            "test_auroc": perf.get("test_auroc"),
        })
    if min_confidence is not None:
        findings = [f for f in findings if f["confidence"] >= min_confidence]
    return {
        "status": result.get("status"),
        "model": analyzer.model_status(),
        "findings": findings,
        "label_scores": result.get("label_scores", []),
        "confidence_note": "confidence is the model's uncalibrated score, not a probability",
        "disclaimer": result.get("disclaimer"),
        "result": result,
    }
