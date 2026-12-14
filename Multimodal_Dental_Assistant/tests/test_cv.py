"""CV contract, preprocessing, inference, scope blocking and Grad-CAM tests."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

import config
from cv import preprocessing as cvp
from cv.original_dental_cv_module import ImageRejected


def test_validate_upload_rejects_unsupported_format():
    errors = cvp.validate_upload("photo.bmp", 1024)
    assert errors and "Unsupported format" in errors[0]


def test_validate_upload_rejects_empty_and_oversized():
    assert cvp.validate_upload("photo.jpg", 0)
    assert cvp.validate_upload("photo.jpg", config.CV_MAX_UPLOAD_MB * 1024 * 1024 + 1)


def test_validate_upload_accepts_jpeg():
    assert cvp.validate_upload("photo.JPG", 1024) == []


def test_load_bytes_returns_rgb_and_metadata(sample_image):
    img, info = cvp.load_bytes(sample_image)
    assert img.mode == "RGB"
    assert info["valid"] is True
    assert info["format"] == "JPEG"
    assert info["original_width"] > 0 and info["original_height"] > 0
    assert len(info["sha256"]) == 64


def test_load_bytes_rejects_empty_and_corrupt():
    with pytest.raises(ImageRejected):
        cvp.load_bytes(b"")
    with pytest.raises(ImageRejected):
        cvp.load_bytes(b"not an image at all")


def test_preprocessing_tensor_contract(sample_image):
    img, _ = cvp.load_bytes(sample_image)
    small = cvp.downscale(img)
    canvas, geometry = cvp.letterbox(small)
    tensor = cvp.to_tensor(canvas)
    assert canvas.size == (224, 224)
    assert len(geometry) == 4
    assert tuple(tensor.shape) == (3, 224, 224)
    values = tensor.numpy()
    assert values.dtype == np.float32
    assert values.min() > -3.0 and values.max() < 3.0


def test_model_status(cv_service):
    status = cv_service.status()
    assert status["image_level"]["available"] is True
    assert status["visit_level"]["available"] is True
    assert len(status["labels"]) == 11
    assert status["score_type"]


def test_single_image_inference(cv_result):
    assert cv_result["status"] == "ok"
    assert cv_result["unit"] == "single image"
    assert len(cv_result["label_scores"]) == 11
    scores = [s["score"] for s in cv_result["label_scores"]]
    assert scores == sorted(scores, reverse=True)
    for item in cv_result["label_scores"]:
        assert 0.0 <= item["score"] <= 1.0
        assert 0.0 <= item["decision_threshold"] <= 1.0
        assert item["above_threshold"] == (item["score"] >= item["decision_threshold"])
    assert cv_result["inputs"][0]["valid"] is True
    assert cv_result["scope"]["within_scope"] is True


def test_findings_are_above_threshold(cv_result):
    for finding in cv_result["findings"]:
        assert finding["score"] >= finding["decision_threshold"]
        assert finding["evidence_source"] == "image"


def test_grad_cam_png_present(cv_result):
    if not cv_result["findings"]:
        pytest.skip("no positive finding for this photograph; Grad-CAM is only produced then")
    explanation = cv_result["explanation"]
    assert explanation["target_label"]
    png = explanation["heatmap_png"]
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert "not a lesion segmentation" in explanation["interpretation_note"].lower()


def test_radiograph_like_input_is_blocked(cv_service, sample_image):
    img = Image.open(io.BytesIO(sample_image)).convert("L")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    result = cv_service.analyze([buf.getvalue()], explain=False)
    assert result["status"] == "ok"
    assert result["scope"]["within_scope"] is False
    assert result["findings"] == []
    assert result["usable_for_fusion"] is False
    assert any("radiograph" in w.lower() or "colour" in w.lower()
               for w in result["warnings"] + [result["scope"]["message"]])


def test_visit_level_inference(cv_service, sample_images):
    result = cv_service.analyze(sample_images[:4], explain=False)
    assert result["status"] == "ok"
    assert result["unit"] == "checkup (multi-image visit)"
    assert len(result["inputs"]) == 4
    assert len(result["label_scores"]) == 11


def test_too_many_images_rejected(cv_service, sample_image):
    result = cv_service.analyze([sample_image] * (config.CV_MAX_IMAGES + 1), explain=False)
    assert result["status"] == "invalid_input"
    assert result["error"]["code"] == "too_many_images"


def test_invalid_image_bytes_do_not_crash(cv_service):
    result = cv_service.analyze([b"garbage"], explain=False)
    assert result["status"] in {"invalid_input", "inference_failed"}
    assert result["error"] is not None
    assert result["findings"] == []


def test_quality_summary_mapping():
    summary = cvp.quality_summary({"flags": ["dark", "low_contrast"], "metrics": {"x": 1},
                                   "flags_status": "ok"})
    assert summary["status"] == "ok"
    assert len(summary["labels"]) == 2
    assert summary["metrics"] == {"x": 1}
