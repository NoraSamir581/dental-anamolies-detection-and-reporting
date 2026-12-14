"""Tests for the hosted-deployment weight bootstrap.

All tests use tiny local files and ``file://`` URLs, so nothing touches the network.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import config
from utils import weights as W


def _make_payload(path: Path, size: int = 4096) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(range(256)) * (size // 256))
    return path


def test_safetensors_dtype_reads_f32_header(tmp_path):
    header = json.dumps({"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    target = tmp_path / "model.safetensors"
    target.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 8)
    assert W.safetensors_dtype(target) == "F32"


def test_safetensors_dtype_handles_garbage(tmp_path):
    target = tmp_path / "model.safetensors"
    target.write_bytes(b"not-a-safetensors-file")
    assert W.safetensors_dtype(target) is None


def test_download_verifies_and_promotes(tmp_path):
    source = _make_payload(tmp_path / "source" / "model.safetensors")
    digest = W.sha256_file(source)
    target = tmp_path / "target" / "model.safetensors"

    report = W.ensure_nlp_weights(
        url=source.as_uri(),
        target=target,
        expected_sha256=digest,
        expected_bytes=source.stat().st_size,
    )

    assert report["status"] == "downloaded"
    assert report["verified"] is True
    assert target.read_bytes() == source.read_bytes()
    assert not (target.parent / "model.safetensors.part").exists()
    assert not (target.parent / "model.safetensors.lock").exists()


def test_cached_file_skips_the_network(tmp_path):
    source = _make_payload(tmp_path / "source" / "model.safetensors")
    target = tmp_path / "target" / "model.safetensors"
    digest = W.sha256_file(source)

    first = W.ensure_nlp_weights(url=source.as_uri(), target=target,
                                 expected_sha256=digest,
                                 expected_bytes=source.stat().st_size)
    assert first["status"] == "downloaded"

    # A second call must not need the URL at all: the marker short-circuits it.
    second = W.ensure_nlp_weights(url="http://127.0.0.1:1/unreachable",
                                  target=target,
                                  expected_sha256=digest,
                                  expected_bytes=source.stat().st_size)
    assert second["status"] == "present"
    assert second["sha256"] == digest


def test_hash_mismatch_leaves_no_checkpoint(tmp_path):
    source = _make_payload(tmp_path / "source" / "model.safetensors")
    target = tmp_path / "target" / "model.safetensors"

    with pytest.raises(W.WeightsUnavailable):
        W.ensure_nlp_weights(url=source.as_uri(), target=target,
                             expected_sha256="0" * 64,
                             expected_bytes=source.stat().st_size)

    assert not target.exists()
    assert not (target.parent / "model.safetensors.part").exists()


def test_unreachable_url_raises_with_reason(tmp_path):
    target = tmp_path / "target" / "model.safetensors"
    with pytest.raises(W.WeightsUnavailable) as excinfo:
        W.ensure_nlp_weights(url="http://127.0.0.1:1/nope", target=target,
                             expected_sha256="0" * 64, expected_bytes=0,
                             retries=1, timeout=2)
    assert "download" in str(excinfo.value).lower()


def test_plausibly_sized_local_artifact_is_kept(tmp_path):
    target = tmp_path / "model.safetensors"
    target.write_bytes(b"\0" * (W.MIN_PLAUSIBLE_BYTES + 1))
    before = target.read_bytes()[:16]

    report = W.ensure_nlp_weights(url="http://127.0.0.1:1/nope", target=target,
                                  expected_sha256="1" * 64,
                                  expected_bytes=12345)

    assert report["status"] == "present"
    assert report["verified"] is False
    assert target.read_bytes()[:16] == before


def test_shipped_config_points_at_a_release_asset():
    assert config.NLP_WEIGHTS_FILE == "model.safetensors"
    assert config.NLP_WEIGHTS_URL.startswith("https://github.com/")
    assert "/releases/download/" in config.NLP_WEIGHTS_URL
    assert len(config.NLP_WEIGHTS_SHA256) == 64
    assert config.NLP_WEIGHTS_BYTES > 100_000_000
