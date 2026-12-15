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
    assert config.NLP_WEIGHTS_RELEASE_URL.startswith("https://github.com/")
    assert "/releases/download/" in config.NLP_WEIGHTS_RELEASE_URL
    assert len(config.NLP_WEIGHTS_SHA256) == 64
    assert config.NLP_WEIGHTS_BYTES > 100_000_000


def test_shipped_parts_tile_the_full_checkpoint():
    parts = list(config.NLP_WEIGHTS_PARTS)
    assert len(parts) == 4
    assert [p["name"] for p in parts] == [
        "model.safetensors.part0", "model.safetensors.part1",
        "model.safetensors.part2", "model.safetensors.part3",
    ]
    assert sum(p["bytes"] for p in parts) == config.NLP_WEIGHTS_BYTES
    assert all(len(p["sha256"]) == 64 for p in parts)
    assert len({p["sha256"] for p in parts}) == len(parts)


def _split_payload(tmp_path, sizes=(4096, 4096, 2048)):
    source = _make_payload(tmp_path / "release" / "full.bin", sum(sizes))
    data = source.read_bytes()
    specs, parts_dir = [], tmp_path / "release"
    offset = 0
    for index, size in enumerate(sizes):
        chunk = data[offset:offset + size]
        offset += size
        name = f"model.safetensors.part{index}"
        (parts_dir / name).write_bytes(chunk)
        specs.append({"name": name, "bytes": len(chunk),
                      "sha256": W.sha256_file(parts_dir / name)})
    digest = W.sha256_file(source)
    return parts_dir, specs, digest, data


def test_multipart_download_assembles_and_verifies(tmp_path):
    parts_dir, specs, digest, data = _split_payload(tmp_path)
    target = tmp_path / "target" / "model.safetensors"

    report = W.ensure_nlp_weights(
        url=parts_dir.as_uri(),
        parts=specs,
        target=target,
        expected_sha256=digest,
        expected_bytes=len(data),
    )

    assert report["status"] == "downloaded"
    assert report["verified"] is True
    assert report["sha256"] == digest
    assert target.read_bytes() == data
    assert not (target.parent / "model.safetensors.parts").exists()
    assert not (target.parent / "model.safetensors.part").exists()
    assert not (target.parent / "model.safetensors.lock").exists()
    assert W.marker_path(target).exists()


def test_multipart_cached_checkpoint_skips_the_network(tmp_path):
    parts_dir, specs, digest, data = _split_payload(tmp_path)
    target = tmp_path / "target" / "model.safetensors"

    first = W.ensure_nlp_weights(url=parts_dir.as_uri(), parts=specs, target=target,
                                 expected_sha256=digest, expected_bytes=len(data))
    assert first["status"] == "downloaded"

    second = W.ensure_nlp_weights(url="http://127.0.0.1:1/unreachable", parts=specs,
                                  target=target, expected_sha256=digest,
                                  expected_bytes=len(data))
    assert second["status"] == "present"
    assert second["verified"] is True
    assert second["sha256"] == digest


def test_multipart_corrupt_part_leaves_no_checkpoint(tmp_path):
    parts_dir, specs, digest, data = _split_payload(tmp_path)
    (parts_dir / specs[1]["name"]).write_bytes(b"\x00" * specs[1]["bytes"])
    target = tmp_path / "target" / "model.safetensors"

    with pytest.raises(W.WeightsUnavailable, match="part1"):
        W.ensure_nlp_weights(url=parts_dir.as_uri(), parts=specs, target=target,
                             expected_sha256=digest, expected_bytes=len(data))

    assert not target.exists()
    assert not (target.parent / "model.safetensors.part").exists()
    assert not (target.parent / "model.safetensors.parts").exists()
    assert not (target.parent / "model.safetensors.lock").exists()


def test_multipart_assembled_hash_mismatch_leaves_no_checkpoint(tmp_path):
    parts_dir, specs, digest, data = _split_payload(tmp_path)
    target = tmp_path / "target" / "model.safetensors"

    with pytest.raises(W.WeightsUnavailable, match="SHA-256"):
        W.ensure_nlp_weights(url=parts_dir.as_uri(), parts=specs, target=target,
                             expected_sha256="0" * 64, expected_bytes=len(data))

    assert not target.exists()
    assert not (target.parent / "model.safetensors.part").exists()
    assert not (target.parent / "model.safetensors.parts").exists()


def test_split_asset_round_trips_through_the_bootstrap(tmp_path):
    from nlp import split_asset

    source = _make_payload(tmp_path / "model.safetensors", 4096 * 3)
    report = split_asset.split(source, tmp_path / "parts", 3)

    assert report["assembled_bytes"] == source.stat().st_size
    assert sum(p["bytes"] for p in report["parts"]) == source.stat().st_size

    target = tmp_path / "target" / "model.safetensors"
    result = W.ensure_nlp_weights(
        url=(tmp_path / "parts").as_uri(),
        parts=report["parts"],
        target=target,
        expected_sha256=report["assembled_sha256"],
        expected_bytes=report["assembled_bytes"],
    )

    assert result["status"] == "downloaded"
    assert result["sha256"] == report["assembled_sha256"]
    assert target.read_bytes() == source.read_bytes()
