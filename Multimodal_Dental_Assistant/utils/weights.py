"""One-time model-weight download for hosted deployments.

The exported BiomedBERT checkpoint is 209 MB in float16, which exceeds GitHub's
100 MB limit for tracked files. It is therefore published as GitHub Release assets
of this repository and fetched once, at start-up, into ``artifacts/nlp/model/``.
Everything else (both CV checkpoints, the tokenizer, ``config.json`` and the
metrics) is small enough to travel with the repository.

The release carries the checkpoint as four parts (``model.safetensors.part0`` …
``part3``) because the publishing uplink cannot keep a single 219 MB upload open
long enough for GitHub to accept it. The download therefore:

* fetches each part into ``model.safetensors.parts/`` and checks its size and
  SHA-256 before using it;
* concatenates the verified parts into ``model.safetensors.part`` and checks the
  assembled byte count and full SHA-256;
* only then promotes it with ``os.replace``, so a broken connection can never
  leave a half-written checkpoint behind;
* is guarded by an exclusive lock file so a second Streamlit session does not
  start a duplicate download;
* is cached with a marker file next to the weights, so later restarts skip both
  the download and the (expensive) hashing.

A single-file source (``DENTIVUE_NLP_WEIGHTS_URL`` or an explicit ``url=``) is
still supported, which is what the tests and air-gapped mirrors use.

Local installations that already hold the float32 export are left untouched: an
existing, plausibly sized checkpoint is accepted as-is.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Sequence

import config

_CHUNK = 1024 * 1024
MARKER_NAME = ".weights.json"
MIN_PLAUSIBLE_BYTES = 50 * 1024 * 1024  # anything smaller is not this checkpoint
LOCK_STALE_SECONDS = 45 * 60
LOCK_WAIT_SECONDS = 10 * 60

Progress = Callable[[int, int], None]


class WeightsUnavailable(RuntimeError):
    """Raised when the checkpoint is missing and cannot be obtained."""


# --------------------------------------------------------------------------- helpers
def weights_path() -> Path:
    return Path(config.NLP_MODEL_DIR) / config.NLP_WEIGHTS_FILE


def marker_path(target: Optional[Path] = None) -> Path:
    return (Path(target) if target else weights_path()).with_suffix(".weights.json")


def sha256_file(path: str | Path, progress: Optional[Progress] = None) -> str:
    digest = hashlib.sha256()
    total = Path(path).stat().st_size
    done = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(_CHUNK)
            if not block:
                break
            digest.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    return digest.hexdigest()


def _read_marker(target: Path) -> dict:
    try:
        payload = json.loads(marker_path(target).read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _write_marker(target: Path, payload: dict) -> None:
    try:
        marker_path(target).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass  # a read-only cache is not fatal: the file itself is verified


def safetensors_dtype(path: str | Path) -> Optional[str]:
    """Read the element type stored in a ``.safetensors`` header (F32, F16, BF16).

    Used to decide whether the classifier has to be loaded in half precision, which
    halves the resident memory on the CPU-only deployment target.
    """
    try:
        with open(path, "rb") as fh:
            header_len = int.from_bytes(fh.read(8), "little")
            if not 0 < header_len < 100_000_000:
                return None
            header = json.loads(fh.read(header_len))
        for key, value in header.items():
            if key == "__metadata__" or not isinstance(value, dict):
                continue
            dtype = value.get("dtype")
            return str(dtype) if dtype else None
    except Exception:
        return None
    return None


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _remove_tree(path: Path) -> None:
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


class _DownloadLock:
    """Portable exclusive lock based on atomic file creation."""

    def __init__(self, target: Path, wait: int = LOCK_WAIT_SECONDS,
                 stale_after: int = LOCK_STALE_SECONDS):
        self.path = target.with_suffix(target.suffix + ".lock")
        self.wait = wait
        self.stale_after = stale_after
        self.acquired = False

    def __enter__(self) -> "_DownloadLock":
        deadline = time.time() + self.wait
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode("ascii"))
                os.close(fd)
                self.acquired = True
                return self
            except FileExistsError:
                age = time.time() - self.path.stat().st_mtime if self.path.exists() else 0
                if age > self.stale_after:
                    _remove(self.path)
                    continue
                if time.time() > deadline:
                    raise WeightsUnavailable(
                        "Another process is already downloading the language model. "
                        "Wait for it to finish and reload the page."
                    )
                time.sleep(1.0)
            except OSError as exc:  # read-only directory, missing parent, ...
                raise WeightsUnavailable(f"Cannot create a lock file at {self.path}: {exc}")

    def __exit__(self, *exc_info) -> bool:
        if self.acquired:
            _remove(self.path)
        return False


def _download(url: str, destination: Path, timeout: int, retries: int,
              progress: Optional[Progress]) -> None:
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": f"{config.APP_NAME}/{config.APP_VERSION} weights-bootstrap",
                    "Accept": "application/octet-stream",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                if status is not None and status != 200:
                    raise WeightsUnavailable(f"The server returned HTTP {status} for {url}.")
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                with open(destination, "wb") as fh:
                    while True:
                        block = response.read(_CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        if progress:
                            progress(done, total)
            if destination.stat().st_size == 0:
                raise WeightsUnavailable("The download produced an empty file.")
            return
        except (urllib.error.URLError, urllib.error.HTTPError, socket.timeout,
                ConnectionError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            _remove(destination)
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise WeightsUnavailable(
        f"Could not download the language-model checkpoint from {url} "
        f"after {retries} attempts ({last_error})."
    )


def _fetch_parts(part_specs: Sequence[dict], base_url: str, target: Path,
                 timeout: int, retries: int,
                 progress: Optional[Progress]) -> list[Path]:
    """Download and verify every part; return the local paths in order."""
    parts_dir = target.parent / (target.name + ".parts")
    _remove_tree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)

    local: list[Path] = []
    for spec in part_specs:
        name = spec["name"]
        destination = parts_dir / name
        _download(f"{base_url.rstrip('/')}/{name}", destination,
                  timeout=timeout, retries=retries, progress=progress)

        size = destination.stat().st_size
        expected_bytes = spec.get("bytes")
        if expected_bytes and size != expected_bytes:
            raise WeightsUnavailable(
                f"Part {name} is {size} bytes, expected {expected_bytes}."
            )
        expected_sha = spec.get("sha256")
        if expected_sha:
            digest = sha256_file(destination)
            if digest != expected_sha:
                raise WeightsUnavailable(
                    f"Part {name} failed its SHA-256 check ({digest} != {expected_sha})."
                )
        local.append(destination)
    return local


def _assemble(parts: Sequence[Path], target: Path) -> Path:
    """Concatenate verified parts into ``<target>.part`` and return that path."""
    partial = target.with_suffix(target.suffix + ".part")
    _remove(partial)
    with open(partial, "wb") as out:
        for part in parts:
            with open(part, "rb") as fh:
                shutil.copyfileobj(fh, out, _CHUNK)
    return partial


def _verify_file(path: Path, expected_sha256: Optional[str],
                 expected_bytes: Optional[int], progress: Optional[Progress]) -> str:
    size = path.stat().st_size
    if expected_bytes and size != expected_bytes:
        raise WeightsUnavailable(
            f"The downloaded checkpoint is {size} bytes, expected {expected_bytes}."
        )
    digest = sha256_file(path, progress)
    if expected_sha256 and digest != expected_sha256:
        raise WeightsUnavailable(
            "The downloaded checkpoint failed its SHA-256 check "
            f"({digest} != {expected_sha256})."
        )
    return digest


def _present_report(target: Path, expected_sha256: Optional[str], progress: Optional[Progress]) -> Optional[dict]:
    """Return a report when ``target`` already holds a usable checkpoint."""
    if not target.exists():
        return None
    stat = target.stat()
    marker = _read_marker(target)
    if (marker.get("sha256") and marker.get("size") == stat.st_size
            and marker.get("mtime_ns") == stat.st_mtime_ns):
        return {
            "status": "present",
            "path": str(target),
            "bytes": stat.st_size,
            "sha256": marker["sha256"],
            "source": marker.get("source"),
            # True only when the file really is the published release checkpoint.
            "verified": bool(expected_sha256 and marker["sha256"] == expected_sha256),
        }
    if stat.st_size >= MIN_PLAUSIBLE_BYTES:
        # A pre-existing checkpoint: either the float32 export produced locally by
        # `python -m nlp.training`, or a copy of the release asset whose marker was
        # lost. Hash it once and record the result.
        digest = sha256_file(target, progress)
        matches_release = bool(expected_sha256 and digest == expected_sha256)
        _write_marker(target, {"sha256": digest, "size": stat.st_size,
                               "mtime_ns": stat.st_mtime_ns,
                               "source": "release asset (pre-existing)"
                               if matches_release else "local artifact"})
        return {"status": "present", "path": str(target), "bytes": stat.st_size,
                "sha256": digest,
                "source": "release asset (pre-existing)" if matches_release
                          else "local artifact",
                "verified": matches_release}
    return None


# --------------------------------------------------------------------------- API
def ensure_nlp_weights(
    url: Optional[str] = None,
    target: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
    expected_bytes: Optional[int] = None,
    parts: Optional[Sequence[dict]] = None,
    timeout: int = 90,
    retries: int = 3,
    force: bool = False,
    progress: Optional[Progress] = None,
) -> dict:
    """Make sure the language-model checkpoint exists locally.

    ``url`` points at a single file; ``parts`` is a sequence of
    ``{"name", "bytes", "sha256"}`` mappings that are downloaded relative to
    ``url`` (or ``config.NLP_WEIGHTS_RELEASE_URL``) and concatenated.

    Returns a small report dict with ``status`` equal to ``present`` (already on
    disk), ``downloaded`` (fetched now) or raises :class:`WeightsUnavailable`.
    """
    target = Path(target) if target else weights_path()
    expected_sha256 = expected_sha256 if expected_sha256 is not None else config.NLP_WEIGHTS_SHA256
    expected_bytes = expected_bytes if expected_bytes is not None else config.NLP_WEIGHTS_BYTES

    # Decide the source: explicit parts → explicit single URL → environment
    # override → the published multi-part release.
    part_specs: Optional[Sequence[dict]]
    if parts is not None:
        part_specs = list(parts)
        base_url = url or config.NLP_WEIGHTS_RELEASE_URL
    elif url is not None:
        part_specs = None
        base_url = url
    elif config.NLP_WEIGHTS_OVERRIDE_URL:
        part_specs = None
        base_url = config.NLP_WEIGHTS_OVERRIDE_URL
    else:
        part_specs = list(config.NLP_WEIGHTS_PARTS)
        base_url = config.NLP_WEIGHTS_RELEASE_URL

    if not force:
        report = _present_report(target, expected_sha256, progress)
        if report is not None:
            return report

    if not part_specs and not base_url:
        raise WeightsUnavailable(
            "The language-model checkpoint is missing and no download URL is configured."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    with _DownloadLock(target):
        # Another session may have finished while we waited for the lock.
        if not force:
            report = _present_report(target, expected_sha256, progress)
            if report is not None:
                return report

        if part_specs:
            parts_dir = target.parent / (target.name + ".parts")
            try:
                local_parts = _fetch_parts(part_specs, base_url, target,
                                           timeout=timeout, retries=retries,
                                           progress=progress)
                partial = _assemble(local_parts, target)
                try:
                    digest = _verify_file(partial, expected_sha256, expected_bytes, progress)
                except WeightsUnavailable:
                    _remove(partial)
                    raise
            except BaseException:
                _remove_tree(parts_dir)
                raise
            _remove_tree(parts_dir)
            source = (f"{base_url.rstrip('/')}/{part_specs[0]['name']}"
                      f" ... {part_specs[-1]['name']}")
        else:
            partial = target.with_suffix(target.suffix + ".part")
            _remove(partial)
            _download(base_url, partial, timeout=timeout, retries=retries, progress=progress)
            try:
                digest = _verify_file(partial, expected_sha256, expected_bytes, progress)
            except WeightsUnavailable:
                _remove(partial)
                raise
            source = base_url

        os.replace(partial, target)
        stat = target.stat()
        _write_marker(target, {"sha256": digest, "size": stat.st_size,
                               "mtime_ns": stat.st_mtime_ns, "source": source})
        return {"status": "downloaded", "path": str(target), "bytes": stat.st_size,
                "sha256": digest, "source": source, "verified": True}


def free_space_bytes(path: str | Path) -> int:
    try:
        return shutil.disk_usage(Path(path).parent).free
    except OSError:
        return 0
