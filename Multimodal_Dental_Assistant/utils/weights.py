"""One-time model-weight download for hosted deployments.

The exported BiomedBERT checkpoint is 209 MB in float16, which exceeds GitHub's
100 MB limit for tracked files. It is therefore published as a GitHub Release
asset of this repository and fetched once, at start-up, into
``artifacts/nlp/model/``. Everything else (both CV checkpoints, the tokenizer,
``config.json`` and the metrics) is small enough to travel with the repository.

The download is:

* streamed to ``<target>.part`` and only promoted with ``os.replace`` after the
  SHA-256 and byte size match, so a broken connection can never leave a
  half-written checkpoint behind;
* guarded by an exclusive lock file so a second Streamlit session does not start
  a duplicate download;
* cached with a marker file next to the weights, so later restarts skip both the
  download and the (expensive) hashing.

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
from typing import Callable, Optional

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


def _write_marker(target: Path, payload: dict) -> None:
    try:
        marker_path(target).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass  # a read-only cache is not fatal: the file itself is verified


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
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


# --------------------------------------------------------------------------- API
def ensure_nlp_weights(
    url: Optional[str] = None,
    target: Optional[Path] = None,
    expected_sha256: Optional[str] = None,
    expected_bytes: Optional[int] = None,
    timeout: int = 90,
    retries: int = 3,
    force: bool = False,
    progress: Optional[Progress] = None,
) -> dict:
    """Make sure the language-model checkpoint exists locally.

    Returns a small report dict with ``status`` equal to ``present`` (already on
    disk), ``downloaded`` (fetched now) or raises :class:`WeightsUnavailable`.
    """
    url = url if url is not None else config.NLP_WEIGHTS_URL
    expected_sha256 = expected_sha256 if expected_sha256 is not None else config.NLP_WEIGHTS_SHA256
    expected_bytes = expected_bytes if expected_bytes is not None else config.NLP_WEIGHTS_BYTES
    target = Path(target) if target else weights_path()

    if target.exists() and not force:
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
                "verified": True,
            }
        if expected_sha256 and stat.st_size == expected_bytes:
            digest = sha256_file(target, progress)
            if digest == expected_sha256:
                _write_marker(target, {"sha256": digest, "size": stat.st_size,
                                       "mtime_ns": stat.st_mtime_ns,
                                       "source": "pre-existing file"})
                return {"status": "present", "path": str(target), "bytes": stat.st_size,
                        "sha256": digest, "source": "pre-existing file", "verified": True}
        if stat.st_size >= MIN_PLAUSIBLE_BYTES:
            # A local, correctly sized export (for example the float32 checkpoint
            # produced by `python -m nlp.training`). Never replace it.
            digest = sha256_file(target, progress)
            _write_marker(target, {"sha256": digest, "size": stat.st_size,
                                   "mtime_ns": stat.st_mtime_ns,
                                   "source": "local artifact"})
            return {"status": "present", "path": str(target), "bytes": stat.st_size,
                    "sha256": digest, "source": "local artifact", "verified": False}

    if not url:
        raise WeightsUnavailable(
            "The language-model checkpoint is missing and no download URL is configured."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    with _DownloadLock(target):
        # Another session may have finished while we waited for the lock.
        if target.exists() and not force and target.stat().st_size >= MIN_PLAUSIBLE_BYTES:
            stat = target.stat()
            return {"status": "present", "path": str(target), "bytes": stat.st_size,
                    "sha256": _read_marker(target).get("sha256"), "source": url,
                    "verified": True}

        partial = target.with_suffix(target.suffix + ".part")
        _remove(partial)
        _download(url, partial, timeout=timeout, retries=retries, progress=progress)

        size = partial.stat().st_size
        if expected_bytes and size != expected_bytes:
            _remove(partial)
            raise WeightsUnavailable(
                f"The downloaded checkpoint is {size} bytes, expected {expected_bytes}."
            )
        digest = sha256_file(partial, progress)
        if expected_sha256 and digest != expected_sha256:
            _remove(partial)
            raise WeightsUnavailable(
                "The downloaded checkpoint failed its SHA-256 check "
                f"({digest} != {expected_sha256})."
            )
        os.replace(partial, target)
        stat = target.stat()
        _write_marker(target, {"sha256": digest, "size": stat.st_size,
                               "mtime_ns": stat.st_mtime_ns, "source": url})
        return {"status": "downloaded", "path": str(target), "bytes": stat.st_size,
                "sha256": digest, "source": url, "verified": True}


def free_space_bytes(path: str | Path) -> int:
    try:
        return shutil.disk_usage(Path(path).parent).free
    except OSError:
        return 0
