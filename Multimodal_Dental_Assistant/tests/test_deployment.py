"""Guards for the hosted-deployment packaging (requirements and entry point)."""
from __future__ import annotations

import re
from pathlib import Path

import config

APP_REQUIREMENTS = Path(config.PROJECT_ROOT) / "requirements.txt"
ROOT_REQUIREMENTS = Path(config.PROJECT_PARENT) / "requirements.txt"
APP_PACKAGES = Path(config.PROJECT_ROOT) / "packages.txt"
ROOT_PACKAGES = Path(config.PROJECT_PARENT) / "packages.txt"
SHIM = Path(config.PROJECT_PARENT) / "streamlit_app.py"

_PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)")
_PACKAGE = re.compile(r"^[a-z0-9][a-z0-9+.\-]*(:[a-z0-9\-]+)?$")


def _pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _PIN.match(line.strip())
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_both_requirements_files_are_cpu_only_and_in_sync():
    """The cloud reads the copy next to the entrypoint; it must match the root one.

    A CUDA pin here once made the hosted build pull ~3 GB of GPU libraries and the
    app went down, so this is a regression guard, not a style check.
    """
    app = _pins(APP_REQUIREMENTS)
    root = _pins(ROOT_REQUIREMENTS)

    for name in ("torch", "torchvision", "streamlit", "transformers", "numpy", "pandas"):
        assert name in app and name in root, f"{name} missing from a requirements file"
        assert app[name] == root[name], f"{name} differs between the two requirements files"

    assert app["torch"].endswith("+cpu")
    assert app["torchvision"].endswith("+cpu")
    assert "cu" not in app["torch"].split("+")[-1]

    for path in (APP_REQUIREMENTS, ROOT_REQUIREMENTS):
        text = path.read_text(encoding="utf-8")
        assert "--extra-index-url https://download.pytorch.org/whl/cpu" in text


def test_root_entry_point_shim_delegates_to_the_app():
    assert SHIM.exists(), f"missing root entry point: {SHIM}"
    body = SHIM.read_text(encoding="utf-8")
    assert "Multimodal_Dental_Assistant" in body
    assert "runpy.run_path" in body


def test_packages_txt_contains_only_apt_package_names():
    """Streamlit Cloud feeds every line of packages.txt to apt-get.

    A ``#`` comment becomes a package argument (``E: Unable to locate package #``)
    and apt exits non-zero, which fails the whole build — that is exactly what took
    the hosted app down. Both copies must therefore be a bare list of package names.
    """
    for path in (APP_PACKAGES, ROOT_PACKAGES):
        assert path.exists(), f"missing {path}"
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines, f"{path} is empty"
        for line in lines:
            assert not line.lstrip().startswith("#"), f"comment in {path}: {line!r}"
            assert _PACKAGE.match(line.strip()), f"not an apt package name in {path}: {line!r}"
        assert "libgomp1" in [line.strip() for line in lines]
        assert " " not in path.read_text(encoding="utf-8")

    assert APP_PACKAGES.read_text(encoding="utf-8") == ROOT_PACKAGES.read_text(encoding="utf-8")
