"""Default entry point for hosted deployments.

Streamlit Community Cloud falls back to ``streamlit_app.py`` in the repository root
when no main file path is configured. The real application lives in
``Multimodal_Dental_Assistant/app.py``; this shim puts that folder on ``sys.path``,
makes it the working directory and runs the app, so the default path works too.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent / "Multimodal_Dental_Assistant"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
os.chdir(APP_DIR)

runpy.run_path(str(APP_DIR / "app.py"), run_name="__main__")
