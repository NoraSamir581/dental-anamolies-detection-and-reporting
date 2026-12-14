"""Page registry."""
from __future__ import annotations

from . import (cv_analysis, dashboard, final_report, multimodal_analysis, nlp_analysis,
               patient_input, technical)

PAGES = {
    "Dashboard": dashboard.render,
    "Patient Input": patient_input.render,
    "CV Analysis": cv_analysis.render,
    "NLP Analysis": nlp_analysis.render,
    "Multimodal Analysis": multimodal_analysis.render,
    "Final Report": final_report.render,
    "Technical Information": technical.render,
}

__all__ = ["PAGES"]
