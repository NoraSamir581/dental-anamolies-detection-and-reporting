"""Computer-vision package.

The original, unchanged CV module is vendored as ``original_dental_cv_module.py``.
The adapter adds caching, a unified result shape and error handling; the preprocessing
contract itself is never re-implemented.
"""
from .cv_adapter import CVService, get_cv_service

__all__ = ["CVService", "get_cv_service"]
