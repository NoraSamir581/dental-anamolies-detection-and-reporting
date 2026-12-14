"""NLP package: preprocessing, training/export and cached inference.

Submodules are imported explicitly (``nlp.nlp_adapter``, ``nlp.preprocessing``) so that
importing the lightweight preprocessing helpers never pulls in the inference stack. The
public names remain available lazily through the package for convenience.
"""
from __future__ import annotations

# Import the lightweight preprocessing module first. It has no heavy dependencies and it
# must be fully initialised before the inference adapter's relative import resolves. This
# ordering also avoids a CPython 3.14 import-lock interaction observed when Streamlit's
# test runner imports the adapter first inside a worker thread.
from . import preprocessing as preprocessing  # noqa: F401

__all__ = ["NLPModel", "NLPModelUnavailable", "get_nlp_service", "preprocessing"]


def __getattr__(name: str):
    if name in __all__:
        from . import nlp_adapter

        return getattr(nlp_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
