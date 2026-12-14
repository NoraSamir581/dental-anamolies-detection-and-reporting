"""Multimodal fusion package."""
from .fusion import fuse
from .pipeline import MultimodalPipeline, get_pipeline

__all__ = ["fuse", "MultimodalPipeline", "get_pipeline"]
