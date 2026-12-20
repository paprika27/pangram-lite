"""Detector registry.

    build("binoculars")   # strongest zero-shot, needs GPU + 2 models
    build("roberta")      # fast supervised classifier, CPU-ok
    build("perplexity")   # local GGUF, weak verdict but great explanations
    build("openai")       # OpenAI-compatible API (cloud / LM Studio / vLLM)
    build("features")     # no verdict, feature layer only
"""

from __future__ import annotations

from .base import DetectionResult, Detector


def build(name: str, **kwargs) -> Detector:
    """Build a detector. ``kwargs`` may carry shared config (device,
    model_path, api_*); keys a backend cannot use are dropped here, so one
    env var like PANGRAMLITE_DEVICE doesn't break backends without models."""
    if name == "binoculars":
        from .binoculars import BinocularsDetector

        return BinocularsDetector(**kwargs)
    if name == "roberta":
        from .roberta import RobertaDetector

        return RobertaDetector(**kwargs)
    if name == "perplexity":
        from .perplexity import PerplexityDetector

        kwargs.pop("device", None)  # GGUF offload is n_gpu_layers, not device
        if not kwargs.get("model_path"):
            raise ValueError("perplexity backend needs a model: --gguf / PANGRAMLITE_GGUF")
        return PerplexityDetector(**kwargs)
    if name in ("openai", "openai-compat", "api"):
        from .openai_compat import OpenAICompatDetector

        # API backend - no local models
        kwargs.pop("device", None)
        kwargs.pop("model_path", None)
        return OpenAICompatDetector(**kwargs)
    if name in ("none", "features"):
        from ..features import FeaturesOnlyDetector

        # no model at all
        kwargs.pop("device", None)
        kwargs.pop("model_path", None)
        return FeaturesOnlyDetector(**kwargs)
    raise ValueError(f"unknown detector: {name!r} (use binoculars|roberta|perplexity|features)")


__all__ = ["Detector", "DetectionResult", "build"]
