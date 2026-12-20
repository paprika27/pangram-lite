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
    if name == "binoculars":
        from .binoculars import BinocularsDetector

        return BinocularsDetector(**kwargs)
    if name == "roberta":
        from .roberta import RobertaDetector

        return RobertaDetector(**kwargs)
    if name == "perplexity":
        from .perplexity import PerplexityDetector

        return PerplexityDetector(**kwargs)
    if name in ("openai", "openai-compat", "api"):
        from .openai_compat import OpenAICompatDetector

        return OpenAICompatDetector(**kwargs)
    if name in ("none", "features"):
        from ..features import FeaturesOnlyDetector

        return FeaturesOnlyDetector(**kwargs)
    raise ValueError(f"unknown detector: {name!r} (use binoculars|roberta|perplexity|features)")


__all__ = ["Detector", "DetectionResult", "build"]
