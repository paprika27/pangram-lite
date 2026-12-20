"""Common detector interface.

A detector maps a text to
  * a document-level score (higher = more AI-like; convention depends on
    ``meta["sentence_score_kind"]`` - see below)
  * per-sentence scores aligned with ``pangramlite.segment.Sentence``
  * free-form metadata (raw scores, model names, perplexity, ...)

Score conventions, declared via ``meta["sentence_score_kind"]``:
  * "p_ai"       - float in [0, 1], 1 = certainly machine-generated
  * "perplexity" - raw perplexity, LOWER = more predictable = more AI-like
  * "none"       - features-only mode, scores are NaN

Detectors that natively use another convention (e.g. Binoculars: lower raw
score = more AI-like) convert internally so the rest of the pipeline and the
UI never care.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List


def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class DetectionResult:
    doc_score: float
    sentence_scores: List[float] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)


class Detector(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, text: str, sentences: List) -> DetectionResult:
        """Score a whole segment and each of its sentences."""
