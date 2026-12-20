"""Fine-tuned RoBERTa classifier backend (fast, CPU-friendly, in-domain).

Good default: Hello-SimpleAI/chatgpt-detector-roberta (trained on HC3,
label 1 = machine-generated). For other checkpoints set ``ai_label``
according to the model's id2label config.

Remember: supervised detectors are brittle out of domain. This one was
trained on QA-style text; on fiction or your own genre, validate on RAID/M4
slices (``python -m pangramlite eval``) before trusting the numbers.
"""

from __future__ import annotations

import os
from typing import List

from .base import Detector, DetectionResult, clip01

DEFAULT_MODEL = "Hello-SimpleAI/chatgpt-detector-roberta"
ENV_MODEL = "PANGRAMLITE_ROBERTA_MODEL"


class RobertaDetector(Detector):
    name = "roberta"

    def __init__(
        self,
        model: str = None,
        ai_label: int = 1,
        device: str = None,
        max_length: int = 512,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = model or os.environ.get(ENV_MODEL, DEFAULT_MODEL)
        self.torch = torch
        self.model_name = model
        self.ai_label = ai_label
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model)
            .to(self.device)
            .eval()
        )

    def _p_ai(self, text: str) -> float:
        with self.torch.no_grad():
            enc = self.tok(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            logits = self.model(**enc).logits
            probs = self.torch.softmax(logits, dim=-1)[0]
        return clip01(float(probs[self.ai_label]))

    def detect(self, text: str, sentences: List) -> DetectionResult:
        doc_score = self._p_ai(text)
        sent_scores: List[float] = []
        for s in sentences:
            if len(s.text.split()) < 3:
                sent_scores.append(float("nan"))
                continue
            sent_scores.append(self._p_ai(s.text))
        return DetectionResult(
            doc_score=doc_score,
            sentence_scores=sent_scores,
            meta={
                "sentence_score_kind": "p_ai",
                "model": self.model_name,
                "note": "in-domain detector; validate on your genre before trusting",
            },
        )
