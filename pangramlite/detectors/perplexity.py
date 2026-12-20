"""Local GGUF perplexity + burstiness via llama-cpp-python.

Fixed version of the logic in sentence_metrics.py:

  * one forward pass per segment (logits_all), like the original;
  * robust token->sentence alignment via character offsets, shared with the
    OpenAI-compatible backend (ppl_common.py), with a per-sentence fallback;
  * no module-level model loading, no blocking input() prompts, no cache
    keyed without a content hash.

Honest framing: perplexity from one general 7B model is a WEAK detector -
modern LLM output is not uniformly low-perplexity, and human editing pushes
perplexity up. Use it for the "why" (which sentences are very predictable,
how bursty the rhythm is), not as the verdict. Prefer binoculars or roberta
for the verdict.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from .base import Detector, DetectionResult
from .ppl_common import doc_score_from_ppl, sentence_perplexities


class PerplexityDetector(Detector):
    name = "perplexity"

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 8,
        n_gpu_layers: int = -1,
    ):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            use_mlock=True,
            verbose=False,
            logits_all=True,
        )

    def _logprobs_for(self, text: str):
        resp = self.llm(prompt=text, max_tokens=0, echo=True, logprobs=0)
        lp = resp["choices"][0]["logprobs"]
        return lp["tokens"], lp["token_logprobs"]

    def detect(self, text: str, sentences: List) -> DetectionResult:
        sent_ppl = sentence_perplexities(text, sentences, self._logprobs_for)
        vals = [p for p in sent_ppl if p == p]
        mean_ppl = sum(vals) / len(vals) if vals else float("nan")
        burstiness = 0.0
        if len(vals) > 1:
            burstiness = (sum((v - mean_ppl) ** 2 for v in vals) / len(vals)) ** 0.5
        doc_score = doc_score_from_ppl(mean_ppl, burstiness)
        return DetectionResult(
            doc_score=doc_score,
            sentence_scores=sent_ppl,  # raw perplexity, lower = more AI-like
            meta={
                "sentence_score_kind": "perplexity",
                "mean_perplexity": mean_ppl,
                "burstiness": burstiness,
                "model": Path(self.llm.model_path).name,
            },
        )
