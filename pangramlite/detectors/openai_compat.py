"""Detector backend for OpenAI-compatible APIs (cloud or local).

Reads the model's token log-probabilities for YOUR text via
POST {base_url}/completions with echo=True + logprobs - the same signal as
the local GGUF backend, just with the model running somewhere else.

Works with servers implementing the completions endpoint with echo:
  * vLLM, LM Studio, llama.cpp server (local, OpenAI-compatible)
  * OpenAI /v1/completions with base models (e.g. gpt-3.5-turbo-instruct)
  * most OpenAI-compatible hosts (Together, DeepInfra, ... - check echo/logprobs)

Chat-only endpoints (/v1/chat/completions) cannot return logprobs for your
prompt tokens, so they cannot power this detector - use them with the
advisory mode (pangramlite/advisor.py) instead.

Configure via constructor args or environment:
  PANGRAMLITE_API_BASE   e.g. https://api.openai.com/v1 or http://localhost:1234/v1
  PANGRAMLITE_API_KEY    your token ("" for local servers)
  PANGRAMLITE_API_MODEL  model name
"""

from __future__ import annotations

import os
from typing import List, Optional

from .base import Detector, DetectionResult
from .ppl_common import doc_score_from_ppl, sentence_perplexities


class OpenAICompatDetector(Detector):
    name = "openai"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 120,
    ):
        self.model = (
            model
            or os.environ.get("PANGRAMLITE_API_MODEL")
            or "gpt-3.5-turbo-instruct"
        )
        self.base_url = (
            base_url
            or os.environ.get("PANGRAMLITE_API_BASE")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = (
            api_key if api_key is not None else os.environ.get("PANGRAMLITE_API_KEY", "")
        )
        self.timeout = timeout

    def _post(self, payload: dict) -> dict:
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        r = requests.post(
            f"{self.base_url}/completions", json=payload, headers=headers,
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()

    def _logprobs_for(self, text: str):
        payload = {
            "model": self.model,
            "prompt": text,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 0,
        }
        try:
            data = self._post(payload)
        except Exception:
            # some servers reject max_tokens=0; generate 1 token and drop it
            payload["max_tokens"] = 1
            data = self._post(payload)
        choice = data["choices"][0]
        lp = choice.get("logprobs") or {}
        tokens, tlps = lp.get("tokens"), lp.get("token_logprobs")
        if not tokens or tlps is None:
            raise RuntimeError(
                f"{self.base_url}/completions returned no logprobs. This detector "
                "needs an endpoint that supports echo+logprobs (vLLM, LM Studio, "
                "llama.cpp server, OpenAI base models). Chat endpoints cannot do "
                "this - use the advisory mode (--advise) instead."
            )
        if payload["max_tokens"] == 1:  # drop the generated token
            tokens, tlps = tokens[:-1], tlps[:-1]
        return tokens, tlps

    def detect(self, text: str, sentences: List) -> DetectionResult:
        # Loud probe: surface endpoint/model errors instead of silently
        # degrading to NaN scores (a wrong model name would otherwise look
        # like "no signals found").
        try:
            self._logprobs_for(text)
        except Exception as e:
            raise RuntimeError(
                f"openai detector: {e} (model={self.model!r}, base_url={self.base_url!r} "
                f"— check PANGRAMLITE_API_MODEL / --api-model)"
            ) from e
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
                "model": self.model,
                "api_base": self.base_url,
            },
        )
