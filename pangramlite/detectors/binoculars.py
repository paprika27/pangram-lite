"""Binoculars (Hans et al., ICML 2024) - the strongest open zero-shot detector.

    score = PPL_observer(text) / X-PPL(observer || performer)

Lower raw score = more machine-like. We soft-map around the official
threshold into p_ai so the pipeline convention (higher = more AI) holds.

Needs two HF causal LMs. The paper uses tiiuae/falcon-7b +
tiiuae/falcon-7b-instruct (~28 GB VRAM in bf16). Smaller pairs work with
some accuracy loss, e.g.:

    Qwen/Qwen2.5-0.5B + Qwen/Qwen2.5-0.5B-Instruct    (~2 GB)
    Qwen/Qwen2.5-1.5B + Qwen/Qwen2.5-1.5B-Instruct    (~6 GB)

The pair can be overridden without code changes:

    PANGRAMLITE_BINOCULARS_OBSERVER   observer model (HF id)
    PANGRAMLITE_BINOCULARS_PERFORMER  performer model (HF id)

Reference implementation: https://github.com/AHaq-Dhar/binoculars
Caveats: the official threshold was calibrated on document-level scores of
~100+ word texts. Sentence-level ratios over short spans are noisier, so
treat per-sentence p_ai as indicative and calibrate on your own data
(``python -m pangramlite eval``). Long texts are truncated at MAX_TOKENS.
"""

from __future__ import annotations

import math
import os
from typing import List

from .base import Detector, DetectionResult, clip01

DEFAULT_OBSERVER = "tiiuae/falcon-7b"
DEFAULT_PERFORMER = "tiiuae/falcon-7b-instruct"
ENV_OBSERVER = "PANGRAMLITE_BINOCULARS_OBSERVER"
ENV_PERFORMER = "PANGRAMLITE_BINOCULARS_PERFORMER"
# Official thresholds from the reference repo (raw score <= t  =>  AI)
THRESHOLD_ACC = 0.901310071423369
THRESHOLD_LOW_FP = 0.9015310719281094
MAX_TOKENS = 1024


def _ensure_get_head_mask(model):
    """transformers v5 (>= 5.0) removed PreTrainedModel.get_head_mask, but the
    cached remote-code falcon implementations (loaded via trust_remote_code)
    still call it in forward(). Patch a faithful shim onto loaded models that
    lack it; head masking itself is never used here (head_mask is None)."""
    if hasattr(model, "get_head_mask"):
        return

    def get_head_mask(head_mask, num_hidden_layers, is_attention_chunked=False):
        return [None] * num_hidden_layers if head_mask is None else head_mask

    model.get_head_mask = get_head_mask


class BinocularsDetector(Detector):
    name = "binoculars"

    def __init__(
        self,
        observer: str = None,
        performer: str = None,
        device: str = None,
        threshold: float = THRESHOLD_ACC,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        observer = observer or os.environ.get(ENV_OBSERVER, DEFAULT_OBSERVER)
        performer = performer or os.environ.get(ENV_PERFORMER, DEFAULT_PERFORMER)
        self.torch = torch
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kw = dict(torch_dtype="auto", device_map=self.device, trust_remote_code=True)
        self.tok = AutoTokenizer.from_pretrained(observer)
        self.observer = AutoModelForCausalLM.from_pretrained(observer, **kw).eval()
        self.performer = AutoModelForCausalLM.from_pretrained(performer, **kw).eval()
        _ensure_get_head_mask(self.observer)
        _ensure_get_head_mask(self.performer)

    def _p_ai_from_raw(self, raw: float) -> float:
        """Soft-map raw Binoculars score around the threshold: raw == t -> 0.5,
        t - 0.05 -> 1.0, t + 0.05 -> 0.0."""
        return clip01((self.threshold - raw) / 0.05 + 0.5)

    def _token_stats(self, input_ids):
        """Per-token (logprob under observer, cross-entropy observer||performer)."""
        torch = self.torch
        with torch.no_grad():
            obs = self.observer(input_ids).logits.float()
            perf = self.performer(input_ids).logits.float()
            obs_lp = torch.log_softmax(obs, dim=-1)
            perf_lp = torch.log_softmax(perf, dim=-1)
            tgt = input_ids[:, 1:]
            tok_lp = obs_lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            xent = -(obs_lp[:, :-1].exp() * perf_lp[:, :-1]).sum(-1)
        return tok_lp[0].cpu().numpy(), xent[0].cpu().numpy()

    def detect(self, text: str, sentences: List) -> DetectionResult:
        try:
            enc = self.tok(
                text,
                return_offsets_mapping=True,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_TOKENS,
            )
            offsets = enc["offset_mapping"][0].tolist()
        except Exception:
            # tokenizer without offset-mapping support (e.g. falcon's custom
            # tokenizer): fall back to per-sentence scoring below
            enc = self.tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
            offsets = None

        input_ids = enc["input_ids"].to(self.device)
        tok_lp, xent = self._token_stats(input_ids)

        ppl = math.exp(-tok_lp.mean()) if len(tok_lp) else float("nan")
        xppl = math.exp(xent.mean()) if len(xent) else float("nan")
        raw = ppl / xppl if xppl and xppl == xppl else float("nan")
        doc_p = self._p_ai_from_raw(raw)

        sent_scores: List[float] = []
        if offsets is not None:
            # Sentence scores: same ratio restricted to each sentence's tokens.
            # stats index j corresponds to token index j+1 (token 0 has no context).
            for s in sentences:
                idx = [
                    i
                    for i, (a, b) in enumerate(offsets)
                    if i > 0 and b > s.start and a < s.end
                ]
                if not idx:
                    sent_scores.append(float("nan"))
                    continue
                sppl = math.exp(-tok_lp[[i - 1 for i in idx]].mean())
                sxppl = math.exp(xent[[i - 1 for i in idx]].mean())
                sraw = sppl / sxppl if sxppl else float("nan")
                sent_scores.append(self._p_ai_from_raw(sraw))
        else:
            # no offsets: score each sentence standalone (loses cross-sentence context)
            for s in sentences:
                if len(s.text.split()) < 3:
                    sent_scores.append(float("nan"))
                    continue
                enc2 = self.tok(s.text, return_tensors="pt", truncation=True,
                                max_length=MAX_TOKENS)
                lp2, xe2 = self._token_stats(enc2["input_ids"].to(self.device))
                sppl = math.exp(-lp2.mean()) if len(lp2) else float("nan")
                sxppl = math.exp(xe2.mean()) if len(xe2) else float("nan")
                sraw = sppl / sxppl if sxppl and sxppl == sxppl else float("nan")
                sent_scores.append(self._p_ai_from_raw(sraw))

        return DetectionResult(
            doc_score=doc_p,
            sentence_scores=sent_scores,
            meta={
                "sentence_score_kind": "p_ai",
                "binoculars_score": raw,
                "ppl": ppl,
                "x_ppl": xppl,
                "observer": self.observer.name_or_path,
                "performer": self.performer.name_or_path,
                "threshold": self.threshold,
                "truncated": len(offsets) >= MAX_TOKENS,
            },
        )
