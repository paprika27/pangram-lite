"""Shared perplexity plumbing for the local-GGUF and OpenAI-compatible backends.

Both backends reduce to the same primitive: a callable that returns
(tokens, token_logprobs) for a piece of text. Everything else - mapping tokens
to sentences, the weak doc-level prior - lives here, once.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

LogprobsFn = Callable[[str], Tuple[Sequence[str], Sequence[Optional[float]]]]


def _ppl_from_logprobs(logprobs: Sequence[Optional[float]]) -> float:
    vals = [lp for lp in logprobs if lp is not None]
    if not vals:
        return float("nan")
    return math.exp(-sum(vals) / len(vals))


def sentence_perplexities(text: str, sentences: List, logprobs_fn: LogprobsFn) -> List[float]:
    """Per-sentence perplexity (lower = more predictable = more AI-like).

    Preferred path: ONE call over the whole text, tokens mapped to sentences by
    cumulative character offsets (robust; replaces the old string endswith()
    matching, which broke on BPE quirks). Fallback: one call per sentence -
    loses cross-sentence context but always works.
    """
    sent_ppl = [float("nan")] * len(sentences)
    tokens = logprobs = None
    try:
        tokens, logprobs = logprobs_fn(text)
    except Exception:
        pass

    if tokens is not None and logprobs is not None and "".join(tokens) == text:
        offs, pos = [], 0
        for t in tokens:
            offs.append(pos)
            pos += len(t)
        for i, s in enumerate(sentences):
            idx = [
                j
                for j, o in enumerate(offs)
                if j > 0 and s.start <= o < s.end and logprobs[j] is not None
            ]
            if idx:
                sent_ppl[i] = _ppl_from_logprobs([logprobs[j] for j in idx])
    else:
        for i, s in enumerate(sentences):
            try:
                _, lps = logprobs_fn(s.text)
                sent_ppl[i] = _ppl_from_logprobs(lps[1:])  # skip first (no context)
            except Exception:
                pass
    return sent_ppl


def doc_score_from_ppl(mean_ppl: float, burstiness: float) -> float:
    """Crude doc-level prior: low mean perplexity AND low burstiness => more
    AI-like. The anchors are arbitrary - calibrate on your own human/AI pairs
    (README, 'Making it more useful')."""
    if mean_ppl != mean_ppl:  # NaN
        return float("nan")
    p_ppl = max(0.0, min(1.0, (45.0 - mean_ppl) / 30.0))      # 45 -> 0.0, 15 -> 1.0
    p_burst = max(0.0, min(1.0, (10.0 - burstiness) / 15.0))  # 10 -> 0.0, 0 -> 0.67
    return max(0.0, min(1.0, 0.6 * p_ppl + 0.4 * p_burst))
