"""Optional semantic layer (the "semantic coherence" block from
sentence_metrics.py, re-added in a form that measures what it claims).

Consecutive-sentence cosine similarity from a sentence-transformer model.
LLM text is unusually cohesive: meaning drifts little from sentence to
sentence, and every sentence stays close to the document's centroid. Human
fiction digresses. Two per-sentence values are attached:

* semantic_coherence - cosine(s_i, s_{i-1}); null for the first sentence.
  HIGH, uniformly, = machine-flat cohesion. A sudden LOW value = topic jump
  (often a good sign in fiction, a red flag in expository text).
* semantic_deviation - 1 - cosine(s_i, document centroid). HIGH = the
  sentence sits off-topic relative to the whole segment.

Doc-level: mean/min coherence, mean deviation, and coherence std ("meaning
burstiness" - the semantic twin of sentence-length burstiness).

Graceful degradation mirrors the textstat pattern: without
sentence-transformers installed nothing is computed and nothing breaks.
The default model (all-MiniLM-L6-v2, ~90 MB) downloads on first use and is
then cached locally; set PANGRAMLITE_SEMANTIC_MODEL to override (e.g. the
multilingual paraphrase-multilingual-MiniLM-L12-v2 for German text).
"""

from __future__ import annotations

import os
from typing import Dict, List

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer

            _MODEL = SentenceTransformer(
                os.environ.get("PANGRAMLITE_SEMANTIC_MODEL", "all-MiniLM-L6-v2")
            )
        except Exception:
            _MODEL = False  # not installed / no model: degrade silently
    return _MODEL


def semantic_features(sentences: List) -> Dict:
    """Returns {"doc": {...}, "sentences": [{...}, ...]} aligned with
    ``sentences``; empty dict when the dependency or model is unavailable."""
    model = _model()
    if not model or len(sentences) < 2:
        return {}

    import numpy as np

    emb = model.encode(
        [s.text for s in sentences], normalize_embeddings=True, show_progress_bar=False
    )
    emb = np.asarray(emb, dtype=float)
    centroid = emb.mean(axis=0)
    centroid /= (np.linalg.norm(centroid) or 1.0)

    # cosines: consecutive pairs + distance to centroid
    coherences = [None]  # sentence 0 has no predecessor
    for i in range(1, len(sentences)):
        coherences.append(round(float(np.dot(emb[i - 1], emb[i])), 4))
    deviations = [round(1.0 - float(np.dot(emb[i], centroid)), 4) for i in range(len(sentences))]

    vals = coherences[1:]
    doc = {
        "semantic_coherence_mean": round(sum(vals) / len(vals), 4),
        "semantic_coherence_min": round(min(vals), 4),
        "semantic_coherence_std": round(
            (sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)) ** 0.5, 4
        ),
        "semantic_deviation_mean": round(sum(deviations) / len(deviations), 4),
    }
    rows = [
        {"semantic_coherence": c, "semantic_deviation": d}
        for c, d in zip(coherences, deviations)
    ]
    return {"doc": doc, "sentences": rows}


def attach_semantic(feats: Dict, sentences: List) -> Dict:
    """Merge semantic features into an extract_features() result in place."""
    sem = semantic_features(sentences)
    if not sem:
        return feats
    feats["doc"].update(sem["doc"])
    for row, extra in zip(feats["sentences"], sem["sentences"]):
        row.update(extra)
    return feats
