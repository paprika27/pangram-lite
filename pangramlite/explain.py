"""Turn detector scores + features into per-sentence, human-readable reasons.

Deliberately rules-based: transparent, cheap, tweakable - no extra model
calls, and every reason carries a priority and a category so the UI can
filter and the report can summarise. (An LLM line-editor can be layered on
top as an *advisory* mode; see README, "Making it more useful".)

Wording matters: these are signals, not proof. The generator never says
"this is AI" - it says what in the sentence looks the way AI output tends
to look, and lets the reader judge.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List


def explain_segment(result, feats: Dict, sentences: List, detector_name: str) -> Dict:
    kind = result.meta.get("sentence_score_kind", "p_ai")
    sent_scores = result.sentence_scores or []

    # doc median perplexity, for relative statements
    ppls = [s for s in sent_scores if s == s] if kind == "perplexity" else []
    ppl_median = sorted(ppls)[len(ppls) // 2] if ppls else None

    doc = feats["doc"]
    mean_len = doc.get("mean_sentence_length", 0)
    sd_len = doc.get("burstiness", 0)

    out: List[Dict] = []
    reason_counter: Counter = Counter()

    for i, s in enumerate(sentences):
        f = feats["sentences"][i]
        spans = f.get("_spans", {})
        score = sent_scores[i] if i < len(sent_scores) else float("nan")
        reasons: List[Dict] = []

        def add(priority: int, kind_: str, msg: str):
            reasons.append({"priority": priority, "kind": kind_, "text": msg})

        # --- detector signal ---
        if kind == "p_ai" and score == score:
            if score >= 0.6:
                add(4, "detector", f"{detector_name} score {score:.2f} \u2192 AI-leaning")
            elif score <= 0.3:
                add(0, "detector", f"{detector_name} score {score:.2f} \u2192 reads human")
        elif kind == "perplexity" and score == score and ppl_median:
            if score < 0.6 * ppl_median:
                add(3, "perplexity",
                    f"very predictable wording (perplexity {score:.0f} vs doc median {ppl_median:.0f})")
            elif score > 1.8 * ppl_median:
                add(0, "perplexity",
                    f"unusually surprising wording (perplexity {score:.0f} vs median {ppl_median:.0f}) \u2014 often a good sign")

        # --- feature signals, strongest first ---
        if spans.get("ai_term"):
            terms = ", ".join(f"'{sp['label']}'" for sp in spans["ai_term"][:3])
            add(4, "ai_term", f"AI-flavoured phrasing: {terms}")
        if spans.get("ngram"):
            grams = ", ".join(f"'{sp['label']}'" for sp in spans["ngram"][:2])
            add(3, "repetition", f"phrase repeated in document: {grams}")
        if f.get("template_start"):
            add(3, "template",
                f"same 3-word opener as {f['template_count'] - 1} other sentence(s): '{f['template_start']}'")
        if f.get("pos_pattern_repeated"):
            add(2, "structure",
                f"POS structure shared by {f['pos_pattern_ratio'] * 100:.0f}% of sentences")
        if f.get("passive_count"):
            add(2, "style", "passive voice")
        if f.get("hedge_count"):
            hedges = sorted({sp["label"] for sp in spans.get("hedge", [])})
            add(1, "style", "hedging: " + ", ".join(hedges[:3]))
        if f.get("triad_count"):
            add(1, "style", "rule-of-three list")
        if f.get("epistrophe"):
            add(3, "template",
                f"same 2-word ending as {f['epistrophe_count'] - 1} other sentence(s): '{f['epistrophe']}'")
        if spans.get("asyndeton"):
            add(1, "style", "asyndeton: list without conjunction")
        if spans.get("polysyndeton"):
            add(1, "style", "polysyndeton: repeated conjunction")
        if f.get("modal_count", 0) >= 2:
            mods = sorted({sp["label"] for sp in spans.get("modal", [])})
            add(1, "style", "speculative modals: " + ", ".join(mods[:3]))
        if f.get("subordinate_clauses", 0) >= 3:
            add(1, "structure", f"{f['subordinate_clauses']} subordinate clauses (layered syntax)")
        if f.get("punct_em_dash", 0) >= 2:
            add(1, "style", "heavy em-dash use")

        # --- semantic layer (only present with --semantic / sentence-transformers) ---
        if f.get("semantic_coherence") is not None and doc.get("semantic_coherence_mean") is not None:
            coh = f["semantic_coherence"]
            mean_coh = doc["semantic_coherence_mean"]
            if coh < max(0.25, 0.6 * mean_coh):
                add(2, "semantic",
                    f"topic jump: similarity {coh:.2f} to the previous sentence vs doc mean {mean_coh:.2f}")

        # --- rhythm outliers ---
        if mean_len and sd_len:
            z = (f.get("n_words", 0) - mean_len) / (sd_len or 1)
            if z >= 2:
                add(1, "rhythm",
                    f"much longer than the document average ({f['n_words']} vs {mean_len:.0f} words)")
            elif z <= -2 and f.get("n_words", 0) < 8:
                add(1, "rhythm",
                    f"much shorter than the document average ({f['n_words']} vs {mean_len:.0f} words)")

        reasons.sort(key=lambda r: -r["priority"])
        for r in reasons[:4]:
            reason_counter[r["kind"]] += 1
        out.append({
            "i": i,
            "text": s.text,
            "start": s.start,
            "end": s.end,
            "score": score,
            "reasons": [r["text"] for r in reasons[:4]],
            "reason_kinds": [r["kind"] for r in reasons[:4]],
            "features": {k: v for k, v in f.items() if not k.startswith("_")},
            "spans": spans,
        })

    # --- document summary ---
    ai_leaning = 0.0
    if kind == "p_ai":
        scored = [x for x in sent_scores if x == x]
        ai_leaning = (sum(1 for x in scored if x >= 0.6) / len(scored)) if scored else 0.0

    doc_summary = {
        "detector": detector_name,
        "doc_score": result.doc_score,
        "detector_meta": {k: v for k, v in result.meta.items() if k != "features"},
        "share_ai_leaning_sentences": round(ai_leaning, 3),
        "top_reasons": dict(reason_counter.most_common(6)),
        **doc,
    }
    return {"doc": doc_summary, "sentences": out}
