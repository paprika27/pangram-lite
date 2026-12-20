"""Statistical + style features: the "why" layer.

Consolidates what was scattered across sentence_metrics.py (~60 columns),
sentence_metrics-copy.py and the Fake Hemingway JS, with these fixes:

* document-context features (n-gram repetition, template openers,
  POS-pattern repetition, AI-term frequency) are computed ONCE per document
  and joined back onto sentences, instead of being recomputed per sentence;
* the AI-terms list lives in data/ai_terms.json and is thresholded on
  DOCUMENT frequency. (The old JS thresholded on the corpus-frequency
  numbers stored next to each term, which selected a fixed subset of the
  list no matter what the document actually contained.)
* every trigger also records a highlight span, so the UI can show exactly
  what fired;
* the convoluted "odd-numbered list" heuristic is replaced by a direct
  rule-of-three detector ("X, Y, and Z");
* the metaphor/alliteration/assonance "literary device" counters from
  sentence_metrics.py were dropped on purpose: they counted literal copulas
  ("her job is a nurse") as metaphors and any three same-initial words as
  alliteration. They produced confident noise, not evidence.
* later re-added from the sentence_metrics audit, in a reliable form:
  flesch-kincaid grade, avg word length, per-sentence root-TTR (lexical
  diversity, length-normalised), repeated 2-word sentence closers
  (epistrophe), asyndeton/polysyndeton, modal (speculative) verbs, and
  subordinate-clause counts. Chosen because regex/spaCy measure them
  accurately and each carries a highlight span or a parse it already pays
  for. The rest of the old literary/rhetorical block stays dropped.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from .segment import Sentence

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HEDGES = [
    "perhaps", "maybe", "seems", "seemed", "somewhat", "apparently", "likely",
    "possibly", "probably", "might", "could", "may", "appears", "appeared",
    "tends to", "can be", "generally", "often", "usually", "relatively",
]

# -ly words that are not adverbs (extended from the JS whitelist)
NON_ADVERBS = {
    "only", "family", "likely", "unlikely", "early", "daily", "weekly",
    "monthly", "yearly", "hourly", "nightly", "friendly", "lovely", "lonely",
    "ugly", "silly", "july", "italy", "holy", "wholly", "belly", "bully",
    "jelly", "lily", "ally", "apply", "comply", "imply", "reply", "supply",
    "rally", "tally", "holly", "polly", "kelly", "emily", "lilly", "molly",
    "sally", "willy", "billy", "curly", "burly", "surly", "wily", "sly",
    "melancholy", "assembly", "anomaly", "butterfly", "dragonfly", "firefly",
    "fly", "jiggly", "wobbly", "giggly", "frilly",
}

IRREGULAR_PARTICIPLES = [
    "written", "bought", "given", "done", "seen", "made", "held", "kept",
    "told", "shown", "taken", "thrown", "driven", "broken", "hidden",
    "spoken", "stolen", "chosen", "known", "grown", "born", "worn", "torn",
    "cut", "hit", "set", "put", "lost", "sent", "built", "found", "felt",
    "left", "meant", "met", "paid", "sold", "caught", "taught", "brought",
    "thought", "sung", "swum", "begun", "won", "heard",
]

BE = r"(?:am|is|are|was|were|be|been|being)"
PASSIVE_RE = re.compile(
    rf"\b{BE}\s+(?:\w+ly\s+)?(?:\w+(?:ed|en)|{'|'.join(IRREGULAR_PARTICIPLES)})\b",
    re.IGNORECASE,
)
ADVERB_RE = re.compile(r"\b([a-z]+ly)\b", re.IGNORECASE)
TRIAD_RE = re.compile(r"\b\w[\w'-]*,\s+\w[\w'-]*,\s+(?:and|or)\s+\w[\w'-]*", re.IGNORECASE)
# polysyndeton: same conjunction repeated ("X and Y and Z"); the backreference
# keeps "X and Y or Z" (mere sloppiness) from counting. Items may carry a
# determiner ("the harbour and the market and the chapel").
_DET = r"(?:(?:the|a|an|his|her|their|its|my|your|our|this|that|these|those)\s+)?"
POLYSYNDETON_RE = re.compile(
    rf"\b{_DET}\w[\w'-]*\s+(and|or|nor)\s+{_DET}\w[\w'-]*\s+\1\s+{_DET}\w[\w'-]*",
    re.IGNORECASE,
)
# asyndeton: three comma-separated items with NO conjunction. The guards on
# items 2/3 exclude a conjunction item ("apples, and oranges") and the
# trailing lookahead excludes "X, Y, and Z" (that is the triad above).
ASYNDETON_RE = re.compile(
    rf"\b{_DET}\w[\w'-]*,\s+(?!and\b|or\b|nor\b){_DET}\w[\w'-]*,\s+"
    rf"(?!and\b|or\b|nor\b){_DET}\w[\w'-]*\b(?!\s*,?\s*(?:and|or|nor)\b)",
    re.IGNORECASE,
)
MODALS = [
    "would", "could", "might", "must", "should", "may",
    "shall", "will", "can", "ought",
]
# clausal dependents (spaCy UD scheme; EN and DE small models agree on these)
CLAUSAL_DEPS = {"advcl", "ccomp", "xcomp", "acl", "relcl", "csubj", "csubjpass"}
WORD_RE = re.compile(r"[A-Za-z0-9']+")


def syllable_estimate(word: str) -> int:
    w = word.lower()
    if not w.isalpha():
        return 1
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(1, n)


def load_ai_terms(path: Optional[Path] = None) -> List[str]:
    path = path or DATA_DIR / "ai_terms.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        # degrade, don't crash: e.g. a partial deployment without data/.
        print(f"pangram-lite: {path} not found - AI-term highlighting disabled",
              file=sys.stderr)
        return []
    return [t["term"] for t in data["terms"]]


def _term_regex(term: str) -> str:
    esc = re.escape(term).replace("___", r"[\w-]+")
    left = r"\b" if re.match(r"\w", term) else ""
    right = r"\b" if re.search(r"\w$", term) else ""
    return f"{left}{esc}{right}"


class AITermMatcher:
    """Matches AI-flavoured terms; thresholds on DOCUMENT frequency."""

    def __init__(self, terms: List[str], threshold: int = 2):
        variants: List[str] = []
        for term in terms:
            for v in term.split("/"):  # "delve/dive" -> two variants
                v = v.strip()
                if v:
                    variants.append(v)
        variants.sort(key=len, reverse=True)  # longest-first alternation
        self.threshold = threshold
        self.combined = re.compile(
            "|".join(_term_regex(v) for v in variants), re.IGNORECASE
        )

    def scan(self, text: str) -> Counter:
        return Counter(m.group(0).lower() for m in self.combined.finditer(text))

    def spans_for_sentence(self, sent_text: str, doc_counts: Counter) -> List[Dict]:
        out = []
        for m in self.combined.finditer(sent_text):
            term = m.group(0).lower()
            if doc_counts.get(term, 0) >= self.threshold:
                out.append({"start": m.start(), "end": m.end(), "label": term})
        return out


def _std(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def _ngrams(words: List[str], n: int) -> List[str]:
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def _merge_spans(spans: List[Dict]) -> List[Dict]:
    spans = sorted(spans, key=lambda s: (s["start"], -(s["end"] - s["start"])))
    out: List[Dict] = []
    for s in spans:
        if out and s["start"] < out[-1]["end"]:
            continue
        out.append(s)
    return out


def _dep_depth(doc) -> int:
    def depth(tok):
        return 1 + max((depth(c) for c in tok.children), default=0)

    return max((depth(t) for t in doc if t.head == t), default=0)


def extract_features(
    text: str,
    sentences: List[Sentence],
    ai_threshold: int = 2,
    nlp=None,
    ai_terms: Optional[List[str]] = None,
) -> Dict:
    """Returns {"doc": {...}, "sentences": [{...numeric features..., "_spans": {...}}]}."""
    words_all = [w.lower() for w in WORD_RE.findall(text)]
    doc: Dict = {
        "n_words": len(words_all),
        "n_sentences": len(sentences),
        "ttr": len(set(words_all)) / len(words_all) if words_all else 0.0,
    }
    lengths = [len(s.text.split()) for s in sentences]
    doc["mean_sentence_length"] = sum(lengths) / len(lengths) if lengths else 0.0
    doc["burstiness"] = _std(lengths)
    doc["avg_word_length"] = (
        round(sum(len(w) for w in words_all) / len(words_all), 2) if words_all else 0.0
    )

    # --- document-context counters (computed once) ---
    ngram_counts = Counter(_ngrams(words_all, 3))
    sent_words = [WORD_RE.findall(s.text) for s in sentences]
    template_counts = Counter(
        " ".join(w.lower() for w in ws[:3]) for ws in sent_words if len(ws) >= 3
    )
    start_counts = Counter(ws[0].lower() for ws in sent_words if ws)
    # sentence closers, for the epistrophe detector (mirror of template_counts)
    closer_counts = Counter(
        " ".join(w.lower() for w in ws[-2:]) for ws in sent_words if len(ws) >= 4
    )
    matcher = AITermMatcher(ai_terms if ai_terms is not None else load_ai_terms(), ai_threshold)
    term_counts = matcher.scan(text)
    doc["ai_term_hits"] = sum(term_counts.values())
    doc["ai_term_density_per_100w"] = 100.0 * doc["ai_term_hits"] / max(1, doc["n_words"])

    # spaCy docs computed once, reused for POS patterns + dependency depth
    spacy_docs = [nlp(s.text) for s in sentences] if nlp else []
    pos_counts: Counter = Counter()
    for d in spacy_docs:
        pos_counts[" ".join(t.pos_ for t in d if not t.is_space)] += 1

    try:
        from textstat import flesch_kincaid_grade, flesch_reading_ease

        have_textstat = True
    except Exception:
        have_textstat = False

    sent_rows: List[Dict] = []
    for i, s in enumerate(sentences):
        ws = sent_words[i]
        wl = [w.lower() for w in ws]
        word_spans = [m.span() for m in WORD_RE.finditer(s.text)]
        syll = sum(syllable_estimate(w) for w in ws)
        row: Dict = {
            "n_words": len(ws),
            "syllables_per_word": syll / len(ws) if ws else 0.0,
            "punct_em_dash": s.text.count("\u2014") + s.text.count("--"),
            "punct_semicolon": s.text.count(";"),
            "punct_colon": s.text.count(":"),
        }
        row["avg_word_length"] = (
            round(sum(len(w) for w in ws) / len(ws), 2) if ws else 0.0
        )
        if len(wl) >= 3:
            # root TTR: types/sqrt(tokens) - length-fair lexical diversity,
            # comparable across sentences of different lengths
            row["lexical_diversity"] = round(len(set(wl)) / len(wl) ** 0.5, 3)
        if have_textstat and len(ws) >= 3:
            try:
                row["flesch_reading_ease"] = flesch_reading_ease(s.text)
                row["flesch_kincaid_grade"] = flesch_kincaid_grade(s.text)
            except Exception:
                pass

        spans: Dict[str, List[Dict]] = {}

        passive = [
            {"start": m.start(), "end": m.end(), "label": m.group(0)}
            for m in PASSIVE_RE.finditer(s.text)
        ]
        if passive:
            row["passive_count"] = len(passive)
            spans["passive"] = passive

        hedges = [
            {"start": m.start(), "end": m.end(), "label": m.group(0).lower()}
            for h in HEDGES
            for m in re.finditer(rf"\b{re.escape(h)}\b", s.text, re.IGNORECASE)
        ]
        if hedges:
            row["hedge_count"] = len(hedges)
            spans["hedge"] = hedges

        # modal (speculative) verbs - distinct lens from adverbial hedging
        modals = [
            {"start": m.start(), "end": m.end(), "label": m.group(0).lower()}
            for mod in MODALS
            for m in re.finditer(rf"\b{re.escape(mod)}\b", s.text, re.IGNORECASE)
        ]
        if modals:
            row["modal_count"] = len(modals)
            spans["modal"] = modals

        adverbs = [
            {"start": m.start(), "end": m.end(), "label": m.group(0)}
            for m in ADVERB_RE.finditer(s.text)
            if m.group(1).lower() not in NON_ADVERBS
        ]
        if adverbs:
            row["adverb_count"] = len(adverbs)
            spans["adverb"] = adverbs

        triads = [
            {"start": m.start(), "end": m.end(), "label": "rule of three"}
            for m in TRIAD_RE.finditer(s.text)
        ]
        if triads:
            row["triad_count"] = len(triads)
            spans["triad"] = triads

        polysyndeton = [
            {"start": m.start(), "end": m.end(), "label": "polysyndeton"}
            for m in POLYSYNDETON_RE.finditer(s.text)
        ]
        if polysyndeton:
            row["polysyndeton_count"] = len(polysyndeton)
            spans["polysyndeton"] = polysyndeton

        asyndeton = [
            {"start": m.start(), "end": m.end(), "label": "asyndeton"}
            for m in ASYNDETON_RE.finditer(s.text)
        ]
        if asyndeton:
            row["asyndeton_count"] = len(asyndeton)
            spans["asyndeton"] = asyndeton

        # repeated 3-grams anywhere in the document
        if len(wl) >= 3:
            reps = []
            for j in range(len(wl) - 2):
                gram = " ".join(wl[j : j + 3])
                if ngram_counts[gram] >= 2:
                    reps.append(
                        {"start": word_spans[j][0], "end": word_spans[j + 2][1], "label": gram}
                    )
            reps = _merge_spans(reps)
            if reps:
                row["ngram_repeat_count"] = len(reps)
                spans["ngram"] = reps

        # repeated 3-word opener ("template start")
        if len(ws) >= 3:
            tmpl = " ".join(w.lower() for w in ws[:3])
            c = template_counts[tmpl]
            if c >= 2:
                row["template_start"] = tmpl
                row["template_count"] = c
                spans["template"] = [
                    {"start": 0, "end": word_spans[2][1], "label": f"{tmpl} ({c}\u00d7)"}
                ]

        # repeated first word
        if wl:
            sc = start_counts[wl[0]]
            if sc >= 3:
                row["start_word_repeat"] = f"{wl[0]} ({sc}\u00d7)"

        # repeated 2-word closer ("epistrophe" - mirror of the opener check)
        if len(ws) >= 4:
            closer = " ".join(wl[-2:])
            c = closer_counts[closer]
            if c >= 2:
                row["epistrophe"] = closer
                row["epistrophe_count"] = c
                spans["epistrophe"] = [
                    {"start": word_spans[-2][0], "end": word_spans[-1][1],
                     "label": f"{closer} ({c}\u00d7)"}
                ]

        # POS-pattern repetition (needs spaCy)
        if spacy_docs:
            pat = " ".join(t.pos_ for t in spacy_docs[i] if not t.is_space)
            ratio = pos_counts[pat] / max(1, len(sentences))
            row["pos_pattern_ratio"] = round(ratio, 3)
            if ratio >= 0.15 and len(sentences) >= 4:
                row["pos_pattern_repeated"] = True
            row["dep_depth"] = _dep_depth(spacy_docs[i])
            clauses = [t for t in spacy_docs[i] if t.dep_ in CLAUSAL_DEPS]
            row["subordinate_clauses"] = len(clauses)
            if clauses:
                row["clause_types"] = dict(Counter(t.dep_ for t in clauses))

        # AI-flavoured terms (document-frequency thresholded)
        ai_spans = matcher.spans_for_sentence(s.text, term_counts)
        if ai_spans:
            row["ai_term_count"] = len(ai_spans)
            spans["ai_term"] = ai_spans

        row["_spans"] = spans
        sent_rows.append(row)

    doc["ngram_repeat_rate"] = (
        sum(1 for c in ngram_counts.values() if c > 1) / max(1, sum(ngram_counts.values()))
    )
    doc["template_start_rate"] = (
        sum(1 for c in template_counts.values() if c > 1) / max(1, len(template_counts))
    )
    doc["epistrophe_rate"] = (
        sum(1 for c in closer_counts.values() if c > 1) / max(1, len(closer_counts))
    )
    return {"doc": doc, "sentences": sent_rows}


class FeaturesOnlyDetector:
    """No verdict - just the feature layer (for pure line-editing sessions)."""

    name = "features"

    def __init__(self, **_kwargs):
        # device/model_path etc. are meaningless here; accepted and ignored so
        # shared detector plumbing can forward them without breaking.
        pass

    def detect(self, text: str, sentences: List[Sentence]):
        from .detectors.base import DetectionResult

        feats = extract_features(text, sentences)
        return DetectionResult(
            doc_score=float("nan"),
            sentence_scores=[float("nan")] * len(sentences),
            meta={"sentence_score_kind": "none", "features": feats},
        )
