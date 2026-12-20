"""Sentence segmentation with character offsets - done ONCE and shared by
detectors, features and the web UI.

Previously each script re-split sentences differently (three different regex
splitters plus spaCy), so their outputs could not be joined and the browser
disagreed with the Excel sheets about where sentences even began.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Sentence:
    index: int
    text: str
    start: int  # char offset in the segment text
    end: int


_NLP = None


def _nlp():
    """Lazy spaCy load; returns False if unavailable (regex fallback kicks in).

    Model is PANGRAMLITE_SPACY_MODEL or en_core_web_sm. For German text install
    `python -m spacy download de_core_news_sm` and set PANGRAMLITE_SPACY_MODEL=de_core_news_sm.
    """
    global _NLP
    if _NLP is None:
        try:
            import spacy, os

            model = os.environ.get("PANGRAMLITE_SPACY_MODEL", "en_core_web_sm")
            _NLP = spacy.load(model, exclude=["ner", "lemmatizer"])
        except Exception:
            try:  # requested model missing? fall back to English
                import spacy

                _NLP = spacy.load("en_core_web_sm", exclude=["ner", "lemmatizer"])
            except Exception:
                _NLP = False
    return _NLP


_SENT_RE = re.compile(r"[^.!?]+[.!?]+[\"'\u201d\u2019)]*\s*|[^.!?]+$")


def split_sentences(text: str) -> List[Sentence]:
    nlp = _nlp()
    out: List[Sentence] = []
    if nlp:
        doc = nlp(text)
        for i, sent in enumerate(doc.sents):
            raw = text[sent.start_char : sent.end_char]
            stripped = raw.strip()
            if stripped:
                lead = len(raw) - len(raw.lstrip())
                out.append(Sentence(i, stripped, sent.start_char + lead, sent.end_char))
        return out

    # regex fallback (no spaCy)
    for i, m in enumerate(_SENT_RE.finditer(text)):
        raw = m.group(0)
        stripped = raw.strip()
        if stripped:
            lead = len(raw) - len(raw.lstrip())
            out.append(Sentence(i, stripped, m.start() + lead, m.end()))
    return out
