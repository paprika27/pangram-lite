"""Load .tex/.md/.txt input and reduce it to clean prose.

One shared implementation. Previously the browser, the line editor and the
metrics script each had their own regex cleaner, so the three tools disagreed
about what the text even was (and the wordcloud script had a fifth variant).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Union

@dataclass
class Segment:
    name: str      # scene name or file stem
    text: str      # cleaned prose
    source: str    # file it came from


# --- LaTeX handling ---------------------------------------------------------
try:  # robust parser if available
    from pylatexenc.latex2text import LatexNodes2Text

    _L2T = LatexNodes2Text(keep_comments=False)
except Exception:  # pragma: no cover
    _L2T = None

LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*")
LATEX_SYM = re.compile(r"\\[^a-zA-Z\s]")
SCENE_RE = re.compile(r"\\scenename\{([^}]+)\}(.*?)\\scenebreak", re.DOTALL)


def latex_to_text(raw: str) -> str:
    if _L2T is not None:
        try:
            return _L2T.latex_to_text(raw)
        except Exception:
            pass
    raw = re.sub(r"%.*$", "", raw, flags=re.MULTILINE)  # comments
    raw = re.sub(
        r"\\begin\{(equation|align|figure|table)\*?\}.*?\\end\{\1\*?\}",
        " ", raw, flags=re.DOTALL,
    )
    raw = re.sub(r"\$[^$]*\$", " ", raw)  # inline math
    raw = LATEX_CMD.sub(" ", raw)
    raw = LATEX_SYM.sub(" ", raw)
    return raw


def tidy(text: str) -> str:
    """Normalise whitespace but PRESERVE paragraph breaks.

    (The old _squash collapsed everything to one line, which made a
    Hemingway-style flowing view impossible and threw away scene layout.)
    Single newlines inside a paragraph become spaces, like LaTeX treats them.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p)


def read_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_segments(path: Path, scenes: bool = True) -> List[Segment]:
    """One Segment per \\scenename{...}...\\scenebreak block (if present and
    scenes=True), else one Segment for the whole file."""
    raw = read_file(path)
    segs: List[Segment] = []
    if scenes:
        for m in SCENE_RE.finditer(raw):
            name, body = m.group(1).strip(), m.group(2)
            text = tidy(latex_to_text(body))
            if len(text) >= 40:
                segs.append(Segment(name=name, text=text, source=path.name))
    if not segs:  # fall back to whole file (also covers .md/.txt)
        text = tidy(latex_to_text(raw)) if path.suffix == ".tex" else tidy(raw)
        if text:
            segs.append(Segment(name=path.stem, text=text, source=path.name))
    return segs


def load_paths(paths: Iterable[Union[str, Path]], scenes: bool = True) -> List[Segment]:
    out: List[Segment] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out.extend(
                load_paths(
                    sorted(p.glob("*.tex")) + sorted(p.glob("*.md")) + sorted(p.glob("*.txt")),
                    scenes,
                )
            )
        elif p.suffix.lower() in {".tex", ".md", ".txt"} and p.is_file():
            out.extend(load_segments(p, scenes))
    return out
