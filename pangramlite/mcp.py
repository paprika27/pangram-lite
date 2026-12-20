"""MCP server: expose pangram-lite to coding agents.

The calling agent is itself an LLM, so this server deliberately does NOT
expose the rewrite-advisor: the agent reads the reasons and rewrites itself.
Everything runs in-process on your machine - text never leaves it.

Transports (see ``python -m pangramlite mcp --help``):

    stdio   - default; agents launch this process and speak JSON-RPC on
              stdin/stdout (Claude Desktop, most MCP clients)
    http    - streamable HTTP at http://HOST:PORT/mcp (remote agents, docker)

Stdio caveat: JSON-RPC owns stdout, so every pipeline call runs with stdout
redirected to stderr. Never print to stdout from pipeline code.

Tools:

    analyze_text          pasted text -> full report (verdict, metrics, reasons)
    analyze_files         .tex/.md/.txt files on this machine -> full report
    list_detectors        which backends exist + hardware requirements
    get_metrics_reference what every metric means, typical ranges for prose
    status                version, configured detector, optional-dep health
"""

from __future__ import annotations

import contextlib
import os
import sys
from typing import List, Optional

from . import __version__

try:  # SDK v2 (current): FastMCP was renamed MCPServer and the transport
    from mcp.server import MCPServer as _MCPServer  # options moved into run()
    _SDK_V2 = True
except ImportError:  # SDK v1.x: the classic fastmcp import path
    try:
        from mcp.server.fastmcp import FastMCP as _MCPServer

        _SDK_V2 = False
    except ImportError:
        sys.exit(
            "The MCP server needs the 'mcp' package:  pip install mcp  "
            "(Python >= 3.10)"
        )

from .server import _get_detector, _jsonable, _run

DETECTORS = ("roberta", "binoculars", "perplexity", "openai", "features")

mcp = _MCPServer("pangram-lite")


def _quiet(fn, *args, **kwargs):
    """Run pipeline code with stdout -> stderr (stdio transport owns stdout)."""
    with contextlib.redirect_stdout(sys.stderr):
        return fn(*args, **kwargs)


def _resolve_detector(detector: Optional[str]) -> str:
    return detector or os.environ.get("PANGRAMLITE_DETECTOR", "roberta")


def _brief(report: dict) -> dict:
    """Token-efficient shape: doc-level metrics + only sentences that carry
    signals (the agent can ask for the full report when it needs them)."""
    for seg in report.get("segments", []):
        seg["n_sentences_total"] = len(seg.get("sentences", []))
        seg["sentences"] = [s for s in seg.get("sentences", []) if s.get("reasons")]
        seg.pop("text", None)
    return report


# --- tools ------------------------------------------------------------------

@mcp.tool()
def analyze_text(
    text: str,
    detector: Optional[str] = None,
    ai_threshold: int = 2,
    semantic: bool = False,
    brief: bool = False,
) -> dict:
    """Analyze pasted text with pangram-lite and return the full report:
    doc_score (0..1, higher = more AI-like; None in features mode), doc-level
    metrics, and per-sentence reasons why something reads as AI-typical.
    detector: roberta | binoculars | perplexity | openai | features
    (default = server's configured detector). semantic=True adds the optional
    sentence-transformer coherence layer. brief=True returns only flagged
    sentences (cheaper for long texts). Text is cleaned of LaTeX markup
    automatically."""
    detector = _resolve_detector(detector)
    if detector not in DETECTORS:
        return {"error": f"unknown detector {detector!r}; one of {DETECTORS}"}
    if len(text.split()) < 10:
        return {"error": "provide at least ~10 words of text"}
    try:
        report = _quiet(
            _run, text, detector, ai_threshold,
            advise=False, advice_mode="line",
            api_model=None, advisor_model=None, semantic=semantic,
        )
        return _brief(report) if brief else report
    except Exception as e:  # model download failures, OOM, missing deps...
        return {"error": f"{type(e).__name__}: {e}"}


@mcp.tool()
def analyze_files(
    paths: List[str],
    detector: Optional[str] = None,
    ai_threshold: int = 2,
    semantic: bool = False,
    brief: bool = False,
    no_scenes: bool = False,
) -> dict:
    """Analyze .tex/.md/.txt files on this machine (paths relative to the
    server's working directory; directories are scanned). LaTeX scenes
    (\\scenename{...}...\\scenebreak) become one report segment each unless
    no_scenes=True. Returns the same report shape as analyze_text, one
    segment per scene/file."""
    from .cli import _analyze_segments
    from .ingest import load_paths
    from .segment import _nlp

    detector = _resolve_detector(detector)
    if detector not in DETECTORS:
        return {"error": f"unknown detector {detector!r}; one of {DETECTORS}"}
    try:
        segments = _quiet(load_paths, paths, scenes=not no_scenes)
        if not segments:
            return {"error": "no readable .tex/.md/.txt input found"}
        det = _quiet(_get_detector, detector)
        nlp = _quiet(_nlp)
        report = {
            "meta": {
                "tool": "pangram-lite", "version": __version__,
                "detector": det.name,
            },
            "segments": _quiet(
                _analyze_segments, segments, det, nlp, ai_threshold,
                semantic=semantic,
            ),
        }
        report = _jsonable(report)
        return _brief(report) if brief else report
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


@mcp.tool()
def list_detectors() -> dict:
    """Available detector backends with what each one needs (hardware,
    models, API keys) and how trustworthy its verdict is."""
    return {
        "detectors": [
            {
                "name": "roberta",
                "verdict": "p_ai in [0,1], higher = more AI-like",
                "needs": "torch + transformers; ~500 MB model, CPU is fine",
                "notes": "fast supervised classifier; default",
            },
            {
                "name": "binoculars",
                "verdict": "p_ai in [0,1], higher = more AI-like",
                "needs": "GPU + two HF causal LMs; falcon-7b pair ~28 GB VRAM, "
                         "Qwen2.5-0.5B pair ~2 GB (set "
                         "PANGRAMLITE_BINOCULARS_OBSERVER/_PERFORMER)",
                "notes": "strongest zero-shot; threshold calibrated on "
                         "document-level English prose - run eval on your "
                         "own data before trusting it",
            },
            {
                "name": "perplexity",
                "verdict": "p_ai is a weak proxy; sentence perplexity is the "
                           "real signal (lower = more predictable wording)",
                "needs": "local GGUF model via PANGRAMLITE_GGUF",
                "notes": "weak verdict but great per-sentence explanations",
            },
            {
                "name": "openai",
                "verdict": "p_ai in [0,1] from a logprob-based prompt",
                "needs": "PANGRAMLITE_API_BASE/KEY/MODEL (cloud or local "
                         "LM Studio / vLLM)",
                "notes": "no local GPU needed",
            },
            {
                "name": "features",
                "verdict": "None - no AI verdict",
                "needs": "nothing heavy (spaCy + optional textstat)",
                "notes": "pure stylistic feature layer for line-editing",
            },
        ],
        "configured_default": _resolve_detector(None),
    }


@mcp.tool()
def get_metrics_reference() -> dict:
    """Reference for every metric pangram-lite reports: what it measures,
    which direction is AI-typical, and typical ranges for literary prose.
    Call once, then interpret analyze_* output without re-reading this."""
    return {
        "conventions": {
            "doc_score": "0..1 detector verdict, higher = more AI-like; "
                         "null in features mode; a number is NOT proof - "
                         "always check the per-sentence reasons",
            "direction": "'higher' = larger values are AI-typical",
            "typical": "rough range for human literary prose",
        },
        "document_metrics": [
            {"name": "share_ai_leaning_sentences", "meaning":
                "share of sentences the detector scored >= 0.6",
             "direction": "higher", "typical": "0 - 0.3"},
            {"name": "mean_perplexity", "meaning":
                "mean per-sentence perplexity (perplexity/openai detectors)",
             "direction": "lower", "typical": "genre-dependent; only compare "
             "within a document"},
            {"name": "binoculars_score", "meaning": "raw Binoculars ratio; "
                "official AI threshold ~0.9013 (lower = more machine-like)",
             "direction": "lower", "typical": "0.85 - 1.1"},
            {"name": "mean_sentence_length", "meaning":
                "average words per sentence", "direction": "context",
             "typical": "12 - 25 (fiction), 18 - 35 (non-fiction)"},
            {"name": "burstiness", "meaning":
                "std-dev of sentence lengths; uniform rhythm is AI-typical",
             "direction": "lower", "typical": "4 - 9"},
            {"name": "avg_word_length", "meaning": "mean word length in chars",
             "direction": "higher", "typical": "4.2 - 5.2"},
            {"name": "ttr", "meaning": "type-token ratio (length-sensitive; "
                "compare only between texts of similar length)",
             "direction": "context", "typical": "0.35 - 0.55 for 500+ words"},
            {"name": "ai_term_hits", "meaning": "total AI-flavoured phrase "
                "hits (document-frequency thresholded by ai_threshold)",
             "direction": "higher", "typical": "0 - 2"},
            {"name": "ai_term_density_per_100w", "meaning":
                "AI-flavoured phrases per 100 words", "direction": "higher",
             "typical": "0 - 0.5"},
            {"name": "ngram_repeat_rate", "meaning": "share of repeated "
                "3-grams among all 3-grams", "direction": "higher",
             "typical": "0 - 0.03"},
            {"name": "template_start_rate", "meaning": "share of repeated "
                "3-word sentence openers", "direction": "higher",
             "typical": "0 - 0.05"},
            {"name": "epistrophe_rate", "meaning": "share of repeated 2-word "
                "sentence endings (>= 2x, sentences >= 4 words)",
             "direction": "higher", "typical": "0 - 0.04"},
        ],
        "sentence_features": [
            {"name": "score", "meaning": "detector score for this sentence "
                "(p_ai, or perplexity when the backend is perplexity/openai)",
             "direction": "see list_detectors"},
            {"name": "n_words", "meaning": "words in the sentence",
             "direction": "context"},
            {"name": "flesch_kincaid_grade", "meaning": "US school-grade "
                "reading level", "direction": "context", "typical":
                "6 - 12 for commercial fiction"},
            {"name": "flesch_reading_ease", "meaning": "0-100 readability, "
                "higher = easier", "direction": "context", "typical":
                "60 - 85 for fiction"},
            {"name": "lexical_diversity", "meaning": "root TTR "
                "(types/sqrt(tokens)) - length-fair vocabulary variety",
             "direction": "lower", "typical": "1.6 - 2.4"},
            {"name": "syllables_per_word", "meaning": "word complexity",
             "direction": "higher", "typical": "1.3 - 1.8"},
            {"name": "avg_word_length", "meaning": "chars per word",
             "direction": "higher", "typical": "4.0 - 5.5"},
            {"name": "dep_depth", "meaning": "dependency-tree depth (spaCy); "
                "deep = layered syntax", "direction": "higher",
             "typical": "3 - 7"},
            {"name": "subordinate_clauses", "meaning": "subordinate clauses "
                "(advcl/ccomp/xcomp/acl/relcl/csubj*); >= 3 is flagged as "
                "layered syntax", "direction": "higher", "typical": "0 - 2"},
            {"name": "clause_types", "meaning": "which clause types "
                "(non-scalar; JSON only)", "direction": "context"},
            {"name": "passive_count", "meaning": "passive-voice spans",
             "direction": "higher", "typical": "0 - 1"},
            {"name": "hedge_count", "meaning": "hedges (perhaps/arguably/...)",
             "direction": "higher", "typical": "0 (fiction)"},
            {"name": "modal_count", "meaning": "speculative modals "
                "(could/might/may/...); >= 2 flagged", "direction": "higher",
             "typical": "0 - 1"},
            {"name": "adverb_count", "meaning": "-ly adverbs (minus a "
                "whitelist)", "direction": "higher", "typical": "0 - 2"},
            {"name": "triad_count", "meaning": "rule-of-three lists",
             "direction": "higher", "typical": "0 - 1"},
            {"name": "polysyndeton_count", "meaning": "lists joined by "
                "repeated 'and/or/nor' (often fine, stylistic)",
             "direction": "context"},
            {"name": "asyndeton_count", "meaning": "lists without any "
                "conjunction", "direction": "context"},
            {"name": "punct_em_dash", "meaning": "em-dashes (--- or Unicode)",
             "direction": "higher", "typical": "0 - 1"},
            {"name": "punct_semicolon", "meaning": "semicolons",
             "direction": "higher", "typical": "0 - 1"},
            {"name": "punct_colon", "meaning": "colons", "direction":
                "higher", "typical": "0 - 1"},
            {"name": "ngram_repeat_count", "meaning": "3-grams repeated "
                "elsewhere in the document", "direction": "higher",
             "typical": "0 - 1"},
            {"name": "template_start", "meaning": "3-word opener shared with "
                "other sentences (with template_count)",
             "direction": "higher"},
            {"name": "start_word_repeat", "meaning": "first word used to open "
                ">= 3 sentences", "direction": "higher"},
            {"name": "epistrophe", "meaning": "2-word closer shared with "
                "other sentences (with epistrophe_count)",
             "direction": "higher"},
            {"name": "pos_pattern_ratio", "meaning": "share of sentences with "
                "the exact same POS sequence", "direction": "higher",
             "typical": "< 0.15"},
            {"name": "semantic_coherence", "meaning": "cosine similarity to "
                "the previous sentence (semantic layer only; low = topic "
                "jump)", "direction": "lower", "typical": "0.3 - 0.8"},
            {"name": "semantic_deviation", "meaning": "distance from the "
                "document's semantic centroid (semantic layer only; high = "
                "off-topic sentence)", "direction": "higher"},
        ],
    }


@mcp.tool()
def status() -> dict:
    """Server health: version, configured detector, which optional extras
    (spaCy model, torch, semantic layer) actually load. Call this first if
    analyze_* returned an error."""
    info = {
        "tool": "pangram-lite",
        "version": __version__,
        "default_detector": _resolve_detector(None),
        "detector_via_env": os.environ.get("PANGRAMLITE_DETECTOR"),
        "device_env": os.environ.get("PANGRAMLITE_DEVICE"),
        "gguf_env": os.environ.get("PANGRAMLITE_GGUF"),
        "binoculars_pair": [
            os.environ.get("PANGRAMLITE_BINOCULARS_OBSERVER"),
            os.environ.get("PANGRAMLITE_BINOCULARS_PERFORMER"),
        ],
        "api_base_env": os.environ.get("PANGRAMLITE_API_BASE"),
        "spacy_model": os.environ.get("PANGRAMLITE_SPACY_MODEL",
                                      "en_core_web_sm"),
    }
    try:
        from .segment import _nlp

        _quiet(_nlp)
        info["spacy_model_ok"] = True
    except Exception as e:
        info["spacy_model_ok"] = f"{type(e).__name__}: {e}"
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
    except Exception:
        info["torch"] = None
    try:
        import sentence_transformers  # noqa: F401

        info["semantic_layer"] = "available"
    except Exception:
        info["semantic_layer"] = "not installed (pip install sentence-transformers)"
    return info


# --- entrypoint -------------------------------------------------------------

def run_server(transport: str = "stdio", host: str = "127.0.0.1",
               port: int = 8001) -> None:
    if transport in ("http", "streamable-http"):
        if _SDK_V2:  # host/port are run() kwargs on the v2 SDK
            mcp.run(transport="streamable-http", host=host, port=port)
        else:  # v1 keeps them on the settings object
            mcp.settings.host = host
            mcp.settings.port = port
            mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
