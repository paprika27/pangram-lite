"""Local API + static web UI.  Run:  python -m pangramlite serve

Everything stays on your machine: text is analysed in-process and never
leaves it (a real advantage over Pangram for unpublished manuscripts).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import __version__
from .detectors import build
from .explain import explain_segment
from .features import extract_features
from .ingest import latex_to_text, tidy
from .segment import _nlp, split_sentences

app = FastAPI(title="pangram-lite", version=__version__)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

_cache = {"key": None, "detector": None}


_models_cache = {"at": 0.0, "data": None}


def _get_detector(name: str, api_model: str | None = None):
    gguf = os.environ.get("PANGRAMLITE_GGUF")
    device = os.environ.get("PANGRAMLITE_DEVICE")
    api_base = os.environ.get("PANGRAMLITE_API_BASE")
    api_key = os.environ.get("PANGRAMLITE_API_KEY")
    api_model = api_model or os.environ.get("PANGRAMLITE_API_MODEL")
    key = (name, gguf, device, api_base, api_key, api_model)
    if _cache["key"] != key or _cache["detector"] is None:
        kw = {}
        if gguf:
            kw["model_path"] = gguf
        if device:
            kw["device"] = device
        if name == "openai":
            if api_base:
                kw["base_url"] = api_base
            if api_key:
                kw["api_key"] = api_key
            if api_model:
                kw["model"] = api_model
        _cache["detector"] = build(name, **kw)
        _cache["key"] = key
    return _cache["detector"]


class AnalyzeRequest(BaseModel):
    text: str
    detector: str = os.environ.get("PANGRAMLITE_DETECTOR", "roberta")
    ai_threshold: int = 2
    advise: bool = False
    advice_mode: str = "line"
    semantic: bool = False              # sentence-transformer coherence layer
    api_model: Optional[str] = None      # per-request override for the openai detector
    advisor_model: Optional[str] = None  # per-request override for --advise


def _jsonable(x):
    """NaN/Inf are not valid JSON and FastAPI's allow_nan=False would 500 on
    them (e.g. the features detector's missing scores) - emit null instead."""
    if isinstance(x, float):
        return x if (x == x and x != float("inf") and x != float("-inf")) else None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _run(text: str, detector_name: str, ai_threshold: int, advise: bool = False,
         advice_mode: str = "line", api_model: Optional[str] = None,
         advisor_model: Optional[str] = None, semantic: bool = False) -> dict:
    # clean LaTeX if it looks like LaTeX; tidy always (keeps paragraph breaks)
    if "\\begin{document}" in text or "\\scenename" in text or text.count("\\") > 5:
        text = tidy(latex_to_text(text))
    else:
        text = tidy(text)
    sentences = split_sentences(text)
    det = _get_detector(detector_name, api_model)
    result = det.detect(text, sentences)
    feats = extract_features(text, sentences, ai_threshold=ai_threshold, nlp=_nlp())
    if semantic:
        from .semantic import attach_semantic

        feats = attach_semantic(feats, sentences)
    explained = explain_segment(result, feats, sentences, det.name)
    report = {
        "meta": {
            "tool": "pangram-lite",
            "version": __version__,
            "detector": det.name,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "segments": [{
            "name": "input",
            "source": "pasted text",
            "text": text,
            "doc_score": result.doc_score,
            "doc": explained["doc"],
            "sentences": explained["sentences"],
        }],
    }
    if advise:
        from .advisor import advise_report

        advise_report(report, mode=advice_mode,
                      advisor_model=advisor_model or None)
    return _jsonable(report)


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    text = req.text.strip()
    if len(text.split()) < 10:
        return JSONResponse(
            {"error": "Please provide at least ~10 words of text."}, status_code=400
        )
    try:
        return _run(text, req.detector, req.ai_threshold, req.advise,
                    req.advice_mode, req.api_model, req.advisor_model, req.semantic)
    except Exception as e:  # model download failures, OOM, ...
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.get("/api/models")
def models():
    """List models from the configured OpenAI-compatible endpoint, with
    availability status, plus which models the server is configured to use.
    Cached for 5 minutes."""
    import time as _time

    base = os.environ.get("PANGRAMLITE_API_BASE")
    api_key = os.environ.get("PANGRAMLITE_API_KEY", "")
    if not base:
        return {"available": False, "reason": "no PANGRAMLITE_API_BASE configured",
                "models": [], "configured": {}}
    now = _time.time()
    if _models_cache["data"] is None or now - _models_cache["at"] > 300:
        try:
            import requests

            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = requests.get(f"{base.rstrip('/')}/models", headers=headers, timeout=20)
            r.raise_for_status()
            _models_cache["data"] = [
                {"id": m.get("id"), "name": m.get("name") or m.get("id"),
                 "status": m.get("status") or "ready"}
                for m in r.json().get("data", [])
            ]
            _models_cache["at"] = now
        except Exception as e:
            if _models_cache["data"] is None:
                return {"available": False, "reason": f"{type(e).__name__}: {e}",
                        "models": [], "configured": {}}
            _models_cache["at"] = now  # serve stale list, refresh again in 5 min
    return {
        "available": True,
        "models": _models_cache["data"],
        "configured": {
            "detector_model": os.environ.get("PANGRAMLITE_API_MODEL", ""),
            "advisor_model": os.environ.get("PANGRAMLITE_ADVISOR_MODEL", ""),
        },
        "fetched": _models_cache["at"],
    }


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/{asset:path}")
def asset(asset: str):
    p = (WEB_DIR / asset).resolve()
    if p.is_file() and str(p).startswith(str(WEB_DIR)):
        return FileResponse(p)
    return JSONResponse({"error": "not found"}, status_code=404)
