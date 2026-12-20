#!/usr/bin/env python
"""pangram_client — send .tex/.md segments to a running pangram-lite server.

Run this where your manuscript lives (e.g. in the aou folder) while pangram-lite
serves on the same machine (serve_academiccloud.bat). Splits .tex files into
\\scenename{...}...\\scenebreak segments (same rules as the server's CLI),
POSTs each to /api/analyze and assembles one combined report.

Usage:
  python pangram_client.py manuscript/*.tex --out report.json
  python pangram_client.py scenes --detector openai --advise --advice-mode grammar
  python pangram_client.py ch01.tex --advisor-model gemma-4-31b-it

Needs only: python 3.8+ (uses urllib; `requests` used if installed).
The server does the analysis; your text stays on your machine.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

SCENE_RE = re.compile(r"\\scenename\{([^}]+)\}(.*?)\\scenebreak", re.DOTALL)
LATEX_CMD = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*")
LATEX_SYM = re.compile(r"\\[^a-zA-Z\s]")


# --- LaTeX -> text (mirrors pangramlite.ingest; pylatexenc if available) -----
def latex_to_text(raw: str) -> str:
    try:
        from pylatexenc.latex2text import LatexNodes2Text

        return LatexNodes2Text(keep_comments=False).latex_to_text(raw)
    except Exception:
        pass
    raw = re.sub(r"%.*$", "", raw, flags=re.MULTILINE)
    raw = re.sub(
        r"\\begin\{(equation|align|figure|table)\*?\}.*?\\end\{\1\*?\}",
        " ", raw, flags=re.DOTALL,
    )
    raw = re.sub(r"\$[^$]*\$", " ", raw)
    raw = LATEX_CMD.sub(" ", raw)
    raw = LATEX_SYM.sub(" ", raw)
    return raw


def tidy(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p)


def collect_files(paths):
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out.extend(sorted(p.glob("*.tex")) + sorted(p.glob("*.md")) + sorted(p.glob("*.txt")))
        elif p.suffix.lower() in {".tex", ".md", ".txt"} and p.is_file():
            out.append(p)
    return out


def segments_from_file(path: Path, scenes: bool = True):
    raw = path.read_text(encoding="utf-8", errors="replace")
    segs = []
    if scenes and path.suffix.lower() == ".tex":
        for m in SCENE_RE.finditer(raw):
            text = tidy(latex_to_text(m.group(2)))
            if len(text) >= 40:
                segs.append({"name": m.group(1).strip(), "text": text})
    if not segs:
        text = tidy(latex_to_text(raw)) if path.suffix.lower() == ".tex" else tidy(raw)
        if text:
            segs.append({"name": path.stem, "text": text})
    return segs


# --- HTTP (requests if available, else stdlib) -------------------------------
def _post(url: str, payload: dict, timeout: int = 900):
    try:
        import requests

        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except ImportError:
        import urllib.request

        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help=".tex/.md/.txt files or folders")
    ap.add_argument("--url", default=os.environ.get("PANGRAMLITE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--detector", default="openai")
    ap.add_argument("--ai-threshold", type=int, default=2)
    ap.add_argument("--advise", action="store_true",
                    help="ask the server for line/grammar suggestions")
    ap.add_argument("--advice-mode", default="line", choices=["line", "grammar"])
    ap.add_argument("--api-model", default=None, help="override the server's detector model")
    ap.add_argument("--advisor-model", default=None, help="override the server's advisor model")
    ap.add_argument("--no-scenes", action="store_true", help="treat each file as one segment")
    ap.add_argument("--out", default=None, help="write combined report (.json, or .xlsx if pandas+openpyxl installed)")
    args = ap.parse_args()

    files = collect_files(args.paths)
    if not files:
        sys.exit("No readable .tex/.md/.txt input found.")
    url = args.url.rstrip("/") + "/api/analyze"

    segments, errors, advisor_meta = [], [], None
    total = sum(len(segments_from_file(f, not args.no_scenes)) for f in files)
    print(f"pangram_client: {len(files)} file(s) -> {total} segment(s) -> {url}")
    n_done = 0
    for f in files:
        for seg in segments_from_file(f, not args.no_scenes):
            n_done += 1
            print(f"  [{n_done}/{total}] {f.name} :: {seg['name']} "
                  f"({len(seg['text'].split())} words)…", flush=True)
            payload = {
                "text": seg["text"], "detector": args.detector,
                "ai_threshold": args.ai_threshold, "advise": args.advise,
                "advice_mode": args.advice_mode,
                "api_model": args.api_model, "advisor_model": args.advisor_model,
            }
            try:
                r = _post(url, payload)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                print(f"      FAILED {msg}")
                errors.append({"segment": f"{f.name}::{seg['name']}", "error": msg})
                continue
            body = (r.get("segments") or [{}])[0]
            if "error" in r:
                print(f"      server error: {r['error']}")
                errors.append({"segment": f"{f.name}::{seg['name']}", "error": r["error"]})
                continue
            segments.append({
                "name": seg["name"], "source": f.name, "text": seg["text"],
                "doc_score": body.get("doc_score"),
                "doc": body.get("doc", {}),
                "sentences": body.get("sentences", []),
            })
            meta = r.get("meta", {})
            if meta.get("advisor"):
                if advisor_meta is None:
                    advisor_meta = dict(meta["advisor"])
                else:
                    advisor_meta["n_flagged"] = advisor_meta.get("n_flagged", 0) + meta["advisor"].get("n_flagged", 0)
                    advisor_meta["n_suggestions"] = advisor_meta.get("n_suggestions", 0) + meta["advisor"].get("n_suggestions", 0)
            if meta.get("advisor_error"):
                print(f"      advise failed: {meta['advisor_error']}")
            score = body.get("doc_score")
            flagged = sum(1 for s in body.get("sentences", []) if s.get("reasons"))
            score_s = f"{score:.2f}" if isinstance(score, (int, float)) and score == score else "n/a"
            print(f"      doc score {score_s}, {flagged} flagged sentence(s)")
            time.sleep(0.3)  # be gentle with the local server

    report = {
        "meta": {
            "tool": "pangram_client", "detector": args.detector,
            "advice_mode": args.advice_mode if args.advise else None,
            "advisor": advisor_meta,
            "errors": errors,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "segments": segments,
    }

    if args.out:
        out = Path(args.out)
        if out.suffix == ".xlsx":
            try:
                import pandas as pd

                rows = [
                    {"file": s["source"], "scene": s["name"], "no": i + 1,
                     "text": s["text"], "score": st.get("score"),
                     "reasons": " | ".join(st.get("reasons", [])),
                     "advice": st.get("advice", "")}
                    for s in segments for i, st in enumerate(s["sentences"])
                ]
                docs = [{"file": s["source"], "scene": s["name"],
                         "doc_score": s["doc_score"], **s["doc"]} for s in segments]
                with pd.ExcelWriter(out, engine="openpyxl") as xw:
                    pd.DataFrame(rows).to_excel(xw, sheet_name="Sentences", index=False)
                    pd.DataFrame(docs).to_excel(xw, sheet_name="Documents", index=False)
                    pd.DataFrame([{k: str(v) for k, v in report["meta"].items()}]
                                 ).to_excel(xw, sheet_name="Meta", index=False)
            except ImportError:
                print("pandas/openpyxl not installed — writing .json instead")
                out = out.with_suffix(".json")
                out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                               encoding="utf-8")
        else:
            out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
        print(f"✓ wrote {out}")
    if errors:
        print(f"{len(errors)} segment(s) failed — see meta.errors in the report")


if __name__ == "__main__":
    main()
