"""Command line interface.

    python -m pangramlite analyze sections/*.tex --detector binoculars --out report.xlsx
    python -m pangramlite analyze chapter.md --detector roberta --out report.json
    python -m pangramlite analyze sections/ --detector features            # no verdict, features only
    python -m pangramlite serve --detector roberta --port 8000             # web UI
    python -m pangramlite mcp --detector roberta                           # MCP server for coding agents
    python -m pangramlite eval labeled.jsonl --detector binoculars         # AUC on {text,label} JSONL
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__
from .detectors import build
from .explain import explain_segment
from .features import extract_features
from .ingest import load_paths
from .report import to_excel, to_json
from .segment import _nlp, split_sentences
from .semantic import attach_semantic


def _detector_kwargs(args) -> dict:
    kw = {}
    if getattr(args, "gguf", None):
        kw["model_path"] = args.gguf
    if getattr(args, "device", None):
        kw["device"] = args.device
    if getattr(args, "detector", "") == "openai":
        if getattr(args, "api_base", None):
            kw["base_url"] = args.api_base
        if getattr(args, "api_key", None):
            kw["api_key"] = args.api_key
        if getattr(args, "api_model", None):
            kw["model"] = args.api_model
    return kw


def _analyze_segments(segments, det, nlp, ai_threshold: int, semantic: bool = False):
    out = []
    for seg in segments:
        print(f"  \u2022 {seg.source} :: {seg.name} ({len(seg.text.split())} words)")
        sentences = split_sentences(seg.text)
        result = det.detect(seg.text, sentences)
        feats = extract_features(seg.text, sentences, ai_threshold=ai_threshold, nlp=nlp)
        if semantic:
            feats = attach_semantic(feats, sentences)
        explained = explain_segment(result, feats, sentences, det.name)
        out.append({
            "name": seg.name,
            "source": seg.source,
            "text": seg.text,
            "doc_score": result.doc_score,
            "doc": explained["doc"],
            "sentences": explained["sentences"],
        })
    return out


def _print_summary(report: dict) -> None:
    for seg in report["segments"]:
        d = seg["doc"]
        score = seg["doc_score"]
        score_s = f"{score:.2f}" if score == score else "n/a"
        print(f"\n== {seg['source']} :: {seg['name']} \u2014 doc score {score_s} ({d.get('detector')})")
        for k in ("mean_perplexity", "burstiness", "binoculars_score",
                  "share_ai_leaning_sentences", "ai_term_density_per_100w"):
            if k in d:
                print(f"   {k}: {d[k]}")
            elif k in (d.get("detector_meta") or {}):
                print(f"   {k}: {d['detector_meta'][k]}")
        if d.get("top_reasons"):
            print("   top signals: " + ", ".join(f"{k}\u00d7{v}" for k, v in d["top_reasons"].items()))
        flagged = [s for s in seg["sentences"] if s["reasons"]]
        print(f"   {len(flagged)}/{len(seg['sentences'])} sentences carry signals:")
        for s in flagged[:10]:
            text = s["text"][:110] + ("\u2026" if len(s["text"]) > 110 else "")
            print(f"   [{s['i'] + 1}] {' | '.join(s['reasons'])}")
            print(f"       {text}")


def cmd_analyze(args) -> None:
    segments = load_paths(args.paths, scenes=not args.no_scenes)
    if not segments:
        sys.exit("No readable .tex/.md/.txt input found.")
    print(f"pangram-lite {__version__}: {len(segments)} segment(s), detector={args.detector}")
    det = build(args.detector, **_detector_kwargs(args))
    nlp = _nlp()
    report = {
        "meta": {
            "tool": "pangram-lite",
            "version": __version__,
            "detector": det.name,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "segments": _analyze_segments(segments, det, nlp, args.ai_threshold,
                                      semantic=args.semantic),
    }
    if args.advise:
        from .advisor import advise_report

        print("  requesting rewrite suggestions for flagged sentences\u2026")
        advise_report(report, base_url=args.api_base, api_key=args.api_key,
                      model=args.api_model, advisor_model=args.advisor_model,
                      mode=args.advice_mode)
    if not args.out:
        _print_summary(report)
        return
    out = Path(args.out)
    if args.format == "json" or out.suffix == ".json":
        to_json(out, report)
    else:
        to_excel(out, report)
    print(f"\u2713 wrote {out}")


def cmd_serve(args) -> None:
    import uvicorn

    os.environ["PANGRAMLITE_DETECTOR"] = args.detector
    if args.gguf:
        os.environ["PANGRAMLITE_GGUF"] = args.gguf
    if args.device:
        os.environ["PANGRAMLITE_DEVICE"] = args.device
    if args.api_base:
        os.environ["PANGRAMLITE_API_BASE"] = args.api_base
    if args.api_key:
        os.environ["PANGRAMLITE_API_KEY"] = args.api_key
    if args.api_model:
        os.environ["PANGRAMLITE_API_MODEL"] = args.api_model
    uvicorn.run("pangramlite.server:app", host=args.host, port=args.port, reload=False)


def cmd_mcp(args) -> None:
    from .mcp import run_server

    os.environ["PANGRAMLITE_DETECTOR"] = args.detector
    if args.gguf:
        os.environ["PANGRAMLITE_GGUF"] = args.gguf
    if args.device:
        os.environ["PANGRAMLITE_DEVICE"] = args.device
    if args.api_base:
        os.environ["PANGRAMLITE_API_BASE"] = args.api_base
    if args.api_key:
        os.environ["PANGRAMLITE_API_KEY"] = args.api_key
    if args.api_model:
        os.environ["PANGRAMLITE_API_MODEL"] = args.api_model
    run_server(transport=args.transport, host=args.host, port=args.port)


def cmd_eval(args) -> None:
    """AUC + best-threshold accuracy on a JSONL of {"text": ..., "label": 0|1} (1 = AI)."""
    det = build(args.detector, **_detector_kwargs(args))
    scores, labels = [], []
    for line in Path(args.file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        r = det.detect(rec["text"], split_sentences(rec["text"]))
        scores.append(r.doc_score)
        labels.append(int(rec["label"]))
        print(f"  scored {len(scores)}\r", end="")
    print()

    n = len(scores)
    n_pos = sum(labels)
    if n < 2 or n_pos in (0, n):
        sys.exit("Need both classes in the JSONL to compute AUC.")

    pairs = sorted(zip(scores, labels))
    ranks = [0.0] * n  # average ranks with ties -> Mann-Whitney AUC
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    auc = (
        sum(r for (_, l), r in zip(pairs, ranks) if l == 1) - n_pos * (n_pos + 1) / 2
    ) / (n_pos * (n - n_pos))

    best_acc, best_t = 0.0, 0.5
    for t in sorted(set(scores)):
        acc = sum((s >= t) == (l == 1) for s, l in zip(scores, labels)) / n
        if acc > best_acc:
            best_acc, best_t = acc, t
    print(f"n={n}  AUC={auc:.3f}  best-accuracy={best_acc:.3f} at threshold {best_t:.3f}")
    print("If AUC is near 0.5 on YOUR data, do not trust this detector for your genre.")


def main() -> None:
    p = argparse.ArgumentParser(
        prog="pangramlite", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze .tex/.md/.txt files")
    a.add_argument("paths", nargs="+")
    a.add_argument("--detector", default="roberta",
                   choices=["roberta", "binoculars", "perplexity", "openai", "features"])
    a.add_argument("--out", default=None,
                   help="output file (.xlsx or .json); omit for a console summary")
    a.add_argument("--format", default=None, choices=["xlsx", "json"])
    a.add_argument("--no-scenes", action="store_true",
                   help="treat each file as one segment (skip \\scenename parsing)")
    a.add_argument("--ai-threshold", type=int, default=2,
                   help="min document frequency for AI-term highlights (default 2)")
    a.add_argument("--semantic", action="store_true",
                   help="semantic coherence/deviation via sentence-transformers "
                        "(optional dep; ~90 MB model downloads on first use)")
    a.add_argument("--gguf", default=None, help="GGUF model path for the perplexity backend")
    a.add_argument("--device", default=None, help="e.g. cuda / cpu / cuda:1")
    a.add_argument("--advise", action="store_true",
                   help="add LLM rewrite suggestions for flagged sentences (needs --api-*)")
    a.add_argument("--api-base", default=None,
                   help="OpenAI-compatible base URL, e.g. https://api.openai.com/v1")
    a.add_argument("--api-key", default=None, help="API token (or set PANGRAMLITE_API_KEY)")
    a.add_argument("--api-model", default=None,
                   help="model name for --advise / the openai detector")
    a.add_argument("--advisor-model", default=None,
                   help="model used only for --advise (overrides --api-model / PANGRAMLITE_ADVISOR_MODEL)")
    a.add_argument("--advice-mode", default="line", choices=["line", "grammar"],
                   help="line = rewrite/clarity suggestions; grammar = grammar errors only "
                        "(no spelling, no style - for a separate proofreading pass)")
    a.set_defaults(func=cmd_analyze)

    s = sub.add_parser("serve", help="run the local web UI")
    s.add_argument("--detector", default="roberta",
                   choices=["roberta", "binoculars", "perplexity", "openai", "features"])
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--gguf", default=None)
    s.add_argument("--device", default=None)
    s.add_argument("--api-base", default=None,
                   help="OpenAI-compatible base URL (or env PANGRAMLITE_API_BASE)")
    s.add_argument("--api-key", default=None, help="API token (or env PANGRAMLITE_API_KEY)")
    s.add_argument("--api-model", default=None,
                   help="model name (or env PANGRAMLITE_API_MODEL)")
    s.set_defaults(func=cmd_serve)

    m = sub.add_parser("mcp",
                       help="run the MCP server for coding agents "
                            "(stdio by default; agents launch this process)")
    m.add_argument("--transport", default="stdio",
                   choices=["stdio", "http"],
                   help="stdio = JSON-RPC on stdin/stdout (Claude Desktop & "
                        "most agents); http = streamable HTTP at /mcp "
                        "(remote agents, docker)")
    m.add_argument("--host", default="127.0.0.1", help="http transport only")
    m.add_argument("--port", type=int, default=8001, help="http transport only")
    m.add_argument("--detector", default="roberta",
                   choices=["roberta", "binoculars", "perplexity", "openai",
                            "features"])
    m.add_argument("--gguf", default=None)
    m.add_argument("--device", default=None)
    m.add_argument("--api-base", default=None)
    m.add_argument("--api-key", default=None)
    m.add_argument("--api-model", default=None)
    m.set_defaults(func=cmd_mcp)

    e = sub.add_parser("eval", help="AUC on a JSONL of {text, label}")
    e.add_argument("file")
    e.add_argument("--detector", default="roberta",
                   choices=["roberta", "binoculars", "perplexity", "openai"])
    e.add_argument("--gguf", default=None)
    e.add_argument("--device", default=None)
    e.set_defaults(func=cmd_eval)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
