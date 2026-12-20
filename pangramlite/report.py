"""Export: JSON (for the web UI) and Excel (one row per sentence + doc sheets)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

_SCALAR = (int, float, str, bool)


def to_json(path: Path, report: Dict) -> None:
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _sentence_rows(report: Dict) -> List[Dict]:
    rows = []
    for seg in report["segments"]:
        for s in seg.get("sentences", []):
            rows.append({
                "file": seg.get("source", ""),
                "scene": seg.get("name", ""),
                "no": s.get("i", 0) + 1,
                "text": s.get("text", ""),
                "score": s.get("score"),
                "reasons": " | ".join(s.get("reasons", [])),
                "advice": s.get("advice", ""),
                **{
                    k: v
                    for k, v in s.get("features", {}).items()
                    if isinstance(v, _SCALAR)
                },
            })
    return rows


def _doc_rows(report: Dict) -> List[Dict]:
    rows = []
    for seg in report["segments"]:
        d = seg.get("doc", {})
        rows.append({
            "file": seg.get("source", ""),
            "scene": seg.get("name", ""),
            "doc_score": seg.get("doc_score"),
            **{k: v for k, v in d.items() if isinstance(v, _SCALAR)},
        })
    return rows


def to_excel(path: Path, report: Dict) -> None:
    import pandas as pd

    path = Path(path)
    sentences = pd.DataFrame(_sentence_rows(report))
    docs = pd.DataFrame(_doc_rows(report))
    meta = pd.DataFrame([{k: str(v) for k, v in report["meta"].items()}])

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        sentences.to_excel(xw, sheet_name="Sentences", index=False)
        docs.to_excel(xw, sheet_name="Documents", index=False)
        meta.to_excel(xw, sheet_name="Meta", index=False)

    # freeze header row + sane column widths
    try:
        from openpyxl import load_workbook

        wb = load_workbook(path)
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max((len(str(c.value or "")) for c in col[:50]), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, width))
        wb.save(path)
    except Exception:
        pass
