"""Advisory LLM pass: concrete rewrite suggestions for flagged sentences.

Runs against any OpenAI-compatible chat endpoint (OpenAI, OpenRouter, LM
Studio, vLLM, ...). This is ADVICE, never evidence:

  * it only sees sentences the detector + features already flagged;
  * ONE batched call per report (the old line_editor made one call per
    sentence, which was slow and expensive);
  * temperature 0 and a plain system prompt (the old one asked the model to
    "always answer in rhymes. Today is Thursday").

Configure via args or environment:
  PANGRAMLITE_API_BASE / PANGRAMLITE_API_KEY / PANGRAMLITE_API_MODEL
  PANGRAMLITE_ADVISOR_MODEL  (optional; overrides the model used for advice only -
                              lets you pair a fast detector model with a stronger writer)
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

SYSTEM_PROMPT = (
    "You are a line editor. For each numbered sentence you receive, judge only "
    "grammar, clarity, concreteness and flow. Answer in the language of the "
    "sentence you are fixing. Reply ONLY with a JSON array: "
    '[{"i": <sentence number>, "suggestion": "<specific rewrite or fix>"}]. '
    "Omit sentences that are already fine. No commentary outside the JSON."
)

GRAMMAR_SYSTEM_PROMPT = (
    "You are a proofreader. For each numbered sentence, report only genuine "
    "grammar errors: subject-verb agreement, tense or aspect inconsistency, "
    "article misuse, pronoun case or agreement, wrong word order, dangling or "
    "misplaced modifiers, broken syntax. Do NOT fix spelling, punctuation "
    "style, word choice, or style in general. Preserve the author's voice: "
    "deliberate fragments, dialect and non-standard dialogue are NOT errors. "
    "If a sentence is grammatically correct, omit it. Answer in the language "
    "of the sentence you are fixing. Reply ONLY with a JSON array: "
    '[{"i": <sentence number>, "suggestion": "<minimal corrected version>"}]. '
    "No commentary outside the JSON."
)

PROMPTS = {"line": SYSTEM_PROMPT, "grammar": GRAMMAR_SYSTEM_PROMPT}

USER_TMPL = """Suggestions for the sentences below. Be specific and brief; keep the author's voice; do not flatter.

{numbered}
"""


def _chat(base_url: str, api_key: str, model: str, messages: List[Dict],
          timeout: int = 180) -> str:
    import requests

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    r = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json={"model": model, "messages": messages, "temperature": 0},
        headers=headers,
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _parse_suggestions(content: str) -> List[Dict]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-zA-Z]*\n?|```$", "", content).strip()
    m = re.search(r"\[.*\]", content, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def advise_report(
    report: Dict,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    advisor_model: Optional[str] = None,
    mode: str = "line",
    max_sentences: int = 40,
) -> None:
    """Attach 'advice' to flagged sentences in-place (report is mutated).

    mode: "line" (rewrite/clarity suggestions) or "grammar" (grammar errors only).
    """
    base_url = base_url or os.environ.get("PANGRAMLITE_API_BASE") or "https://api.openai.com/v1"
    api_key = api_key if api_key is not None else os.environ.get("PANGRAMLITE_API_KEY", "")
    model = advisor_model or model or os.environ.get("PANGRAMLITE_ADVISOR_MODEL") \
        or os.environ.get("PANGRAMLITE_API_MODEL") or "gpt-4o-mini"

    flagged = []
    for seg in report.get("segments", []):
        for s in seg.get("sentences", []):
            if s.get("reasons"):
                flagged.append(s)
    flagged = flagged[:max_sentences]
    if not flagged:
        return

    numbered = "\n".join(f"{n + 1}. {s['text']}" for n, s in enumerate(flagged))
    try:
        content = _chat(
            base_url, api_key, model,
            [
                {"role": "system", "content": PROMPTS.get(mode, SYSTEM_PROMPT)},
                {"role": "user", "content": USER_TMPL.format(numbered=numbered)},
            ],
        )
    except Exception as e:
        report["meta"]["advisor_error"] = f"{type(e).__name__}: {e}"
        return

    suggestions = {
        rec.get("i"): rec.get("suggestion", "")
        for rec in _parse_suggestions(content)
        if isinstance(rec, dict) and rec.get("i") is not None
    }
    for n, s in enumerate(flagged):
        tip = suggestions.get(n + 1)
        if tip:
            s["advice"] = tip
    report["meta"]["advisor"] = {
        "model": model,
        "api_base": base_url,
        "mode": mode,
        "n_flagged": len(flagged),
        "n_suggestions": len(suggestions),
    }
