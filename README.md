# pangram-lite

[![CI](https://github.com/paprika27/pangram-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/paprika27/pangram-lite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Docker images](https://img.shields.io/badge/images-ghcr.io%20%2F%20cpu%20%7C%20gpu-blue)

An open, local, explainable analog of [Pangram](https://pangram.com) — the commercial
AI-text detector that returns per-sentence verdicts *and* reasons. Pangram itself is
closed; this project answers the same two questions with open parts:

1. **Whether** — does this text read as machine-generated? (pluggable detectors)
2. **Why exactly** — which sentences, and what about them? (statistical + style
   forensics, turned into per-sentence reasons)

Everything runs on your machine; the text never leaves it. And it is honest about
what it can't know: outputs are *signals*, not proof.

---

## How close do open options actually get to Pangram?

Short answer: **no single open project is Pangram.** The "whether" is well covered
at document level; the "why" is where open source is thin — and where this project
concentrates.

| Option | What it is | "Whether" | "Why" | Offline | Verdict vs Pangram |
|---|---|---|---|---|---|
| **Binoculars** (Hans et al., ICML 2024) | zero-shot: ratio of two LLMs' perplexities (`github.com/AHaq-Dhar/binoculars`) | strong, doc-level; sentence-level derivable | none — a score only | yes (2×7B ≈ 28 GB VRAM; smaller pairs OK) | **Closest open "whether"**; used as the SOTA open baseline in 2025–26 papers |
| **Fast-DetectGPT** (Bao et al., ICLR 2024) | zero-shot: conditional-probability curvature (`github.com/baoguangsheng/fast-detect-gpt`) | strong, doc-level | none | yes (GPU) | Close second; slower; reference implementation worth reusing |
| **DetectGPT** (2023) | perturbation curvature | dated | none | yes | Obsolete — slow and weaker than Fast-DetectGPT |
| **GLTR** (Gehrmann et al., 2019) | token-rank visualization | weak today | **token-level colors — the original "why" tool** | yes | Dated models, but the right *idea*; ancestor of the feature layer here |
| **Ghostbuster** (Verma et al., ACL 2024) | feature-based classifier + weak LLMs | doc-level, GPT-3-era | feature weights | partial | Dated; conceptually it *is* a `features.py` |
| **RoBERTa fine-tunes** (HC3, M4, desklib on HF) | supervised classifiers | fast; good in-domain, brittle out-of-domain | none (SHAP-able) | yes (CPU-ok) | Good cheap prior; must be validated per genre |
| **SeqXGPT** (EMNLP 2023) | supervised **sentence-level** detection from multi-model log-probs | native sentence scores | none | yes | The right granularity; needs a training pipeline |
| **RAID** (Dugan et al., ACL 2024) / **M4** (SemEval-2024 Task 8) | benchmarks + datasets (11 generators, adversarial attacks) | — | — | — | Not detectors — **how you find out if yours works** |
| 2025–26 research (SV-Detect, Triospect, HiDet, …) | robustness vs "humanizer" paraphrase attacks | improving | some | varies | Research code, not packaged tools |
| Pangram (commercial) | proprietary ensemble | per-sentence verdicts | per-sentence reasons | no | The target |

**The gap pangram-lite fills:** open detectors give you a number; open forensics
(GLTR-style) show you tokens; nobody ships "sentence 14 reads AI-ish *because* its
phrasing recurs, its opener is templated, and the detector scores it 0.81". That
explanation layer is exactly what the original artefacts were groping toward —
they just lacked a real detector, shared plumbing, and calibration.

---

## Quickstart

```bash
cd pangram-lite
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Web UI (easiest)

```bash
python -m pangramlite serve --detector roberta
# open http://127.0.0.1:8000  → paste text or drop a .txt/.md/.tex file → Analyze
```

You get: a document verdict card, per-sentence heat colours, reason chips under
each sentence ("AI-flavoured phrasing: 'delve into'", "same 3-word opener as 2
other sentences", "very predictable wording (perplexity 14 vs doc median 31)"),
toggleable highlight layers, a Hemingway-style **flow view** (continuous prose
with inline highlights — tick *flow view*), optional LLM **rewrite suggestions**
for flagged sentences, and JSON export. First analysis downloads the detector
model (~500 MB for roberta).

### Command line

```bash
# console summary, fast CPU-ok detector
python -m pangramlite analyze ../sections/ --detector roberta

# Excel report (Sentences / Documents / Meta sheets)
python -m pangramlite analyze ../sections/*.tex --detector roberta --out report.xlsx

# strongest zero-shot detector (needs GPU; downloads ~28 GB of weights)
python -m pangramlite analyze ../sections/*.tex --detector binoculars --out report.json

# your local GGUF (weak verdict, good explanations)
python -m pangramlite analyze ../sections/*.tex --detector perplexity \
    --gguf ../scripts/mistral-7b-v0.3-q5_k_m.gguf

# features only — pure line-editing mode, no verdict
python -m pangramlite analyze chapter.md --detector features

# add the optional semantic coherence layer (needs sentence-transformers)
python -m pangramlite analyze sections/ --detector roberta --semantic --out report.xlsx
```

`.tex` input is parsed for `\scenename{...}...\scenebreak` blocks (one report row
per scene, like the old scripts); `--no-scenes` treats each file as one segment.
LaTeX is cleaned with `pylatexenc` when installed (regex fallback otherwise).

### Calibrate before you trust it

```bash
python -m pangramlite eval labeled.jsonl --detector binoculars
# labeled.jsonl: one {"text": "...", "label": 0|1} per line  (1 = AI-generated)
```

Prints AUC and best-threshold accuracy **on your data**. If AUC ≈ 0.5 for your
genre, that detector is decoration, not evidence. Good labeled sources: slices of
[RAID](https://github.com/liamdugan/RAID) and
[M4](https://github.com/mbzuai-nlp/SemEval2024-Task8), plus — most honestly —
your own human drafts vs your own ChatGPT/LLM drafts of the same material.

---

## Use it from your agent (MCP)

pangram-lite ships an [MCP](https://modelcontextprotocol.io) server, so a coding
agent (Claude Desktop, Claude Code, Cursor, any MCP client) can analyze text
directly — no copy-pasting through the web UI. The agent is itself an LLM, so
the MCP tools deliberately **omit the rewrite-advisor**: the agent reads the
per-sentence reasons and does the advising itself.

```bash
pip install mcp        # only extra dependency (already in requirements.txt)
python -m pangramlite mcp --detector roberta
```

Tools the agent gets:

| tool | what it does |
| --- | --- |
| `analyze_text` | full report for pasted text: doc_score, metrics, per-sentence reasons; `brief=true` returns only flagged sentences |
| `analyze_files` | same for `.tex/.md/.txt` files/paths on the machine the server runs on (scene-splitting like the CLI) |
| `list_detectors` | backends, hardware needs, how much to trust each verdict |
| `get_metrics_reference` | every metric explained with typical prose ranges — call once, then interpret reports cheaply |
| `status` | version, configured detector, whether spaCy/torch/semantic extras load |

**Claude Desktop / local agents (stdio):** the agent launches the process
itself, e.g. in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "pangram-lite": {
      "command": "C:\\path\\to\\.venv\\Scripts\\python.exe",
      "args": ["-m", "pangramlite", "mcp", "--detector", "roberta"]
    }
  }
}
```

**Remote agents (HTTP):**

```bash
python -m pangramlite mcp --transport http --host 0.0.0.0 --port 8001
# agent connects to  http://your-server:8001/mcp
```

Env vars all work as usual (`PANGRAMLITE_DETECTOR`, `PANGRAMLITE_DEVICE`,
`PANGRAMLITE_API_*`, `PANGRAMLITE_BINOCULARS_OBSERVER/_PERFORMER`,
`PANGRAMLITE_SEMANTIC_MODEL`); CLI flags override them for that process.
Text stays on the machine running the MCP server.

---

## Cloud & local LLMs via OpenAI-compatible APIs

Two independent hooks, both configured with `--api-base`, `--api-key`,
`--api-model` (or the env vars `PANGRAMLITE_API_BASE` / `PANGRAMLITE_API_KEY` /
`PANGRAMLITE_API_MODEL`):

**1. The `openai` detector backend** — scores your text through any endpoint
that implements `/v1/completions` with `echo` + `logprobs`. It reads the
log-probabilities of *your* tokens — the same signal as the local GGUF backend,
just with the model running somewhere else:

```bash
# cloud (OpenAI base models support echo+logprobs)
export PANGRAMLITE_API_BASE=https://api.openai.com/v1
export PANGRAMLITE_API_KEY=sk-...
python -m pangramlite analyze chapter.md --detector openai --api-model gpt-3.5-turbo-instruct

# local OpenAI-compatible server instead (LM Studio, vLLM, llama.cpp server)
PANGRAMLITE_API_BASE=http://localhost:1234/v1 PANGRAMLITE_API_MODEL=mistral-7b-instruct-v0.3 \
  python -m pangramlite analyze sections/ --detector openai
```

Caveat: **chat** endpoints (`/v1/chat/completions`) cannot return log-probs for
your prompt tokens, so they cannot power this detector — an API limitation, not
an implementation one. Chat endpoints *can* power:

**2. Advisory mode (`--advise`)** — the fixed version of the old line_editor:
it sends only the sentences the detector + features flagged (one batched call,
temperature 0, JSON output) to any chat endpoint and attaches rewrite
suggestions to the report and UI:

```bash
python -m pangramlite analyze sections/*.tex --detector roberta --advise \
    --api-base https://api.openai.com/v1 --api-key sk-... --api-model gpt-4o-mini \
    --out report.xlsx
```

In the web UI: pick the *openai-compatible API* detector (configured via env or
`serve --api-*`) and tick *rewrite suggestions*.

### Verified setup: GWDG academiccloud (`chat-ai.academiccloud.de`)

This endpoint (vLLM-backed, OpenAI-compatible) supports **both** hooks —
including `/v1/completions` with `echo` + `logprobs`, which most chat hosts
don't offer. One token therefore powers the `openai` detector *and* `--advise`:

```bash
export PANGRAMLITE_API_BASE=https://chat-ai.academiccloud.de/v1
export PANGRAMLITE_API_KEY=<your-token>
export PANGRAMLITE_API_MODEL=qwen3-30b-a3b-instruct-2507      # detector: fast echo+logprobs
export PANGRAMLITE_ADVISOR_MODEL=deepseek-v4-flash-0731       # advice: better writer (optional)
python -m pangramlite analyze sections/ --detector openai --advise --out report.xlsx
```

Model notes (tested 2026-12): `qwen3-30b-a3b-instruct-2507` is the best
detector (echo+logprobs in ~0.2 s); for advice, `mistral-large-4-1t-a52b` gave
the best rewrites (~40 s, one batched call), `deepseek-v4-flash-0731` a fast
middle ground, `gemma-4-31b-it` the quickest (its ```json fences are parsed
fine). `glm-5.3` / `qwen3.5-397b-a17b` were overloaded at test time;
`eurollm-22b-instruct-2512` declines to edit (returns `[]`);
`deepseek-v4.1-flash-1017` is listed but not routable. Re-check with
`GET /v1/models` — the fleet changes often.

**German text:** install `python -m spacy download de_core_news_sm` and set
`PANGRAMLITE_SPACY_MODEL=de_core_news_sm` (sentence splitting + POS features
switch to German); `data/ai_terms.json` now also contains German LLM boilerplate
("es ist wichtig zu beachten", "darüber hinaus", "wegweisend", …).

### Grammar-only proofreading pass (`--advice-mode grammar`)

For a separate grammar check (no spelling, no style — leave those to your human
editor), the advisor has a second prompt tuned to report *only* genuine grammar
errors and to leave deliberate fragments/dialect alone (fiction-safe):

```bash
python -m pangramlite analyze scenes/*.tex --detector openai --advise \
    --advice-mode grammar --advisor-model gemma-4-31b-it --out report.xlsx
```

In the web UI: tick *rewrite suggestions* + *grammar only*. `gemma-4-31b-it`
benchmarked best (2–4 s, zero false positives on correct sentences and
deliberate fragments, English + German); `meta-llama-3.1-8b-instruct` is the
smallest but false-flags fiction fragments. Temperature is fixed at 0.

### Model selection with availability check (UI + `/api/models`)

The web UI shows a model dropdown next to the detector (when *openai-compatible
API* is selected) and next to the advice options. `GET /api/models` lists the
endpoint's fleet with its own availability status (models the host reports as
busy are shown greyed out), caches for 5 minutes, and preselects the
server-configured model (`PANGRAMLITE_API_MODEL` / `PANGRAMLITE_ADVISOR_MODEL`),
falling back to the first available one. A model picked per request overrides
the server default for that analysis only.

### Analyzing a manuscript on another machine (`pangram_client.py`)

Run the server where the API config lives (`serve_academiccloud.bat`), then —
from the folder holding the manuscript, on the same machine:

```bash
python pangram_client.py manuscript/*.tex --out report.json
python pangram_client.py scenes --detector openai --advise --advice-mode grammar
```

It splits `\scenename{...}...\scenebreak` blocks (same rules as the CLI),
cleans LaTeX, POSTs each segment to `/api/analyze` and assembles one combined
report (JSON, or Excel if pandas is installed). Needs only Python 3.8+ on the
client side. Text stays on your machine.

---

## Docker (server deployment)

### Prebuilt images from GHCR (recommended)

CI builds and publishes both variants on every push to `main` and every
`v*` tag — no local build needed:

```bash
docker pull ghcr.io/paprika27/pangram-lite:latest        # CPU (~2 GB): web UI + MCP + roberta, offline
docker pull ghcr.io/paprika27/pangram-lite:latest-gpu    # CUDA torch + sentence-transformers (binoculars, semantic)

docker pull ghcr.io/paprika27/pangram-lite:1.0.0         # release tags are kept too
```

(For a **private** repo, log the server in first: create a token with
`read:packages`, then `docker login ghcr.io -u YOUR_USER -p <token>`.)

> **First-publish step:** GHCR creates the package as **private** even for
> public repos. After the first CI run, open
> `https://github.com/users/paprika27/packages/container/pangram-lite/settings`
> once, *link* it to this repository and set visibility to *public* — after
> that `docker pull` works anonymously on any server.

What CI covers: syntax check + a features-mode pipeline run (JSON/Excel
round-trip) + an MCP stdio handshake on plain Python, then the CPU image is
built and smoke-tested in-container (web UI served, `/api/analyze` with the
`features` and `roberta` detectors, MCP `initialize` + `tools/list` over
stdio) before anything is published. PRs build and smoke-test without pushing.

### Building locally instead

Images are multi-stage; both bake in the spaCy model so features always work:

```bash
# CPU image (~2 GB): web UI + MCP + features/openai detectors + roberta, fully offline
docker build -t pangramlite .

# GPU image (CUDA torch + sentence-transformers): for the binoculars backend
docker build -t pangramlite:gpu --target gpu .
```

**Web UI + MCP together** — see `docker-compose.yml`:

```bash
docker compose up -d                   # web UI at :8000 (detector from .env, or roberta)
docker compose --profile mcp up -d     # + MCP over HTTP at :8001/mcp
docker compose --profile gpu build     # one-time: build the CUDA image
docker compose --profile gpu up -d     # binoculars with the Qwen2.5-0.5B pair
```

**MCP from a local agent through docker** (no install on the host beyond docker):

```json
{
  "mcpServers": {
    "pangram-lite": {
      "command": "docker",
      "args": ["run", "-i", "--rm",
               "-v", "C:/manuscripts:/data/manuscripts:ro",
               "pangramlite:latest",
               "python", "-m", "pangramlite", "mcp"]
    }
  }
}
```

(`-i` without `-t` — stdio transport talks JSON-RPC on stdin/stdout.)

**Sizing for an 8 GB VRAM / 48 GB RAM server:**

| setup | VRAM | notes |
| --- | --- | --- |
| `roberta` (default CPU image) | 0 (CPU) | the safe default; RAM ~2 GB |
| `openai` detector → local LM Studio/vLLM | 0 here | VRAM is the LLM server's problem; point `PANGRAMLITE_API_BASE` at it |
| `binoculars` + Qwen2.5-0.5B pair | ~2 GB | good zero-shot accuracy, fits 8 GB easily |
| `binoculars` + Qwen2.5-1.5B pair | ~6 GB | fits, but leave headroom for the OS |
| `binoculars` + falcon-7b pair | ~28 GB | **does not fit** 8 GB |

The GPU image defaults to `PANGRAMLITE_DEVICE=cuda`; the Qwen pair (~2 GB total)
downloads on first use into the `hf-cache` volume. 48 GB RAM is far more than
any of these need — you could even run the falcon pair on CPU there, slowly.

Useful env vars inside the container (all optional):
`PANGRAMLITE_DETECTOR`, `PANGRAMLITE_DEVICE`, `PANGRAMLITE_GGUF`,
`PANGRAMLITE_SPACY_MODEL`, `PANGRAMLITE_SEMANTIC_MODEL`,
`PANGRAMLITE_ROBERTA_MODEL`, `PANGRAMLITE_BINOCULARS_OBSERVER`,
`PANGRAMLITE_BINOCULARS_PERFORMER`, `PANGRAMLITE_API_BASE/KEY/MODEL`,
`PANGRAMLITE_ADVISOR_MODEL`, `HF_HOME` (defaults to `/data/hf` in the image).

Both compose files load a **`.env`** file from the repo root and pass it into
the container, so all of the above (detector, binoculars pair, API credentials)
is configured in one place — gitignored, template committed as `.env.example`:

```bash
cp .env.example .env && chmod 600 .env   # then edit: key, detector, models
```

`IMAGE_TAG` in `.env` also works as a compose variable (so you can pin
`IMAGE_TAG=1.0.0-gpu` instead of passing it per command).

### Server deployment with Traefik (`docker-compose.server.yml`)

Two containers from the same image, both configured by the single `.env`:
the **web UI** at the root host (port 8000) and the **MCP endpoint** for
agents under `/mcp` (port 8001), GPU passed through, models persisted in a
shared volume. Edit the `image:` lines and the `Host(...)` rules, then:

```bash
docker network create proxy        # if Traefik doesn't share one with this name yet
IMAGE_TAG=latest-gpu docker compose -f docker-compose.server.yml up -d
```

Agent configuration (streamable HTTP, no local install):

```json
{
  "mcpServers": {
    "pangram-lite": {
      "url": "https://pangram.example.com/mcp"
    }
  }
}
```

The compose file ships commented labels for basic-auth on the web UI and for
exposing MCP on its own subdomain. Note the web UI and `/mcp` are then
reachable by anyone who can resolve the hostname — the basic-auth middleware
(and/or Traefik IP allowlists) is worth switching on for a public server.

---

## What it measures

**Detectors** (the "whether", pluggable via `pangramlite/detectors/`):

| backend | needs | strength | caveat |
|---|---|---|---|
| `binoculars` | 2 HF causal LMs (default falcon-7b pair; `Qwen2.5-0.5B` pair works on ~2 GB) | best open zero-shot | official threshold is doc-level; per-sentence scores are indicative — calibrate |
| `roberta` | ~500 MB classifier | fast, CPU-ok | in-domain (HC3 QA text); brittle out-of-domain |
| `perplexity` | a GGUF model via llama-cpp-python | great explanations (per-sentence predictability, burstiness) | weak verdict — modern LLM text isn't uniformly low-perplexity |
| `features` | nothing | pure line-editing | no verdict at all |
| `openai` | any OpenAI-compatible API with `/v1/completions` echo+logprobs (vLLM, LM Studio, llama.cpp server, OpenAI base models) | cloud-scale perplexity + burstiness | chat endpoints can't return prompt logprobs — use them for `--advise` instead |

Note on transformers ≥ 5: cached remote-code falcon weights break (`PreTrainedModel.get_head_mask` was
removed); pangram-lite patches the loaded models automatically, so `binoculars` keeps working. The
Qwen2.5 pairs avoid the issue entirely and need far less VRAM.

**Features** (the "why", `pangramlite/features.py`): per-sentence perplexity,
passive voice (incl. irregular participles), hedging, modal (speculative)
verbs, -ly adverbs (whitelisted), rule-of-three lists, asyndeton and
polysyndeton, repeated 3-grams, repeated 3-word openers, repeated first words,
repeated 2-word sentence closers (epistrophe), POS-pattern repetition,
dependency depth, subordinate-clause counts, sentence-length outliers,
punctuation profile, readability (Flesch Reading Ease + Flesch-Kincaid grade),
avg word length, per-sentence lexical diversity (root TTR), and AI-flavoured
terms from `data/ai_terms.json` (751 phrases harvested from your old JS, now
thresholded on **document** frequency). Document-level: burstiness, type–token
ratio, avg word length, n-gram and template-start repetition rates, epistrophe
rate, AI-term density.

**Semantic layer** (optional, `pangramlite/semantic.py`, `--semantic` or the UI
checkbox): consecutive-sentence cosine similarity with a sentence-transformer
model — per-sentence `semantic_coherence` (vs the previous sentence) and
`semantic_deviation` (vs the document centroid), plus doc-level mean/min/std
coherence and mean deviation ("meaning burstiness"). Unusually uniform
coherence is one of the strongest AI signals; needs `pip install
sentence-transformers` (~90 MB model downloads on first use, cached locally;
set `PANGRAMLITE_SEMANTIC_MODEL` for a multilingual model). Without the
dependency, nothing is computed and nothing breaks.

The web UI adds a **metrics board** above the text view: a per-sentence score
timeline (click a bar to jump to that sentence), doc-level metric cards with
typical-prose reference bands and ▲/▼ direction badges, a distribution
explorer (histogram of any sentence-level metric), hover explanations for
every metric, and a collapsible "Reading the scores" full reference.

**Explanations** (`pangramlite/explain.py`): rules that combine detector scores
and feature triggers into ≤4 prioritised, categorised reasons per sentence, plus
a document summary (share of AI-leaning sentences, top signals). Deliberately
transparent and tweakable — edit the rules to match your judgement.

---

## Making it more useful (ranked)

1. **Calibrate (the `eval` command).** Run every backend over a few hundred
   labeled pairs from *your* genre. Ten minutes of work converts "interesting
   numbers" into "known error rates". RAID/M4 give you the pairs for free.
2. **Reference-corpus z-scores.** Absolute thresholds ("burstiness < 8") are
   guesses. Z-score every feature against a corpus of *your own known-human
   text* so "why" statements become comparative: "2.3σ more templated openers
   than your human baseline".
3. **GLTR-style token view.** The single best "why" visual: colour each token by
   its rank under the scoring model (top-10 green, top-100 yellow, top-1000 red,
   tail purple). ~40 lines on top of the perplexity backend; machine text glows
   green, human text speckles.
4. **Advisory LLM mode — built in.** `--advise` sends only the flagged sentences
   to any OpenAI-compatible chat endpoint (temperature 0, one batched call, JSON
   output) and attaches rewrite suggestions to the report and UI. Advice, never
   evidence.
5. **Sentence-level training.** If per-sentence scores matter, train a small
   head SeqXGPT-style on M4 (features = per-model log-prob lists). A weekend
   project that beats heuristic sentence mapping.
6. **Sliding windows** in the Binoculars backend for texts > 1024 tokens
   (currently truncated, flagged in `meta.truncated`).

## Limitations & ethics

- **False positives are real.** RAID shows every detector degrades under
  paraphrase; non-native English writing is disproportionately flagged
  (Liang et al., 2023). Never treat output as accusation — this tool is for
  *self-review* of drafts, not policing.
- Detectors age: each new model family shifts the distribution; re-calibrate.
- The feature layer detects *typical LLM texture*, not truth or authorship.
  Heavily edited AI text and polished human text converge.

## Layout

```
pangram-lite/
├── requirements.txt
├── data/ai_terms.json            # 751 AI-flavoured terms (from your JS, now data)
├── web/index.html                # self-contained UI (paste/drop → heat + reasons)
└── pangramlite/
    ├── ingest.py                 # .tex/.md/.txt → clean segments (one shared cleaner)
    ├── segment.py                # sentence splitting with char offsets (done once)
    ├── detectors/                # base + binoculars + roberta + perplexity + openai
    │   └── ppl_common.py         # shared token→sentence perplexity plumbing
    ├── features.py               # the "why" layer (doc-context features + spans)
    ├── semantic.py               # optional semantic coherence layer (--semantic)
    ├── explain.py                # scores + features → per-sentence reasons
    ├── advisor.py                # optional LLM rewrite suggestions (--advise)
    ├── report.py                 # JSON / Excel export
    ├── cli.py                    # analyze | serve | mcp | eval
    ├── mcp.py                    # MCP server for coding agents (stdio / HTTP)
    └── server.py                 # FastAPI: /api/analyze + static UI
```

Also: `Dockerfile` + `docker-compose.yml` (build from source) +
`docker-compose.server.yml` (pull prebuilt images, GPU + Traefik),
`.dockerignore`, `.env.example` (template for the gitignored `.env`),
`serve_academiccloud.sh.example` (personal-launcher template;
copy to `serve_academiccloud.sh` and add your token — the real file is
gitignored).

---

## License

[MIT](LICENSE). The detector model weights (RoBERTa checkpoint, Qwen /
falcon pairs, spaCy models, MiniLM) keep their own licenses and are
downloaded from Hugging Face at runtime — check them if you redistribute
images or models commercially.
