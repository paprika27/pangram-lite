# pangram-lite in Docker.
#
#   CPU image (default):  docker build -t pangramlite .
#   GPU image (binoculars, semantic layer):
#                         docker build -t pangramlite:gpu --target gpu .
#
#   Web UI:   docker run --rm -p 8000:8000 pangramlite
#   MCP stdio (local agents):  docker run -i --rm pangramlite \
#                                python -m pangramlite mcp
#   MCP http  (remote agents): docker run --rm -p 8001:8001 pangramlite \
#                                python -m pangramlite mcp --transport http --host 0.0.0.0
#
# The CPU image bakes in the spaCy model + the roberta detector, so it runs
# fully offline. The GPU image downloads whichever binoculars pair you pick
# at first use - mount a volume at /data/hf to keep it.

# syntax=docker/dockerfile:1
ARG PYTHON=3.11

# ---------- common base: system + lite python deps ----------
FROM python:${PYTHON}-slim AS base
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf \
    TOKENIZERS_PARALLELISM=false
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-lite.txt ./
RUN pip install -r requirements-lite.txt "mcp>=1.2"
# spaCy model baked in: segmentation/POS features work offline
RUN python -m spacy download en_core_web_sm

# ---------- default target: CPU, roberta detector ready out of the box ----------
FROM base AS cpu
COPY requirements.txt ./
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install "transformers>=4.44" "accelerate>=0.33"
COPY pangramlite ./pangramlite
COPY data ./data
COPY web ./web
COPY README.md ./
# pre-download the roberta detector (~500 MB) so first analyze works offline
RUN python - <<'EOF'
from transformers import AutoModelForSequenceClassification, AutoTokenizer
name = "Hello-SimpleAI/chatgpt-detector-roberta"
AutoTokenizer.from_pretrained(name)
AutoModelForSequenceClassification.from_pretrained(name)
print("roberta detector cached")
EOF
ENV PANGRAMLITE_DEVICE=cpu
EXPOSE 8000
CMD ["python", "-m", "pangramlite", "serve", "--host", "0.0.0.0", "--port", "8000"]

# ---------- gpu target: CUDA torch for the binoculars backend ----------
# Needs NVIDIA driver >= 525 on the host + nvidia-container-toolkit.
# 8 GB VRAM: use the Qwen2.5-0.5B pair (~2 GB); 1.5B pair (~6 GB) also fits.
FROM base AS gpu
RUN pip install torch --index-url https://download.pytorch.org/whl/cu124 \
 && pip install "transformers>=4.44" "accelerate>=0.33" "sentence-transformers>=3.0"
COPY pangramlite ./pangramlite
COPY data ./data
COPY web ./web
COPY README.md ./
# reuse the roberta cache baked into the cpu target
COPY --from=cpu /data/hf /data/hf
ENV PANGRAMLITE_DEVICE=cuda \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 8000
CMD ["python", "-m", "pangramlite", "serve", "--host", "0.0.0.0", "--port", "8000"]
