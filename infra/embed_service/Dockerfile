# =============================================================================
# ARM64 CUDA 13.0 Embedding + Reranking Microservice for Jetson AGX Thor
# Serves BAAI/bge-m3 (/v1/embeddings) & BAAI/bge-reranker-v2-m3 (/v1/rerank)
# Hardened: version-pinned CUDA base image, non-root `embedder` runtime user.
# =============================================================================
FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/bin:${PATH}" \
    HF_HOME=/home/embedder/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        curl \
        ca-certificates \
        libgomp1 \
        libnuma1 \
        libatomic1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

RUN uv venv --python 3.12 "${VIRTUAL_ENV}" \
    && uv pip install --python "${VIRTUAL_ENV}/bin/python" \
        --index-url https://download.pytorch.org/whl/cu130 \
        torch \
    && uv pip install --python "${VIRTUAL_ENV}/bin/python" \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.32" \
        "pydantic>=2.9" \
        "sentence-transformers>=3.3" \
        "transformers>=4.46" \
        einops

RUN useradd --create-home --shell /usr/sbin/nologin --uid 10003 embedder \
    && mkdir -p /app /home/embedder/.cache/huggingface \
    && chown -R embedder:embedder /app /home/embedder

WORKDIR /app
COPY --chown=embedder:embedder app.py /app/app.py

USER embedder
EXPOSE 8002

# Published exclusively to 127.0.0.1:8002 via Docker Compose port mapping.
CMD ["sh", "-c", "uvicorn app:app --host ${EMBED_HOST:-0.0.0.0} --port ${EMBED_PORT:-8002}"]
