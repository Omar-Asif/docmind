FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/.cache/huggingface

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data/sample ./data/sample
RUN uv sync --frozen --no-dev

# Optionally bake the embedding + reranker models into the image: --build-arg PRELOAD_MODEL=1
ARG PRELOAD_MODEL=0
RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      uv run --no-dev python -c "from sentence_transformers import SentenceTransformer as S, CrossEncoder as C; S('intfloat/multilingual-e5-small'); C('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"; \
    fi

EXPOSE 8000
CMD ["uv", "run", "--no-dev", "uvicorn", "docmind.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
