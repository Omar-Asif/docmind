# Stage 1: build the static web UI
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

# Stage 2: API + models, serving the UI from the same origin
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/.cache/huggingface

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
RUN useradd --create-home --uid 1000 app && mkdir /app && chown app:app /app
USER app
WORKDIR /app

COPY --chown=app pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Bake the models in (~600 MB) so a cold start does not download them. This layer comes before
# the source code, so code changes do not repeat it. Skip with --build-arg PRELOAD_MODEL=0.
ARG PRELOAD_MODEL=1
RUN if [ "$PRELOAD_MODEL" = "1" ]; then \
      .venv/bin/python -c "from sentence_transformers import SentenceTransformer as S, CrossEncoder as C; S('intfloat/multilingual-e5-small'); C('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"; \
    fi

COPY --chown=app src ./src
COPY --chown=app data/sample ./data/sample
RUN uv sync --frozen --no-dev
COPY --from=web --chown=app /web/out ./web/out

# Created here so that a named volume mounted on it is writable by `app`
RUN mkdir -p data/index

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD [".venv/bin/python", "-c", "import os,urllib.request as u; u.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health\")"]
# PORT is set by Cloud Run and most other hosts
CMD ["sh", "-c", "exec .venv/bin/uvicorn docmind.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
