FROM ghcr.io/astral-sh/uv:0.13.12 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy FASTEMBED_CACHE_PATH=/opt/models PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
# The embedding model is part of the image, so containers start without downloading anything.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" && chmod -R a+rX /opt/models
COPY README.md* ./
COPY src src
COPY kb kb
COPY data data
COPY prompts prompts
RUN uv sync --frozen --no-dev && useradd --system app
ENV HF_HUB_OFFLINE=1 HOST=0.0.0.0 LANGSMITH_TRACING=false
USER app
