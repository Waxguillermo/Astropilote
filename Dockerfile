FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install Python dependencies first (cached Docker layer, zero PyTorch, ~245 MB)
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Pre-build OpenNGC catalog (13,372 DSOs) + SQLite WAL/FTS5 & BM25 index
RUN mkdir -p data/raw data/processed data/index data/cache && \
    uv run --no-dev python -m astropilote.ingest.run_ingest --offline-fallback && \
    uv run --no-dev python -m astropilote.index.build_index

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["uv", "run", "--no-dev", "uvicorn", "astropilote.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
