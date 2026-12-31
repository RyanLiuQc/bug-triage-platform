FROM python:3.12-slim

WORKDIR /app

# Install uv for fast, deterministic lockfile installs
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY benchmarks ./benchmarks
COPY scripts ./scripts

RUN uv sync --frozen --no-dev

ENV TRIAGE_REPO_PATH=/app/benchmarks/sample_repo
ENV TRIAGE_DB_PATH=/app/data/triage.db

EXPOSE 8000

CMD [".venv/bin/uvicorn", "triage.api.server:build_live_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
