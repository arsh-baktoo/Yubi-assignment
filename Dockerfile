# syntax=docker/dockerfile:1.7
FROM python:3.11.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

# Install pinned uv binary from official distroless image
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

# Copy dependency manifests first for deterministic layer caching
COPY pyproject.toml uv.lock requirements.lock ./

# Install strictly pinned runtime + test dependencies
RUN uv pip install --system --no-cache -r requirements.lock

# Copy application source and tests
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

# Run test verification at build time or runtime; default CMD runs full E2E pipeline
CMD ["python", "-m", "bond_engine.cli", "--run-all"]
