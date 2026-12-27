FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# git: the API clones target repos by URL
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY common/ common/
COPY analyzer/ analyzer/
COPY ingestion/ ingestion/
COPY agent/ agent/
COPY api/ api/
COPY eval/ eval/
COPY tests/fixtures/agent_osv/ tests/fixtures/agent_osv/

# Never run a tool that parses untrusted repos as root
RUN useradd --create-home --uid 10001 scanner && mkdir -p /models && chown scanner /models
USER scanner

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
