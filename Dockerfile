FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY migrations ./migrations
COPY eval ./eval

RUN pip install --upgrade pip && pip install ".[postgres]"

RUN useradd --create-home --shell /bin/bash mnemo && mkdir -p /app/data && chown -R mnemo:mnemo /app
USER mnemo

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)"

CMD ["sh", "-c", "exec uvicorn mnemo.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
