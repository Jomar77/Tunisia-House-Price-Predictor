# python:3.12-slim pinned by digest (#17). To bump: docker buildx imagetools inspect python:3.12-slim
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY backend/ ./backend/
COPY artifacts/ ./artifacts/
RUN useradd -u 10001 -m app && chown -R app:app /app
USER 10001
EXPOSE 8000
# Readiness, not liveness: /api/v1/health answers 200 only once the model is loaded.
# Standard library only, so the slim image needs no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT', '8000') + '/api/v1/health', timeout=3)"
CMD ["sh", "-c", "python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
