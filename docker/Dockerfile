# Optional containerised deployment.
#
# Docker is NOT required — the normal installation (see README) works without
# it. This image is for users who prefer an isolated environment.
#
# This is a CPU image. For GPU support see docker/README.md.

# --- Stage 1: build the frontend ---------------------------------------
FROM node:22-slim AS frontend-build

WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: the application ------------------------------------------
FROM python:3.12-slim

# libgl/libglib are needed by OpenCV; the rest keeps the image small.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the CPU PyTorch build first so it is cached independently of the
# application requirements.
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY --from=frontend-build /build/dist ./frontend/dist

# Run as a non-root user. The bind-mounted data volume must be writable by it.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser

ENV PYTHONPATH=/app/backend \
    PYTHONUNBUFFERED=1 \
    DATA_ROOT=/app/data \
    HOST=0.0.0.0 \
    PORT=8000 \
    YOLO_OFFLINE=true

WORKDIR /app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/system/health || exit 1

# The built frontend is served by FastAPI at /, so one process serves both.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
