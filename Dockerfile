# ---------- 1. Build the React UI ----------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---------- 2. Python API that also serves the UI ----------
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    STATIC_DIR=/app/frontend/dist

# Set LEAN_MODE=1 at runtime on 512 MB hosts; spaCy is then never loaded.
# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements*.txt backend/
RUN pip install -r backend/requirements.txt

COPY backend/ backend/
COPY --from=web /web/dist frontend/dist

# Bake the ONNX embedding model into the image: zero download on cold start.
RUN cd backend && python -c "from app.embeddings import warmup; warmup()" \
 && chown -R user /app

USER user
WORKDIR /app/backend
EXPOSE 7860
# Single worker: each extra process would load the embedding model again.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
