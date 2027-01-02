FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Install system build essentials minimal layer
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight production backend deps by default.
# Pass --build-arg INSTALL_ML_HEAVY=true to add CPU-only PyTorch + Transformers (for Hugging Face Spaces 16GB RAM).
ARG INSTALL_ML_HEAVY=false
COPY backend/requirements.deploy.txt /app/backend/requirements.deploy.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements.deploy.txt
RUN if [ "$INSTALL_ML_HEAVY" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch>=2.5.0 && \
      pip install transformers>=4.42.0 safetensors>=0.4.5 huggingface-hub>=0.25.0; \
    fi

# Copy backend source
COPY backend /app/backend

# Ensure writable data directories (compatible with Hugging Face Spaces non-root UID 1000)
RUN mkdir -p /app/backend/data/raw /app/backend/data/cleaned /app/backend/data/cache /app/backend/data/models && \
    chmod -R 777 /app/backend/data

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
