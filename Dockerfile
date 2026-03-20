# --- STAGE 1: BUILD ---
FROM python:3.10-slim AS builder

# Install build-time dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy entire project
COPY . .

# Build C++ and Python bindings
RUN mkdir build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && \
    make -j$(n_proc)

# --- STAGE 2: RUNTIME ---
FROM python:3.10-slim

WORKDIR /app

# Note: Python package should be installed for production
COPY --from=builder /app/build/aegis_tokenizer*.so /usr/local/lib/python3.10/site-packages/
# Copy Python wrapper and API code
COPY --from=builder /app/python_wrapper.py /app/
COPY --from=builder /app/api /app/api
# Pre-create data/models directories
RUN mkdir -p /app/data /app/models

# Install minimal runtime dependencies
RUN pip install --no-cache-dir -r /app/api/requirements.txt

# Environment configuration
ENV PYTHONPATH=/app
ENV MODEL_DIR=/app/models
EXPOSE 8000

# Metadata
LABEL maintainer="ML Infrastructure Team"
LABEL version="1.0.0"

# Startup
ENTRYPOINT ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
