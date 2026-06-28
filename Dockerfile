FROM python:3.12-slim

WORKDIR /app

# Install uv for fast dependency install
RUN pip install --no-cache-dir uv

# Copy dependency manifests first for layer caching
COPY pyproject.toml uv.lock ./

# Install dependencies into the system environment
RUN uv pip install --system --no-cache .

# Copy the application code and prebuilt assets
COPY app.py ./
COPY nia/ ./nia/
COPY static/ ./static/
COPY qdrant_data/ ./qdrant_data/
COPY README.md ./

# HF Spaces expects the app on port 7860
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
