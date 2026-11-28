FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt
# download the embedding model at build time, so the container needs no network to serve
ENV FASTEMBED_CACHE_PATH=/app/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')"
COPY serving/ serving/
COPY sql/ sql/
EXPOSE 8000
# 2 workers: each request is one indexed DB lookup, so the API is I/O-bound
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
