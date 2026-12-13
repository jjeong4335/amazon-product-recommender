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
# 2 workers: each request is one indexed DB lookup, so the API is I/O-bound.
# Metrics from both workers are aggregated through this directory (prometheus_client multiprocess
# mode); it is emptied at every start so counters from a previous container run never leak in.
ENV PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus
CMD ["sh", "-c", "rm -rf \"$PROMETHEUS_MULTIPROC_DIR\" && mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\" && exec uvicorn serving.app:app --host 0.0.0.0 --port 8000 --workers 2"]
