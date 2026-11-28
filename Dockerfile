FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY serving/ serving/
COPY sql/ sql/
EXPOSE 8000
# 2 workers: each request is one indexed DB lookup, so the API is I/O-bound
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
