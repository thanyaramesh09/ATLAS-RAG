FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag ./rag
COPY scripts ./scripts
COPY sample_docs ./sample_docs
COPY evaluation ./evaluation
RUN mkdir -p /app/data
EXPOSE 8000
CMD ["uvicorn","rag.api:app","--host","0.0.0.0","--port","8000"]
