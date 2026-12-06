# Shared GPU Job Broker: the API, the tests and the report scripts in one small image.
# Semantic embeddings are left out (see requirements-embeddings.txt): retrieval uses char n-gram TF-IDF.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # The database lives outside the code, in a directory meant to be mounted as a volume.
    BROKER_DATABASE_URL=sqlite:////app/state/broker.db

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY data ./data
COPY scripts ./scripts
COPY tests ./tests
COPY reports ./reports
COPY pytest.ini .

RUN useradd --create-home broker && mkdir -p /app/state && chown -R broker /app/state /app/reports
USER broker

EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
