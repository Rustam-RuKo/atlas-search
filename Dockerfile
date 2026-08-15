# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements.txt \
    && useradd --create-home atlas \
    && mkdir -p /app/snapshots \
    && chown atlas:atlas /app/snapshots

COPY pyproject.toml README.md ./
COPY atlas_search ./atlas_search
COPY data ./data

USER atlas

EXPOSE 8000

CMD ["uvicorn", "atlas_search.api:app", "--host", "0.0.0.0", "--port", "8000"]
