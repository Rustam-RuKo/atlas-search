FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY atlas_search ./atlas_search
COPY data ./data

RUN python -m pip install --no-cache-dir ".[api,production]" \
    && useradd --create-home atlas \
    && mkdir -p /app/snapshots \
    && chown atlas:atlas /app/snapshots

USER atlas

EXPOSE 8000

CMD ["uvicorn", "atlas_search.api:app", "--host", "0.0.0.0", "--port", "8000"]
