# Conveyor foreign-object pipeline: FastAPI + Streamlit (see docker-compose.yml).
# Build from this directory: docker compose build

FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANOMOLY2_STATE=/app/artifacts/state.pt

# OpenCV headless + common numeric stack deps on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY engine.py streamlit_app.py __init__.py ./
COPY pipeline ./pipeline
COPY api ./api

RUN mkdir -p /app/artifacts

EXPOSE 8000 8501

# Overridden by docker-compose per service
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
