# Minimal image for serving the churn prediction API.
# Model artifacts (models/) are baked into the image rather than mounted,
# so the container is self-contained and runnable with nothing but `docker run`
# — no separate volume or training step required at deploy time.

FROM python:3.11-slim

WORKDIR /app

# Install dependencies first, separately from app code, so Docker's layer
# cache only reinstalls packages when requirements.txt actually changes —
# not on every single code edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/

# monitoring_logs/ is created automatically by app/main.py on startup if
# missing, but creating it here means the container doesn't need write
# permission magic on first run.
RUN mkdir -p monitoring_logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
