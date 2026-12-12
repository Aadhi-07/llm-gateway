# WHY python:3.12-slim:
# Much smaller (~150 MB) than the full python image (~1 GB), saving RAM and
# build time, while keeping standard glibc so prebuilt Python wheels work.
FROM python:3.12-slim

# WHY these env vars:
# - PYTHONDONTWRITEBYTECODE: avoids writing .pyc files inside the container
# - PYTHONUNBUFFERED: sends logs straight to stdout so `docker logs` is real-time
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# WHY copy requirements.txt before the rest of the code:
# Docker caches each step as a layer. Installing dependencies first means code
# edits won't force pip to re-download packages on every rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app/ ./app/

# WHY run as a non-root user:
# If the web process is ever compromised, it won't have root privileges inside
# the container.
RUN useradd --create-home --shell /bin/bash appuser
USER appuser

EXPOSE 8000

# WHY Python urllib in HEALTHCHECK:
# python:3.12-slim has no curl installed; using stdlib keeps the image tiny.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# WHY 0.0.0.0, single worker, and --proxy-headers:
# 0.0.0.0 listens on all container interfaces; a single async worker keeps RAM
# low on small VMs; --proxy-headers + --forwarded-allow-ips="*" trusts the
# Caddy reverse proxy on the internal Docker network.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
