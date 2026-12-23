# syntax=docker/dockerfile:1
# Runtime image for the FinOps jobs (pipeline, anomaly alert, digest) and the agent CLI.
# Dependabot keeps the base image current; pin it by digest once you have one (FROM python:3.12-slim@sha256:...).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FINOPS_DATA=/data

WORKDIR /app

# Apply Debian security fixes released since the base image was built (the image scan fails on
# fixable high/critical vulnerabilities, e.g. in OpenSSL).
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Hash-pinned dependencies only: a tampered or unexpected package fails the build.
COPY requirements.txt .
# Wheels only: never compile from source in the image (a missing wheel fails fast and clearly).
RUN pip install --require-hashes --no-deps --only-binary=:all: -r requirements.txt \
    && pip uninstall -y pip  # not needed at runtime; removes its own CVEs from the image

COPY finops/ ./finops/
COPY goals.toml ./goals.toml
# Microsoft FinOps toolkit open data (service categories) used to scope AI spend.
COPY data-ref/ ./data-ref/

# Run as an unprivileged user with no shell login.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data && chown 10001:10001 /data
USER 10001:10001

# Default job: build the curated store. Override the command for other jobs, e.g.
#   python -m finops.digest draft 2026-11-24 2026-11-30
CMD ["python", "-m", "finops.pipeline"]
