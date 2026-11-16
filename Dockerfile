# linux/amd64: pipecat-ai 1.x requires onnxruntime>=1.24.3, which has no Intel-macOS wheels.
FROM --platform=linux/amd64 python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Non-root user, and the data directory it owns (the SQLite database lives there).
RUN useradd --create-home --uid 10001 agent \
    && mkdir -p /data \
    && chown agent:agent /data

# Only the TTS module is needed for the model download; copying it alone keeps the ~350 MB
# download layer cached across changes to the rest of app/.
COPY app/__init__.py app/tts.py app/

USER agent

# Pre-download the Kokoro model into the non-root user's cache (~/.cache/pipecat/kokoro-onnx),
# Pipecat's default path, so the first call does not wait. Constructing the service also checks
# that KOKORO_VOICE exists in the voices file, failing the build if it does not.
RUN python -c "from app.tts import KOKORO_VOICE; \
from pipecat.services.kokoro.tts import KokoroTTSService; \
KokoroTTSService(settings=KokoroTTSService.Settings(voice=KOKORO_VOICE))"

COPY app/ app/


# Test image: `docker build --target test -t voice-agent-test . && docker run --rm voice-agent-test`
FROM base AS test
USER root
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY tests/ tests/
USER agent
ENTRYPOINT ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]


# Runtime image (default target).
FROM base AS runtime

# Mount a volume here so bookings survive restarts: `-v voice-agent-data:/data`.
VOLUME /data

EXPOSE 7860

# Configuration comes only from the environment (e.g. `docker run --env-file .env`).
ENTRYPOINT ["python", "-m", "app.bot", "-t", "telnyx", "--host", "0.0.0.0"]
