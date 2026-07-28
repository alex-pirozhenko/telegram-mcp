# Alpine keeps the image small: with the Gemini transcription engine there are
# no native wheels to build (Telethon and the MCP SDK are pure Python), so none
# of the usual musl pain applies.
FROM python:3.13-alpine

WORKDIR /app

# Prevent Python from writing pyc files to disc
ENV PYTHONDONTWRITEBYTECODE=1
# Ensure Python output is sent straight to terminal (useful for logs)
ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY main.py sanitize.py ./
COPY telegram_mcp ./telegram_mcp

# uid/gid 1000 explicitly, not an auto-assigned id: the Kubernetes deployment
# pins runAsUser: 1000 with a matching fsGroup so this user can write the /data
# PVC. Busybox adduser syntax (-D no password, -H no home dir, -u uid) — the
# Debian-style long flags used before are not available on Alpine.
RUN addgroup -g 1000 appuser \
    && adduser -D -H -u 1000 -G appuser appuser \
    && mkdir -p /data \
    && chown -R appuser:appuser /app /data
USER appuser

# Telegram credentials and the session string are injected at runtime from a
# Kubernetes Secret — never baked in.
ENV TELEGRAM_API_ID=""
ENV TELEGRAM_API_HASH=""
ENV TELEGRAM_SESSION_STRING=""

# Persistent SQLite transcript cache. Backed by the PVC in the cluster; falls
# back to the working directory if this path is unwritable (see transcript_cache).
ENV TELEGRAM_MCP_DATA_DIR=/data

# Serve streamable HTTP on all interfaces so the Kubernetes Service and the
# liveness/readiness probes can reach it. Upstream defaults to 127.0.0.1:8765,
# which is right for a local one-process-per-client setup but unreachable from
# outside the pod's network namespace.
ENV MCP_TRANSPORT=http
ENV MCP_HOST=0.0.0.0
ENV MCP_PORT=8000

EXPOSE 8000

CMD ["python", "main.py"]
