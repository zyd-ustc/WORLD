#!/usr/bin/env bash
# Persistent auto-reconnecting SSH port-forward: Mac 127.0.0.1:8099 -> modelarts-qwen 127.0.0.1:8099
set -u

PORT="${PROXY_PORT:-8099}"
REMOTE_HOST="${PROXY_SSH_HOST:-modelarts-qwen}"

pkill -f "ssh.*-L ${PORT}:127.0.0.1:${PORT}.*${REMOTE_HOST}" 2>/dev/null || true
sleep 0.3

echo "[$(date '+%H:%M:%S')] Starting auto-reconnecting SSH tunnel 127.0.0.1:${PORT} -> ${REMOTE_HOST}:${PORT}"
while true; do
  ssh -N \
    -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=3 \
    -o TCPKeepAlive=yes \
    -o ConnectTimeout=10 \
    -o ExitOnForwardFailure=yes \
    "$REMOTE_HOST" || true
  echo "[$(date '+%H:%M:%S')] Tunnel disconnected; reconnecting in 2s..."
  sleep 2
done
