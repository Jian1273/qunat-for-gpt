#!/usr/bin/env bash
set -euo pipefail

# Startup entry for hosted/container deployments. Listens on the injected PORT
# and binds 0.0.0.0 so the reverse proxy can reach Streamlit.
PORT="${PORT:-8501}"

exec streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port "$PORT" \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  --browser.gatherUsageStats false
