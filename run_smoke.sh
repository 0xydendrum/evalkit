#!/bin/bash
# Run an Inspect smoke task against the local llama-server (127.0.0.1:8091, --alias local).
# Usage: ./run_smoke.sh smoke_model.py   (or smoke_docker.py after Docker is running)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
Task="${1:-smoke_model.py}"
export LLAMACPP_BASE_URL="http://127.0.0.1:8091/v1"
export LLAMACPP_API_KEY="$(cat .secrets/llama_api_key | tr -d '[:space:]')"
# JSON logs (publish gate D-R2-4), concurrency = llama-server -np 4 (P3)
./.venv/bin/inspect eval "$Task" \
    --model openai-api/llamacpp/local \
    --max-connections 4 \
    --max-tokens 4096 \
    --log-format json \
    --log-dir logs \
    --display plain
