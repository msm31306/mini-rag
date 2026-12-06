#!/usr/bin/env bash
# Start the three services. Assumes mini-vllm and mini-vectordb are cloned next
# to this repo (override with MINI_VLLM / MINI_VECTORDB) and each has its own .venv.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MINI_VLLM="${MINI_VLLM:-$HERE/../mini-vllm}"
MINI_VECTORDB="${MINI_VECTORDB:-$HERE/../mini-vectordb}"
mkdir -p "$HERE/data/logs"

(cd "$MINI_VECTORDB" && MVDB_DATA="$HERE/data/vectordb" .venv/bin/uvicorn minivectordb.server:app \
  --port 8100 > "$HERE/data/logs/vectordb.log" 2>&1) &
(cd "$MINI_VLLM" && HF_HOME="${HF_HOME:-$MINI_VLLM/.cache/hf}" MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  MAX_MODEL_LEN=4096 KV_CACHE_GB="${KV_CACHE_GB:-2}" DTYPE="${DTYPE:-float16}" PREFIX_CACHING="${PREFIX_CACHING:-1}" \
  .venv/bin/uvicorn server.app:app --port 8000 > "$HERE/data/logs/llm.log" 2>&1) &
trap 'kill 0' EXIT
sleep 2
cd "$HERE" && RAG_MIN_SIMILARITY="${RAG_MIN_SIMILARITY:-0.72}" HF_HOME="${HF_HOME_RAG:-$HERE/.cache/hf}" .venv/bin/uvicorn rag.app:app --port 8200
