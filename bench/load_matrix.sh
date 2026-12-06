#!/usr/bin/env bash
# Load test, prefix caching on vs off, with a fresh mini-vllm for every run so
# no prompt is cached from an earlier run. On and off are interleaved so that
# thermal throttling on a fanless laptop hits both about equally.
# Needs mini-vectordb (:8100) and mini-rag (:8200) already running; this script
# starts and stops mini-vllm (:8000) itself.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MINI_VLLM="${MINI_VLLM:-$HERE/../mini-vllm}"
OUT="${OUT:-$HERE/bench/results/load.csv}"
mkdir -p "$HERE/data/logs"

start_llm() {  # $1 = 1 or 0
  (cd "$MINI_VLLM" && HF_HOME="${HF_HOME:-$MINI_VLLM/.cache/hf}" MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
    MAX_MODEL_LEN=4096 KV_CACHE_GB="${KV_CACHE_GB:-2}" DTYPE="${DTYPE:-float16}" PREFIX_CACHING="$1" \
    exec .venv/bin/uvicorn server.app:app --port 8000 >> "$HERE/data/logs/llm_load.log" 2>&1) &
  LLM_PID=$!
  for _ in $(seq 120); do
    curl -sf localhost:8000/health > /dev/null && break
    sleep 1
  done
  # warm up the GPU kernels with a prompt that shares nothing with the eval prompts
  curl -sf localhost:8000/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"Count to five."}],"max_tokens":16,"temperature":0}' > /dev/null
}

stop_llm() {
  kill "$LLM_PID" 2> /dev/null || true
  wait "$LLM_PID" 2> /dev/null || true
  sleep 3
}

i=0
for users in 1 4 8 16; do
  if (( i % 2 == 0 )); then order="1 0"; else order="0 1"; fi
  for pc in $order; do
    label=$([[ $pc == 1 ]] && echo prefix_on || echo prefix_off)
    start_llm "$pc"
    (cd "$HERE" && .venv/bin/python -m eval.load --users "$users" --label "$label" --out "$OUT")
    stop_llm
  done
  i=$((i + 1))
done
echo "results: $OUT"
