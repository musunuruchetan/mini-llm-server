#!/usr/bin/env bash
# Compare miniserve with vLLM over HTTP, using vLLM's own load generator for both.
#
# Needs Linux or WSL2, an NVIDIA GPU that nothing else is using, and vLLM in its own environment:
#   uv venv ~/vllm-env --python 3.12 && uv pip install -p ~/vllm-env vllm
# Then: VLLM=~/vllm-env/bin/vllm bench/run_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

VLLM=${VLLM:-vllm}
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
PORT=${PORT:-8100}
REPEATS=${REPEATS:-3}
OUT=bench/results/http
BLOCKS=1600        # KV cache: 1600 blocks of 16 tokens
BATCH=32
# The same cache for vLLM, in bytes: 25,600 tokens * 28 layers * (K, V) * 8 heads * 128 * 2 bytes.
CACHE_BYTES=${CACHE_BYTES:-2936012800}

mkdir -p "$OUT"
server=""
stop() { [ -z "$server" ] || { kill "$server" 2>/dev/null; wait "$server" 2>/dev/null; } || true; server=""; }
trap stop EXIT

bench() {  # bench <concurrency> <repeat> [more options]
  local concurrency=$1 repeat=$2
  shift 2
  # A new seed every time. Repeated prompts would be served from the prefix cache.
  "$VLLM" bench serve --backend openai --base-url "http://localhost:$PORT" \
    --endpoint /v1/completions --model "$MODEL" --dataset-name random \
    --random-input-len 256 --random-output-len 128 --random-range-ratio 0.5 \
    --num-prompts $((concurrency * 6 + 10)) --max-concurrency "$concurrency" \
    --seed $((concurrency * 1000 + repeat)) --ignore-eos --temperature 0 --disable-tqdm \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99 "$@" \
    | grep -E "Successful|Failed|Output token throughput|P99 ITL"
}

load() {  # load <server name>
  for _ in $(seq 300); do
    curl -sf "localhost:$PORT/health" >/dev/null && break
    kill -0 "$server" || { echo "$1 did not start; see $OUT/$1.log"; exit 1; }
    sleep 1
  done
  bench 8 999 >/dev/null  # warm up, unsaved, with a seed that is not used again
  for concurrency in 1 8 32; do
    for repeat in $(seq "$REPEATS"); do
      bench "$concurrency" "$repeat" --save-result --result-dir "$OUT" \
        --result-filename "$1-c$concurrency-r$repeat.json"
    done
  done
}

echo "== miniserve"
uv run miniserve --model "$MODEL" --port "$PORT" --num-blocks "$BLOCKS" --max-batch "$BATCH" \
  >"$OUT/miniserve.log" 2>&1 & server=$!
load miniserve
stop

echo "== vLLM"
"$VLLM" serve "$MODEL" --port "$PORT" --dtype bfloat16 --max-model-len 4096 \
  --max-num-seqs "$BATCH" --kv-cache-memory-bytes "$CACHE_BYTES" >"$OUT/vllm.log" 2>&1 & server=$!
load vllm
stop

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
"$VLLM" --version 2>/dev/null | tail -1 | tee "$OUT/vllm-version.txt"
uv run python bench/report.py
