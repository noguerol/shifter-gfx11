#!/usr/bin/env bash
# A/B of prefill knobs: prints total feed time and a few stamps per configuration.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_DIR"
engram=${ENGRAM_PATH:-models/qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf}
for cfg in "$@"; do
  echo "=== $cfg"
  env $cfg ENGINE=build/hx-prof HX_LOOKUP=0 .venv/bin/python hx/core.py qwen --sizes 4096 --tasks code --reps 2 --n 8 --timing 2>&1 \
    | grep -E "^feed 4096|   (hc\.quant0|hc\.up|hc\.down|moe\.gateup|moe\.down|gdn\.in|combine|total) " | awk '/^feed/{n++} n==2' | cut -c1-60
done
