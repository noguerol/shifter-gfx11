#!/usr/bin/env bash
# Can the engine hold a 128k context? Load with the given capacity, feed long prompts,
# report KV size, speed and the lowest available RAM seen.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_DIR"
cap=$1; shift
( while sleep 0.5; do grep MemAvailable /proc/meminfo; done ) > /tmp/memavail.$$ &
mon=$!
ENGINE_GPU_PRIORITY=medium HX_LOOKUP=0 CTX=$cap .venv/bin/python serve.py --engine build/hx-prof --name qwen4 --model models/qwen4 \
  --engram ${ENGRAM_PATH:-models/qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf} --spec-k 3 --mtp-vocab 65536 \
  --capacity $cap --port 18099 --host 127.0.0.1 --no-thinking --mmproj none --cache-dir '' > /tmp/svc128.log 2>&1 &
svc=$!
for i in $(seq 120); do curl -sf -m2 http://127.0.0.1:18099/v1/models | grep -q qwen4 && break; sleep 1; done
curl -s http://127.0.0.1:18099/v1/models | python3 -c 'import json,sys; print("max_model_len", json.load(sys.stdin)["data"][0]["max_model_len"])'
kill $svc; wait $svc 2>/dev/null
kill $mon 2>/dev/null; wait $mon 2>/dev/null
echo "min MemAvailable during load: $(( $(sort -n /tmp/memavail.$$ | head -1 | cut -d" " -f2) / 1024 )) MiB"
grep -E "kv [0-9.]+ MiB|resident" /tmp/svc128.log | head -3
HX_LOOKUP=0 CTX=$cap .venv/bin/python hx/core.py qwen --sizes 16384,32768 --tasks prose --reps 1 --n 32 2>&1 | grep -E "^\{|^feed" | python3 -c '
import sys,json
for l in sys.stdin:
    if l.startswith("{"):
        d=json.loads(l); print("  n=%d pp=%.0f tok/s tg=%.1f tok/s" % (d["n"], d["pp"], d["tg"]))
    else: print(l.strip()[:60])'
rm -f /tmp/memavail.$$
