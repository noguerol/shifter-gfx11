#!/usr/bin/env bash
# Speed and RAM with a 128k context: prefill 16k and 32k tokens, then decode 32.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_DIR"
( while sleep 0.5; do awk '/MemAvailable/{print $2}' /proc/meminfo; done ) > /tmp/ma.txt &
mon=$!
HX_LOOKUP=0 CTX=131072 .venv/bin/python hx/core.py qwen --sizes 16384,32768 --tasks prose --reps 1 --n 32 2>/tmp/ctx.err | cut -c1-150
kill $mon
echo "min_MemAvailable_MiB $(( $(sort -n /tmp/ma.txt | head -1) / 1024 ))"
grep -E "resident|^feed" /tmp/ctx.err | cut -c1-110
