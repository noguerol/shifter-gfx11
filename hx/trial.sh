#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
label=$1; model=$2; shift 2
[[ $label =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p trials
out=trials/$label
[[ ! -e $out.jsonl ]] || { echo "Already recorded: $label" >&2; exit 1; }
export PORT=${PORT:-18091}
if curl -s -m 1 "http://127.0.0.1:$PORT/v1/models" >/dev/null; then echo 'port occupied' >&2; exit 1; fi
{
  date -Is; uname -a
  env | grep -E '^(HX_(LOOKUP|PLE_LEAD|PLE_RANDOM|PLE_THREADS|PROFILE|MIN_MIB|SCALAR|DSPARK_TAIL|HC_SQ)|ENGINE(_GPU_PRIORITY|_KV_Q8|_DENSE_SQ|_SPEC_CONF)?|LOOM_(SLAB|WARM|STATE|BYTES)|MODEL_DIR|ENGRAM|K|SHORTLIST|CTX|PORT)=' || :
  grep . /sys/devices/system/cpu/cpufreq/policy0/{scaling_governor,energy_performance_preference} || :
  sha256sum "${ENGINE:-build/engine}"
  printf '%q ' "$model" "$@"; echo
} >"$out.meta"
bash hx/run.sh "$model" >"$out.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || :; wait "$server" || :' EXIT
for ((i=0;i<${TRIAL_WAIT:-240};i++)); do
  kill -0 "$server" || { tail -20 "$out.log"; exit 1; }
  if curl -sf -m 2 "http://127.0.0.1:$PORT/v1/models" | grep -q '"id"'; then
    python3 hx/http_bench.py "$label" --port "$PORT" "$@" >"$out.jsonl"
    exit 0
  fi
  if [[ $model == loom* ]] && curl -sf -m 2 "http://127.0.0.1:$PORT/v1/status" >"$out.status" && grep -q '"registration":"failed"' "$out.status"; then
    head -c 520 "$out.status" >&2; exit 1
  fi
  sleep 1
done
echo 'server not ready' >&2; exit 1
