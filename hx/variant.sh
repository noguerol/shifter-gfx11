#!/usr/bin/bash
# Root benchmark driver: for each variant, bench it (25 W, six prompts per task) and run the
# quality eval on a dedicated lab port (never rewriting listen.conf).
# Usage: variant.sh "NAME|MODEL_DIR|EXTRA_ENV" ...
set -euo pipefail
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_DIR" || exit 1
port=${LAB_PORT:-18092}
url="http://127.0.0.1:$port/v1"
restore() {
  systemctl start shifter-gfx11@qwen || :
}
trap restore EXIT
for spec in "$@"; do
  IFS='|' read -r name dir extra <<<"$spec"
  dir=$(realpath -e -- "$dir") || { echo "Missing MODEL_DIR for $name: $dir" >&2; exit 1; }
  [[ -d $dir && -s $dir/config.json ]] || { echo "Invalid MODEL_DIR for $name: $dir" >&2; exit 1; }
  echo "=== $name ($dir) $extra"
  systemctl stop shifter-gfx11@qwen
  env PORT="$port" MODEL_DIR="$dir" $extra /usr/local/bin/shifter-gfx11-sweep 25 bash -c "cd "$REPO_DIR"; PORT=$port MODEL_DIR='$dir' $extra bash hx/trial.sh v-$name qwen --reps 6 --tasks code,prose,copy --sizes 6200" </dev/null
  python3 hx/report.py "trials/v-$name.jsonl" 2>/dev/null | cut -f1-3,5,7,10
  runuser -u "${RUN_USER:-${SUDO_USER:-root}}" -- env PORT="$port" MODEL_DIR="$dir" $extra bash -c "cd "$REPO_DIR"; bash hx/run.sh qwen" >"trials/eval-$name.server.log" 2>&1 &
  srv=$!
  for _ in $(seq 120); do
    kill -0 "$srv" || { tail -20 "trials/eval-$name.server.log"; exit 1; }
    curl -sf -m2 "$url/models" | grep -q qwen4 && break
    sleep 1
  done
  runuser -u "${RUN_USER:-${SUDO_USER:-root}}" -- bash -c "cd "$REPO_DIR"; ${EVAL_PYTHON:-python3} hx/eval.py '$name' '$url' --out 'trials/eval-$name.raw.jsonl' > 'trials/eval-$name.json' 2> 'trials/eval-$name.log'"
  kill -TERM "$srv" 2>/dev/null || :
  wait "$srv" || :
  cut -c1-150 "trials/eval-$name.json"
done
echo "=== done; listen.conf untouched, restoring shifter-gfx11@qwen"
