#!/usr/bin/env bash
# Prefill profile of one chunk: writes prof.ids (4096 tokens) then runs the engine with --timing.
set -euo pipefail
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_DIR"
.venv/bin/python - <<'PY'
from tokenizers import Tokenizer
t=Tokenizer.from_file('models/qwen4/tokenizer.json')
ids=t.encode('def parse(rows):\n    return sorted(rows, key=lambda r: r["tok_s"])\n\n'*2000).ids[:4096]
open('prof.ids','w').write(','.join(map(str,ids)))
PY
ENGINE_GPU_PRIORITY=medium "${ENGINE:-build/hx-prof}" --model models/qwen4 --engram ${ENGRAM_PATH:-models/qwen4/Qwen4-35B-A3B-ngram-Q8_0.gguf} \
  --capacity 32768 --chunk 4096 --layers-per-submit 2 --spec-k 3 --mtp-vocab 65536 --timing --ids "$(cat prof.ids)" --gen 2 2>&1 \
  | grep -A40 "^feed\|   total" | head -60
