#!/usr/bin/env bash
# Per-step GPU timing breakdown for Qwen4 decode (plain and speculative).
set -euo pipefail
cd "$(dirname "$0")/.."
engram=${ENGRAM:-$HOME/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf}
ids=$(.venv/bin/python - <<'PY'
from tokenizers import Tokenizer
t=Tokenizer.from_file('models/qwen4/tokenizer.json')
print(','.join(map(str,t.encode('Write a Python function that sorts a list of dictionaries by key. '*80).ids[:2048])))
PY
)
for k in 1 2 3 4; do
  echo "=== spec-k $k ==="
  build/engine --model models/qwen4 --engram "$engram" --capacity 8192 --chunk 4096 --layers-per-submit 2 \
    --spec-k "$k" --mtp-vocab 65536 --timing --ids "$ids" --gen 24 2>&1 | grep -E "^spec profile|^   verify|^   [a-z]" | sort | uniq -c | cut -c1-80
done
