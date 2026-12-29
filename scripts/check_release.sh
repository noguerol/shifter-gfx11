#!/usr/bin/env bash
# Minimal local CI / release check. Works on CPU; uses the repo .venv if present.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=${PY:-python3}; fi
echo "[check] python: $($PY --version 2>&1)"

echo "[check] py_compile"
$PY -m py_compile serve.py compaction.py \
  hx/core.py hx/eval.py hx/eval_agentic.py hx/http_bench.py hx/ctx_http.py \
  hx/ablation_local.py hx/guard.py tools/gguf_dump.py scripts/fetch-parallel.py \
  evals/eval.py evals/eval_agentic.py evals/longctx.py evals/eval_long.py \
  evals/eval_formats.py evals/eval_sessions.py evals/run_suite.py

echo "[check] unit + regression tests"
$PY -m unittest discover -s tests -p 'test_*.py'

echo "[check] release static invariants"
grep -q 'HX_HEAD_CASCADE=0' README.md
grep -q 'HX_HEAD_CASCADE=0' docs/HF_MODEL_CARD.md
grep -q 'must stay `0`' hx/README.md
grep -q 'release_idle_slots' src/serve.cpp
grep -q 'release_idle_slots' src/qwen4.cpp
grep -q -- '--engine-chunk' serve.py
grep -q 'DEFAULT_ENGINE_CHUNK = 2048' serve.py
grep -q 'apache-2.0' docs/HF_MODEL_CARD.md
grep -q 'license: apache-2.0' docs/HF_MODEL_CARD.md || true

# GPU memory telemetry / long-context guard must remain wired.
grep -q 'mem_info_live' src/serve.cpp
grep -q 'deviceLocalUsage' src/vk.hpp src/vk.cpp
grep -q 'HX_MEM_BUDGET_MIB' serve.py
grep -q 'GET /debug/memory\|/debug/memory' serve.py
grep -q 'LONG_FREE_SNAPSHOTS' serve.py

echo "[check] public sanitization"
$PY scripts/check_public_sanitization.py

# Private workspace notes must never be tracked.
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git ls-files | grep -E '(^|/)(private/|\.private/)'; then
    echo "[check] ERROR: private workspace file is tracked" >&2
    exit 1
  fi
fi

echo "[check] OK"
