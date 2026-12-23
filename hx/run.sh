#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
port=${PORT:-18091}
ctx=${CTX:-32768}
engram=${ENGRAM:-$HOME/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf}
engine=${ENGINE:-build/engine}
if [[ ${HX_PROFILE:-hx} == hx && $engine != build/upstream ]]; then
  export HX_LOOKUP=${HX_LOOKUP:-1} ENGINE_GPU_PRIORITY=${ENGINE_GPU_PRIORITY:-medium}
  if [[ ${1:-} == qwen ]]; then
    export HX_PLE_LEAD=${HX_PLE_LEAD:-1} HX_PLE_RANDOM=${HX_PLE_RANDOM:-1}
    K=${K:-4}
  fi
fi
case ${1:-} in
  qwen)
    model=${MODEL_DIR:-models/qwen4}
    model=$(realpath -e -- "$model") || { echo "Missing MODEL_DIR: ${MODEL_DIR:-models/qwen4}" >&2; exit 1; }
    [[ -d $model && -s $model/config.json ]] || { echo "Invalid MODEL_DIR (missing config.json): $model" >&2; exit 1; }
    [[ -s $engram ]] || { echo "Missing ENGRAM: $engram" >&2; exit 1; }
    echo "[hx/run.sh] qwen model=$model" >&2
    args=(--name qwen4 --model "$model" --engram "$engram" --spec-k "${K:-3}" --mtp-vocab "${SHORTLIST:-65536}") ;;
  inkling)
    args=(--name inkling --model models/inkling2/Inkling-2-Mini-SHI4.gguf --draft models/inkling2/Inkling-2-Mini-DSpark.gguf --spec-k "${K:-7}" --mtp-vocab "${SHORTLIST:-0}") ;;
  loom|loom-ink)
    card=$HOME/models/Qwen4-35B-A3B-890M; preset=chat
    if [[ $1 == loom-ink ]]; then card=$PWD/models/loom-ink; preset=chat-gfx1150; fi
    preset=${LOOM_PRESET:-$preset}
    exec "$py" hx/guard.py "$HOME/loom-venv/bin/loom-serve" --model="${LOOM_CARD:-$card}" --preset="$preset" '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes="${LOOM_BYTES:-24700000000}" --pool_backing=elastic --memory_prewarm_bytes="${LOOM_WARM:-4gib}" --weight_slab_bytes="${LOOM_SLAB:-1gib}" --state_slab_bytes="${LOOM_STATE:-64mib}" --listen="127.0.0.1:$port" ;;
  llama-ink)
    export LD_LIBRARY_PATH=$HOME/llama/patched/out GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296
    exec "$py" hx/guard.py "$LD_LIBRARY_PATH/llama-server" -m "$HOME/models/inkling2/Inkling-2-Mini-UD-Q4_K_XL.gguf" -c "$ctx" -np 1 -ngl 99 -fa on -b 2048 -ub 1024 -ctk q8_0 -ctv q8_0 -dev Vulkan0 --host 127.0.0.1 --port "$port" --alias inkling ;;
  llama)
    export LD_LIBRARY_PATH=$HOME/llama/patched/out GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296 GGML_VK_FA_SPARSE_PREFILL=8192 GGML_VK_FA_SPARSE_TILE=4
    export LLAMA_QSA_INDEXER_ROWS=1 LLAMA_QSA_REP_ROTATE=1 GGML_VK_LI_CL=2 LLAMA_PLE_CONV_SSM=1 GGML_VK_CONV_CAT=1 GGML_VK_FA_SPARSE_LIST=1
    exec "$py" hx/guard.py "$LD_LIBRARY_PATH/llama-server" -m "$HOME/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" -c "$ctx" -np 1 -ngl 99 -fa on -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU --lazy-mode on -dev Vulkan0 --host 127.0.0.1 --port "$port" --alias qwen4 ;;
  *) echo 'Usage: bash hx/run.sh qwen|inkling|loom|llama|loom-ink|llama-ink' >&2; exit 2;;
esac
shift
exec "$py" hx/guard.py "$py" serve.py --engine "$engine" "${args[@]}" --capacity "$ctx" --port "$port" --host "${HOST:-127.0.0.1}" --no-thinking --mmproj "${MMPROJ:-none}" --cache-dir "${CACHE_DIR:-}" ${SERVE_EXTRA_ARGS:-} "$@"
