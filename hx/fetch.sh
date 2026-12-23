#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
hf=${HF_CLI:-$HOME/hf-venv/bin/hf}
export HF_HUB_DOWNLOAD_TIMEOUT=90 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
mkdir -p models/{qwen4,inkling2}
case ${1:-both} in
  qwen|both)
    "$hf" download turboderp/Qwen4-35B-A3B-exl3 --revision ee2ff78cfe159758c40a603f5edb2d072c4288f8 --local-dir models/qwen4 model-00001-of-00002.safetensors model-00002-of-00002.safetensors mtp3.safetensors model.safetensors.index.json config.json quantization_config.json tokenizer_config.json generation_config.json tokenizer.json chat_template.jinja merges.txt vocab.json tiktoken.model LICENSE
    ;;
  inkling) ;;
  *) exit 2;;
esac
if [[ ${1:-both} != qwen ]]; then
  "$hf" download chrisjaustin/Inkling-2-Mini-SHI4-GGUF Inkling-2-Mini-SHI4.gguf Inkling-2-Mini-DSpark.gguf --revision e6dd14920b0f3ba900fdb42d94879853535fb440 --local-dir models/inkling2
fi
