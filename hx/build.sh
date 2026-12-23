#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
flags='-O3 -march=x86-64-v3 -std=c++20 -Wall -Wextra -Wno-missing-field-initializers'
make -j"${JOBS:-12}" CXXFLAGS="$flags" build/engine build/spv/.stamp
"${CXX:-g++}" -O3 -std=c++20 hx/test_hx.cpp src/sampler.cpp -o build/test_hx
build/test_hx
HX_SCALAR=1 build/test_hx
if [[ ${PAIRED:-0} == 1 ]]; then
  mkdir -p build/paired
  cp build/engine build/paired/
  cp -r build/spv build/paired/
  glslc --target-env=vulkan1.3 -O -DHX_PAIRED -Isrc/shaders src/shaders/exl3_gemm.comp -o build/paired/spv/exl3_gemm.spv
fi
