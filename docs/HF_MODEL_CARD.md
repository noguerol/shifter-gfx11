---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
language:
  - en
  - es
tags:
  - exl3
  - quantized
  - moe
  - agentic
  - vulkan
  - amd
  - rdna3
  - rdna3.5
  - gfx11
  - shifter-gfx11
  - qwen4
pipeline_tag: text-generation
---

<p align="center">
  <img src="https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/resolve/main/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B calibrated EXL3 hybrid on HX 370 at 35 W; 63.8 tok/s single-slot decode, 1,059 tok/s cold prefill, 88.7 tok/s multi-slot aggregate decode, 256K context, 78.0% MMLU, 96.0% GSM8K" width="100%">
</p>

# Qwen4-35B-A3B — `shifter-gfx11` hybrid EXL3

Calibrated **EXL3 + overlay** build of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for **[`shifter-gfx11`](https://github.com/noguerol/shifter-gfx11)** (pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)).

## Scope

- **Target:** local coding/tool-calling agents on **24–32 GB unified-memory AMD RDNA3/3.5 APUs**.
- **Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W.
- **Pending:** Radeon 780M (`gfx1103`), Strix Halo / 8060S (`gfx1151`), real 24 GB hardware.
- **Not a generic high-end quant:** if you have 64–128 GB RAM or a discrete GPU, use a higher-precision build.
- **Runtime required:** standard `llama.cpp` cannot load this checkpoint (not GGUF); ExLlamaV3 will not use the fork's LUT3/router/KV-Q4 paths.
- **Quality evidence is small:** MMLU-300 + GSM8K-100 + 22-case agentic smoke; parity within noise, not a broad benchmark claim.

## Why this build

APU limits: **memory bandwidth** and **24–32 GB shared RAM**. This build trades some model size/algorithmic exactness for speed and footprint:

- **`qwen4-e1-smooth12`** — 12 least-sensitive MoE layers re-quantized from BF16 master to `2.5 bpw`; other 28 and dense tensors stay at `3.0 bpw` EXL3.
- **`lut3g64-v2.bin`** — calibrated `LUT3-G64` dense decode copies (557 MiB); faster than unpacking trellis on always-active layers.
- **`e5_routers_top6_z8.bin`** — distilled top-6 routers with original top-8 mass preserved (`z8`); prefill stays top-8.
- **`mtp3.safetensors`** — re-distilled `mtp3-e6-balanced` speculative drafter; all accepted tokens still verified by target.
- **Runtime overlays:** sparse paged Q4 KV/QSA (`ENGINE_KV_Q4=1`), QSA pool cap 128, INT4 HC up path, on-demand INT8 vision, multi-slot prefix/session reuse, live heap/host memory guard.

Overlays are optional for running other compatible EXL3 checkpoints, but the published numbers use them.

## Measured (HX 370 / 890M, 35 W, 32 GB)

| Metric | Result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **63.8 / 56.3 / 107.8 tok/s** |
| Cold prefill — 4K / 16K / 32K | **960 / 1,060 / 1,059 tok/s** |
| Multi-slot aggregate — B=2 / 3 / 4 | **64.5 / 82.5 / 88.7 tok/s** |
| MMLU-300 / GSM8K-100 / agentic | **78.0% (234/300) / 96.0% (96/100) / 22/22** |
| Engine resident / KV+QSA at 256K | **14.03 GiB / up to 1.72 GiB** (7,040 B/token; shared blocks) |
| Long context | **7/7 needles + multi-hop at 32K, 64K and 260K** |
| Profiles | 32 GB: **1×256K, 2×128K, 4×64K, 4×70K, 4×128K**; 24 GB cap-sim: **1×128K, 2×64K, 1×256K, 2×128K** |
| Shared prefix / resume | Full KV/QSA blocks shared by refcount; disk pin load **0.03 s**, restored prompt **0.56 s** |

Small quality sample; 95% CIs overlap stock `shifter-780m` and `llama.cpp`. Full methodology/charts: [`docs/BENCHMARKS.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/BENCHMARKS.md).

## Files

- `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` — weights (`13.85 GiB`; hybrid 2.5/3.0 bpw EXL3).
- `mtp3.safetensors` — canonical `mtp3-e6-balanced` MTP shard (`349 MiB`).
- `lut3g64-v2.bin` (`557 MiB`) · `e5_routers_top6_z8.bin` (`40 MiB`) — optional overlays.
- `mmproj-Qwen4-35B-A3B-BF16.gguf` — vision projector (`861 MiB`); runtime INT8 quantizes on load, no separate INT8 file.
- `config.json`, tokenizer/template files, `LICENSE`, `NOTICE`, `SHA256SUMS`, `evals/`.
- **External, required for full quality:** `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (`21.76 GB`) from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).

`SHA256SUMS` covers every file except itself: `sha256sum -c SHA256SUMS`.

## Run

```sh
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 --local-dir /path/to/qwen4-e1-smooth12
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir /path/to/qwen4-ista

git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11 && make -j$(nproc) && uv sync

export ENGINE_DENSE_SQ=3 HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1
export HX_LUT3_PACK=/path/to/qwen4-e1-smooth12/lut3g64-v2.bin
export HX_ROUTER_PACK=/path/to/qwen4-e1-smooth12/e5_routers_top6_z8.bin
export HX_SPEC_TOPK_COPY=4 HX_LOOKUP=1 HX_PLE_LEAD=1 HX_PLE_RANDOM=1
export ENGINE_KV_Q4=1 HX_QSA_TOPP=128 HX_HC_UP_I4=1
export HX_VISION_I8=1 HX_VISION_ON_DEMAND=1
export HX_MULTI_BATCH=1 HX_BATCH_SPEC=1
export HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1 HX_SESSION_MAX_TOKENS=131072
export HX_MEM_RESERVE_MIB=512 HX_HEAD_CASCADE=0

.venv/bin/python serve.py \
  --model /path/to/qwen4-e1-smooth12 \
  --engram /path/to/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj /path/to/qwen4-e1-smooth12/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --capacity 262144 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

- **24 GB:** `--capacity 262144` + `HX_MEM_BUDGET_MIB=17920`; verified **1×256K**, **2×128K**, **1×128K**, **2×64K** (cap-sim on 32 GB).
- **16 GB:** not supported; NVMe expert offload not wired into the runtime.
- **32 GB:** `1×256K`, `2×128K`, `4×64K`, `4×70K`, `4×128K` verified.
- Full runtime/quick-start/limits: [`README.md`](https://github.com/noguerol/shifter-gfx11#readme) · [`docs/SUPPORT.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/SUPPORT.md).

## Changelog

### v0.2.0 — 2026-12-24

- **More context with the same RAM:** 256K of KV/QSA cache now takes **1.72 GiB** instead of 2.41 GiB (7,040 B/token), because transient indexer data no longer stays in memory.
- **Shared long prompts:** system/tool prefix blocks are shared between long slots instead of duplicated; GPU and disk snapshots load in ~0.03 s and a resumed request in ~0.56 s.
- **Larger verified profiles:** 32 GB now supports **4×70K** and **4×128K** (plus 1×256K, 2×128K, 4×64K); 24 GB cap-sim supports **1×256K** and **2×128K** (plus 1×128K, 2×64K).
- **Safer memory handling:** idle long slots are released before a new long prompt, so 260K still fits after other long contexts.
- **Small fixes:** tokenizer lookup in the context helper (`hx/ctx_http.py`), Python 3.12 CI compatibility, new ring/block tests (124 tests, 1 skipped).

## Provenance / license

- **Hybrid checkpoint:** 12 MoE layers re-quantized by us from original BF16 master to `2.5 bpw`; remaining 28 MoE layers and dense tensors from [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) `3.0 bpw` EXL3 baseline. No transformer layers copied from ISTA-DASLab or Unsloth.
- **Caveats:** `lut3g64-v2.bin` was calibrated from EXL3 dense weights (double-quantization); no single all-BF16 re-quantization pipeline yet. `quantization_config.json` declares integer `"bits": 3` for HF schema compatibility; actual checkpoint is mixed `2.5/3.0 bpw` (loader reads tensor headers).
- **External companions:** vision projector redistributed from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0); external Engram table from same source. [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) provides compatible alternative companion files only.
- **License:** Apache-2.0 (`LICENSE`, `NOTICE`). Not affiliated with or endorsed by Qwen, Alibaba, Unsloth, ISTA-DASLab, or AMD.
