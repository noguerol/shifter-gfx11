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
  <img src="https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/resolve/main/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B Q2-PRO EXL3 on HX 370 at 35 W; 64.6 tok/s single-slot decode, 1,061 tok/s cold prefill, 90.2 tok/s multi-slot aggregate decode, 4×192K context on 32 GB, 77.3% MMLU, 97.0% GSM8K" width="100%">
</p>

# Qwen4-35B-A3B — `shifter-gfx11` EXL3 checkpoints

Calibrated **EXL3 + overlay** builds of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for **[`shifter-gfx11`](https://github.com/noguerol/shifter-gfx11)** (pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)).

## Checkpoints in this repository

| Folder / path | Checkpoint | Experts | Resident | Use |
| --- | --- | --- | ---: | --- |
| **`q2pro-2bpw/`** *(recommended)* | **Q2-PRO 2.0 bpw** (`qwen4-q2pro`) + `mtp3-q2pro-ft` | 12×3.0 + 16×2.5 + 12×2.0 (avg **2.50 bpw**); dense 7, head 4, MTP 3, vision 6, embed 6 | **12.72 GiB** | 24–32 GB primary; less RAM, speed parity, quality/needles preserved |
| **root files** | **Legacy hybrid 3.0/2.5 bpw** (`qwen4-e1-smooth12`) + `mtp3-e6-balanced` | 28×3.0 + 12×2.5; dense 7, head 4, MTP 3, vision 6 | 14.03 GiB | Higher-precision fallback, 32 GB |

`q2pro-2bpw/` is self-contained (weights, MTP, `lut3g64-v2.bin`, `e5_routers_top6_z8.bin`, `mmproj-Qwen4-35B-A3B-BF16.gguf`, configs/tokenizer). Root files are the unchanged legacy checkpoint with the same overlays/mmproj.

## Scope

- **Target:** local coding/tool-calling agents on **24–32 GB unified-memory AMD RDNA3/3.5 APUs**.
- **Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W.
- **Pending:** Radeon 780M (`gfx1103`), Strix Halo / 8060S (`gfx1151`), real 24 GB and 16 GB hardware.
- **16 GB:** experimental cap-simulation only — 12 GiB cap, `chunk=512`, one 8K slot; real hardware not validated; 24 GB is the practical floor.
- **Runtime required:** standard `llama.cpp` cannot load this checkpoint (not GGUF); ExLlamaV3 will not use the fork's LUT3/router/KV-Q4 paths.
- **Quality evidence is small:** MMLU-300 + GSM8K-100 + 22-case agentic smoke + long-context/format/session suites; parity within noise, not a broad benchmark claim.

## Why these builds

APU limits: **memory bandwidth** and **24–32 GB shared RAM**.

- **Q2-PRO (primary):** all 40 layers re-quantized from the BF16 master with layer-sensitive rates: top-12 sensitive layers stay `3.0 bpw`; mid-16 `2.5 bpw`; bottom-12 soft layers `2.0 bpw` (expert avg 2.50 bpw). Dense/attention/shared experts `7 bpw`, head 4, MTP 3, vision 6, embedding 6. **12.88 GiB** safetensors total (**12.54 GiB** model shards + 0.34 GiB MTP), **12.72 GiB** engine resident (`moe_experts=9.66 GiB`, arenas 11.07 GiB).
- **MTP:** `mtp3-q2pro-ft` — warm-start re-distillation of the 17 plain F16/BF16 MTP tensors against Q2-PRO hidden states from the real HX 370 engine; speculative verification stays exact.
- **Overlays:** `lut3g64-v2.bin` (557 MiB, LUT3-G64 dense decode copies) and `e5_routers_top6_z8.bin` (40 MiB, distilled top-6 routers with original top-8 mass preserved). Optional at runtime, used for published numbers.
- **Runtime:** sparse paged Q4 KV/QSA (`ENGINE_KV_Q4=1`, 7,040 B/token, 256K ≈ 1.72 GiB), QSA top-128 pool cap, INT4 HC up path, on-demand INT8 vision, block-shared prefix/session reuse, live heap/host guard, multi-slot continuous batching (max 4 active slots).

## Measured (HX 370 / 890M, 35 W, 32 GB; Q2-PRO + `mtp3-q2pro-ft`; speed rows refreshed 2026-12-28)

| Metric | Result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **64.6 / 55.3 / 104.5 tok/s** (refreshed 2026-12-28; previous campaign 62.9 / 54.8 / 104.8) |
| Cold prefill — 4K / 16K / 32K | **975 / 1,062 / 1,061 tok/s** |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **63.7 / 79.6 / 90.2 tok/s** |
| Multi-slot speculative verify @100 % acceptance | **101.9 / 108.3 / 110.9 tok/s** (B2K2 / B2K3 / B4K1; conditional) |
| MMLU-300 / GSM8K-100 / combined / agentic | **77.33 % (232/300) / 97.0 % (97/100) / 82.25 % (329/400) / 22/22** |
| Engine resident / arenas / KV+QSA at 256K | **12.72 GiB / 11.07 GiB / 1.72 GiB** (20.67 GiB device-local heap) |
| Long context | **7/7 needles + multi-hop at 32K, 64K, 98K, 130K and 260K** |
| Formats / malformedness | **45/45 at 16K** (9 cases × 5 depths); full-slot 260K: edit-tool call pass, raw tool XML one tag-drift documented in `evals/README.md` |
| Deep session / cache / concurrency | **5/5 checkpoints, cache isolation 2/2, concurrent isolation 2/2** |
| 32 GB profiles | **4×192K** (768K tokens), 1×256K, 2×128K, 4×64K/70K, 4×128K |
| 24 GB cap-sim profiles (17.5 GiB cap) | **4×128K** (512K tokens), 1×256K, 2×128K, 1×128K, 2×64K |
| 16 GB experimental cap-sim (12 GiB) | **1×8K** (`chunk=512`, `capacity=8192`, 1 slot) |

Legacy `qwen4-e1-smooth12` (root): single-slot 63.8 / 56.3 / 107.8 tok/s, prefill 960 / 1,060 / 1,059 tok/s, MMLU 234/300 (78.0 %), GSM 96/100 (96.0 %), resident 14.03 GiB. Small quality sample; 95 % CIs overlap stock `shifter-780m` and `llama.cpp`. Full methodology/charts: [`docs/BENCHMARKS.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/BENCHMARKS.md) · [`evals/README.md`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/blob/main/evals/README.md).

## Files

- **`q2pro-2bpw/` (primary):** `model-00001-of-00002.safetensors` (8,519,397,251 B), `model-00002-of-00002.safetensors` (4,944,104,007 B), `mtp3.safetensors` (365,765,744 B, `mtp3-q2pro-ft`), `lut3g64-v2.bin`, `e5_routers_top6_z8.bin`, `mmproj-Qwen4-35B-A3B-BF16.gguf`, config/tokenizer/template files.
- **Root legacy checkpoint:** old 3.0/2.5 bpw model shards, `mtp3.safetensors` (`mtp3-e6-balanced`), overlays, mmproj, config/tokenizer files.
- **Shared root:** `README.md`, `SHA256SUMS` (recursive, covers all files except itself), `LICENSE`, `NOTICE`, banner, `evals/`.
- **External, required for full quality:** `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB) from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (SHA-256 `537fac73…ba0e`).

`sha256sum -c SHA256SUMS` verifies both checkpoints and evals.

## Run

```sh
# Q2-PRO primary (self-contained folder)
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --include "q2pro-2bpw/*" --local-dir /path/to/qwen4-release

# Legacy higher-precision checkpoint
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --exclude "q2pro-2bpw/*" --local-dir /path/to/qwen4-e1-smooth12

hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir /path/to/qwen4-ista

git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11 && make -j$(nproc) && uv sync

MODEL=/path/to/qwen4-release/q2pro-2bpw
export ENGINE_DENSE_SQ=3 HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1
export HX_LUT3_PACK=$MODEL/lut3g64-v2.bin
export HX_ROUTER_PACK=$MODEL/e5_routers_top6_z8.bin
export HX_SPEC_TOPK_COPY=4 HX_LOOKUP=1 HX_PLE_LEAD=1 HX_PLE_RANDOM=1
export ENGINE_KV_Q4=1 HX_QSA_TOPP=128 HX_HC_UP_I4=1
export HX_VISION_I8=1 HX_VISION_ON_DEMAND=1
export HX_MULTI_BATCH=1 HX_BATCH_SPEC=1
export HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1 HX_SESSION_MAX_TOKENS=131072
export HX_MEM_RESERVE_MIB=512 HX_HEAD_CASCADE=0

.venv/bin/python serve.py \
  --model "$MODEL" \
  --engram /path/to/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj "$MODEL/mmproj-Qwen4-35B-A3B-BF16.gguf" \
  --capacity 262144 --engine-chunk 2048 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

- **24 GB:** `--capacity 262144` + `HX_MEM_BUDGET_MIB=17920`; verified cap-sim **4×128K**, `1×256K`, `2×128K`, `1×128K`, `2×64K` (real 24 GB hardware pending).
- **16 GB experimental:** `HX_MEM_BUDGET_MIB=12288 HX_ENGINE_CHUNK=512 HX_MULTI_BATCH=0`, `--engine-chunk 512 --capacity 8192 --session-slots 0`; cap-sim **1×8K** slot (real 16 GB hardware not validated).
- **32 GB:** `4×192K`, `1×256K`, `2×128K`, `4×64K/70K`, `4×128K` verified; max 4 active slots.
- Full runtime/quick-start/limits: [`README.md`](https://github.com/noguerol/shifter-gfx11#readme) · [`docs/SUPPORT.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/SUPPORT.md).

## Changelog

### v0.3.0 — 2026-12-24

- **New Q2-PRO 2.0 bpw checkpoint (`q2pro-2bpw/`):** unified BF16→EXL3 conversion (expert avg 2.50 bpw) + re-distilled `mtp3-q2pro-ft`; 12.72 GiB resident / 12.88 GiB safetensors (−1.31 GiB), paired speed within ±3 %, MMLU/GSM/agentic + 260K needles maintained. Legacy 3.0/2.5 bpw checkpoint remains at root.
- **Larger verified profiles:** 32 GB **4×192K** (768K active tokens, peak 18.81 GiB, ≥1.96 GiB free), 24 GB cap-sim **4×128K** (peak 16.65 GiB under 17.5 GiB cap); 16 GB experimental cap-sim 1×8K at 12 GiB cap.
- **Quality smoke + fixes:** 7/7+multi-hop needles at 32K–260K, 45/45 formats at 16K, full-slot 260K checks (edit-tool pass; raw XML tag drift documented), 5/5 deep session/cache/concurrency; JSON-fenced tool-call fallback, session history preservation, `response_template` and integer `bits` HF metadata; 126 tests OK (1 skipped).
- **v0.2.0:** block-shared 4096-token KV/QSA (7,040 B/token, 256K ≈ 1.72 GiB), V2 snapshots/shared prefixes, tokenizer/CI fixes.

## Provenance / license

- **Q2-PRO checkpoint (`q2pro-2bpw/`):** full BF16→EXL3 conversion from the Qwen4 BF16 master (`12×3.0 + 16×2.5 + 12×2.0` expert layers; dense/attention/shared 7, head 4, MTP 3, vision 6, embed 6), calibrated Hessian/KL; MTP `mtp3-q2pro-ft` fine-tuned from `mtp3-e6-balanced` against Q2-PRO engine dumps. No layers copied from other quantizers.
- **Legacy checkpoint (root):** hybrid `qwen4-e1-smooth12` — 12 MoE layers re-quantized by us from BF16 to 2.5 bpw, remaining 28 MoE layers and dense tensors from [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) 3.0 bpw EXL3; `mtp3-e6-balanced`.
- **Schema note:** `quantization_config.json` uses integer `"bits": 3` for HF/Transformers schema compatibility; the loader reads actual per-tensor rates (Q2-PRO: 2.0/2.5/3.0 experts; legacy: 2.5/3.0).
- **Overlays:** `lut3g64-v2.bin` calibrated from EXL3 dense weights; `e5_routers_top6_z8.bin` distilled top-6 routers with top-8 mass preservation.
- **External companions:** vision projector redistributed from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0); external Engram table from same source. [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) provides compatible alternative companion files only.
- **License:** Apache-2.0 (`LICENSE`, `NOTICE`). Not affiliated with or endorsed by Qwen, Alibaba, Unsloth, ISTA-DASLab, or AMD.
