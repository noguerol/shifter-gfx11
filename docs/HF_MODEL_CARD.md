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

# Qwen4-35B-A3B — `shifter-gfx11` Q2-PRO EXL3

Calibrated **EXL3 + overlay** build of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for **[`shifter-gfx11`](https://github.com/noguerol/shifter-gfx11)** (pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)).

## Checkpoint

The repository contains one checkpoint, self-contained in **`q2pro-2bpw/`**:

- **Architecture:** Qwen4 MoE — 40 layers, hidden 2048, 16 attention heads / 2 KV heads, head dim 256, 256 experts (top-8), shared expert 512, vocab 248,320, 1 MTP layer.
- **Q2-PRO 2.0 bpw (`qwen4-q2pro`):** all 40 layers converted BF16→EXL3 with layer-sensitive rates: 12 layers `3.0 bpw`, 16 layers `2.5 bpw`, 12 layers `2.0 bpw` (expert average **2.50 bpw**); dense/shared experts `7 bpw`, head `4 bpw`, MTP `3 bpw`, vision `6 bpw`, embedding `6 bpw`.
- **Drafter:** `mtp3-q2pro-ft` (re-distilled from `mtp3-e6-balanced` against Q2-PRO hidden states; exact speculative verification).
- **Size:** **12.88 GiB** safetensors (12.54 GiB model shards + 0.34 GiB MTP), **12.72 GiB** engine resident (`moe_experts=9.66 GiB`, arenas 11.07 GiB).
- **Overlays (included):** `lut3g64-v2.bin` (557 MiB, LUT3-G64 dense decode copies), `e5_routers_top6_z8.bin` (40 MiB, distilled top-6 routers with original top-8 mass preserved), `mmproj-Qwen4-35B-A3B-BF16.gguf` (861 MiB, vision projector).
- **Config/tokenizer/template:** included in `q2pro-2bpw/` (HF-compatible metadata; `quantization_config.json` uses integer `"bits": 3` for schema compatibility while per-tensor rates remain 2.0/2.5/3.0).

The previous 3.0/2.5 bpw checkpoint (`qwen4-e1-smooth12`) has been removed from this repository.

## Scope

- **Target:** local coding/tool-calling agents on **24–32 GB unified-memory AMD RDNA3/3.5 APUs**.
- **Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W; Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), 26 GiB memory budget (32 GB-equivalent), AC performance 80 W.
- **Pending:** Radeon 780M (`gfx1103`), real 24 GB and 16 GB hardware.
- **16 GB:** experimental cap-simulation only — 12 GiB cap, `chunk=512`, one 8K slot; 24 GB is the practical floor.
- **Runtime required:** standard `llama.cpp` cannot load this checkpoint; ExLlamaV3 will not use the fork's LUT3/router/KV-Q4 paths.
- **Quality evidence is small:** MMLU-300 + GSM8K-100 + 22-case agentic smoke + long-context/format/session suites; parity within noise, not a broad benchmark claim.

## Runtime notes

- Sparse paged Q4 KV/QSA (`ENGINE_KV_Q4=1`, 7,040 B/token, 256K ≈ 1.72 GiB), QSA top-128 pool cap, INT4 HC up path, on-demand INT8 vision, block-shared prefix/session reuse, live heap/host guard, multi-slot continuous batching (max 4 active slots).
- Optional `QWEN4_QSA_WINDOW=1` (windowed top-K selector, bit-exact selection): +1.7 % cold prefill at 130K with identical outputs and no memory/quality change; enabled in the 32 GB profile.
- Prefill tuning with `HX_PREFILL_TOPK=6`, `HX_QSA_TOPP=64` or `chunk=4096` was rejected after quality gates (MMLU/GSM regressions).

## Measured (HX 370 / 890M, 35 W, 32 GB; Q2-PRO + `mtp3-q2pro-ft`)

| Metric | Result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **64.6 / 55.3 / 104.5 tok/s** (12 samples/task, 2026-12-28) |
| Cold prefill — 4K / 16K / 32K | **975 / 1,062 / 1,061 tok/s** |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **63.7 / 79.6 / 90.2 tok/s** (direct `decode_batch`) |
| Multi-slot speculative verify @100 % acceptance | **101.9 / 108.3 / 110.9 tok/s** (B2K2 / B2K3 / B4K1; conditional) |
| MMLU-300 / GSM8K-100 / combined / agentic | **77.33 % (232/300) / 97.0 % (97/100) / 82.25 % (329/400) / 22/22** |
| Engine resident / arenas / KV+QSA at 256K | **12.72 GiB / 11.07 GiB / 1.72 GiB** (20.67 GiB device-local heap) |
| Long context | **7/7 needles + multi-hop at 32K, 64K, 98K, 130K and 260K** |
| Formats / malformedness | **45/45 at 16K** (9 cases × 5 depths); full-slot 260K: edit-tool call pass, raw tool XML one tag-drift documented in `evals/README.md` |
| Deep session / cache / concurrency | **5/5 checkpoints, cache isolation 2/2, concurrent isolation 2/2** |
| 32 GB profiles | **4×192K** (768K tokens), 1×256K, 2×128K, 4×64K/70K, 4×128K |
| 24 GB cap-sim profiles (17.5 GiB cap) | **4×128K** (512K tokens), 1×256K, 2×128K, 1×128K, 2×64K |
| 16 GB experimental cap-sim (12 GiB) | **1×8K** (`chunk=512`, `capacity=8192`, 1 slot) |

Speed rows refreshed **2026-12-28** on current main build (`build/engine` SHA-256 `0a5a3e93…`). Full methodology/charts: [`docs/BENCHMARKS.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/BENCHMARKS.md) · [`evals/README.md`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/blob/main/evals/README.md).

### Strix Halo (`gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S), 26 GiB budget, performance 80 W

Verified with cgroup `MemoryMax=26G` + `MemorySwapMax=0` and `HX_MEM_BUDGET_MIB=26624` (32 GB-equivalent budget), `platform_profile=performance`, PPT limits 80/80/80 W (observed 78.7 W mean / 80.1 W max prefill; 78.5 / 79.6 W decode), same Q2-PRO checkpoint/configuration as HX 370.

| Metric | Strix Halo result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **117.6 / 99.5 / 187.7 tok/s** (12 samples/task) |
| Cold prefill — 4K / 16K / 32K | **2,241 / 2,412 / 2,413 tok/s** |
| Long prefill — 130K / 192K | **2,301 / 2,209 tok/s** |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **96.7 / 129.1 / 149.4 tok/s** |
| Spec verify @100 % — B2K2 / B2K3 / B4K1 | **188.5 / 216.0 / 206.8 tok/s** |
| Memory under 26 GiB budget | resident **12.71 GiB**; 1×192K peak **14.31 GiB**; 1×256K **14.56 GiB**; 4×192K peak **18.38 GiB**; KV/QSA 7,040 B/token |
| 4×192K concurrent | **4/4**, wall **451.3 s**, peak allocated **18.38 GiB** |
| Quality / compatibility | MMLU **232/300**, GSM **97/100**, agentic **22/22**; needles 32–130K 28/28+multi-hop, 260K **7/7+multi-hop**; formats **45/45**; sessions **5/5**; vision OK |

## Files

- **`q2pro-2bpw/`:** `model-00001-of-00002.safetensors` (8,519,397,251 B), `model-00002-of-00002.safetensors` (4,944,104,007 B), `mtp3.safetensors` (365,765,744 B), `lut3g64-v2.bin` (583,894,325 B), `e5_routers_top6_z8.bin` (41,943,040 B), `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,048 B), configs/tokenizer/template/processor files.
- **Shared root:** `README.md`, `SHA256SUMS` (recursive, covers all files except itself), `LICENSE`, `NOTICE`, banner, `evals/`.
- **External, required for full quality:** `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB) from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (SHA-256 `537fac73…ba0e`).

`sha256sum -c SHA256SUMS` verifies the checkpoint and evals.

## Run

```sh
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --include "q2pro-2bpw/*" --local-dir /path/to/qwen4-release

hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir /path/to/qwen4-engram

git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11 && make -j$(nproc) && uv sync

MODEL=/path/to/qwen4-release/q2pro-2bpw
export ENGINE_DENSE_SQ=3 HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1
export HX_LUT3_PACK=$MODEL/lut3g64-v2.bin HX_ROUTER_PACK=$MODEL/e5_routers_top6_z8.bin
export HX_SPEC_TOPK_COPY=4 HX_LOOKUP=1 HX_PLE_LEAD=1 HX_PLE_RANDOM=1
export ENGINE_KV_Q4=1 HX_QSA_TOPP=128 HX_HC_UP_I4=1 QWEN4_QSA_WINDOW=1
export HX_VISION_I8=1 HX_VISION_ON_DEMAND=1
export HX_MULTI_BATCH=1 HX_BATCH_SPEC=1 HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1 HX_SESSION_MAX_TOKENS=131072
export HX_PREFILL_CHUNK=512 HX_ENGINE_CHUNK=2048 HX_MEM_RESERVE_MIB=512 HX_HEAD_CASCADE=0

.venv/bin/python serve.py \
  --model "$MODEL" \
  --engram /path/to/qwen4-engram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj "$MODEL/mmproj-Qwen4-35B-A3B-BF16.gguf" \
  --capacity 262144 --engine-chunk 2048 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

- **4×192K on 32 GB (32 GB profile):** `--capacity 196608` (each slot 192K) and `CTX=196608`; verified 4/4 slots at peak 18.81 GiB.
- **24 GB:** `--capacity 262144` + `HX_MEM_BUDGET_MIB=17920`; verified cap-sim **4×128K**, `1×256K`, `2×128K`, `1×128K`, `2×64K` (real 24 GB hardware pending).
- **16 GB experimental:** `HX_MEM_BUDGET_MIB=12288 HX_ENGINE_CHUNK=512 HX_MULTI_BATCH=0`, `--engine-chunk 512 --capacity 8192 --session-slots 0`; cap-sim **1×8K** slot (real 16 GB hardware not validated).
- Full runtime/quick-start/limits: [`README.md`](https://github.com/noguerol/shifter-gfx11#readme) · [`docs/SUPPORT.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/SUPPORT.md).

## Changelog

### Unreleased — 2026-12-29

- **Strix Halo (`gfx1151`) validation:** performance 80 W, 26 GiB budget: decode **117.6 / 99.5 / 187.7 tok/s**, prefill **2,241 / 2,412 / 2,413 tok/s**, multi-slot **96.7 / 129.1 / 149.4 tok/s**, spec **188.5 / 216.0 / 206.8 tok/s**; 4×192K 4/4, peak **18.38 GiB**; quality/formats/sessions parity.
- **HF cleanup:** removed the legacy 3.0/2.5 bpw checkpoint; `q2pro-2bpw/` is the only checkpoint.
- **Speed refresh:** single-slot 64.6 / 55.3 / 104.5 tok/s (code/prose/copy); prefill 975 / 1,062 / 1,061 tok/s (4K/16K/32K); multi-slot 63.7 / 79.6 / 90.2 tok/s; speculative 101.9 / 108.3 / 110.9 tok/s. Quality unchanged (MMLU 232/300, GSM 97/100, agentic 22/22).
- **Runtime (opt-in):** `QWEN4_QSA_WINDOW=1` bit-exact selector (+1.7 % prefill at 130K); LUT2-G32 prefill expansion and BF16→EXL3 pipeline tooling in the GitHub repo.

### v0.3.0 — 2026-12-24

- **Q2-PRO 2.0 bpw checkpoint:** 12×3.0 + 16×2.5 + 12×2.0 expert layers (avg 2.50 bpw), dense/shared 7, head 4, MTP 3, vision 6, embed 6; **12.88 GiB** safetensors / **12.72 GiB** resident; `mtp3-q2pro-ft`.
- **Verified profiles:** 32 GB **4×192K** (peak 18.81 GiB, ≥1.96 GiB free), 24 GB cap-sim **4×128K** (peak 16.65 GiB under 17.5 GiB cap); 16 GB experimental cap-sim 1×8K at 12 GiB.
- **Quality smoke + fixes:** 7/7+multi-hop needles at 32K–260K, 45/45 formats at 16K, full-slot 260K (edit-tool pass; raw XML tag drift documented), 5/5 sessions; JSON-fenced tool-call fallback, session history preservation, HF metadata compatibility.

## Provenance / license

- **Checkpoint:** full BF16→EXL3 conversion from the Qwen4 BF16 master (`12×3.0 + 16×2.5 + 12×2.0` expert layers; dense/attention/shared 7, head 4, MTP 3, vision 6, embed 6), calibrated Hessian/KL; MTP `mtp3-q2pro-ft` fine-tuned from `mtp3-e6-balanced` against Q2-PRO engine dumps. No layers copied from other quantizers.
- **Overlays:** `lut3g64-v2.bin` calibrated from EXL3 dense weights; `e5_routers_top6_z8.bin` distilled top-6 routers with top-8 mass preservation.
- **External companions:** vision projector redistributed from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0); external Engram table from same source. [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) provides compatible alternative companion files only.
- **License:** Apache-2.0 (`LICENSE`, `NOTICE`). Not affiliated with or endorsed by Qwen, Alibaba, Unsloth, ISTA-DASLab, or AMD.
