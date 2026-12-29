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

# Qwen4-35B-A3B Q2-PRO EXL3 for `shifter-gfx11`

Calibrated **EXL3 + overlays** build of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) for [`noguerol/shifter-gfx11`](https://github.com/noguerol/shifter-gfx11), a pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m). **v0.4.0 — 2026-12-29.**

## Checkpoint (`q2pro-2bpw/`, only checkpoint)

- Qwen4 MoE: 40 layers, hidden 2048, 16 attention heads / 2 KV heads, head dim 256, 256 experts top-8, shared expert 512, vocab 248,320, 1 MTP layer.
- Q2-PRO 2.0 bpw: experts `12×3.0 + 16×2.5 + 12×2.0` (avg **2.50 bpw**); dense/shared 7, head 4, MTP 3, vision 6, embed 6.
- Drafter `mtp3-q2pro-ft` (exact speculative verification).
- **12.88 GiB** safetensors, **12.72 GiB** engine resident (`moe_experts=9.66 GiB`, arenas 11.07 GiB).
- Overlays: `lut3g64-v2.bin` (LUT3-G64 dense decode), `e5_routers_top6_z8.bin` (top-6/z8 distilled routers), `mmproj-Qwen4-35B-A3B-BF16.gguf`.
- Config/tokenizer/template included; `quantization_config.json` uses integer `bits: 3` for HF schema compatibility while tensors keep per-layer rates.
- Old 3.0/2.5 bpw checkpoint removed.

## Hardware / scope

- **Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W; Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), 26 GiB budget, 80 W.
- **Cap-sim only:** 16 GB and 24 GB profiles (real hardware pending); Radeon 780M (`gfx1103`) pending.
- **24 GB cap-sim (20 GiB cap + unified RADV heap):** 4×192K, 1×1M, 1×768K, 1×512K, 1×256K tested; real hardware pending.
- **16 GB cap-sim (UMA 512 MB + unified RADV heap):** cap12: 1×16K (`chunk512`); cap12.25–12.5: 1×32–64K (`chunk512`), 1×116–128K (`chunk128`, ~2× slower prefill); cap13: ~1×147–175K. Real hardware pending.
- The v0.4.0 engine fixes `alloc_host` fallback when RADV exposes a unified APU heap (`radv_enable_unified_heap_on_apu=true`).
- Native checkpoint requires `shifter-gfx11`; `llama.cpp` cannot load it and ExLlamaV3 will not use the fork's LUT3/router/KV-Q4 paths.

## Runtime profile

Sparse paged Q4 KV/QSA (`ENGINE_KV_Q4=1`, **7,040 B/token**, 256K ≈ 1.72 GiB), QSA top-128, INT4 HC up, on-demand INT8 vision, block-shared 4096-token cache and V2 snapshots, live heap/host guard, up to 4 active slots. Required: `HX_HEAD_CASCADE=0` (must stay `0`: `=1` corrupts paths/XML). Optional bit-exact `QWEN4_QSA_WINDOW=1` (+1.7 % prefill at 130K). Rejected after quality gates: `chunk=4096`, `HX_PREFILL_TOPK=6`, `HX_QSA_TOPP=64`.

## Measured (Q2-PRO + `mtp3-q2pro-ft`)

| Metric | HX 370 / 890M · 35 W · 32 GB | Strix Halo / 8060S · 80 W · 26 GiB |
| --- | ---: | ---: |
| Single-slot decode — code / prose / copy | **64.6 / 55.3 / 104.5 tok/s** | **117.6 / 99.5 / 187.7 tok/s** |
| Cold prefill — 4K / 16K / 32K | **975 / 1,062 / 1,061 tok/s** | **2,241 / 2,412 / 2,413 tok/s** |
| Long prefill — 130K / 192K | — | **2,301 / 2,209 tok/s** |
| Multi-slot aggregate — B=2 / 3 / 4 | **63.7 / 79.6 / 90.2 tok/s** | **96.7 / 129.1 / 149.4 tok/s** |
| Spec verify @100 % — B2K2 / B2K3 / B4K1 | **101.9 / 108.3 / 110.9 tok/s** | **188.5 / 216.0 / 206.8 tok/s** |
| 4×192K concurrent | — | **4/4**, 451.3 s, peak **18.38 GiB** |
| Quality | MMLU **232/300**, GSM **97/100**, agentic **22/22** | Parity: needles 32–260K, formats 45/45, sessions 5/5 |

HX 370 decode/prefill refreshed 2026-12-28; Strix Halo 2026-12-29. Small sample; parity within noise, not a broad quality claim. Details: [`evals/README.md`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/blob/main/evals/README.md) · [`docs/BENCHMARKS.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/BENCHMARKS.md).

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

.venv/bin/python serve.py --model "$MODEL" \
  --engram /path/to/qwen4-engram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj "$MODEL/mmproj-Qwen4-35B-A3B-BF16.gguf" \
  --capacity 262144 --engine-chunk 2048 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

Profiles: 32 GB → `--capacity 196608`; 24 GB cap-sim → `HX_MEM_BUDGET_MIB=20480`; 16 GB cap-sim → cap12–13 GiB, `HX_MULTI_BATCH=0`, `--session-slots 0`. Full details: [README](https://github.com/noguerol/shifter-gfx11#readme) · [SUPPORT](https://github.com/noguerol/shifter-gfx11/blob/main/docs/SUPPORT.md).

## Files

- `q2pro-2bpw/`: two model shards, `mtp3.safetensors`, `lut3g64-v2.bin`, `e5_routers_top6_z8.bin`, `mmproj-Qwen4-35B-A3B-BF16.gguf`, configs/tokenizer/template/processor, `LICENSE`/README-tokenizer.
- Shared root: `README.md`, `SHA256SUMS` (recursive, excludes itself), `LICENSE`, `NOTICE`, banner, `evals/`.
- External companion required for full quality: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB, SHA-256 `537fac73…ba0e`).

## Changelog

### v0.4.0 — 2026-12-29

- Strix Halo (`gfx1151`) verification: decode 117.6/99.5/187.7, prefill 2,241/2,412/2,413, multi-slot 96.7/129.1/149.4, spec 188.5/216.0/206.8, 4×192K 4/4 peak 18.38 GiB.
- 16/24 GB cap-sim profiles (24 GB: 4×192K, 1×1M, 1×768K/512K/256K; 16 GB: 1×16–64K chunk512, 1×116–175K chunk128) and RADV unified-heap `alloc_host` fallback fix.
- Single-slot speed refresh: 64.6/55.3/104.5 decode; 975/1,062/1,061 prefill; multi-slot 63.7/79.6/90.2; spec 101.9/108.3/110.9.

### v0.3.0 — 2026-12-24

Q2-PRO checkpoint, 32 GB 4×192K, 24 GB cap-sim 4×128K, quality/needle/format/session gates, JSON tool-call fallback, HF metadata.

## Provenance / license

Full BF16→EXL3 conversion from the Qwen4 BF16 master with calibrated Hessian/KL, re-distilled MTP `mtp3-q2pro-ft`, dense LUT3 and router packs calibrated against the checkpoint; no layers copied from other quantizers. Vision projector and external Engram table from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (Apache-2.0). License Apache-2.0 (`LICENSE`, `NOTICE`). Not affiliated with or endorsed by Qwen, Alibaba, Unsloth, ISTA-DASLab or AMD.
