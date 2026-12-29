# shifter-gfx11

<p align="center">
  <img src="docs/assets/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B Q2-PRO EXL3 on HX 370 at 35 W; 64.6 tok/s single-slot decode, 1,061 tok/s cold prefill, 90.2 tok/s multi-slot aggregate decode, 4×192K context on 32 GB, 77.3% MMLU, 97.0% GSM8K" width="100%">
</p>

Pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m), tuned for **Qwen4-35B-A3B coding agents** on unified-memory AMD APUs. No ROCm/HIP/CUDA.

**Model / quant on Hugging Face:** [`off-engineering/Qwen4-35B-A3B-shifter-gfx11`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11) → [`q2pro-2bpw/`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/tree/main/q2pro-2bpw) (Q2-PRO 2.0 bpw weights, `mtp3-q2pro-ft`, overlays, mmproj, config/tokenizer).

**Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W; Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), 26 GiB memory budget (32 GB-equivalent), AC performance 80 W.  
**Pending:** Radeon 780M (`gfx1103`), real 24 GB / 16 GB hardware.

## What this fork adds

- **Q2-PRO 2.0 bpw checkpoint (`qwen4-q2pro`, [`q2pro-2bpw/` on Hugging Face](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/tree/main/q2pro-2bpw)):** unified BF16→EXL3 conversion — 12 layers at `3.0 bpw`, 16 at `2.5`, 12 at `2.0` (expert avg **2.50 bpw**; dense/shared 7, head 4, MTP 3, vision 6, embed 6) — **12.88 GiB safetensors / 12.72 GiB resident**, `moe_experts=9.66 GiB`; re-distilled `mtp3-q2pro-ft`. The only checkpoint published on HF.
- **Overlays:** `lut3g64-v2.bin` (LUT3-G64 dense decode copies) and `e5_routers_top6_z8.bin` (40 MiB, distilled top-6 routers with top-8 mass preserved); optional at runtime. `QWEN4_QSA_WINDOW=1` is a bit-exact windowed QSA selector (+1.7 % at 130K; off by default).
- **Reproducible model tooling:** `hx/exl3_pipeline/build_unified.py` + pinned `exllamav3_qwen4.patch` + mixed-precision recipe (`docs/EXL3_PIPELINE.md`); `hx/qat_lut2_gpu.py` output-aware QAT/STE LUT2 packer.
- **Long context / low RAM:** sparse paged `Q4` KV/QSA (`ENGINE_KV_Q4=1`), block-shared 4096-token cache (**7,040 B/token**, 256K ≈ **1.72 GiB**), live Vulkan heap/host admission with clean HTTP 503 when over budget.
- **Agentic serving:** continuous batching (up to **4 active slots**; extra `--session-slots` parked), shared weights, speculative batch verify, suffix lookup, disk V2 snapshots/shared prefixes, cache isolation, compaction.
- **Runtime fixes:** strict JSON-fenced tool-call fallback, session history preserves assistant `tool_calls` + tool results, HF metadata (`response_template`, integer `bits` schema compatibility).

## Scope / limits

- **Minimum practical RAM: 24 GB.** **16 GB is experimental cap-sim only** — 12 GiB cap, `chunk=512`, one 8K slot; real 16 GB hardware not validated.
- **24 GB is cap-simulated on 32 GB** (`HX_MEM_BUDGET_MIB=17920`): verified **4×128K** (+ `1×256K`, `2×128K`, `1×128K`, `2×64K`); real 24 GB hardware pending.
- **32 GB verified:** **4×192K** (768K tokens, max 4 active slots), `1×256K`, `2×128K`, `4×64K/70K`, `4×128K`.
- **Native checkpoint + overlays require this runtime**; standard `llama.cpp` cannot load it and ExLlamaV3 will not use the fork's LUT3/router/KV-Q4 paths.
- **Quality evidence is small:** MMLU-300 + GSM8K-100 + 22-case agentic smoke + long-context/format/session suites; parity within noise, not a broad benchmark claim.
- **Only `gfx1150` (35 W) and `gfx1151` (26 GiB budget, performance 80 W) verified**; other GPUs/APUs pending. NVMe expert offload is not wired into the runtime.

## Measured (HX 370 / 890M, 35 W, 32 GB; Q2-PRO + `mtp3-q2pro-ft`)

| Metric | Result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **64.6 / 55.3 / 104.5 tok/s** (12 samples/task, 2026-12-28) |
| Cold prefill — 4K / 16K / 32K | **975 / 1,062 / 1,061 tok/s** |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **63.7 / 79.6 / 90.2 tok/s** |
| Multi-slot speculative verify @100 % acceptance | **101.9 / 108.3 / 110.9 tok/s** (B2K2 / B2K3 / B4K1; conditional) |
| Quality — MMLU-300 / GSM8K-100 / combined / agentic | **77.33 % (232/300) / 97.0 % (97/100) / 82.25 % (329/400) / 22/22** |
| Resident engine / arenas / KV+QSA at 256K | **12.72 GiB / 11.07 GiB / up to 1.72 GiB** (20.67 GiB device-local heap) |
| Long context | **7/7 needles + multi-hop at 32K, 64K, 98K, 130K and 260K** |
| Formats / malformedness | **45/45 at 16K**; full-slot 260K: edit-tool pass, raw tool XML one tag-drift documented in `evals/README.md` |
| Deep session / cache / concurrency | **5/5 checkpoints, cache isolation 2/2, concurrent isolation 2/2** |
| Shared prefix / resume | full KV/QSA block refcount; disk pin load **0.03 s**, restored prompt **0.56 s** |

Speed rows refreshed **2026-12-28** on build `0a5a3e93…`. Rejected prefill tuning (`HX_PREFILL_TOPK=6 + HX_QSA_TOPP=64`, `chunk=4096`) is documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md); `QWEN4_QSA_WINDOW=1` is the adopted safe opt-in (+1.7 % at 130K, identical outputs). Quality sample is small; 95 % CIs overlap stock `shifter-780m` and `llama.cpp`.

### Strix Halo (`gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S), 26 GiB budget, AC performance 80 W

Verified on 128 GB host with cgroup `MemoryMax=26G` + `MemorySwapMax=0` and `HX_MEM_BUDGET_MIB=26624` (32 GB-equivalent budget); `platform_profile=performance`, ASUS PPT limits **80/80/80 W** (observed PPT sensor: mean 78.7 W / max 80.1 W prefill, 78.5 / 79.6 W decode; max temp 80 °C); `CTX=196608`, same Q2-PRO + MTP-3 K=4 + QSA window configuration as HX 370.

| Metric | Strix Halo result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **117.6 / 99.5 / 187.7 tok/s** (12 samples/task) |
| Cold prefill HTTP — 4K / 16K / 32K | **2,241 / 2,412 / 2,413 tok/s** (TTFT 1.8 / 6.8 / 13.6 s) |
| Long prefill — 130K / 192K | **2,301 / 2,209 tok/s** (TTFT 56.5 / 86.9 s) |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **96.7 / 129.1 / 149.4 tok/s** |
| Multi-slot speculative verify @100 % | **188.5 / 216.0 / 206.8 tok/s** (B2K2 / B2K3 / B4K1) |
| 4×192K concurrent (768K tokens) | **4/4**, wall **451.3 s**, peak allocated **18.38 GiB** |
| Memory under 26 GiB budget | resident **12.71 GiB**; 1×192K peak **14.31 GiB**; 1×256K **14.56 GiB**; 4×192K peak **18.38 GiB**; KV/QSA 7,040 B/token |
| Quality / compatibility parity | MMLU **232/300**, GSM **97/100**, agentic **22/22**; needles 32–130K 28/28+multi-hop, 260K **7/7+multi-hop**; formats **45/45**; sessions **5/5**; vision OK |

## Quick start

**Requirements:** Linux + Mesa RADV (`libvulkan`), `g++` (C++20), `glslc`, Python 3.10+, `uv`, fast NVMe for the ~22 GB Engram table.

```sh
git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11 && make -j$(nproc) && uv sync

# Q2-PRO checkpoint (only checkpoint published on HF)
# https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/tree/main/q2pro-2bpw
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --include "q2pro-2bpw/*" --local-dir /path/to/qwen4-release

# External SSD Engram (~21.76 GB; required for full quality)
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir /path/to/qwen4-engram
```

```sh
MODEL=/path/to/qwen4-release/q2pro-2bpw
export ENGINE_DENSE_SQ=3 HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1
export HX_LUT3_PACK=$MODEL/lut3g64-v2.bin HX_ROUTER_PACK=$MODEL/e5_routers_top6_z8.bin
export HX_SPEC_TOPK_COPY=4 HX_LOOKUP=1 HX_PLE_LEAD=1 HX_PLE_RANDOM=1
export ENGINE_KV_Q4=1 HX_QSA_TOPP=128 HX_HC_UP_I4=1 QWEN4_QSA_WINDOW=1
export HX_VISION_I8=1 HX_VISION_ON_DEMAND=1
export HX_MULTI_BATCH=1 HX_BATCH_SPEC=1 HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1 HX_SESSION_MAX_TOKENS=131072
export HX_PREFILL_CHUNK=512 HX_ENGINE_CHUNK=2048 HX_MEM_RESERVE_MIB=512
export HX_HEAD_CASCADE=0        # must stay 0: =1 corrupts paths/XML

.venv/bin/python serve.py \
  --model "$MODEL" \
  --engram /path/to/qwen4-engram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj "$MODEL/mmproj-Qwen4-35B-A3B-BF16.gguf" \
  --capacity 262144 --engine-chunk 2048 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

- **4×192K on 32 GB:** `--capacity 196608` and `CTX=196608`; verified 4/4 slots (peak 18.81 GiB).
- **24 GB:** `HX_MEM_BUDGET_MIB=17920` + `--capacity 262144`; verified cap-sim `4×128K`, `1×256K`, `2×128K`, `1×128K`, `2×64K`.
- **16 GB experimental:** `HX_MEM_BUDGET_MIB=12288 HX_ENGINE_CHUNK=512 HX_MULTI_BATCH=0`, `--engine-chunk 512 --capacity 8192 --session-slots 0`; cap-sim `1×8K` slot.
- **35 W systemd:** set `SHIFTER_GFX11_WATTS=35` in the drop-in.
- **Endpoints:** OpenAI-compatible `/v1/chat/completions`; `GET /slots`; `GET /debug/memory`.

**Docker:**

```sh
docker build -t shifter-gfx11 .
docker run --rm --init -p 8000:8000 --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v "$PWD/models:/app/models" -v shifter-cache:/root/.cache/shifter-780m \
  shifter-gfx11 --model models/qwen4-q2pro --capacity 262144
```

## Changelog

### Unreleased — 2026-12-29

- **Strix Halo (`gfx1151`) validated:** Q2-PRO under 26 GiB budget (32 GB-equivalent), AC performance 80 W; single decode **117.6 / 99.5 / 187.7 tok/s** (code/prose/copy), prefill **2,241 / 2,412 / 2,413 tok/s** (4K/16K/32K), long prefill **2,301 / 2,209 tok/s** (130K/192K), multi-slot **96.7 / 129.1 / 149.4 tok/s**, speculative **188.5 / 216.0 / 206.8 tok/s**; 4×192K 4/4 in 451.3 s at peak **18.38 GiB**; memory 1×192K 14.31 GiB / 1×256K 14.56 GiB. Quality/needles/formats/sessions identical to HX 370 35 W. Raw data in `evals/*-strixhalo-20261229.*`.
- **HF cleanup:** legacy 3.0/2.5 bpw checkpoint removed; `q2pro-2bpw/` is the only published checkpoint. READMEs simplified and metrics/parameters re-verified against `config.json`/`quantization_config.json`/the reference profile.
- **Runtime (opt-in):** `QWEN4_QSA_WINDOW=1` bit-exact selector (130K +1.7 %); LUT2-G32 prefill expansion (`ENGINE_DENSE_SQ=2` + `HX_LUT2_PACK`); BF16→EXL3 pipeline and QAT tooling.
- **Benchmarks (2026-12-28, 35 W):** single-slot **64.6 / 55.3 / 104.5 tok/s**; prefill **975 / 1,062 / 1,061 tok/s**; multi-slot **63.7 / 79.6 / 90.2 tok/s**; speculative **101.9 / 108.3 / 110.9 tok/s**. Raw JSONL under `evals/speed-*20261228.jsonl`; tests **134 OK (1 skipped)**.

### v0.3.0 — 2026-12-24

- **Q2-PRO 2.0 bpw:** 12×3.0 + 16×2.5 + 12×2.0 expert layers (avg 2.50 bpw), dense/shared 7, head 4, MTP 3, vision 6, embed 6; **12.72 GiB resident / 12.88 GiB checkpoint**; `mtp3-q2pro-ft`.
- **Profiles:** 32 GB **4×192K** (peak 18.81 GiB), 24 GB cap-sim **4×128K** (peak 16.65 GiB under 17.5 GiB cap), 16 GB exp **1×8K**.
- **Quality + fixes:** needles 32K–260K, 45/45 formats at 16K, full-slot 260K checks, 5/5 sessions; JSON-fenced tool-call fallback, session history, HF metadata.
- **v0.2.0:** block-shared 4096-token KV/QSA (7,040 B/token, 256K ≈ 1.72 GiB), V2 snapshots/shared prefixes, tokenizer/CI fixes.

## Tests / docs / license

- Tests/evals: `make check`; [`evals/README.md`](evals/README.md), [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
- Hardware/limits: [`docs/SUPPORT.md`](docs/SUPPORT.md).
- Model files/integrity: [`docs/HF_RELEASE.md`](docs/HF_RELEASE.md).
- Technical notes: [`hx/README.md`](hx/README.md); BF16→EXL3 pipeline: [`docs/EXL3_PIPELINE.md`](docs/EXL3_PIPELINE.md).
- License: Apache-2.0; attributions in `NOTICE`. Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B); upstream engine: [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m).
