# shifter-gfx11

<p align="center">
  <img src="docs/assets/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B Q2-PRO EXL3 on HX 370 at 35 W; 64.6 tok/s single-slot decode, 1,061 tok/s cold prefill, 90.2 tok/s multi-slot aggregate decode, 4×192K context on 32 GB, 77.3% MMLU, 97.0% GSM8K" width="100%">
</p>

Pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m), tuned for **Qwen4-35B-A3B coding agents** on unified-memory AMD APUs. No ROCm/HIP/CUDA.

**Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W.  
**Expected, pending validation:** Radeon 780M (`gfx1103`), Strix Halo / 8060S (`gfx1151`).

Generic runtime/serving changes go upstream as small focused PRs; the calibrated checkpoints, overlays and APU/agentic tuning stay in this fork.

## What this fork adds vs `shifter-780m`

- **Q2-PRO 2.0 bpw checkpoint (`qwen4-q2pro`, primary):** unified BF16→EXL3 conversion — 12 sensitive MoE layers at `3.0 bpw`, 16 at `2.5`, 12 soft layers at `2.0` (expert avg **2.50 bpw**; dense 7, head 4, MTP 3, vision 6, embed 6) — **12.88 GiB safetensors / 12.72 GiB resident**, `moe_experts=9.66 GiB`. Paired speed parity with the previous checkpoint (within ±3 %); quality and 260K needles preserved. Re-distilled `mtp3-q2pro-ft` drafter.
- **Legacy higher-precision checkpoint (`qwen4-e1-smooth12`):** still published on HF root as the 3.0/2.5 bpw higher-bitrate fallback (14.03 GiB resident, `mtp3-e6-balanced`).
- **Overlays:** `LUT3-G64-v2` dense decode copies, distilled `E5-6K` top-6/z8 routers; optional at runtime. Optional LUT2-G32 prefill expansion (`ENGINE_DENSE_SQ=2` + `HX_LUT2_PACK`) drops the duplicated INT8 dense copy and uses the 2-bit path for research/evaluation; default remains LUT3.
- **Reproducible BF16 → EXL3 pipeline:** `hx/exl3_pipeline/build_unified.py` + pinned `exllamav3_qwen4.patch` + mixed-precision recipe (`docs/EXL3_PIPELINE.md`) rebuild the 40-layer checkpoint from the BF16 master with plan, smoke and full-output manifest audits; `hx/qat_lut2_gpu.py` provides the output-aware QAT/STE LUT2 packer.
- **Optional QSA selector:** `QWEN4_QSA_WINDOW=1` enables the windowed radix top-K selector for >2048 pools (ported from upstream #74, adapted to `HX_QSA_TOPP` 32..512; selection matches the CPU reference; off by default).
- **Long context / low RAM:** sparse paged `Q4` KV/QSA (`ENGINE_KV_Q4=1`), block-shared 4096-token cache (**7,040 B/token**, 256K ≈ **1.72 GiB**), `262144` configured positions; live Vulkan heap/host admission with clean HTTP 503 when over budget.
- **Verified profiles with Q2-PRO:** **32 GB: 4×192K (768K tokens total)** plus `1×256K`, `2×128K`, `4×64K/70K`, `4×128K`; **24 GB cap-sim (17.5 GiB): 4×128K (512K total)** plus `1×256K`, `2×128K`, `1×128K`, `2×64K`; **16 GB experimental cap-sim (12 GiB): 1×8K** with `chunk=512`, `capacity=8192`, one slot.
- **Prefix reuse:** shared system/tool prefixes via refcounted KV/QSA blocks; disk snapshots V2 (`SHFTKVK2`) load in ~0.03 s and resume a prompt in ~0.56 s.
- **Multi-slot agentic serving:** continuous batching (up to **4 active slots**; extra `--session-slots` are parked conversations), shared weights, speculative batch verify, suffix lookup, cache isolation, compaction.
- **Other runtime tuning:** `layersPerSubmit=4`, bounded attention scratch, AVX-512 sampler, QSA top-128 pruning, INT4 HC up path, on-demand INT8 vision, suffix lookup.
- **Fixes in v0.3.0:** strict JSON-fenced tool-call fallback when the model answers with a tool's JSON arguments; session harness preserves assistant `tool_calls` + tool result; Q2-PRO HF metadata keeps `response_template` and integer `bits` for schema compatibility.

## Scope / not supported

- **Best numbers need this fork + Q2-PRO/legacy checkpoint + overlays.** Any compatible Qwen4 EXL3 checkpoint (`2/2.5/3/4 bpw`) and upstream Shifter GGUF (`SHI4`/`SQ4`/`SQ6`) still run; generic `llama.cpp` GGUF formats do not.
- **Minimum practical RAM: 24 GB.** **16 GB is experimental**: cap-sim at 12 GiB runs one 8K slot, but real 16 GB hardware is not validated and leaves little OS/GPU headroom. NVMe expert offload is not wired into the runtime (Tier-2 benchmark only).
- **24 GB is cap-simulated on 32 GB** (`HX_MEM_BUDGET_MIB=17920`): verified **4×128K**, `1×256K`, `2×128K`, `1×128K`, `2×64K`; real 24 GB hardware pending.
- **32 GB verified:** `4×192K` (max active slots), `1×256K`, `2×128K`, `4×64K/70K`, `4×128K`; active multi-batch concurrency is capped at 4 slots by `serve.py`.
- **Quality evidence is small:** MMLU-300 + GSM8K-100 + 22-case agentic smoke + long-context/format/session suites; parity within noise, not a broad quality claim.
- **Not a generic APU benchmark:** other GPUs/APUs pending; only `gfx1150` verified.
- **Native EXL3 + custom overlays** require this runtime; standard ExLlamaV3 will not use LUT3/routers/KV-Q4 paths.

## Measured (HX 370 / 890M, 35 W, 32 GB; Q2-PRO primary)

| Metric | Result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **64.6 / 55.3 / 104.5 tok/s** (current-main 12-sample refresh; previous campaign 62.9 / 54.8 / 104.8) |
| Cold prefill — 4K / 16K / 32K | **975 / 1,062 / 1,061 tok/s** |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **63.7 / 79.6 / 90.2 tok/s** (direct `decode_batch`, median 12 rounds) |
| Multi-slot speculative verify @100 % acceptance | **101.9 / 108.3 / 110.9 tok/s** (B2K2 / B2K3 / B4K1; conditional) |
| Quality — MMLU-300 / GSM8K-100 / combined / agentic | **77.33 % (232/300) / 97.0 % (97/100) / 82.25 % (329/400) / 22/22** |
| Resident engine / arenas / KV+QSA at 256K | **12.72 GiB / 11.07 GiB / up to 1.72 GiB** (7,040 B/token; 20.67 GiB device-local heap) |
| Long context | **7/7 needles + multi-hop at 32K, 64K, 98K, 130K and 260K** |
| Formats / malformedness | **45/45 at 16K** (9 cases × 5 depths); full-slot 260K: edit-tool call pass, raw tool XML one tag-drift documented in `evals/README.md` |
| Deep session / cache / concurrency | **5/5 checkpoints, cache isolation 2/2, concurrent isolation 2/2** |
| Profiles | 32 GB: **4×192K**, 1×256K, 2×128K, 4×64K/70K, 4×128K; 24 GB cap-sim: **4×128K**, 1×256K, 2×128K, 1×128K, 2×64K; 16 GB cap-sim exp: 1×8K |
| Shared prefix / resume | Full KV/QSA blocks shared via refcount; disk pin load **0.03 s**, restored prompt **0.56 s** |

Q2-PRO speed rows refreshed **2026-12-28** on the current main build (`build/engine` SHA-256 `0a5a3e93…`); quality and baseline rows are from the same-machine campaign. **Prefill tuning (rejected after gate):** `HX_PREFILL_TOPK=6 + HX_QSA_TOPP=64` at `chunk=2048` lifted HTTP prefill to **1,075 / 1,171 / 1,173 tok/s** at 4K/16K/32K (+10.5 %), with needles 32K–130K and agentic 22/22 passing, **but failed quality**: MMLU-300 **215/300 (71.7 %)** vs 232/300 (77.3 %) and GSM8K **95/100** vs 97/100 (combined 310 vs 329/400), so it was rolled back. Isolation: top-6 prefill alone reproduces MMLU 215/300; QSA-64 alone keeps MMLU 232/300 but drops GSM8K to **92/100**, so neither is safe alone. `--chunk 4096` alone also failed the gate: MMLU matched (232/300) and HTTP prefill rose to 1,052/1,114/1,126 tok/s (+5 %), but GSM8K dropped to **92/100** vs 97/100 and it needs +1.27 GiB, so it was rejected too; `--chunk 8192` reaches ~1,267–1,321 tok/s direct but needs +3.8 GiB and breaks the 4×192K/24 GB profiles; top-5 ~1,350 tok/s is also a quality risk. These are **not** the default or published HTTP numbers. **Safe opt-in adopted:** `QWEN4_QSA_WINDOW=1` (bit-exact selector, off repo default) gives **1,072 vs 1,069 tok/s at 32K** and **1,015 vs 998 tok/s (+1.7 %) at 130K** with identical outputs and no memory/quality change; enabled in our Sombra profile. Legacy `qwen4-e1-smooth12` on the same machine: single-slot decode 63.8 / 56.3 / 107.8 tok/s, prefill 960 / 1,060 / 1,059 tok/s, MMLU 234/300 (78.0 %), GSM 96/100 (96.0 %), resident 14.03 GiB. Small quality sample; 95 % CIs overlap stock `shifter-780m` and `llama.cpp`. Full methodology/charts: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/charts/`](docs/charts/) · [`evals/README.md`](evals/README.md).

## Quick start

### Requirements

Linux with Mesa RADV (`libvulkan`), `g++` (C++20), `glslc` (`shaderc`), Python 3.10+, [`uv`](https://docs.astral.sh/uv/); fast NVMe recommended for the ~22 GB Engram table.

### Build

```sh
git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11
make -j$(nproc)
uv sync
```

### Model files

The HF repo publishes two checkpoints. **Recommended: Q2-PRO in `q2pro-2bpw/`** (self-contained: weights, MTP, overlays, mmproj).

```sh
# Q2-PRO 2.0 bpw (primary, 12.72 GiB resident)
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --include "q2pro-2bpw/*" --local-dir /path/to/qwen4-release

# Higher-precision legacy checkpoint (root files, 14.03 GiB resident)
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --exclude "q2pro-2bpw/*" --local-dir /path/to/qwen4-e1-smooth12

# External SSD Engram (~21.76 GB; required for full quality)
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir /path/to/qwen4-ista
```

### Run (Q2-PRO, 32 GB default)

```sh
MODEL=/path/to/qwen4-release/q2pro-2bpw
export ENGINE_DENSE_SQ=3
export HX_LUT3_PACK=$MODEL/lut3g64-v2.bin
export HX_ROUTER_PACK=$MODEL/e5_routers_top6_z8.bin
export HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1
export HX_SPEC_TOPK_COPY=4 HX_LOOKUP=1
export HX_PLE_LEAD=1 HX_PLE_RANDOM=1
export ENGINE_KV_Q4=1 HX_HC_UP_I4=1 HX_QSA_TOPP=128
export HX_VISION_I8=1 HX_VISION_ON_DEMAND=1
export HX_MULTI_BATCH=1 HX_BATCH_SPEC=1
export HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1 HX_SESSION_MAX_TOKENS=131072
export HX_MEM_RESERVE_MIB=512
export HX_HEAD_CASCADE=0        # required: =1 corrupts paths/XML

.venv/bin/python serve.py \
  --model "$MODEL" \
  --engram /path/to/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj "$MODEL/mmproj-Qwen4-35B-A3B-BF16.gguf" \
  --capacity 262144 --engine-chunk 2048 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

- **24 GB profile:** `HX_MEM_BUDGET_MIB=17920`, `--capacity 262144`; verified cap-sim `4×128K` (+ `1×256K`, `2×128K`, `1×128K`, `2×64K`).
- **16 GB experimental profile:** `HX_MEM_BUDGET_MIB=12288 HX_ENGINE_CHUNK=512 HX_MULTI_BATCH=0`, `--engine-chunk 512 --capacity 8192 --session-slots 0`; cap-sim `1×8K` slot (12 GiB cap). Real 16 GB hardware not validated.
- **Legacy checkpoint:** use `/path/to/qwen4-e1-smooth12` as `--model`; same flags/overlays.
- **35 W systemd:** set `SHIFTER_GFX11_WATTS=35` in the service drop-in.
- **Endpoints:** OpenAI-compatible `/v1/chat/completions`; llama.cpp-compatible `GET /slots`; `GET /debug/memory`.

**Docker:**

```sh
docker build -t shifter-gfx11 .
docker run --rm --init -p 8000:8000 --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v "$PWD/models:/app/models" -v shifter-cache:/root/.cache/shifter-780m \
  shifter-gfx11 --model models/qwen4-q2pro --capacity 262144
```

## Changelog

### Unreleased — 2026-12-28

- **Qwen4 runtime (opt-in):** added the windowed QSA top-K selector (`QWEN4_QSA_WINDOW=1`, ported from upstream #74 and adapted to runtime `HX_QSA_TOPP` 32..512; bit-identical selection vs CPU reference for topK 512/128/64). Added LUT2-G32 prefill expansion (`ENGINE_DENSE_SQ=2` + `HX_LUT2_PACK`) and INT8 duplicate dropping for `dqBits=2`; default remains LUT3-G64.
- **Reproducible model tooling:** added `hx/exl3_pipeline/` (40/40 BF16→EXL3 encoder driver, pinned exllamav3 patch, mixed-precision recipe, plan/smoke/output audits, `docs/EXL3_PIPELINE.md`) and `hx/qat_lut2_gpu.py` (output-aware QAT/STE LUT2-G32 packer). Validated with an end-to-end 40-layer conversion and offline manifest/shard audit.
- **Docs/tests:** upstream review notes updated (`docs/UPSTREAMING.md`, `hx/README.md`); tests **134 OK (1 skipped)**.
- **Benchmarks refreshed (2026-12-28, 35 W):** single-slot decode **64.6 / 55.3 / 104.5 tok/s** (code/prose/copy); cold prefill **975 / 1,062 / 1,061 tok/s** (4K/16K/32K); multi-slot aggregate **63.7 / 79.6 / 90.2 tok/s** (B=2/3/4); conditional speculative verify **101.9 / 108.3 / 110.9 tok/s** (B2K2/B2K3/B4K1). Production profile, checkpoints and quality metrics unchanged; raw JSONL added under `evals/speed-*20261228.jsonl`.

### v0.3.0 — 2026-12-24

- **New Q2-PRO 2.0 bpw checkpoint:** unified BF16→EXL3 conversion (`12×3.0 + 16×2.5 + 12×2.0` expert layers, avg 2.50 bpw) + re-distilled `mtp3-q2pro-ft`; **12.72 GiB resident / 12.88 GiB checkpoint**, −1.31 GiB vs the previous checkpoint. Speed parity within ±3 %, quality/needles maintained. The old 3.0/2.5 bpw checkpoint remains on HF root as the higher-precision fallback.
- **Larger verified memory profiles:** 32 GB **4×192K** (768K active tokens, peak 18.81 GiB, ≥1.96 GiB free); 24 GB cap-sim **4×128K** (512K tokens, 16.65 GiB peak under 17.5 GiB cap). 16 GB experimental cap-sim **1×8K** with `chunk=512`, cap 12 GiB.
- **Quality smoke + bug fixes:** MMLU/GSM/agentic re-run, 7/7+multi-hop needles at 32K–260K, 45/45 formats at 16K, full-slot 260K checks (edit-tool pass; raw XML tag drift documented), 5/5 sessions. Fixed JSON-fenced tool-call fallback, session history tool-call preservation, and Q2-PRO HF metadata (`response_template`, integer `bits`). Tests: **126 OK (1 skipped)**.
- **v0.2.0:** block-shared 4096-token KV/QSA (7,040 B/token, 256K ≈ 1.72 GiB), V2 snapshots/shared prefixes, tokenizer lookup and CI fixes.

## Tests / docs / license

- Tests/evals: `make check`; `evals/README.md` and `docs/benchmarks/`.
- Hardware/limitations/memory policy: [`docs/SUPPORT.md`](docs/SUPPORT.md).
- Model files/license/SHA-256: [`docs/HF_RELEASE.md`](docs/HF_RELEASE.md).
- Technical notes: [`hx/README.md`](hx/README.md).
- BF16 → EXL3 conversion pipeline: [`docs/EXL3_PIPELINE.md`](docs/EXL3_PIPELINE.md).
- License: Apache-2.0; attributions in `NOTICE`. Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B); upstream engine: [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m).
