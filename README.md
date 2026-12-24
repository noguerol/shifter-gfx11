# shifter-gfx11

<p align="center">
  <img src="docs/assets/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B calibrated EXL3 hybrid on HX 370 at 35 W; 63.8 tok/s single-slot decode, 1,059 tok/s cold prefill, 88.7 tok/s multi-slot aggregate decode, 256K context, 78.0% MMLU, 96.0% GSM8K" width="100%">
</p>

Pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m), tuned for **Qwen4-35B-A3B coding agents** on unified-memory AMD APUs. No ROCm/HIP/CUDA.

**Verified:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`), 32 GB, 35 W.  
**Expected, pending validation:** Radeon 780M (`gfx1103`), Strix Halo / 8060S (`gfx1151`).

Generic runtime/serving changes go upstream as small focused PRs; the calibrated checkpoint, overlays and APU/agentic tuning stay in this fork.

## What this fork adds vs `shifter-780m`

- **Calibrated model stack:** hybrid EXL3 checkpoint `qwen4-e1-smooth12` (12 MoE layers at `2.5 bpw`, 28 at `3.0 bpw`), `LUT3-G64` dense decode copies, distilled `E5-6K` top-6/z8 routers, re-distilled `mtp3-e6-balanced` drafter. Overlays are optional.
- **Long context / low RAM:** sparse paged `Q4` KV/QSA (`ENGINE_KV_Q4=1`), block-shared 4096-token cache (**7,040 B/token**, 256K ≈ **1.72 GiB**), `262144` configured positions, `14.03 GiB` resident at default `chunk=2048`; live Vulkan heap/host admission, clean HTTP 503 when over budget.
- **Prefix reuse:** shared system/tool prefixes via pinned snapshots backed by shared KV/QSA blocks (no full copy); disk snapshots V2 (`SHFTKVK2`); long multi-batch slots park state-only prefix snapshots and resume incrementally (`HX_MB_KEEP_SLOTS=1`); long sessions park in GPU snapshots up to `--session-max-tokens` / `HX_SESSION_MAX_TOKENS` (default `131072`, LRU).
- **Multi-slot agentic serving:** continuous batching, shared weights, speculative batch verify (`HX_BATCH_SPEC=1`), suffix lookup (`HX_LOOKUP=1`), prefix/session cache isolation, compaction (`--compaction bg_mask`).
- **Other runtime tuning:** `layersPerSubmit=4`, bounded attention scratch, AVX-512 sampler, QSA top-128 pruning, INT4 HC up path, on-demand INT8 vision, suffix lookup.
- **Correctness:** per-slot state isolation (`pleTokenRing_`, `iqr` stride), single-slot/multi-batch cache invalidation, regression/eval suites.

## Scope / not supported

- **Best numbers need this fork + calibrated checkpoint/overlays.** Any compatible Qwen4 EXL3 checkpoint (`2/2.5/3/4 bpw`) and upstream Shifter GGUF (`SHI4`/`SQ4`/`SQ6`) still run; generic `llama.cpp` GGUF formats do not.
- **Minimum practical RAM: 24 GB.** 16 GB and NVMe expert offload are not wired into the runtime (Tier-2 benchmark only).
- **24 GB is cap-simulated on 32 GB** (`HX_MEM_BUDGET_MIB=17920`): verified **1×256K**, **2×128K**, **1×128K** and **2×64K**; real 24 GB hardware pending.
- **Quality evidence is small:** MMLU-300 + GSM8K-100 + 22-case agentic smoke; parity within noise, not a broad quality claim.
- **Not a generic APU benchmark:** other GPUs/APUs pending; only `gfx1150` verified.
- **Native EXL3 + custom overlays** require this runtime; standard ExLlamaV3 will not use LUT3/routers/KV-Q4 paths.

## Measured (HX 370 / 890M, 35 W, 32 GB)

| Metric | Result |
| --- | ---: |
| Single-slot decode — code / prose / copy | **63.8 / 56.3 / 107.8 tok/s** |
| Cold prefill — 4K / 16K / 32K | **960 / 1,060 / 1,059 tok/s** (range 938–1,063) |
| Multi-slot aggregate decode — B=2 / 3 / 4 | **64.5 / 82.5 / 88.7 tok/s** (per-slot 32.3 / 27.5 / 22.2) |
| Multi-slot speculative verify @100% acceptance | **102.3–108.6 tok/s** — conditional, not expected throughput |
| Quality — MMLU-300 / GSM8K-100 / agentic | **78.0% (234/300) / 96.0% (96/100) / 22/22** |
| Resident engine / KV+QSA at 256K | **14.03 GiB / up to 1.72 GiB** (7,040 B/token; 20.67 GiB device-local heap) |
| Long context | **7/7 needles + multi-hop at 32K, 64K and 260K** |
| Shared prefix / resume | Full KV/QSA blocks shared via refcount; disk pin load **0.03 s**, restored prompt **0.56 s** |
| Long-context profiles | 32 GB now supports 4×128K (plus 1×256K, 2×128K, 4×64K); 24 GB cap-sim supports 1×256K and 2×128K and 4×64K. |

Baselines (`shifter-780m` stock, `llama.cpp` b13327) and full methodology/charts: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/charts/`](docs/charts/).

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

```sh
# Checkpoint, overlays (lut3g64-v2.bin, e5_routers_top6_z8.bin) and BF16 mmproj
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --local-dir /path/to/qwen4-e1-smooth12
# External SSD Engram (~21.76 GB; required for full quality)
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir /path/to/qwen4-ista
```

### Run

```sh
export ENGINE_DENSE_SQ=3
export HX_LUT3_PACK=/path/to/qwen4-e1-smooth12/lut3g64-v2.bin
export HX_ROUTER_PACK=/path/to/qwen4-e1-smooth12/e5_routers_top6_z8.bin
export HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1
export HX_SPEC_TOPK_COPY=4 HX_LOOKUP=1
export HX_PLE_LEAD=1 HX_PLE_RANDOM=1
export ENGINE_KV_Q4=1
export HX_QSA_TOPP=128
export HX_HC_UP_I4=1
export HX_VISION_I8=1 HX_VISION_ON_DEMAND=1
export HX_MULTI_BATCH=1 HX_BATCH_SPEC=1
export HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1 HX_SESSION_MAX_TOKENS=131072
export HX_MEM_RESERVE_MIB=512
export HX_HEAD_CASCADE=0        # required: =1 corrupts paths/XML
# 24 GB profile: export HX_MEM_BUDGET_MIB=17920 (verified 1×256K and 2×128K with --capacity 262144)

.venv/bin/python serve.py \
  --model /path/to/qwen4-e1-smooth12 \
  --engram /path/to/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj /path/to/qwen4-e1-smooth12/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --capacity 262144 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

Alternative: `MODEL_DIR=... ENGRAM=... MMPROJ=... bash hx/run.sh qwen` (adds guard/power defaults).

- **35 W systemd:** set `SHIFTER_GFX11_WATTS=35` in the service drop-in.
- **Endpoints:** OpenAI-compatible `/v1/chat/completions`; llama.cpp-compatible `GET /slots`; `GET /debug/memory`.

**Docker:**

```sh
docker build -t shifter-gfx11 .
docker run --rm --init -p 8000:8000 --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v "$PWD/models:/app/models" -v shifter-cache:/root/.cache/shifter-780m \
  shifter-gfx11 --model models/qwen4-e1-smooth12 --capacity 262144
```

## Changelog

### v0.2.0 — 2026-12-24

- **More context with the same RAM:** 256K of KV/QSA cache now takes **1.72 GiB** instead of 2.41 GiB (7,040 B/token), because transient indexer data no longer stays in memory.
- **Shared long prompts:** system/tool prefix blocks are shared between long slots instead of duplicated; GPU and disk snapshots load in ~0.03 s and a resumed request in ~0.56 s.
- **Larger verified profiles:** 32 GB now supports **4×70K** and **4×128K** (plus 1×256K, 2×128K, 4×64K); 24 GB cap-sim supports **1×256K** and **2×128K** (plus 1×128K, 2×64K).
- **Safer memory handling:** idle long slots are released before a new long prompt, so 260K still fits after other long contexts.
- **Small fixes:** tokenizer lookup in the context helper (`hx/ctx_http.py`), Python 3.12 CI compatibility, new ring/block tests (124 tests, 1 skipped).

## Tests / docs / license

- Tests/evals: `make check`; `evals/README.md` and `docs/benchmarks/`.
- Hardware/limitations/memory policy: [`docs/SUPPORT.md`](docs/SUPPORT.md).
- Model files/license/SHA-256: [`docs/HF_RELEASE.md`](docs/HF_RELEASE.md).
- Technical notes: [`hx/README.md`](hx/README.md).
- License: Apache-2.0; attributions in `NOTICE`. Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B); upstream engine: [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m).
