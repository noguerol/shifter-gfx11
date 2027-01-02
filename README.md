# shifter-gfx11

<p align="center">
  <img src="docs/assets/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B Q2-PRO EXL3 on HX 370 at 35 W; 64.6 tok/s single-slot decode, 1,061 tok/s cold prefill, 90.2 tok/s multi-slot aggregate decode, 4×192K context on 32 GB, 77.3% MMLU, 97.0% GSM8K" width="100%">
</p>

Pure-Vulkan fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) for **Qwen4-35B-A3B coding agents** on unified-memory AMD APUs. No ROCm/HIP/CUDA.

**Model:** [`off-engineering/Qwen4-35B-A3B-shifter-gfx11`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11) → self-contained [`q2pro-2bpw/`](https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/tree/main/q2pro-2bpw) (Q2-PRO 2.0 bpw, `mtp3-q2pro-ft`, overlays, mmproj, tokenizer).

**Verified hardware:** Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`, 32 GB, 35 W); Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 26 GiB budget, 80 W).  
**Cap-sim only:** 16 GB and 24 GB HX 370 profiles (real hardware pending). **Pending:** Radeon 780M (`gfx1103`).

## What this fork adds

- **Q2-PRO 2.0 bpw (`q2pro-2bpw/`):** 12 expert layers at 3.0 bpw, 16 at 2.5, 12 at 2.0 (avg 2.50 bpw); dense/shared 7, head 4, MTP 3, vision 6, embed 6; **12.88 GiB** checkpoint, **12.72 GiB** resident. Only checkpoint on HF.
- **Overlays:** `lut3g64-v2.bin` (LUT3-G64 dense decode copies), `e5_routers_top6_z8.bin` (40 MiB distilled top-6/z8 routers), optional at runtime.
- **Long context:** sparse paged Q4 KV/QSA (`ENGINE_KV_Q4=1`, **7,040 B/token**, 256K ≈ 1.72 GiB), block-shared snapshots, live heap/host admission with clean HTTP 503, max **4 active slots** (+ parked sessions).
- **Agentic serving:** continuous batching, shared prefix pins, suffix lookup, speculative batch verify, disk V2 snapshots, compaction, tool-call JSON fallback, vision INT8 on-demand.
- **Runtime fixes:** `QWEN4_QSA_WINDOW=1` bit-exact QSA window (+1.7 % at 130K); unified RADV APU heap support via `alloc_host` fallback in `src/vk.cpp` (v0.4.0).
- **Dense verification diagnostic** — Rebuild the engine and shaders together, then set `HX_DENSE_VERIFY_PER_ROW=1` to run independent Qwen4 attention rows in one dispatch. This applies when the entire verification block fits within the first 2051 positions. Each row reads its own KV prefix, which can increase memory traffic. Speed and token parity depend on the workload. Unset the variable to restore the default.
- **Model tooling:** `hx/exl3_pipeline/` (reproducible BF16→EXL3) and `hx/qat_lut2_gpu.py` (research).

## Measured (Q2-PRO + `mtp3-q2pro-ft`)

| Metric | HX 370 / 890M · 35 W · 32 GB | Strix Halo / 8060S · 80 W · 26 GiB budget |
| --- | ---: | ---: |
| Single-slot decode — code / prose / copy | **64.6 / 55.3 / 104.5 tok/s** | **117.6 / 99.5 / 187.7 tok/s** |
| Cold prefill — 4K / 16K / 32K | **975 / 1,062 / 1,061 tok/s** | **2,241 / 2,412 / 2,413 tok/s** |
| Long prefill — 130K / 192K | — | **2,301 / 2,209 tok/s** |
| Multi-slot aggregate — B=2 / 3 / 4 | **63.7 / 79.6 / 90.2 tok/s** | **96.7 / 129.1 / 149.4 tok/s** |
| Spec verify @100 % — B2K2 / B2K3 / B4K1 | **101.9 / 108.3 / 110.9 tok/s** | **188.5 / 216.0 / 206.8 tok/s** |
| 4×192K concurrent | — | **4/4**, 451.3 s, peak **18.38 GiB** |
| Resident engine | **12.72 GiB** (chunk2048) | **12.71 GiB** |
| Quality | MMLU **232/300**, GSM **97/100**, agentic **22/22** | Parity: needles 32–260K, formats 45/45, sessions 5/5 |

Raw JSONL and methodology: [`evals/README.md`](evals/README.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). HX 370 decode/prefill refreshed 2026-12-28; Strix Halo 2026-12-29. Small quality sample; no broad quality edge claimed.

## Memory / slots (Q2-PRO + Q4 KV)

| Memory | Verified / cap-sim profiles | Notes |
| --- | --- | --- |
| **32 GB** | **4×192K** (768K tokens, peak 18.81 GiB), 1×256K, 2×128K, 4×64K/70K, 4×128K | Verified on 32 GB HX 370; max 4 active slots |
| **24 GB cap-sim** | **4×192K**, **1×1M**, 1×768K, 1×512K, 1×256K (cap 20 GiB) | Tested on larger host with 20 GiB engine cap + unified RADV heap; real hardware pending |
| **16 GB cap-sim** | cap12: 1×16K (chunk512); cap12.25–12.5: 1×32–64K (chunk512), 1×116–128K (chunk128); cap13: ~1×147–175K | Real hardware pending; UMA=512 MB + minimal headless OS required; `chunk128` is ~2× slower in prefill |
| **1×256K** | 14.56 GiB peak | Also fits a default split RADV heap |

- **Memory rule of thumb:** `chunk512` base **11.75 GiB**; `chunk2048` base **12.72 GiB**; **7,040 B/token** + 63.1 MiB slot state.
- **16/24 GB hardware note:** set BIOS UMA to **512 MB**; for budgets above the default split-heap device limit use RADV unified APU heap (`radv_enable_unified_heap_on_apu=true` in `.drirc`), supported by the v0.4.0 `vk` fallback fix.
- Real 16 GB / 24 GB hardware validation and Radeon 780M remain pending. Public profile evidence: [`evals/profiles-16-24gb-20261229.json`](evals/profiles-16-24gb-20261229.json).

## Quick start

Requirements: Linux + Mesa RADV (`libvulkan`), `g++` C++20, `glslc`, Python 3.10+, `uv`, fast NVMe for the ~22 GB Engram table.

```sh
git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11 && make -j$(nproc) && uv sync

hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 \
  --include "q2pro-2bpw/*" --local-dir /path/to/qwen4-release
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

.venv/bin/python serve.py --model "$MODEL" \
  --engram /path/to/qwen4-engram/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj "$MODEL/mmproj-Qwen4-35B-A3B-BF16.gguf" \
  --capacity 262144 --engine-chunk 2048 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

Profiles: 32 GB → `--capacity 196608` + `CTX=196608` (4×192K); 24 GB cap-sim → `HX_MEM_BUDGET_MIB=20480`; 16 GB cap-sim → `HX_MEM_BUDGET_MIB=12288..13312`, `HX_MULTI_BATCH=0`, `--session-slots 0`. Endpoints: OpenAI `/v1/chat/completions`, `GET /slots`, `GET /debug/memory`. 35 W systemd: `SHIFTER_GFX11_WATTS=35`.

### Checking sparse verification across draft lengths

Set `HX_QSA_VERIFY_PER_ROW=1` before launch to run Qwen4 sparse speculative
verification with the existing per-query attention kernel. By default, GPUs
with cooperative matrices group the selected pools from several draft rows.
Changing a later row can change how earlier rows are grouped for the FP16
reduction, even when the attention mask excludes future tokens.

The per-row path avoids that grouping and may be slower. It leaves dense
attention, prefill, multi-slot batch decoding and expert counts unchanged.
Other sources of numerical differences remain. Unset the variable to restore
the default.

### Optional Qwen4 single-token decode top-k

`HX_DECODE_TOPK` optionally reduces expert selection for single-token Qwen4 decode steps, including one-token feeds. It does not affect batched prefill, MTP draft, multi-slot batch, or verify. Set exactly one digit from `1` to `8`. The value is capped at the model's configured topK. If absent or invalid, the default is unchanged. On a model selecting eight experts per token, `HX_TOPK_MASS_PRESERVE=1` keeps the top-8 denominator when selection is reduced.

Use these settings to select six experts for decode, verification, and lookup copies.

```sh
export HX_DECODE_TOPK=6 HX_SPEC_TOPK=6 HX_SPEC_TOPK_COPY=6 HX_SPEC_ADAPTIVE=0
```

Equal counts do not guarantee identical outputs across execution paths.

## Limits

- Minimum practical RAM: **24 GB**; 16 GB is experimental cap-sim only. Real 24/16 GB hardware pending.
- Native checkpoint + overlays require this runtime; `llama.cpp` cannot load it.
- Rejected after quality gates: `chunk=4096`, `HX_PREFILL_TOPK=6`, `HX_QSA_TOPP=64`. Details in `docs/BENCHMARKS.md`.
- Quality evidence is small (MMLU-300, GSM8K-100, 22-case agentic, needles/formats/sessions); parity within noise.

## Changelog

### v0.4.0 — 2026-12-29

- **Strix Halo (`gfx1151`) verified:** 26 GiB budget, 80 W: decode 117.6/99.5/187.7, prefill 2,241/2,412/2,413, multi-slot 96.7/129.1/149.4, spec 188.5/216.0/206.8, 4×192K 4/4 peak 18.38 GiB.
- **16/24 GB cap-sim profiles:** 24 GB cap20: 4×192K, 1×1M, 1×768K/512K/256K; 16 GB cap12–13: 1×16K–64K (chunk512), 1×116–175K (chunk128), tested with unified RADV heap.
- **`vk` fix:** `alloc_host` fallback now works with RADV unified APU heap (`radv_enable_unified_heap_on_apu=true`); fixes startup with `no memory type for staging`.
- **Docs/evals:** simplified READMEs, added `evals/profiles-16-24gb-20261229.json`; HF only `q2pro-2bpw/`.

### v0.3.0 — 2026-12-24

Q2-PRO 2.0 bpw checkpoint, 32 GB 4×192K verified, 24 GB cap-sim 4×128K, quality/needle/format/session gates, JSON tool-call fallback, HF metadata.

## Docs / license

`evals/README.md` (evals) · `docs/BENCHMARKS.md` (method/charts) · `docs/SUPPORT.md` (hardware/profiles) · `docs/HF_MODEL_CARD.md` · `docs/HF_RELEASE.md` · `hx/README.md` (technical notes) · `docs/EXL3_PIPELINE.md`.
Apache-2.0 (`LICENSE`, `NOTICE`). Base model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B); upstream [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m).

## Qwen4 integration profiles

Use one engine with `--spec-k 4 --mtp-vocab 65536`. Set `ENGINE_MTP_VOCAB_FILE` to the vocabulary file generated by `tools/build_mtp_script.py`. This changes only the draft shortlist.

### Optional settings

- `HX_MTP_EXTEND=1` enables high-confidence-only MTP extension.
- `HX_ADAPTIVE_K=1` enables adaptive K. Add `HX_ADAPTIVE_PATIENT=1` to change the low-acceptance threshold from two rounds to three.
- Set `HX_DECODE_TOPK`, `HX_SPEC_TOPK`, and `HX_SPEC_TOPK_COPY`. Example combinations are `8/6/4` or `6/6/6`, in that order.
- `HX_MB_SHORT_PREFILL=1` and `HX_MB_PIN_PRIORITY=1` enable the short-prefill and pin-priority options.
- `HX_QSA_VERIFY_PER_ROW=1` enables per-row QSA verification.

Validate output quality on your workload before deployment.
