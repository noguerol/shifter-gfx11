# shifter-gfx11 — technical notes and workflow

Fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) (`877746f`) tuned for AMD RDNA3 / RDNA3.5 APUs, especially **Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`)** with unified LPDDR5X memory, Vulkan/RADV and no ROCm dependency.

The user-facing overview and quick start live in the [root README](../README.md). This file keeps the engineering notes and the command-line workflow.

## Current profile

The release profile targets Qwen4-35B-A3B with a hybrid EXL3 checkpoint and optional calibration overlays:

- `qwen4-e1-smooth12`: 12 smoother MoE layers at 2.5 bpw, the other 28 at 3.0 bpw, plus `mtp3-e6-balanced.safetensors`.
- `lut3g64-v2.bin` + `ENGINE_DENSE_SQ=3`: calibrated 3.25-bpw dense decode copies (attention, GDN, shared expert); prefill expands them to INT8 on the fly.
- `e5_routers_top6_z8.bin` + `HX_SPEC_TOPK=6` + `HX_TOPK_MASS_PRESERVE=1`: norm-aware distilled routers for top-6 expert selection with top-8 mass preservation. Prefill stays at exact top-8.
- `ENGINE_KV_Q4=1`: block-shared sparse paged Q4 KV cache, 144 B per head per position, with `CTX=262144` configured. Cold 7-needle recall is 7/7 at 32K/64K/130K and 260K + multi-hop. KV/QSA is **7,040 B/token** (256K ≈ **1.72 GiB**, 64 shared 4096-token blocks of 27.5 MiB); full blocks are refcount-shared across pinned prefixes and disk V2 snapshots. Profiles: 32 GB **1×256K / 2×128K / 4×64K / 4×70K / 4×128K**; 24 GB cap (`HX_MEM_BUDGET_MIB=17920`, `--capacity 262144`) **1×256K / 2×128K / 1×128K / 2×64K** (real 24 GB hardware pending).
- `HX_HC_UP_I4=1` + FWHT rotation: INT4 hyper-connection up projection path.
- `HX_QSA_TOPP=128`: QSA pool pruning; 7/7 needle recall at 32K/64K/96K/128K and 260K (with multi-hop).
- `HX_HEAD_CASCADE=0`: keep the head cascade disabled; `=1` caused hallucinated paths and malformed XML in ablations.
- `HX_VISION_I8=1` + `HX_VISION_ON_DEMAND=1`: the BF16/F16 `mmproj` is quantized to per-row INT8 at load time and loaded only while an image is processed (no separate INT8 mmproj file).
- Engine prefill scratch: `HX_ENGINE_CHUNK` / `--engine-chunk` / `--chunk` (default `2048`) controls `--chunk` passed to the engine; resident drops from `15.30 GiB` at 4096 to `14.03 GiB` at 2048 (`13.40` at 1024, `13.08` at 512); see `docs/BENCHMARKS.md` for the local prefill trade-off.
- Multi-slot: `HX_MULTI_BATCH=1`, `HX_PREFILL_CHUNK=512`, `--session-slots 4`, CoW snapshots for parked sessions, `HX_BATCH_SPEC=1` for zero-cost suffix-lookup speculation in `B=2..4`. In continuous batching, the first request captures its system/tool prefix at `sys_split` into a pinned snapshot (`HX_MB_PREFIX_SHARE=1`, default), so concurrent agents restore it instead of prefilling it again; `HX_MB_DYNAMIC_CHUNK=1` (default) reduces chunk size when several agents are decoding. Long prompts (>32K) park a state-only snapshot per slot at prompt end (`HX_MB_KEEP_SLOTS=1`, default) and resume the longest matching prefix on the next turn; parked slots are kept at batch idle and evicted LRU only under memory pressure.

`HX_HEAD_CASCADE` must stay `0`: ablations showed that truncating the vocabulary at the head corrupted paths, identifiers and structured tool-call XML. The two multi-slot state bugs (`iqr` stride and frozen `pleTokenRing_`) were also fixed in this fork.

## Reference measurements

Measured on the HX 370 / Radeon 890M class system at 35 W with the profile above; treat them as engineering measurements rather than universal benchmarks:

| Area | Result | Notes |
|---|---:|---|
| Prefill cold, 4K–32K | 938–1,063 tok/s | two passes: 4K 938–982; 16K 1,056–1,063; 32K 1,059 |
| Single-slot code / prose / copy | 63.8 / 56.3 / 107.8 tok/s (means) | 12 prompts/task (2 passes), ~2.7K prompt, 128 out, MTP `K=4`; ranges 56.8–70.2 / 48.1–66.9 / 98.1–114.8 |
| Multi-slot aggregate decode `B=2/3/4` | 64.5 / 82.5 / 88.7 tok/s aggregate | Direct `decode_batch`, 35 W, median 12 rounds; per-slot 32.3/27.5/22.2; speedup 1.01×/1.29×/1.39× vs single-slot code mean 63.8 |
| Multi-slot `B=2 K=2/3`, `B=4 K=1` | 102.3 / 108.1 / 108.6 agg tok/s @100% | `decode_batch_spec_k`; conditional on acceptance, not expected throughput |
| Session / cache / concurrency | 5/5 · 2/2 · 2/2 | 30K deep session, same-prefix isolation 2/2, two concurrent unique sessions 2/2, 0 malformed; formats 45/45 at 16K, 9/9 at 64K, 4/4 at 130K |

Memory guard: multi-batch admission is bounded by `HX_MB_MAX_ACTIVE_TOKENS` (default 150000); long prompts (>32K) enter multi-batch when `HX_MULTI_BATCH_LONG=1` (default). Transient checkpoints are skipped unless `HX_LONG_KEEP_CHECKPOINTS=1`; reusable prefixes, shared pins, parked sessions and slot snapshots are kept when they fit, LRU caches are evicted first, and idle slots are released only if live Vulkan heap free plus host `MemAvailable` cannot cover projected KV/QSA + `HX_MEM_RESERVE_MIB` (default 512). Long sessions can be parked in GPU snapshots up to `HX_SESSION_MAX_TOKENS` / `--session-max-tokens` (default 131072); `HX_LONG_KEEP_CHECKPOINTS=0` skips extra per-turn checkpoints. `HX_MEM_BUDGET_MIB` adds an optional hard total-allocation cap (e.g. 17920 for a 24 GB profile). Over-budget requests get a clean HTTP 503 instead of OOM; `GET /debug/memory` reports live heap budget/usage and cache state. Avoid running multiple 256K contexts simultaneously on a 32 GB APU (single 256K slot verified).

Memory: the model logs `resident 14.03 GiB` at default `chunk=2048` (`15.30 GiB` at `chunk=4096`), `state 63.1 MiB`, and **7,040 B/token** for KV + QSA index storage (**1,760 MiB** at 262144 positions; sparse 4096-token blocks committed on demand, shared by refcount). Fresh load allocates 14.17 GiB including 2 pinned snapshots (device-local heap 20.67 GiB, ~6.6 GiB free). A filled 260K single slot fits with ~4.2 GiB free; a 20K system prefix pin saves 198.6 MiB read in 0.03 s and resumes in ~0.56 s. **Profiles:** 32 GB → 1×256K, 2×128K, 4×64K/4×70K or 4×128K (P3-1); 24 GB cap → 1×256K (~15.8 GiB), 2×128K (~15.9 GiB), 1×128K or 2×64K under 17.5 GiB cap. **Long-prompt multi-batch:** 2×128K 2/2 (294 s), 4×70K 4/4 (316 s) concurrent on 32 GB; 1×256K 287 s, 2×128K 296 s, 1×128K 128 s, 2×64K 142 s under 17.5 GiB cap.

Quality release evaluation (raw JSONL in `evals/`) on `qwen4-e1-smooth12 + E5-6K`: `MMLU-300 234/300 (78.0 %, 95 % CI 72.97–82.32, trunc=1, no_fmt=8)`, `GSM8K-100 96/100 (96.0 %, CI 90.16–98.43, trunc=0)`, combined `330/400 (82.5 %)`; small sample, indicative only. Agentic smoke suite: 22/22.

## Techniques evaluated and not included

- Zero-shot expert pruning (`256 → 224`): saved ~1.4 GiB but GSM8K collapsed; rejected.
- 2-bit dense copies (`ENGINE_DENSE_SQ=2`, RTN/QAT): speed record in `B=4`, but GSM8K loss remained; kept opt-in/research only.
- EXL3 2.5-bpw expert decode: unpacking cost outweighed byte savings; LUT3 dense path won.
- `svh` diagonal ridge (`HX_SVH_PACK`), HC cascade, aggressive KV compression, INT4 HC without `QK` rotation: rejected by quality or stability.
- EAGLE-3 and NVMe expert streaming (`src/tier2_nvme.hpp`, `bench/bench_tier2_nvme.cpp`): benchmark/prototype only. The QD=8 `O_DIRECT` + LRU pool was measured on the HX 370 test machine (4.54 GiB/s random 1.17 MiB reads; 80% RAM → 95.6% hit / 7.87 ms/round), but the header is unused and the benchmark simulates offsets; there is no runtime offload path in `qwen4.cpp` yet.

## Workflow

```sh
make -j                      # build engine and SPIR-V
bash hx/run.sh qwen          # guarded server with the release defaults
bash hx/core.py <model> --check
bash hx/trial.sh <label> qwen --reps 6 --tasks code,prose,copy --sizes 6200
```

Set `MODEL_DIR`, `ENGRAM`, `MMPROJ`, `CACHE_DIR`, `CTX` and `SERVE_EXTRA_ARGS` for your paths. `hx/variant.sh` benchmarks checkpoints on an isolated lab port without touching the live service configuration. `hx/guard.py` stops only its process group when available RAM, GPU temperature or AC power leaves the safe range.

On systemd, `hx/shifter-gfx11@.service` is a generic template; configure `User`, `WorkingDirectory`, `PORT`, `CTX`, model paths and `SHIFTER_GFX11_WATTS` in a drop-in. The helper in `hx/power` saves/restores the platform power limits and CPU governor.

## Correctness checks

- `hx/core.py --check` compares batched verify/rollback with single-token decoding; argmax agreed for Qwen4 T=2–5 and Inkling T=2–8 in validation checks.
- `hx/test_hx.cpp` covers sampler ties, NaNs, top-k, remapping and suffix lookup with and without AVX-512.
- Use `--check-verify` after changing quant formats or shaders; compare exact tokens and state rollback, not just fluent text.
- `evals/run_suite.py` (or `make eval-suite`) runs the reproducible stack: MMLU/GSM/agentic quality, 7-needle multi-hop to 128K and 260K, 9-case × 5-depth malformedness matrix, and deep sessions with prefix-cache/concurrency isolation. Results and methodology are in `evals/README.md`; unit tests for validators/haystack are in `tests/test_eval_suites.py` and memory guard tests in `tests/test_memory_guard.py`.
- Known fixed issue: multi-batch requests share slots 0..3 with the single-slot live state; `serve.py` now invalidates single-slot live bookkeeping in `_mb_loop` so a later identical prefix cannot reuse the wrong conversation state (regression test in `tests/test_regressions.py`).
- Do not run two heavy inference jobs at once on a unified-memory APU: both compete for the same bandwidth and can trigger the guard.

