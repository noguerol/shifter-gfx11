# shifter-gfx11 — technical notes and workflow

Fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) (`877746f`) tuned for AMD RDNA3 / RDNA3.5 APUs, especially **Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`)** with unified LPDDR5X memory, Vulkan/RADV and no ROCm dependency.

The user-facing overview and quick start live in the [root README](../README.md). This file keeps the engineering notes and the command-line workflow.

## Current profile

The release profile targets Qwen4-35B-A3B with EXL3 checkpoints and optional calibration overlays:

- **Primary `qwen4-q2pro` (Q2-PRO 2.0 bpw):** 12 sensitive MoE layers at 3.0 bpw, 16 at 2.5, 12 soft layers at 2.0 (expert avg 2.50 bpw), dense 7, head 4, MTP 3, vision 6, embed 6; **12.72 GiB resident**; `mtp3-q2pro-ft` re-distilled MTP. **Legacy `qwen4-e1-smooth12`:** 12 MoE layers 2.5 bpw + 28 at 3.0 bpw + `mtp3-e6-balanced`, resident 14.03 GiB, kept on HF root as the higher-precision checkpoint.
- `lut3g64-v2.bin` + `ENGINE_DENSE_SQ=3`: calibrated 3.25-bpw dense decode copies (attention, GDN, shared expert); prefill expands them to INT8 on the fly.
- `e5_routers_top6_z8.bin` + `HX_SPEC_TOPK=6` + `HX_TOPK_MASS_PRESERVE=1`: norm-aware distilled routers for top-6 expert selection with top-8 mass preservation. Prefill stays at exact top-8.
- `ENGINE_KV_Q4=1`: block-shared sparse paged Q4 KV cache, 144 B per head per position, with `CTX=262144` configured. Cold 7-needle recall is 7/7 at 32K/64K/130K and 260K + multi-hop. KV/QSA is **7,040 B/token** (256K ≈ **1.72 GiB**, 64 shared 4096-token blocks of 27.5 MiB); full blocks are refcount-shared across pinned prefixes and disk V2 snapshots. Profiles (Q2-PRO): 32 GB **4×192K / 1×256K / 2×128K / 4×64K / 4×70K / 4×128K** (max 4 active slots); 24 GB cap (`HX_MEM_BUDGET_MIB=17920`, `--capacity 262144`) **4×128K / 1×256K / 2×128K / 1×128K / 2×64K** (real 24 GB hardware pending); 16 GB experimental cap-sim (12 GiB, chunk512, capacity8192, 1 slot) **1×8K**.
- `HX_HC_UP_I4=1` + FWHT rotation: INT4 hyper-connection up projection path.
- `HX_QSA_TOPP=128`: QSA pool pruning; 7/7 needle recall at 32K/64K/96K/128K and 260K (with multi-hop).
- `QWEN4_QSA_WINDOW=1`: opt-in windowed radix QSA selector for rows with >2048 pools (adapted from upstream #74 to the runtime `HX_QSA_TOPP` 32..512); selection is bit-identical to the CPU reference in `tests/qwen4_qsa_window.cpp`; off by default.
- `HX_HEAD_CASCADE=0`: keep the head cascade disabled; `=1` caused hallucinated paths and malformed XML in ablations.
- `HX_VISION_I8=1` + `HX_VISION_ON_DEMAND=1`: the BF16/F16 `mmproj` is quantized to per-row INT8 at load time and loaded only while an image is processed (no separate INT8 mmproj file).
- **BF16 → EXL3 reproducible encoder pipeline:** see `docs/EXL3_PIPELINE.md` (`hx/exl3_pipeline/build_unified.py`, exllamav3 patch + mixed recipe, plan/output validation).
- Engine prefill scratch: `HX_ENGINE_CHUNK` / `--engine-chunk` / `--chunk` (default `2048`) controls `--chunk` passed to the engine; Q2-PRO resident is `12.72 GiB` at 2048 (`11.73` at 512, `11.50` at 128 on HX 370 capacity4096; legacy 14.03 GiB at 2048); see `docs/BENCHMARKS.md`.
- Multi-slot: `HX_MULTI_BATCH=1`, `HX_PREFILL_CHUNK=512`, `--session-slots 4`, CoW snapshots for parked sessions, `HX_BATCH_SPEC=1` for zero-cost suffix-lookup speculation in `B=2..4`. In continuous batching, the first request captures its system/tool prefix at `sys_split` into a pinned snapshot (`HX_MB_PREFIX_SHARE=1`, default), so concurrent agents restore it instead of prefilling it again; `HX_MB_DYNAMIC_CHUNK=1` (default) reduces chunk size when several agents are decoding. Long prompts (>32K) park a state-only snapshot per slot at prompt end (`HX_MB_KEEP_SLOTS=1`, default) and resume the longest matching prefix on the next turn; parked slots are kept at batch idle and evicted LRU only under memory pressure.

`HX_HEAD_CASCADE` must stay `0`: ablations showed that truncating the vocabulary at the head corrupted paths, identifiers and structured tool-call XML. The two multi-slot state bugs (`iqr` stride and frozen `pleTokenRing_`) were also fixed in this fork.

## Reference measurements

Measured on the HX 370 / Radeon 890M class system at 35 W with the profile above; treat them as engineering measurements rather than universal benchmarks:

| Area | Result | Notes |
|---|---:|---|
| Prefill cold, 4K–32K | 986 / 1,067 / 1,065 tok/s | Q2-PRO two-pass result (legacy 960/1,060/1,059); 16K/32K cold |
| Single-slot code / prose / copy | 62.9 / 54.8 / 104.8 tok/s (means) | Q2-PRO+ft160, 12 samples/task; paired legacy baseline 63.0/55.6/106.1 (within ±3 %) |
| Multi-slot aggregate decode `B=2/3/4` | 63.8 / 78.6 / 88.7 tok/s aggregate | Direct `decode_batch`, 35 W, median 12 rounds; per-slot 31.9/26.2/22.2; speedup 1.01×/1.25×/1.41× vs single-slot code mean 62.9 |
| Multi-slot `B=2 K=2/3`, `B=4 K=1` | 104.0 / 109.6 / 112.4 agg tok/s @100% | `decode_batch_spec_k`; conditional on acceptance, not expected throughput |
| Session / cache / concurrency | 5/5 · 2/2 · 2/2 | Q2-PRO 30K deep session, same-prefix isolation 2/2, concurrent unique sessions 2/2, 0 malformed; formats 45/45 at 16K + full-context 260K checks |

Memory guard: multi-batch admission is bounded by `HX_MB_MAX_ACTIVE_TOKENS` (default 150000); long prompts (>32K) enter multi-batch when `HX_MULTI_BATCH_LONG=1` (default). Transient checkpoints are skipped unless `HX_LONG_KEEP_CHECKPOINTS=1`; reusable prefixes, shared pins, parked sessions and slot snapshots are kept when they fit, LRU caches are evicted first, and idle slots are released only if live Vulkan heap free plus host `MemAvailable` cannot cover projected KV/QSA + `HX_MEM_RESERVE_MIB` (default 512). Long sessions can be parked in GPU snapshots up to `HX_SESSION_MAX_TOKENS` / `--session-max-tokens` (default 131072); `HX_LONG_KEEP_CHECKPOINTS=0` skips extra per-turn checkpoints. `HX_MEM_BUDGET_MIB` adds an optional hard total-allocation cap (e.g. 17920 for a 24 GB profile). Over-budget requests get a clean HTTP 503 instead of OOM; `GET /debug/memory` reports live heap budget/usage and cache state. Avoid running multiple 256K contexts simultaneously on a 32 GB APU (single 256K slot verified).

Memory: Q2-PRO logs `resident 12.72 GiB` at default `chunk=2048` (arenas 11.07 GiB + runtime 1.65 GiB; legacy 14.03 GiB), `state 63.1 MiB`, and **7,040 B/token** for KV + QSA index storage (**1,760 MiB** at 262144 positions; sparse 4096-token blocks committed on demand, shared by refcount). Device-local heap is 20.67 GiB. A filled 260K single slot allocates ~14.56 GiB; a 20K system prefix pin saves 198.6 MiB read in 0.03 s and resumes in ~0.56 s. **Profiles (Q2-PRO):** 32 GB → **4×192K max** (768K tokens, peak 18.81 GiB, wall 934 s), 1×256K, 2×128K, 4×64K/70K, 4×128K; 24 GB cap → **4×128K** (512K tokens, peak 16.65 GiB <17.5 GiB, wall 602 s), 1×256K, 2×128K, 1×128K, 2×64K; 16 GB cap-sim exp → 1×8K (chunk512, capacity8192, 1 slot; real hardware pending). Active multi-batch slots are capped at 4. **Long-prompt multi-batch:** 4×192K 4/4 (934 s), 4×128K 4/4 (597 s legacy), 4×70K 4/4 (316 s), 2×128K 2/2 (294 s); under 17.5 GiB cap 4×128K 4/4 (602 s).

Quality release evaluation (raw JSONL in `evals/`) on Q2-PRO + `mtp3-q2pro-ft`: `MMLU-300 232/300 (77.33 %, 95 % CI 72.27–81.71, trunc=3, no_fmt=18)`, `GSM8K-100 97/100 (97.0 %, CI 91.55–98.97, trunc=1, no_fmt=1)`, combined `329/400 (82.25 %)`; small sample, indicative only. Agentic smoke suite: 22/22. Legacy `qwen4-e1-smooth12`: MMLU 234/300 (78.0 %), GSM 96/100 (96.0 %), combined 330/400 (82.5 %), agentic 22/22.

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

