# Hardware, feature and known-limitation matrix

## Hardware support

| GPU / APU | ISA | Status | Notes |
| --- | --- | --- | --- |
| **Radeon 890M / 880M** (Ryzen AI HX 370/470, etc.) | `gfx1150` (RDNA3.5) | **Verified** | All 35 W measurements and HF release were made on Ryzen AI 9 HX 370 / Radeon 890M (16 CU, 32 GB LPDDR5X-7500, Bazzite, RADV 26.3.2, kernel 7.3.8). |
| Radeon 780M (Ryzen 7 8745HS / 7840U, etc.) | `gfx1103` (RDNA3) | **Expected, not yet validated for this release** | Code paths support RDNA3 cooperative-matrix and non-cooperative fallback (`vit_*_rdna2`); a 35 W validation run is still pending. |
| Radeon 8060S / 8050S (Strix Halo) | `gfx1151` (RDNA3.5) | **Expected, not yet validated for this release** | Architecture shares RDNA3.5 kernels; memory/context tuning differs (large unified memory); validation run pending. |
| Discrete AMD Vulkan GPUs | RDNA3/RDNA4 | Not target | Used only as a local engineering bench for relative ablations; no HX 370 performance claims. |
| NVIDIA / Intel / ROCm / CPU | — | Not supported | Pure Vulkan RADV target; no ROCm/HIP/CUDA runtime. |

## Memory / context support

| System RAM | Status | Practical guidance |
| --- | --- | --- |
| **32 GB** (~26 GiB OS usable) | **Verified to 260K (single slot); profiles 2×128K / 4×64K** | Default engine `chunk=2048`: weights 12.38 GiB + runtime/scratch ~1.65 GiB = 14.03 GiB resident; KV/QSA 9,856 B/token (256K = 2.41 GiB). Profiles: **1×256K** (259,921 tokens, code recall 1/1, peak 16.43 GiB; 260,023-token 7/7 + multi-hop), **2×128K** (~16.6 GiB) or **4×64K** (~16.7 GiB) against the **20.67 GiB** device-local heap. Long prompts >32K retain reusable prefixes/sessions when they fit and evict LRU caches/idle slots under live heap + host `MemAvailable` admission (512 MiB reserve). 7-needle matrix passes 28/28 at 32,790/65,557/98,327/130,021; formats 45/45 at 16K, 9/9 at 64K, 4/4 at 130K. **Concurrent profiles verified:** 2×128K (2/2) and 4×64K (4/4) on 32 GB; 1×128K and 2×64K under 17.5 GiB cap (2/2 code recall). |
| **24 GB** (~18–19.5 GiB OS usable) | **Tight; profiles 1×128K / 2×64K** | Profiles: **1×128K** (~15.3 GiB) or **2×64K** (~15.4 GiB), with `--capacity 131072` and optionally `HX_MEM_BUDGET_MIB=17920` (~17.5 GiB cap). Cap test on 32 GB: 1×128K 127,918 tokens code recall 1/1 (wall 129 s), 2×64K 63,922 tokens each code recall 2/2 (wall 142.5 s); 260K is **cleanly rejected HTTP 503 in 1.3 s** instead of OOM. Real 24 GB hardware validation is pending; 256K single-slot needs 32 GB (or further footprint work). Keep vision on-demand (`HX_VISION_ON_DEMAND=1`, 0 MiB idle). |
| **16 GB** | **Not supported by runtime** | Resident engine (~14.0 GiB) does not fit. Isolated NVMe Tier-2 pool/LRU benchmark exists (`src/tier2_nvme.hpp`, `bench/bench_tier2_nvme.cpp`: 4.54 GiB/s QD=8 O_DIRECT; 80% RAM → 95.6% hit/7.87 ms/round) but **is not wired into `qwen4.cpp`**; no `experts.bin`/eviction/prefetch or runtime flag yet. |

## Feature matrix / known limitations

- **Checkpoint format:** native EXL3 directories (2/2.5/3/4 bpw support) and
  upstream Shifter-format GGUF checkpoints (`SHI4`/`SQ4`/`SQ6`); generic
  `llama.cpp` GGUF quant formats are not supported by this fork.
- **Vision:** server needs a BF16/F16 `mmproj` GGUF (`--mmproj`); `HX_VISION_I8=1`
  quantizes it per-row to INT8 **at load time** (`vision.cpp`, `vit_gemm_i8w.comp`)
  and `HX_VISION_ON_DEMAND=1` loads it only for image requests (0 MiB idle). There
  is no separate pre-quantized INT8 mmproj file. The tested BF16 projector
  (`mmproj-Qwen4-35B-A3B-BF16.gguf`) is in the HF model repo.
- **Engram/PLE:** `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB) is required for
  full quality and stays external (ISTA-DASLab source, SHA-256 in model card);
  omitting it disables PLE and changes quality.
- **Context guard / memory policy:** prompts >32K run under live heap/OS admission and, by default
  (`HX_LONG_FREE_SNAPSHOTS=1`), keep reusable prefixes, shared pinned system/tool snapshots,
  parked sessions and multi-batch slot states when they fit; LRU caches are evicted first and idle
  slots are released only as a last resort. Transient checkpoints are skipped before prefill.
  Admission requires live Vulkan device-local/host heap free and host `MemAvailable` to cover
  projected KV/QSA plus `HX_MEM_RESERVE_MIB` (default 512 MiB). Long multi-batch slots park a
  state-only snapshot at prompt end (`HX_MB_KEEP_SLOTS=1`) and resume the longest matching prefix
  incrementally on the next turn; shared system/tool prefixes restore from pinned `sys_split`
  snapshots (`HX_MB_PREFIX_SHARE=1`). Long sessions park in GPU snapshots up to
  `--session-max-tokens` / `HX_SESSION_MAX_TOKENS` (default 131072, LRU). `HX_MEM_BUDGET_MIB`
  (0=off) adds a hard total allocation cap; `GET /debug/memory` reports live budget/usage,
  allocated bytes, committed KV/QSA, snapshots and serve caches. Over-budget long prompts get a
  clean HTTP 503 (`insufficient_memory`) without worker restart; `HX_LONG_MEMORY_GUARD=0`
  disables admission. Verified: filled 260,023-token single slot passes 7/7 + multi-hop on 32 GB;
  32 GB concurrent 2×128K and 4×64K pass; under a 17.5 GiB cap (24 GB profile test) 1×128K and
  2×64K pass and 260K is rejected cleanly. Snapshots are full allocations (state 63.1 MiB;
  KV/QSA 9,856 B/token); slot prefix snapshots are state-only (63.1 MiB) and LRU-evicted.
- **`HX_HEAD_CASCADE` must stay `0`:** `1` caused hallucinated paths and malformed
  XML in ablations; regression check in `tests/test_regressions.py`.
- **Multi-slot:** `HX_MULTI_BATCH=1`, `--session-slots 4`, shared-prefix pinned
  snapshots, long-slot prefix parking (`HX_MB_KEEP_SLOTS=1`), long sessions up to
  `HX_SESSION_MAX_TOKENS`/`--session-max-tokens` (default 131072); 4×30K cold
  shared-prefix wall ~29.9 s (warm 1.84 s), 2×40K serialized ~77.4 s; long-prompt
  profiles 32 GB 2×128K (2/2) and 4×64K (4/4), 24 GB cap-sim 1×128K (1/1) and
  2×64K (2/2). Baselines (`llama.cpp`, stock `shifter-780m`) were not tested multi-slot.
- **Quality and stability evaluation:** raw JSONL and summaries live in `evals/`:
  MMLU-300 / GSM8K-100 and the 22-case agentic suite, plus 7-needle multi-hop tests to
  130K, a 9-case × 5-depth format/malformedness matrix (16K, 64K, 130K spot checks),
  and deep 30K sessions with cache/concurrency isolation. Run them with
  `evals/run_suite.py` or `make eval-suite` (see `evals/README.md`); quality sample
  is indicative only. A multi-batch session-cache invalidation bug found by the
  concurrency test is fixed in `serve.py` with a regression test.
- **16 GB NVMe offload:** benchmark-only; runtime integration not implemented.
- **Baseline comparison:** speed/prefill/memory/quality HX 370 baseline campaign
  complete (`docs/BENCHMARKS.md`); baselines were not tested multi-slot at long context.

## Minimum requirements

- Linux with Mesa RADV (`libvulkan`), `g++` C++20, `glslc` (`shaderc`), Python
  3.10+; fast NVMe recommended for the ~22 GB Engram table.
- Headless terminal profile for 35 W on HX 370 (`sddm` stopped,
  `INFERENCE_FORCE=on /usr/local/bin/inference-perf-boot`); normal desktop use can
  run at lower power with reduced throughput/thermal headroom.
