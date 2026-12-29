# Hardware, feature and known-limitation matrix

## Hardware support

| GPU / APU | ISA | Status | Notes |
| --- | --- | --- | --- |
| **Radeon 890M / 880M** (Ryzen AI HX 370/470, etc.) | `gfx1150` (RDNA3.5) | **Verified** | All 35 W measurements and HF release were made on Ryzen AI 9 HX 370 / Radeon 890M (16 CU, 32 GB LPDDR5X-7500, Bazzite, RADV 26.3.2, kernel 7.3.8). |
| Radeon 780M (Ryzen 7 8745HS / 7840U, etc.) | `gfx1103` (RDNA3) | **Expected, not yet validated for this release** | Code paths support RDNA3 cooperative-matrix and non-cooperative fallback (`vit_*_rdna2`); a 35 W validation run is still pending. |
| Radeon 8060S / 8050S (Strix Halo) | `gfx1151` (RDNA3.5) | **Verified (26 GiB budget, performance 80 W)** | Ryzen AI Max+ 395 / Radeon 8060S, 128 GB host constrained to 26 GiB (`MemoryMax=26G`, `MemorySwapMax=0`, `HX_MEM_BUDGET_MIB=26624`); Q2-PRO decode 117.6/99.5/187.7 tok/s, prefill 2,241/2,412/2,413 tok/s, 4×192K 4/4 peak 18.38 GiB; quality/needles/formats/sessions parity. Real 24 GB hardware still pending. |
| Discrete AMD Vulkan GPUs | RDNA3/RDNA4 | Not target | Used only as a local engineering bench for relative ablations; no HX 370 performance claims. |
| NVIDIA / Intel / ROCm / CPU | — | Not supported | Pure Vulkan RADV target; no ROCm/HIP/CUDA runtime. |

## Memory / context support

| System RAM | Status | Practical guidance |
| --- | --- | --- |
| **32 GB** (~26 GiB OS usable) | **Verified: 4×192K max; also 1×256K / 2×128K / 4×64K-70K / 4×128K** | Q2-PRO default `chunk=2048`: **12.72 GiB resident** (arenas 11.07 GiB + runtime 1.65 GiB); block-shared KV/QSA **7,040 B/token** (256K ≈ **1.72 GiB**); heap device-local **20.67 GiB**. Verified max **4 active slots × 192K = 768K tokens** (192,023 tokens each, wall 934 s, peak **18.81 GiB**, ≥1.96 GiB free) plus **1×256K** (260K 7/7 needles + multi-hop), **2×128K**, **4×64K/70K**, **4×128K**. Active multi-batch concurrency is capped at **4 slots** in `serve.py`; extra `--session-slots` park conversations. Full blocks shared by refcount; disk V2 snapshots (`SHFTKVK2`) load in ~0.03 s and restore a prompt in ~0.56 s. Long prompts release idle slots only as needed under live heap + `MemAvailable` + 512 MiB reserve. |
| **24 GB** (~18–19.5 GiB OS usable) | **Cap-simulated: 4×128K max; also 1×256K / 2×128K / 1×128K / 2×64K** | With `HX_MEM_BUDGET_MIB=17920` (~17.5 GiB cap) and `--capacity 262144`: **4×128K** (512K tokens total; wall **602 s**, peak **16.65 GiB**, ≥4.43 GB free), **1×256K** (260K needles 7/7+multi-hop; ~14.56 GiB), **2×128K**, **1×128K**, **2×64K**. Real 24 GB hardware validation still pending. Keep vision on-demand (`HX_VISION_ON_DEMAND=1`, 0 MiB idle). |
| **16 GB** | **Experimental cap-sim only; real hardware not validated** | With Q2-PRO, `HX_MEM_BUDGET_MIB=12288` (12 GiB cap), `--engine-chunk 512`, `--capacity 8192`, `HX_MULTI_BATCH=0`, `--session-slots 0`: **1 slot × 8K** verified (prompt 8,023 tokens, code recall OK, idle 11.73 GiB, peak/final ~11.9 GiB; `chunk=128` also works, plus 2×3K with chunk128). Idle minimum with chunk512/128 is 11.73/11.50 GiB; real 16 GB OS/GPU headroom is tight and unvalidated. Default practical minimum remains **24 GB**. Isolated NVMe Tier-2 benchmark exists (`src/tier2_nvme.hpp`, 4.54 GiB/s QD=8) but is **not wired** into `qwen4.cpp`. |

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
  allocated bytes, shared/private physical blocks, committed KV/QSA, snapshots and serve caches.
  Over-budget long prompts get a clean HTTP 503 (`insufficient_memory`) without worker restart;
  `HX_LONG_MEMORY_GUARD=0` disables admission. Verified: 260,023-token single slot 7/7 + multi-hop;
  32 GB concurrent **4×192K** (4/4, 768K tokens), 4×128K, 2×128K, 4×70K; under a 17.5 GiB cap
  (24 GB cap-sim) **4×128K** (4/4, 512K tokens), 1×256K and 2×128K pass; 16 GB cap-sim 1×8K with
  chunk512. Snapshots share full 4096-token KV/QSA blocks via refcount and
  copy only the partial tail (state 63.1 MiB; KV/QSA 7,040 B/token); slot prefix snapshots are
  state-only and LRU-evicted.
- **`HX_HEAD_CASCADE` must stay `0`:** `1` caused hallucinated paths and malformed
  XML in ablations; regression check in `tests/test_regressions.py`.
- **Multi-slot:** `HX_MULTI_BATCH=1`, `--session-slots 4`, shared-prefix pinned
  snapshots, long-slot prefix parking (`HX_MB_KEEP_SLOTS=1`), long sessions up to
  `HX_SESSION_MAX_TOKENS`/`--session-max-tokens` (default 131072); 4×30K cold
  shared-prefix wall ~29.9 s (warm 1.84 s), 2×40K serialized ~77.4 s; long-prompt
  profiles 32 GB **4×192K** (4/4), 4×128K, 2×128K, 1×256K; 24 GB cap-sim **4×128K**
  (4/4), 1×256K, 2×128K, 1×128K, 2×64K; 16 GB cap-sim experimental 1×8K. Baselines (`llama.cpp`,
  stock `shifter-780m`) were not tested multi-slot.
- **Quality and stability evaluation:** raw JSONL and summaries live in `evals/`:
  MMLU-300 / GSM8K-100 and the 22-case agentic suite, plus 7-needle multi-hop tests to
  130K, a 9-case × 5-depth format/malformedness matrix (16K, 64K, 130K spot checks),
  and deep 30K sessions with cache/concurrency isolation. Latest Q2-PRO run: MMLU
  232/300 (77.33%), GSM 97/100 (97.0%), agentic 22/22, needles 7/7+multi-hop at
  32K–260K, formats 45/45 at 16K + full-context 260K checks, sessions 5/5
  (cache/concurrency isolation 2/2). Tool-call JSON-fence fallback and session
  history preservation are covered by unit/regression tests (134 tests OK,
  1 skipped). Run them with
  `evals/run_suite.py` or `make eval-suite` (see `evals/README.md`); quality sample
  is indicative only. A multi-batch session-cache invalidation bug found by the
  concurrency test is fixed in `serve.py` with a regression test.
- **16 GB NVMe offload:** benchmark-only; runtime integration not implemented. Q2-PRO
  with chunk512/128 and 12 GiB cap-sim is experimental for ~8K single-slot use only;
  real 16 GB hardware is not validated.
- **Baseline comparison:** speed/prefill/memory/quality HX 370 baseline campaign
  complete (`docs/BENCHMARKS.md`); baselines were not tested multi-slot at long context.

## Minimum requirements

- Linux with Mesa RADV (`libvulkan`), `g++` C++20, `glslc` (`shaderc`), Python
  3.10+; fast NVMe recommended for the ~22 GB Engram table.
- Headless terminal profile for 35 W on HX 370 (`sddm` stopped,
  `INFERENCE_FORCE=on /usr/local/bin/inference-perf-boot`); normal desktop use can
  run at lower power with reduced throughput/thermal headroom.
