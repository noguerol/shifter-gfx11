# HX 370 / Radeon 890M — 35 W head-to-head benchmarks

Measured on the same HX 370 test machine, in serial runs, with the same prompts, task mix and power profile. This page compares three real-world ways
to run **Qwen4-35B-A3B** on a 32 GB Bazzite/RADV laptop APU:

1. **`shifter-gfx11`** *(this fork)* — Q2-PRO 2.0 bpw primary checkpoint at 35 W (legacy 3.0/2.5 bpw row shown where useful).
2. **`shifter-780m`** *(upstream, stock)* — original engine and stock EXL3 3 bpw checkpoint.
3. **`llama.cpp` vanilla** — `b13327` Vulkan server with an equivalent Unsloth GGUF.

The charts live in [`docs/charts/`](charts/) and are generated from the checked-in
summary [`data.json`](benchmarks/data.json) by
[`make_charts.py`](benchmarks/make_charts.py).

---

## Results

### Single-slot decode speed (`tok/s`)

`hx/http_bench.py`: 6 prompts per task × 2 cycles = **12 samples/task**, ~2.7K-token
prompt, 128 greedy output tokens, no thinking, one request at a time.

| Runtime | Code | Prose | Copy / edit |
| --- | ---: | ---: | ---: |
| **`shifter-gfx11` (Q2-PRO)** | **64.6** (56.2–72.7) | **55.3** (48.0–63.2) | **104.5** (93.9–109.9) |
| `shifter-gfx11` (legacy 3.0 bpw) | 63.8 (56.8–70.2) | 56.3 (48.1–66.9) | 107.8 (98.1–114.8) |
| `shifter-780m` stock | 52.5 (45.0–60.9) | 40.2 (36.2–46.5) | 64.4 (60.7–69.9) |
| `llama.cpp` b13327 | 23.6 (22.8–24.2) | 23.4 (22.9–24.3) | 24.2 (24.0–24.3) |

*Mean (observed min–max).* Q2-PRO row refreshed **2026-12-28** on the current main build (12 samples/task; previous campaign 62.9 / 54.8 / 104.8; paired release baseline 63.0 / 55.6 / 106.1). Relative to `llama.cpp`, Q2-PRO is **2.7× / 2.4× / 4.3×** faster on code / prose / copy; relative to stock `shifter-780m`, **1.23× / 1.38× / 1.62×**.

> Only `shifter-gfx11` was tested multi-slot. Its direct `decode_batch` steady
> state at 35 W (Q2-PRO, refreshed 2026-12-28) is **B=2 63.7 · B=3 79.6 · B=4 90.2 aggregate tok/s**; per-slot
> speed is **31.9 / 26.5 / 22.6 tok/s** and speedup vs the single-slot code mean
> (64.6 tok/s) is **0.99× / 1.23× / 1.40×**. Previous campaign: B2/B3/B4
> 63.8 / 78.6 / 88.7; spec @100 % is now **101.9 / 108.3 / 110.9**
> (B2K2/B2K3/B4K1, conditional). Aggregate = tokens/s summed across
> active slots; scaling is memory-bandwidth limited. HTTP end-to-end wall time
> includes cold prefill and staggered turns and is not decode throughput; see the
> aggregate chart below.

### Cold prefill throughput (`tok/s`)

`hx/ctx_http.py`: same corpus, cold prompt, 32 output tokens. `llama.cpp` was run
with `cache_prompt=false` to disable its automatic prefix cache.

| Prompt tokens | `shifter-gfx11` | `shifter-780m` | `llama.cpp` |
| ---: | ---: | ---: | ---: |
| 4,144 (4K) | **975** (4.2 s) | 859 (4.8 s) | 417 (9.9 s) |
| 16,432 (16K) | **1,062** (15.5 s) | 1,009 (16.3 s) | 417 (39.4 s) |
| 32,816 (32K) | **1,061** (30.9 s) | 971 (33.8 s) | 402 (81.6 s) |

*Throughput (TTFT) for Q2-PRO + `mtp3-q2pro-ft`, refreshed 2026-12-28 (previous campaign 986 / 1,067 / 1,065); legacy checkpoint measured 960 / 1,060 / 1,059. Q2-PRO is **2.3–2.6×** faster than `llama.cpp` and **1.05–1.14×** faster than stock `shifter-780m` on cold prefill.

### Prefill tuning sweep (experimental, opt-in — not the published default)

Direct engine `--prefill`, 16K random-token prompt, MTP K=4 loaded, 35 W; the default HTTP row is the serving benchmark above:

| Config | Path | 16K prefill | Resident |
| --- | --- | ---: | ---: |
| Default `chunk=2048`, `HX_QSA_TOPP=128`, prefill top-8 | HTTP serving | **1,062 tok/s** | 12.71 GiB |
| Default `chunk=2048`, `HX_QSA_TOPP=128`, prefill top-8 | direct engine, MTP K=4 | 1,092 tok/s | 12.71 GiB |
| `--chunk 4096 HX_PREFILL_TOPK=6 HX_QSA_TOPP=64` | direct engine, MTP K=4 | **1,267 tok/s** (+16 %) | 13.98 GiB |
| `--chunk 8192 HX_PREFILL_TOPK=6 HX_QSA_TOPP=64` | direct engine, MTP K=4 | 1,244 tok/s | 16.51 GiB |
| `--chunk 4096 HX_PREFILL_TOPK=6 HX_QSA_TOPP=64` | earlier direct sweep, no MTP | 1,257–1,303 tok/s | 13.53 GiB |
| `--chunk 8192 HX_PREFILL_TOPK=6 HX_QSA_TOPP=64` | earlier direct sweep, no MTP | 1,321 tok/s | 16.06 GiB |
| `--chunk 4096 HX_PREFILL_TOPK=5 HX_QSA_TOPP=64` | earlier direct sweep, no MTP | 1,350 tok/s (quality risk) | 13.53 GiB |

**Gate result (2026-12-28):** `HX_PREFILL_TOPK=6 + HX_QSA_TOPP=64` at `chunk=2048`
(HTTP, 35 W) improved prefill to **1,075 / 1,171 / 1,173 tok/s** at 4K/16K/32K
(+10.3/+10.3/+10.6 % vs baseline 975/1,062/1,061), and passed agentic 22/22,
needles 32K/64K/130K (7/7 + multi-hop each) and hygiene, **but regressed quality**:
MMLU-300 215/300 = 71.67 % (CI 66.32–76.47) vs 232/300 = 77.33 % (CI 72.27–81.71),
GSM8K-100 95/100 = 95.0 % vs 97/100 = 97.0 %, combined 310/400 = 77.5 % vs
329/400 = 82.25 %. It was therefore **rejected and rolled back** to the production
profile (`HX_QSA_TOPP=128`, prefill top-8, `chunk=2048`). `chunk=4096` alone also
failed the gate: HTTP prefill 1,052/1,114/1,126 tok/s (+5 %) and MMLU 232/300
matched, but GSM8K dropped to 92/100 (1 trunc, 1 no_fmt) and resident grew
+1.27 GiB, so it was rejected. `chunk=8192` adds +3.8 GiB and does not fit the
verified 4×192K (20.67 GiB device-local heap) or 24 GB cap profiles; top-5 is a
quality risk; the direct sweep excludes HTTP/tokenization and MTP prompt-tail KV.
Isolation (same build/35 W, HTTP): `HX_PREFILL_TOPK=6` alone gives
1,065/1,137/1,140 tok/s (+7.1–9.2 %) and reproduces MMLU **215/300** (the MMLU
regression culprit); `HX_QSA_TOPP=64` alone gives 1,000/1,082/1,082 tok/s
(+2.0–2.6 %), keeps MMLU **232/300** but drops GSM8K to **92/100** (1 trunc,
1 no_fmt). Both rejected individually. Separately, `QWEN4_QSA_WINDOW=1` is a
bit-exact selector and off by default: selector microbenchmark 64K-pool row
53–61 µs → 11–14 µs, 262K 191–355 µs → 31–147 µs; end-to-end HTTP A/B with
identical outputs gives **32K 1,072 vs 1,069 tok/s** and **130K 1,015 vs 998 tok/s
(+1.7 %)** (30.6 s vs 30.7 s; 128.1 s vs 130.3 s), no memory/quality change.
This is the adopted safe opt-in in the reference profile; it is not the source
of the ~1,300 tok/s sweep.

### Quality evaluation (small eval)

`hx/eval.py` was run for all three runtimes with the same protocol: MMLU-300 (32-token
budget, `stop=["\\n"]`, strict single-letter parser) + GSM8K-100 (1024-token budget,
strict `####` parser), greedy, no thinking, seed 1234. Dataset hashes and raw JSONL
are in [`evals/`](../evals/README.md).

| Runtime | MMLU-300 | GSM8K-100 | Combined (400) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`shifter-gfx11` (Q2-PRO)** | **232/300 (77.33%)** | 97/100 (97.0%) | **329/400 (82.25%)** | CI95 `72.27–81.71` / `91.55–98.97` / `78.20–85.68`; trunc `3`/`1`; no-fmt `18`/`1` |
| `shifter-gfx11` (legacy 3.0 bpw) | 234/300 (78.0%) | 96/100 (96.0%) | 330/400 (82.5%) | CI95 `72.97–82.32` / `90.16–98.43` / `78.47–85.91`; trunc `1`/`0`; no-fmt `8`/`1` |
| `shifter-780m` stock | 231/300 (77.0%) | 97/100 (97.0%) | 328/400 (82.0%) | CI95 `71.91–81.4` / `91.55–98.97` / `77.94–85.46`; trunc `1`/`0`; no-fmt `6`/`0` |
| `llama.cpp` b13327 | 226/300 (75.33%) | 96/100 (96.0%) | 322/400 (80.5%) | CI95 `70.16–79.87` / `90.16–98.43` / `76.33–84.08`; trunc `5`/`0`; no-fmt `23`/`0` |

**Agentic smoke suite (22 deterministic cases):** all three runtimes
scored **22/22** (10/10 tool calls, 6/6 JSON-schema outputs, 6/6 Python code edits);
mean per-case latency was ~0.9 s (`shifter-gfx11`), ~0.9 s (`shifter-780m`) and
~1.9 s (`llama.cpp`) on their 35 W servers. This is a small smoke suite, not a broad
tool-use/coding benchmark. Raw results: `evals/agentic-*.raw.jsonl`.

*Small 300/100 sample, indicative only.* Differences of ~2–3 pp have overlapping 95%
Wilson CIs; no statistically significant quality edge is claimed.

### Baseline fairness notes (HX 370, 35 W)

- **llama.cpp config sweep (short 64-token runs, 1 prompt/task):**
  - Q8 KV baseline: code/prose/copy ~23.6/23.4/24.2 tok/s (12-sample campaign).
  - `-ctk q4_0 -ctv q4_0` (KV Q4): 23.99/24.02/24.15 tok/s, prefill ~445–450 tok/s
    (vs 417–435 Q8 cold) — same decode class, no large gain.
  - `-ub 512` (b=2048): decode 22.98/24.18/24.28 tok/s; prefill was served from
    llama.cpp's prefix cache (TTFT ~0.1 s), so prefill is not comparable; decode is
    within noise.
  - `-np 4` multi-slot: 2 concurrent short prompts wall 2.04 s (latencies 1.05–2.04 s),
    4 concurrent short prompts wall 5.17 s (1.62–5.17 s), all 200 OK. Tiny prompts, so
    this verifies multi-slot works but does not replace a mixed long-agent benchmark.
  - Decode length: 16,434-token prompt prefill 430 tok/s / decode ~21.7 tok/s;
    32,818-token prompt prefill 416 tok/s / decode ~18.9 tok/s (model answered "OK"
    in ~2 tokens, so the decode estimate is over a very short output; prefill is
    the reliable number). `UD-Q4_K_XL` (36 GB) does not fit 26 GiB; `UD-IQ3_XXS`
    remains the feasible GGUF.
- **shifter-780m original serve.py vs fork serve.py:** one-pass 64-token HTTP
  means with the stock upstream engine and same flags:
  - fork `serve.py`: code 45.83, prose 43.24, copy 56.51 tok/s.
  - original `877746f serve.py`: code 45.85, prose 42.20, copy 54.71 tok/s.
  - Difference ≤~3% (run-to-run noise); HTTP overhead is not driving the baseline gap.
    Upstream 16K/32K cold prefill: 986/964 tok/s (decode response was 1 token “OK”).
- **Baseline limitations:** shifter-780m and llama.cpp were not tested multi-slot at long
  context; baseline quality raw JSONL and summaries are published in `evals/`.
  Full temperature/consumption and p50/p95 mixed-agent traces remain future work.

### Context and memory at 262,144 positions

All three stacks were loaded with a 262,144-position server (`max_model_len=262144`) on this 32 GB machine (26 GiB usable RAM). The table separates model weights, runtime/workspace/state, full-context KV/QSA and headroom against 26 GiB usable RAM; note the Vulkan device-local heap is 20.67 GiB (plus a separate 10.33 GiB host heap).

| Runtime | Weights (GiB) | Runtime / state / scratch (GiB) | KV / QSA at 256K (GiB) | Nominal total (GiB) | Headroom vs 26 GiB usable¹ (GiB) | KV type |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`shifter-gfx11` (Q2-PRO)** | **11.07** | **1.65** | **1.72** | **14.44** | **11.56** | Q4 rows, shared sparse blocks |
| `shifter-780m` stock | 13.70 | 3.42 | 6.36 | 23.48 | 2.52 | FP16 |
| `llama.cpp` b13327 | ~15.58* | ~0.46* | ~2.66* | ~18.70* (observed 18–19) | ~7.30 | Q8_0 + lazy Engram |

¹ Headroom against 26 GiB OS usable RAM; the GPU allocation limit is the 20.67 GiB device-local heap. For Q2-PRO nominal 14.44 GiB leaves 6.23 GiB in that heap before snapshots/sessions/driver (legacy 14.03 GiB resident leaves 4.92 GiB).

- **`shifter-gfx11` (Q2-PRO):** arenas **11.07 GiB** (MoE experts 9.66, dense INT8 kept 0.12, LUT3/dq 0.64, other/MTP) + **1.65 GiB runtime/workspace** = **12.72 GiB resident** at default `chunk=2048`. Legacy `qwen4-e1-smooth12` is 12.38 arenas / 14.03 GiB resident. Block-shared KV/QSA is sparse and committed on demand: **7,040 B/token** = **1,760 MiB** at 262,144 positions (64 blocks of 27.5 MiB). Measured Q2-PRO chunk/context resident on HX 370: `chunk=2048` 12.72 GiB (262K), `chunk=512` 11.73 GiB (cap4096), `chunk=128` 11.50 GiB; used for the experimental 16 GB profile. The R9700 chunk table below was measured on the legacy checkpoint.

  Engine `chunk` trade-off (measured on a Radeon PRO R9700 test bench with the same model/overlays/MTP; prefill speed is indicative, not an HX 370 number):

  | `chunk` | Resident (GiB) | Runtime/scratch (GiB) | Full total + Q4 KV (GiB) | Local 4K prefill (tok/s) |
  | ---: | ---: | ---: | ---: | ---: |
  | 4096 | 15.30 | 2.92 | 17.02 | 974.8 |
  | **2048 (default)** | **14.03** | **1.65** | **15.75** | **1,045.8** |
  | 1024 | 13.40 | 1.02 | 15.12 | 979.3 |
  | 512 | 13.08 | 0.70 | 14.80 | 785.6 |

  `serve.py` accepts `--chunk`/`--engine-chunk` (or `HX_ENGINE_CHUNK`) and passes `--chunk` to the engine; invalid values outside `[128, 65536]` are rejected. Cold prefill on HX 370 (two passes): 4K 938–982 tok/s, 16K 1,056–1,063, 32K 1,059.
- **`shifter-780m`:** upload log has **13.70 GiB weight arenas**, resident **17.12 GiB** at 262,144 (~3.42 GiB runtime/workspace) and **6,512 MiB** FP16 KV/QSA at full context.
- **`llama.cpp`:** split GGUF is **28.72 GB**. First shard is 16.03 GiB; llama.cpp ignores **0.45 GiB of `blk.40` MTP tensors**, leaving **~15.58 GiB** effective model weights. Its **10.73 GiB Engram shard** stays lazy/mmap on disk (`--lazy-mode on -ot per_layer_token_embd=CPU`); without that workaround `llama-server` OOM-kills on 26 GiB. Q8 KV is derived (~2.66 GiB) and workspace (~0.46 GiB) is estimated from observed 18–19 GiB host use.

Long prompts >32K keep reusable prefixes, shared system-prefix snapshots, parked sessions and multi-batch slot states when they fit; LRU caches/idle slots are evicted only if live Vulkan heap + host `MemAvailable` fall short of the projected KV/QSA plus a 512 MiB reserve (`HX_MEM_RESERVE_MIB`); `HX_MEM_BUDGET_MIB` adds an optional hard allocation cap. Over-budget requests get HTTP 503 without killing the worker; live accounting is exposed at `GET /debug/memory`.

### Long-context and concurrency (HX 370, 35 W, KV Q4)

Needle matrix (7 positions 2–98% + HUB + DEPLOY, unique codes per request, full protocol in [`evals/README.md`](../evals/README.md)):

| Prompt tokens | Needle recall | Multi-hop | TTFT | Prefill | Decode |
| ---: | :---: | :---: | ---: | ---: | ---: |
| 32,790 | **7/7** | OK | 31.9 s | 1,027 tok/s | 67.8 tok/s |
| 65,557 | **7/7** | OK | 65.1 s | 1,007 tok/s | 69.3 tok/s |
| 98,327 | **7/7** | OK | 100.2 s | 981 tok/s | 64.7 tok/s |
| 130,021 | **7/7** | OK | 135.1 s | 963 tok/s | 65.1 tok/s |
| 260,023 | **7/7** | OK | 296.3 s | 878 tok/s | 59.9 tok/s |

**28/28 + 4/4 + 7/7 passed, 0 malformed/truncated** (Q2-PRO + `mtp3-q2pro-ft`). Single-slot 260K run uses 64 shared blocks (1.72 GiB KV/QSA); measured allocated ~14.56 GiB (Q2-PRO) vs ~15.8 GiB (legacy) and leaves 6.66 GB free device-local.

#### Memory profiles

KV/QSA budget is **7,040 B/token** + 63.1 MiB state per active slot; full 4096-token blocks are shared by refcount across pinned prefixes (disk V2 snapshot load ~0.03 s; restored prompt ~0.56 s); Q2-PRO engine base **12.72 GiB** (legacy 14.03 GiB). Active multi-batch slots are capped at **4** in `serve.py`; extra `--session-slots` are parked conversations.

| Machine | Profile | Approx. peak / notes (Q2-PRO) | Status |
| --- | --- | ---: | --- |
| 32 GB | **4×192K** | **18.81 GiB peak**, ≥1.96 GiB free, 768K tokens | **Verified max concurrent** (4/4 unique code recall; wall 934 s; 192,023 tok each) |
| 32 GB | **1×256K** | 14.56 GiB; 64 blocks | Verified single-slot: 260K 7/7 needles + multi-hop |
| 32 GB | **2×128K** | ~14.8 GiB | Verified concurrent (2/2, wall 294 s on legacy; Q2-PRO fits with more margin) |
| 32 GB | **4×64K / 4×70K / 4×128K** | ~15–17.6 GiB | Verified concurrent (4×70K 4/4 316 s; 4×128K 4/4 597 s on legacy) |
| 24 GB cap (17.5 GiB) | **4×128K** | **16.65 GiB peak**, ≥4.43 GB free, 512K tokens | **Verified max under cap** (4/4 unique code recall; wall 602 s); real 24 GB hardware pending |
| 24 GB cap | **1×256K** | 14.56 GiB | Verified under 17.5 GiB cap (260K needles 7/7+multi-hop; real hardware pending) |
| 24 GB cap | **2×128K / 1×128K / 2×64K** | ~14.6–15.1 GiB | Verified under 17.5 GiB cap (2/2 296 s; 1/1 128 s; 2/2 142 s on legacy; Q2-PRO more margin) |
| 16 GB cap-sim (12 GiB) | **1×8K** | 11.73 GiB idle, ~11.9 GiB final | **Experimental**: chunk512, capacity8192, 1 slot, prompt 8,023 tok OK; real 16 GB hardware not validated |

Long-prompt multi-batch is enabled by default (`HX_MULTI_BATCH_LONG=1`) with live heap/OS admission per slot. Long slots park a state-only prefix snapshot at prompt end (`HX_MB_KEEP_SLOTS=1`) and resume the longest matching prefix incrementally on the next turn; shared system/tool prefixes restore from pinned `sys_split` snapshots (`HX_MB_PREFIX_SHARE=1`). Long sessions park in GPU snapshots up to `--session-max-tokens` / `HX_SESSION_MAX_TOKENS` (default 131072).

**Concurrency matrix (multi-batch enabled, shared prefix pinned):**

| Case | n | Wall | Per-request latency | Result |
| --- | ---: | ---: | --- | --- |
| 30K shared system prefix, cold | 2 | 30.06 s | 29.8 / 30.1 s | 2/2 OK |
| 30K shared system prefix, fresh unique prefix, cold | 4 | 29.92 s | 29.1–29.9 s | 4/4 OK |
| Same shared prefix, warm pinned cache | 4 | 1.84 s | 1.0–1.8 s | 4/4 OK |
| 30K unique prompts (no shared prefix) | 2 | 57.80 s | 29.1 / 57.8 s | 2/2 OK |
| 40K long prompts (>32K threshold) | 2 | 77.42 s | 38.8 / 77.4 s | 2/2 OK, serialized |
| 2×128K long prompts | 2 | 293.96 s | ~294 s | 2/2 OK |
| 4×64K / 4×70K long prompts | 4 | 315.76 s (4×70K) | 157–316 s | 4/4 OK |
| 4×128K long prompts | 4 | 597.03 s | 298–597 s | 4/4 OK (legacy; Q2-PRO similar +1.31 GiB margin) |
| **4×192K long prompts (Q2-PRO)** | 4 | **934.05 s** | 461–933 s | **4/4 OK; peak 18.81 GiB, ≥1.96 GiB free** |
| cap 1×256K / 2×128K | 1 / 2 | 287.41 / 295.94 s | — | 1/1 / 2/2 OK |
| **cap 4×128K (Q2-PRO)** | 4 | **602.18 s** | 299–602 s | **4/4 OK; peak 16.65 GiB < 17.5 GiB cap** |
| cap 1×8K (Q2-PRO, chunk512, 12 GiB cap) | 1 | 9.70 s | 9.55 s | 1/1 OK (experimental 16 GB profile) |

Memory stayed stable after these cases (no worker restart; 35 W; max 80 °C). Long prompts keep reusable parked sessions/pins/prefixes when memory fits; concurrent 256K slots are out of scope.

## Strix Halo (`gfx1151`) — 26 GiB budget (32 GB-equivalent), performance 80 W

Additional validation on **AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, RADV STRIX_HALO)**,
128 GB host constrained to a **32 GB-equivalent budget**: systemd cgroup `MemoryMax=26G`,
`MemorySwapMax=0`, runtime `HX_MEM_BUDGET_MIB=26624`; `platform_profile=performance` with ASUS
PPT limits **80/80/80 W**; same Q2-PRO 2.0 bpw + `mtp3-q2pro-ft` checkpoint, overlays, Engram,
`CTX=196608`, `chunk=2048`, `HX_PREFILL_CHUNK=512`, `HX_QSA_TOPP=128`, `QWEN4_QSA_WINDOW=1`,
`HX_SPEC_TOPK=6`, `HX_HEAD_CASCADE=0`.

| Test | Result |
| --- | ---: |
| Single-slot decode (12 samples/task) — code / prose / copy | **117.6 / 99.5 / 187.7 tok/s** (medians 117.9 / 100.5 / 185.6; ranges 105.0–128.8 / 89.5–109.7 / 169.4–204.5) |
| Cold prefill HTTP — 4K / 16K / 32K | **2,241 / 2,412 / 2,413 tok/s** (TTFT 1.8 / 6.8 / 13.6 s) |
| Long prefill HTTP — 130K / 192K | **2,301 / 2,209 tok/s** (TTFT 56.5 / 86.9 s) |
| Multi-slot aggregate `decode_batch` — B=2 / 3 / 4 | **96.7 / 129.1 / 149.4 tok/s** (median 20.68 / 23.24 / 26.77 ms per round) |
| Spec verify @100 % — B2K2 / B2K3 / B4K1 | **188.5 / 216.0 / 206.8 tok/s** (median 31.84 / 37.03 / 38.68 ms) |
| 4×192K concurrent (prompt 191,906 each) | **4/4** unique recall; wall **451.3 s**; TTFT 208.3 / 208.3 / 329.6 / 450.9 s |
| Peak allocated engine memory (4×192K) | **18.38 GiB** (19,734,632,960 B); min device-free 25.01 GiB; min host `mem_available` 26.51 GiB |
| Memory (26 GiB budget) | resident **12.71 GiB**; 1×192K peak **14.31 GiB** (KV/QSA 1.26 GiB); 1×256K peak **14.56 GiB**; 4×192K peak **18.38 GiB**; KV/QSA 7,040 B/token |
| Power / thermals | configured 80/80/80 W; observed PPT sensor mean **78.7 W** / max **80.1 W** (prefill), mean **78.5** / max **79.6 W** (decode); max temp 80 °C |
| Quality / compatibility | MMLU **232/300 (77.33 %)**; GSM8K **97/100 (97.0 %)**; agentic **22/22**; needles 32K–130K **4/4, 28/28 + 4/4 multi-hop**, 260K **7/7 + multi-hop**; formats **45/45**; sessions **5/5** + cache/concurrency 2/2; vision OK |

Method: same `hx/http_bench.py` (12 samples/task, 128 tokens, 6,200 B corpus prompts) and
`hx/ctx_http.py` (32 output tokens, cold prompt) as the HX 370 campaign; multi-slot and spec
use direct `decode_batch` / `decode_batch_spec_k` (12 timed rounds after 4 warmings).
Raw files: `evals/speed-qwen4-q2pro-strixhalo-20261229.json`,
`evals/speed-{single,prefill,multislot,multislot-spec}-qwen4-q2pro-strixhalo-20261229.jsonl`,
`evals/long-multislot-qwen4-q2pro-strixhalo.json`.

## 16/24 GB cap-sim profiles (v0.4.0, 2026-12-29)

Recalculated with the ~2.0 GiB headless Linux overhead measured on the HX 370 test machine, the v0.4.0
`alloc_host` fallback fix and a RADV unified APU heap (`radv_enable_unified_heap_on_apu=true`).
All are **cap-sim** (engine `HX_MEM_BUDGET_MIB`), not real 16/24 GB hardware validation. 16 GB also
requires BIOS UMA=512 MB and minimal headless OS; 24 GB assumes the recovered ~20 GiB engine budget.

| Profile | Cap | Prompt tested | Result | Peak engine | Wall |
| --- | ---: | ---: | --- | ---: | ---: |
| 16 GB, chunk512, 1×16K | 12.0 GiB | 15,785 tok | OK | 11.97 GiB | 21 s |
| 16 GB, chunk128, ~1×56K | 12.0 GiB | ~54K target | HTTP 503 (no room) | idle 11.51 GiB | — |
| 16 GB, chunk512, 1×32K | 12.25 GiB | 34,258 tok | OK | 12.05 GiB | 45 s |
| 16 GB, chunk512, 1×64K | 12.5 GiB | 60,862 tok | OK | 12.21 GiB | 81 s |
| 16 GB, chunk128, 1×128K | 12.5 GiB | 116,076 tok | OK | 12.35 GiB final | 309 s |
| 16 GB, chunk512, 1×160K | 13.0 GiB | 146,995 tok | OK | 12.79 GiB | 222 s |
| 16 GB, chunk128, 1×192K | 13.0 GiB | 175,622 tok | OK | 12.74 GiB | 491 s |
| 24 GB, **4×192K** | 20.0 GiB | 180,410 ×4 | **4/4 OK** | 17.97 GiB | 389 s |
| 24 GB, **1×1M** chunk512 | 20.0 GiB | 971,259 tok | OK | 18.31 GiB | 795 s |
| 24 GB, 1×768K | 20.0 GiB | 725,022 tok | OK | 17.62 GiB | 429 s |
| 24 GB, 1×512K | 20.0 GiB | 472,664 tok | OK | 15.93 GiB | 243 s |
| 24 GB, 1×256K | 20.0 GiB | 232,251 tok | OK | 14.31 GiB | 106 s |

Raw summary: `evals/profiles-16-24gb-20261229.json`. `chunk128` is ~2× slower in prefill; full 4×192K
and 1×1M peaks extrapolate to ~18.3–18.8 GiB under the 20 GiB cap. Earlier 17.5 GiB / 8K cap-sim rows
above remain valid historical measurements for the older caps; the v0.4.0 profiles supersede them when
the unified heap/headless assumptions hold.

## Charts

| Chart | Light | Dark |
| --- | --- | --- |
| Single-slot decode | [decode-light.svg](charts/hx370-35w-decode-light.svg) | [decode-dark.svg](charts/hx370-35w-decode-dark.svg) |
| Cold prefill | [prefill-light.svg](charts/hx370-35w-prefill-light.svg) | [prefill-dark.svg](charts/hx370-35w-prefill-dark.svg) |
| Multi-slot aggregate decode | [aggregate-light.svg](charts/hx370-35w-aggregate-light.svg) | [aggregate-dark.svg](charts/hx370-35w-aggregate-dark.svg) |
| Quality | [quality-light.svg](charts/hx370-35w-quality-light.svg) | [quality-dark.svg](charts/hx370-35w-quality-dark.svg) |
| Context / memory | [context-light.svg](charts/hx370-35w-context-light.svg) | [context-dark.svg](charts/hx370-35w-context-dark.svg) |
| Verified filled context | [context-verified-light.svg](charts/hx370-35w-context-verified-light.svg) | [context-verified-dark.svg](charts/hx370-35w-context-verified-dark.svg) |

Regenerate with:

```sh
python3 docs/benchmarks/make_charts.py
```

---

## Test setup

### Hardware and power profile

- **Host:** AMD Ryzen AI 9 HX 370, **Radeon 890M (`gfx1150`, 16 CU)**, 32 GB LPDDR5X-7500 (26 GiB usable), Bazzite, kernel 7.3.8, Mesa RADV 26.3.2, 35 W STAPM/PPT.
- **Headless terminal profile:** `sddm` stopped, `INFERENCE_FORCE=on /usr/local/bin/inference-perf-boot` (CPU `performance`, GPU DPM `high`, `vm.swappiness=10`).
- **Serial protocol:** only one inference engine at a time; the `shifter-gfx11@qwen` service was stopped while each baseline ran and restored afterwards. All inference runs used the **35 W** power helper. Benchmark runs completed without OOM; the first `llama.cpp` attempt with a fully resident 10.73 GiB Engram shard was OOM-killed and is excluded (all baseline results use the lazy-Engram workaround).

### Runtimes

| Runtime | Engine / binary | Model | Configuration |
| --- | --- | --- | --- |
| **`shifter-gfx11`** | `build/engine` SHA-256 `0a5a3e93…` | `qwen4-q2pro` (Q2-PRO EXL3 2.0/2.5/3.0, expert avg 2.50) + `lut3g64-v2.bin` + `e5_routers_top6_z8.bin` + `mtp3-q2pro-ft` + Q8 Engram (legacy `qwen4-e1-smooth12` row shown where useful) | 35 W; KV Q4; `HX_HC_UP_I4=1`; `HX_SPEC_TOPK=6`; `HX_TOPK_MASS_PRESERVE=1`; `HX_QSA_TOPP=128`; `HX_LOOKUP=1`; `HX_HEAD_CASCADE=0`; `--spec-k 4`; `--capacity 262144`; service on port 8081 |
| **`shifter-780m`** | `build/upstream` SHA-256 `0af9218e…` | Stock Qwen4-35B-A3B EXL3 3 bpw (`models/qwen4`, resident 16.70–17.12 GiB) + Q8 Engram | 35 W; single-slot via this repo's `serve.py` (`--engine build/upstream`, cache dir empty) so HTTP/chat/template handling matches; `--spec-k 4 --mtp-vocab 65536 --no-thinking`; `ENGINE_GPU_PRIORITY=medium`; capacity 65536 for speed/quality, 262144 tested separately |
| **`llama.cpp` vanilla** | `llama-b13327` `1.1.1-dev`, commit `f8b8b0d8b`, Vulkan RADV | Unsloth `Qwen4-35B-A3B-UD-IQ3_XXS` GGUF, 3.0625 bpw, 28.72 GB (two shards; `blk.40` MTP tensors ignored by llama.cpp) | 35 W; `-c 65536 -np 1 -ngl 99 -fa on -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --lazy-mode on -ot per_layer_token_embd=CPU --no-reasoning-preserve --reasoning-budget 0`; `-c 262144` tested separately |

Why `UD-IQ3_XXS` for `llama.cpp`? The other available GGUF, `UD-Q4_K_XL`, is
36 GB total and cannot fit in 26 GiB usable RAM. `UD-IQ3_XXS` (3.06 bpw) is the
closest feasible standard GGUF equivalent to the stock EXL3 3 bpw checkpoint. It
still needs lazy Engram for the 26 GiB machine. The comparison is therefore
between complete, actually runnable stacks, not a quant-controlled experiment:
`shifter-gfx11` uses its calibrated Q2-PRO 2.0 bpw checkpoint and overlays, stock
`shifter-780m` uses the stock 3 bpw EXL3 checkpoint, and `llama.cpp` uses the
standard 3.06 bpw GGUF.

### Metrics and commands

- **Decode:** `hx/http_bench.py LABEL --host 127.0.0.1 --port 18093 --reps 12 --tasks code,prose,copy --sizes 6200 --n 128`. Bar = mean, whisker = min–max; `tg_est = (completion_tokens - 1) / (end - first_token)`. `llama.cpp` automatically reuses the shared prompt prefix in this HTTP loop, so its TTFT is not used for comparison; decode speed is unaffected and cold prefill is measured separately.
- **Prefill:** `hx/ctx_http.py 4096,16384,32768 http://127.0.0.1:18093/v1 32` (for `llama.cpp`, an identical copy with `cache_prompt: false`). Prompt lengths are actual tokenizer counts: ~4,144 / 16,432 / 32,816 tokens; TTFT from request start to first streamed token.
- **Engine chunk:** `--chunk N` / `--engine-chunk N` / `HX_ENGINE_CHUNK=N` (default 2048; valid 128–65536); passed to `build/engine --chunk N`; reduces prefill scratch allocation.
- **Quality:** `hx/eval.py` (MMLU-300 with 32 tokens + `stop=["\\n"]` + strict parser; GSM8K-100 with 1024 tokens; greedy, `chat_template_kwargs.enable_thinking=false`) and `hx/eval_agentic.py` (10 tool calls + 6 JSON + 6 code edits). Raw JSONL, summary JSON, dataset hashes and evaluation scripts are published in [`evals/`](../evals/README.md).
- **Context:** start each baseline with capacity `262144`, wait for `/v1/models` (`max_model_len=262144`), issue a smoke chat request, and read memory from engine logs (plus `/proc`/`free` for `llama.cpp`). `shifter-gfx11` is the already-running production service at 35 W.

### Raw result files (archived on the test host)

- `single-{a,b}.jsonl` (+ `.meta`) — `shifter-gfx11`
- `upstream-780m.jsonl` (+ `.meta`) — stock `shifter-780m`
- `llama-b13327-iq3xxs.jsonl` (+ `.meta`) — `llama.cpp`
- `evals/` — release MMLU/GSM8K raw JSONL + agentic raw JSONL + summaries + harness for all three runtimes and context-long (published with the HF release)
- `prefill-{a,b}.jsonl`, `cap-upstream-262k.log`, `cap-llama-262k.log`
- `mb-*`, `direct-mb.jsonl` — multi-slot campaign (own stack only)

The repository snapshot [`docs/benchmarks/data.json`](benchmarks/data.json) contains
the exact values used by the charts.

---

## Caveats and interpretation

- **Not a quant-controlled test.** The three stacks use different checkpoint
  formats/quantizations (`EXL3 Q2-PRO 2.0/2.5/3.0` vs stock `EXL3 3 bpw` vs standard
  `GGUF IQ3_XXS`). That is deliberate: it compares what a user can actually run
  today. The speed gap comes from the engine plus quantization/overlays together.
- **Single-slot baselines.** `llama.cpp` and stock `shifter-780m` were measured
  single-slot. Only `shifter-gfx11` supports and was tested with the multi-slot
  server path (B=2..4).
- **`llama.cpp` limitations here.** The `Qwen4` GGUF's `blk.40` MTP tensors were
  ignored by llama.cpp b13327, so it ran without speculative decoding; its Engram
  shard had to be lazy-mapped on disk to fit 26 GiB. The `shifter-gfx11` results
  include its calibrated MTP drafter and suffix lookup.
- **Quality sample is small.** MMLU-300 and GSM8K-100 with greedy decoding are a
  smoke-level quality check, not a broad evaluation. Results for all three runtimes
  with the same protocol have overlapping CIs (Q2-PRO `77.33/97.0`, legacy
  `78.0/96.0`, stock `shifter-780m` `77.0/97.0`, `llama.cpp` `75.33/96.0`); the
  22-case agentic suite is a deterministic smoke check (all 22/22), not a broad
  tool-use benchmark.
- **Context test scope.** 262,144 is configured capacity. The 7-needle + multi-hop
  matrix passes 28/28 + 4/4 up to 130,021 tokens; filled 260,023 tokens passes 7/7 + 1/1
  on 32 GB; 32 GB concurrent profiles **4×192K** (4/4, 768K tokens), 4×128K, 2×128K,
  4×70K pass; 24 GB cap-sim under 17.5 GiB passes **4×128K** (4/4, 512K tokens),
  1×256K, 2×128K, 1×128K and 2×64K; 16 GB cap-sim 1×8K with chunk512 is experimental.
  v0.4.0 headless recalculation + unified heap extends the cap-sim tests to 24 GB 4×192K/1×1M
  and 16 GB 1×16K–175K (see the v0.4.0 section above; real 24/16 GB hardware pending). Formats 45/45 at 16K, full-slot 260K format checks
  and sessions 5/5 (cache/concurrency isolation 2/2) pass on Q2-PRO. Concurrent
  long-context tests were not run on the baselines; `llama.cpp`'s Q8 KV and workspace
  numbers are derived/estimated. Runtime workspace is configurable via
  `--chunk`/`HX_ENGINE_CHUNK` (default 2048, ~1.65 GiB; chunk=4096 ~2.92 GiB).
- **Hardware scope.** Primary head-to-head numbers are for the HX 370 / 890M machine at 35 W.
  Strix Halo / 8060S (`gfx1151`) was validated separately under the 26 GiB budget / performance 80 W
  configuration above; Radeon 780M (`gfx1103`) validation is still pending.
