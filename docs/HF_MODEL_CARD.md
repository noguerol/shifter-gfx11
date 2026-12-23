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
  <img src="https://huggingface.co/off-engineering/Qwen4-35B-A3B-shifter-gfx11/resolve/main/off-shifter-gfx11-banner-1200.png" alt="OFF / shifter-gfx11 banner — Qwen4-35B-A3B calibrated EXL3 hybrid on HX 370 at 35 W; 63.8 tok/s single-slot decode, 1,059 tok/s cold prefill, 88.7 tok/s multi-slot aggregate decode, 256K context, 78.0% MMLU, 96.0% GSM8K" width="100%">
</p>

# Qwen4-35B-A3B — `shifter-gfx11` Agentic Quant

A hybrid, calibrated **EXL3 + overlay** build of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) designed specifically for **[`shifter-gfx11`](https://github.com/noguerol/shifter-gfx11)** (our fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)) running on **low-cost AMD RDNA3 / RDNA3.5 (`gfx11`) APUs** with unified memory.

> [!NOTE]

---

## Scope & Target Use Case

Let's be completely upfront about what this release is:

- **We already know full-precision models on expensive discrete GPUs are much faster and produce better outputs.** We are not trying to beat or replace workstation GPU setups or pretend that this really aggressive quantization beats lesser compressed quants.
- **The problem we are trying to solve is having a capable, local **coding/tool-calling agent** on the very common **affordable, compact, low-power AMD APU hardware** (gaming consoles, laptops and mini-PCs with unified RAM: **Radeon 780M `gfx1103`**, **Radeon 880M/890M `gfx1150`**, and even low memory **Strix Halo / Radeon 8060S `gfx1151`**) with reasonably fast, reasonably accurate, and stable enough for multi-turn, multi-agent sessions with enough context**.

If you have 64–128 GB of RAM or a discrete GPU, you are usually better off running a higher-precision build. If you have **24–32 GB of unified RAM** and want `Qwen4-35B-A3B` working as a local agent on your consumer-grade AMD hardware, this release targets you. **16 GB with NVMe offloading is not wired into the runtime in this release:** the isolated Tier-2 QD=8 `O_DIRECT`/LRU benchmark is implemented and measured, but the shipping engine still loads all experts resident.

---

## Measured Results (`Ryzen AI 9 HX 370 / Radeon 890M`, `35 W`, `32 GB LPDDR5X-7500`)

| Metric | Value | Notes |
| --- | ---: | --- |
| **Engine resident allocation (weights + scratch + state)** | **`14.03 GiB`** | `12.38 GiB` weight arenas (duplicated dense INT8 copies dropped) + `~1.65 GiB` runtime/scratch incl. `63 MiB` state at default `chunk=2048` (`15.30 GiB` at `chunk=4096`); KV/QSA slabs are lazy |
| **KV + QSA at 262144 positions** | **up to `2464 MiB` (`2.4 GiB`)** | Sparse paged `ENGINE_KV_Q4=1`; committed on demand. Nominal 16.44 GiB vs **20.67 GiB device-local heap**; filled **259,921-token** single slot passes code recall (peak 16.43 GiB, 4.34 GiB free); 260,023 tokens pass 7/7 + multi-hop. Concurrent 2×128K/4×64K on 32 GB and 1×128K/2×64K under 17.5 GiB cap are verified. |
| **Long-context & malformedness stability** | **7/7 needles at 32K–128K and 260K + multi-hop; 45/45 formats** | 4 contexts × 7 positions (2–98%) pass 28/28 + 4/4 multi-hop up to 130,021 tokens; filled **260,023** passes 7/7 + 1/1 on 32 GB (882 tok/s prefill, TTFT 294.9 s, decode 60.55 tok/s); 24 GB cap test: 1×128K and 2×64K pass, 260K HTTP 503. 9-case × 5-depth format matrix 45/45 at 16K, 9/9 at 64K, 4/4 at 130K; deep 30K session 5/5 + cache/concurrency 2/2. |
| **Prefill (cold, 4K–32K)** | **`938–1,063 tok/s`** | two cold passes: 4K `938–982` (4.2–4.4 s), 16K `1,056–1,063` (15.5 s), 32K `1,059` (31.0 s) |
| **Decode — Code (`hx/http_bench.py`)** | **`63.8 mean`** (`56.8–70.2`) | 12 samples/task, ~2.7K prompt, 128 out, greedy, MTP `K=4` |
| **Decode — Prose (`hx/http_bench.py`)** | **`56.3 mean`** (`48.1–66.9`) | Same protocol |
| **Decode — Copy / Edit (`hx/http_bench.py`)** | **`107.8 mean`** (`98.1–114.8`) | Same protocol; verified suffix lookup (`HX_LOOKUP=1`) |
| **Multi-slot aggregate decode (`decode_batch`, steady)** | **`B=2 64.5 · B=3 82.5 · B=4 88.7 agg tok/s`** | Per-slot `32.3 / 27.5 / 22.2`; speedup `1.01× / 1.29× / 1.39×` vs single-slot code mean `63.8`; direct, 35 W, median 12 rounds; shared weights, `HX_SPEC_TOPK=6 (z8)` + `E5-6K` |
| **Multi-slot speculative verify @100% acceptance (conditional)** | **`102.3–108.6 tok/s`** | `MaxVerify=8`; **not expected throughput** (`B=2, K=2`: `102.3`, `B=2, K=3`: `108.1`, `B=4, K=1`: `108.6`) |
| **MMLU-300** | **`234/300 (78.0%)`** | 95% CI `72.97–82.32`; `1` truncated, `8` no-format; stock `shifter-780m` 231/300 (77.0%), `llama.cpp` 226/300 (75.33%); raw in `evals/`; small sample, indicative |
| **GSM8K-100** | **`96/100 (96.0%)`** | 95% CI `90.16–98.43`; `0` truncated; stock `shifter-780m` 97/100 (97.0%), `llama.cpp` 96/100 (96.0%); combined **`330/400 (82.5%)`**, CI `78.47–85.91` |
| **Agentic smoke (22 cases)** | **`22/22`** | 10 tool calls + 6 JSON + 6 code edits; all three runtimes 22/22 on this small deterministic suite; raw in `evals/` |
| **Long session / cache / concurrency** | **`5/5` · `2/2` · `2/2`** | 30K-token deep session 5/5, cache isolation 2/2, concurrent unique sessions 2/2, 0 malformed (`evals/sessions-long-qwen4-e1-smooth12.json`) |

*35 W campaign on the release binary and service configuration. Single-slot means are over 12 prompts per task (two passes); ranges are observed prompt-to-prompt. HTTP multi-slot includes prefill and scheduling; direct `decode_batch` is the steady-state comparison. Long prompts (>32K tokens) enforce live heap/host admission (512 MiB reserve) and keep reusable slot/prefix/session caches when they fit; sequential long turns resume the parked prefix, shared system/tool prefixes restore from pinned snapshots, and over-budget requests return HTTP 503. Concurrent profiles 1×256K/2×128K/4×64K are supported subject to memory budget.*

*Built on top of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m). The `63.8 / 56.3 / 107.8 tok/s` numbers are 35 W `hx/http_bench.py` measurements over two passes (12 prompts per task).*

*Head-to-head 35 W results against stock `shifter-780m` and vanilla `llama.cpp` b13327 are documented in [`docs/BENCHMARKS.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/BENCHMARKS.md): single-slot decode `63.8 / 56.3 / 107.8 tok/s`, cold prefill `938–1,063 tok/s`, and all three configured with `262,144` capacity; for `shifter-gfx11`, a filled 260,023-token single slot passes 7/7 + multi-hop and 32 GB profiles 1×256K/2×128K/4×64K are verified. Quality sample and caveats are disclosed there.*

---

## What Changed

Every piece in this build addresses either **limited memory bandwidth** or the **limited RAM** in these APUs:

| Component | What it is (plain language) | Why we did it | Gain we measured |
| --- | --- | --- | --- |
| **`qwen4-e1-smooth12`** *(12 MoE layers at `2.5 bpw`)* | We found the 12 least-sensitive MoE layers and re-quantized them from the **original BF16 weights** down to `2.5 bpw` instead of `3.0 bpw` (the other 28 stay at `3.0 bpw`). | Saves RAM and memory traffic on every token without degrading the hardest layers. | Smaller weight footprint (**`12.38 GiB` weight arenas**; **`14.03 GiB` engine resident** at default `chunk=2048` including runtime scratch + state) and fewer bytes read per expert. |
| **`lut3g64-v2.bin`** *(`LUT3-G64` dense copies)* | Dense layers (attention, GDN, shared expert) run on *every* token. Instead of unpacking EXL3 trellis weights each time, the GPU uses calibrated 3-bit lookup-table copies. | Trellis is great for sparse MoE compression, but faster 3-bit copies win for always-active dense layers. | Faster decode; release quality **`MMLU 78.0%`**, **`GSM8K 96.0%`** (small sample; not a per-feature quality claim). |
| **`e5_routers_top6_z8.bin`** *(`E5-6K` router distillation)* | Normally each token activates `8` MoE experts. We distilled the 40 routers to pick the `6` most *impactful* experts (norm-aware) while preserving the original `top-8` weight mass (`z8`). | Drops `25%` of MoE work per token — the single biggest bandwidth lever on APUs. | **B=4 steady `88.7 agg tok/s` in the final 35 W campaign**; quality impact not isolated by the small sample. |
| **`ENGINE_KV_Q4=1`** *(4-bit KV cache)* | Stores conversation history (KV cache) in 4 bits per value instead of 8 bits (~`144 B/head`). | Cuts KV/QSA storage at long context; slabs are committed on demand. | **`262144` configured capacity** with up to ~`2.4 GiB` KV/QSA at full occupancy (vs ~`5.5 GiB` FP16); filled 260K verified on 32 GB. |
| **`HX_QSA_TOPP=128`** *(QSA top-p pruning)* | Focuses sparse attention on the most relevant context blocks (`top-p=128`). | Cuts long-context attention traffic without breaking recall. | `7/7` needle recall at 32K–128K and 260K (+ multi-hop); improved long-context prefill. |
| **`HX_HC_UP_I4=1`** *(INT4 Hyper-Connections)* | Packs Hyper-Connection `up` projections in INT4. | Trims extra RAM and decode bandwidth on a layer touched every token. | Lower memory footprint with neutral quality. |
| **`mtp3-e6-balanced.safetensors`** *(balanced MTP drafter)* | The speculative draft head predicts tokens ahead; its small F16/BF16 tensors were re-distilled on a mix of real `<tool_call>` XML trajectories, code, prose and JSON. | Agents emit many structured XML tags; speculative decoding is verified by the target model, so a rejected draft does not change the sampled distribution when verification is exact. | Agentic smoke **`22/22`**; improve draft acceptance on structured output (all target tokens still verified). |

### Provenance — what is mixed, and what is not

- **Transformer weights:** a single Qwen4-35B-A3B lineage. `qwen4-e1-smooth12` is a *hybrid* checkpoint: the **12 smoothest MoE layers** were re-quantized by us from the original **BF16 master** to `2.5 bpw`; the **other 28 MoE layers and dense tensors** remain from the `3.0 bpw` EXL3 baseline (`turboderp/Qwen4-35B-A3B-exl3`). No transformer layers are copied from ISTA-DASLab or Unsloth checkpoints.
- **Our overlays:** `lut3g64-v2.bin` (calibrated dense decode copies, derived from the EXL3 dense weights — known double-quantization caveat), `e5_routers_top6_z8.bin` (distilled top-6/z8 routers), and `mtp3.safetensors` (re-distilled `mtp3-e6-balanced` drafter).
- **External companions (not transformer layers):** `mmproj-Qwen4-35B-A3B-BF16.gguf` (vision projector, redistributed from ISTA-DASLab, Apache-2.0) and the external SSD Engram/PLE table `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` from ISTA-DASLab required at runtime. `unsloth/Qwen4-35B-A3B-GGUF` only provides compatible alternative Engram/vision projector files; it is not a source of layers in this checkpoint.
- **Not yet unified:** a single reproducible all-BF16 re-quantization pipeline (all 40 layers/dense tensors/overlays from one calibration run, removing the EXL3 baseline and dense double-quantization) is not yet implemented. Until then, this is explicitly a calibrated hybrid release, not a claim of a single-pipeline quantization recipe.

---

## Files Included

- `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` — `qwen4-e1-smooth12` hybrid `2.5 / 3.0 bpw` EXL3 weights (14.84 GiB total).
- `model.safetensors.index.json`, `config.json`, `configuration.json`, `generation_config.json`, `quantization_config.json`, and tokenizer/template files (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `tiktoken.model`, `chat_template.jinja`, `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`).
- `lut3g64-v2.bin` — calibrated `LUT3-G64` dense decode pack (optional overlay; 557 MiB, at repo root).
- `e5_routers_top6_z8.bin` — distilled `E5-6K` MoE router pack for `top-6 (z8)` (optional overlay; 40 MiB, at repo root).
- `mtp3.safetensors` — canonical MTP shard referenced by `model.safetensors.index.json`; **contains the promoted `mtp3-e6-balanced` weights** (349 MiB, SHA-256 below). This is the only MTP file shipped.
- `mmproj-Qwen4-35B-A3B-BF16.gguf` — vision projector actually used by the release service (902,822,048 B, SHA-256 below), redistributed from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache-2.0). **There is no separate INT8 mmproj file:** `HX_VISION_I8=1` quantizes the BF16/F16 projector weights to per-row INT8 at load time inside `vision.cpp` (`add_i8_from_f32`, `vit_gemm_i8w.comp`); the on-disk projector stays BF16/F16. `HX_VISION_ON_DEMAND=1` loads it only for image requests (0 MiB idle).
- `LICENSE`, `NOTICE`, `SHA256SUMS` — Apache-2.0 license text, attribution notice, and GNU `sha256sum -c` checksums for every file in this repo except `SHA256SUMS` itself.
- `evals/` — release evaluation harness (`eval.py`, `eval_agentic.py`), raw JSONL and summaries for MMLU-300/GSM8K-100 and the 22-case agentic suite for all three runtimes (shifter-gfx11, stock shifter-780m, llama.cpp), dataset hashes, plus `long-context-matrix-qwen4-e1-smooth12.{json,raw.jsonl}`, `long-context-matrix-qwen4-e1-smooth12-256k.{json,raw.jsonl}`, `context-memory-qwen4-e1-smooth12.json` and `long-multislot-qwen4-e1-smooth12.json` (see `evals/README.md`).

**External companion (not redistributed here; download from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)):**

- `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 B, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`) — SSD Engram/PLE table required for full quality (`--engram`). This is the exact Engram file used by the release service. Other formats (BF16/IQ4_NL) and Unsloth's `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` / `mmproj-F16.gguf` are compatible alternatives if you prefer.

*Note: this checkpoint is specifically built for [`shifter-gfx11`](https://github.com/noguerol/shifter-gfx11). Standard `llama.cpp` cannot load it (not GGUF), and standard `ExLlamaV3` will not use the custom `LUT3-G64`, `E5-6K`, or `KV_Q4` runtime paths.*

*Hardware/known-limitations matrix: [`docs/SUPPORT.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/SUPPORT.md). Upstreaming plan: [`docs/UPSTREAMING.md`](https://github.com/noguerol/shifter-gfx11/blob/main/docs/UPSTREAMING.md).*

*Schema note: `config.json` and `quantization_config.json` declare integer `"bits": 3` for Hugging Face / Transformers config-schema compatibility (float `3.17` triggers `quantization_config.bits must be an int`). The checkpoint itself is mixed **2.5 / 3.0 bpw**; `shifter-gfx11` derives per-tensor bit widths from the safetensors headers, and `head_bits`/`vision_bits`/`mtp_bits` are already integer fields.*

---

## Integrity and SHA-256

Every file in this repository is listed in [`SHA256SUMS`](SHA256SUMS) in GNU `sha256sum` format. After downloading the repo, verify it with:

```sh
sha256sum -c SHA256SUMS
```

Key artifact SHA-256 (full list in `SHA256SUMS`):

| File | SHA-256 |
| --- | --- |
| `model-00001-of-00002.safetensors` | `4ba3091745612e4e08c1a6162031898dd970dac3b4440a69e4566a3263f7ca6f` |
| `model-00002-of-00002.safetensors` | `3375435d3a10b8f1d2c97b42be52a90f11b349b95745d45fc8e52153cf9ced9c` |
| `mtp3.safetensors` (balanced) | `03356674c1ece9bfd01ad58b429b12e8935004a56590cd1ba3e650f54838527a` |
| `lut3g64-v2.bin` | `446a686053960dff599600f18d7ae1e95ec2375b687d506ae5f23231aba4bcc4` |
| `e5_routers_top6_z8.bin` | `31a81ef2a2be020d23c8d582a5924a75b42d889ff4e0af1c02fab258391be1c6` |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` |

Hugging Face also records the SHA-256 OID for each LFS file in the repository file metadata/API. `SHA256SUMS` is the offline reference covering the full set of published files (including README, configs, tokenizers, license and notice).

---

## Quick Usage

```sh
# 1) Model + overlays + MTP + vision projector (this repo)
hf download off-engineering/Qwen4-35B-A3B-shifter-gfx11 --local-dir Qwen4-35B-A3B-shifter-gfx11
# 2) External Engram companion (required for full quality; 21.76 GB)
#    ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF: ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
#    SHA-256 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
#    (Unsloth engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file is a compatible alternative)
# 3) Engine
git clone https://github.com/noguerol/shifter-gfx11.git
cd shifter-gfx11
make -j$(nproc)

export ENGINE_DENSE_SQ=3
export HX_LUT3_PACK=/path/to/Qwen4-35B-A3B-shifter-gfx11/lut3g64-v2.bin
export HX_ROUTER_PACK=/path/to/Qwen4-35B-A3B-shifter-gfx11/e5_routers_top6_z8.bin
export HX_SPEC_TOPK=6
export HX_TOPK_MASS_PRESERVE=1
export HX_SPEC_TOPK_COPY=4
export HX_LOOKUP=1
export HX_PLE_LEAD=1
export HX_PLE_RANDOM=1
export HX_MAX_DISK_PINS=16
export HX_MULTI_BATCH=1
export HX_BATCH_SPEC=1
export HX_PREFILL_CHUNK=512
export HX_ENGINE_CHUNK=2048
export ENGINE_KV_Q4=1
export HX_HC_UP_I4=1
export HX_HEAD_CASCADE=0
export HX_QSA_TOPP=128

python3 serve.py --model /path/to/Qwen4-35B-A3B-shifter-gfx11 \
  --engram /path/to/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --mmproj /path/to/Qwen4-35B-A3B-shifter-gfx11/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --capacity 262144 --spec-k 4 --mtp-vocab 65536 --no-thinking \
  --cache-dir /path/to/kv-cache --session-slots 4 \
  --compaction bg_mask --report-effective-usage
```

`--engram` is required for PLE injection; if omitted and not auto-detected next to the model, the engine disables PLE and quality changes.

### Memory setups (headless Linux)
- **32 GB RAM:** full speed, `262,144` configured capacity. Long-context profiles: **1×256K** (259,921 tokens code recall 1/1, peak 16.43 GiB of 20.67 GiB heap; 260,023-token 7/7 needles + multi-hop), **2×128K** (~16.6 GiB) and **4×64K** (~16.7 GiB). Concurrent 2×128K (2/2, wall 298 s) and 4×64K (4/4, wall 295 s) verified on 32 GB, plus 1×256K single 1/1 (286 s); long prompts >32K retain reusable prefixes/shared pinned snapshots/parked sessions/multi-batch slot states when they fit, resume long slots incrementally from state-only snapshots (`HX_MB_KEEP_SLOTS=1`), park long sessions up to `--session-max-tokens` / `HX_SESSION_MAX_TOKENS` (default 131072, LRU), and evict LRU caches under live heap + host `MemAvailable` budget (512 MiB reserve); HTTP 503 when over budget.
- **24 GB RAM:** profiles **1×128K** (~15.3 GiB) or **2×64K** (~15.4 GiB), with `--capacity 131072` and `HX_MEM_BUDGET_MIB=17920` (~17.5 GiB cap). Verified under that cap on 32 GB: 1×128K code recall 1/1 (129 s), 2×64K code recall 2/2 (142.5 s); 260K cleanly rejected HTTP 503. Real 24 GB hardware validation is pending; 256K single-slot needs 32 GB or further footprint work; keep vision on-demand (`0 MiB` idle).
- **16 GB RAM:** not supported by the shipping runtime yet. Resident + KV (~14 GiB resident plus context) does not fit; the isolated NVMe `QD=8` `O_DIRECT` + LRU benchmark works and was measured (4.54 GiB/s random 1.17 MiB reads; 80% RAM → 95.6% hit / 7.87 ms/round), but `src/tier2_nvme.hpp` is not included by the engine, `bench_tier2_nvme.cpp` only simulates offsets, and there is no `experts.bin`/eviction/prefetch integration or runtime flag yet.

---

## Credits & License

- **License:** **Apache-2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- **EXL3 quantization baseline:** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) (Apache 2.0).
- **Inference engine:** [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) → [`noguerol/shifter-gfx11`](https://github.com/noguerol/shifter-gfx11).
- **External companion / vision projector source:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache 2.0) — `mmproj-Qwen4-35B-A3B-BF16.gguf` is redistributed here; `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` remains external.
- **Compatible alternative companions:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (Apache 2.0) — `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, `mmproj-F16.gguf`.

This project is not affiliated with or endorsed by Qwen, Alibaba, Unsloth, ISTA-DASLab, or AMD. Third-party components retain their own licenses and notices.
