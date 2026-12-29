# Hardware and memory support (v0.4.0)

## Hardware

| GPU / APU | ISA | Status | Notes |
| --- | --- | --- | --- |
| Radeon 890M / 880M (Ryzen AI HX 370/470) | `gfx1150` | **Verified** | 32 GB, 35 W: decode 64.6/55.3/104.5, prefill 975/1,062/1,061 tok/s. |
| Radeon 8060S / 8050S (Strix Halo) | `gfx1151` | **Verified** | 26 GiB budget, 80 W: decode 117.6/99.5/187.7, prefill 2,241/2,412/2,413; 4×192K 4/4 peak 18.38 GiB. |
| Radeon 780M (Ryzen 7 8745HS/7840U) | `gfx1103` | **Pending** | RDNA3 paths exist; 35 W validation not yet run. |
| Discrete AMD / NVIDIA / Intel / CPU / ROCm | — | Not target | Pure Vulkan RADV. |

## Memory profiles (Q2-PRO + Q4 KV)

| RAM | Status / tested profiles | Notes |
| --- | --- | --- |
| **32 GB** | **Verified:** 4×192K, 1×256K, 2×128K, 4×64K/70K, 4×128K | 4×192K peak 18.81 GiB; max 4 active slots; 1×256K peak 14.56 GiB. |
| **24 GB** | **Cap-sim (20 GiB cap):** 4×192K, 1×1M, 1×768K, 1×512K, 1×256K, 4×128K | Real hardware pending. Tested peaks: 4×180K/slot 17.97 GiB; 1×971K 18.31 GiB; 1×725K 17.62 GiB; 1×473K 15.93 GiB; 1×232K 14.31 GiB. |
| **16 GB** | **Cap-sim only:** cap12: 1×16K (`chunk512`); cap12.25–12.5: 1×32–64K (`chunk512`), 1×116–128K (`chunk128`); cap13: ~1×147–175K | Real hardware pending. `chunk128` ~2× slower prefill. Require BIOS UMA=512 MB and minimal headless OS. |
| 1×256K | 14.56 GiB peak | Fits even a default split RADV heap. |

**Memory accounting:** `chunk2048` base **12.72 GiB**, `chunk512` base **11.75 GiB**; KV/QSA **7,040 B/token** in shared 4096-token blocks (27.5 MiB each); state **63.1 MiB**/slot; block-shared snapshots and prefixes.

**Important for 16/24 GB:** set BIOS **UMA=512 MB**. For peaks above the default split RADV device-local heap (~2/3 of total), use **`radv_enable_unified_heap_on_apu=true`** in `.drirc`; v0.4.0 fixes the `alloc_host` fallback (`no memory type for staging`) so the engine starts with a unified APU heap. Headless Linux overhead measured ~2 GiB on Bazzite; profile ceilings depend on that margin.

## Features / limits

- **Required runtime flags:** `HX_HEAD_CASCADE=0` must stay `0` (`=1` corrupts paths/XML). `ENGINE_KV_Q4=1`, QSA top-128, INT4 HC up, on-demand INT8 vision, sparse block-shared KV/QSA, live `HX_MEM_BUDGET_MIB` cap with clean HTTP 503, `GET /debug/memory`.
- **Checkpoint format:** native EXL3 (2/2.5/3/4 bpw) and upstream Shifter GGUF (`SHI4`/`SQ4`/`SQ6`); generic `llama.cpp` GGUF not supported.
- **Engram/PLE:** external `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB) required for full quality.
- **Vision:** BF16/F16 `mmproj` GGUF; `HX_VISION_I8=1` quantizes at load; `HX_VISION_ON_DEMAND=1` keeps 0 MiB idle.
- **Multi-slot:** up to 4 active slots; extra `--session-slots` parked; shared prefix pins, long-prompt parking, disk V2 snapshots.
- **Quality/evals:** MMLU 232/300, GSM 97/100, agentic 22/22, needles 7/7+multi-hop 32K–260K, formats 45/45 at 16K, sessions 5/5; indicative small sample. Raw data in `evals/`.
- **Not included:** NVMe expert offload (benchmark-only), 16 GB real-hardware validation, 24 GB real-hardware validation, Radeon 780M validation. Rejected prefill tuning: `chunk=4096`, `HX_PREFILL_TOPK=6`, `HX_QSA_TOPP=64`.

## Requirements

Linux + Mesa RADV (`libvulkan`), `g++` C++20, `glslc`, Python 3.10+, fast NVMe for Engram (~22 GB). HX 370 35 W requires the headless terminal profile; normal desktop works with less headroom.
