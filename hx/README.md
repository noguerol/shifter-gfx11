# shifter-gfx11 — technical notes (v0.4.0)

Fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) (`877746f`) for AMD RDNA3/3.5 APUs, especially Ryzen AI 9 HX 370 / Radeon 890M (`gfx1150`). User quick start: [root README](../README.md).

## Release profile

- `qwen4-q2pro` (Q2-PRO 2.0 bpw, only HF checkpoint): experts 12×3.0 + 16×2.5 + 12×2.0 (avg 2.50), dense/shared 7, head 4, MTP 3, vision 6, embed 6; `mtp3-q2pro-ft`; **12.72 GiB resident** at `chunk=2048`, **11.75 GiB** at `chunk=512`.
- `ENGINE_DENSE_SQ=3` + `HX_LUT3_PACK=lut3g64-v2.bin`: calibrated dense decode copies, expanded to INT8 during prefill.
- `HX_SPEC_TOPK=6 HX_TOPK_MASS_PRESERVE=1` + `HX_ROUTER_PACK=e5_routers_top6_z8.bin`: distilled top-6/z8 routers; prefill remains exact top-8.
- `ENGINE_KV_Q4=1`: sparse block-shared Q4 KV/QSA, **7,040 B/token** (27.5 MiB per 4096-token block; 256K ≈ 1.72 GiB), state 63.1 MiB/slot.
- `HX_QSA_TOPP=128`, `HX_HC_UP_I4=1`, `QWEN4_QSA_WINDOW=1` (bit-exact window selector, +1.7 % at 130K), `HX_VISION_I8=1 HX_VISION_ON_DEMAND=1`.
- `HX_MULTI_BATCH=1 HX_BATCH_SPEC=1 HX_MULTI_BATCH_LONG=1 HX_MB_KEEP_SLOTS=1`, `--session-slots 4`: max 4 active slots, shared prefix pins, long-slot parking, V2 disk snapshots, suffix lookup, compaction.
- `HX_HEAD_CASCADE=0`: **must stay `0`** (v0.4.0 included: `=1` corrupts paths and tool-call XML). Multi-slot state bugs (`iqr` stride, frozen `pleTokenRing_`) fixed.
- `HX_MEM_BUDGET_MIB` sets an optional allocation cap; `GET /debug/memory` reports live heap/host/caches; over-budget prompts get HTTP 503.
- `src/vk.cpp` v0.4.0: `make()` returns an empty buffer when a requested memory type is missing, so `alloc_host` falls back on RADV unified APU heaps (`radv_enable_unified_heap_on_apu=true`).

## Profiles (cap-sim where noted)

- **32 GB verified:** 4×192K (peak 18.81 GiB), 1×256K (14.56 GiB), 2×128K, 4×64K/70K, 4×128K.
- **24 GB cap-sim (20 GiB cap):** 4×192K (tested 180K/slot, peak 17.97 GiB), 1×1M (tested 971K, 18.31 GiB), 1×768K/512K/256K, 4×128K. Real hardware pending.
- **16 GB cap-sim:** cap12: 1×16K chunk512; cap12.25–12.5: 1×32–64K chunk512 or 1×116–128K chunk128; cap13: ~1×147–175K. Real hardware pending; UMA=512 MB + unified heap.
- **Headless budget:** real Linux headless overhead measured ~2.0 GiB; `MemTotal = physical − UMA − 1 GiB`; basic 16 GB needs UMA=512 MB.

## Measurements

| Area | HX 370 35 W, 32 GB | Strix Halo 80 W, 26 GiB budget |
| --- | ---: | ---: |
| Cold prefill 4K/16K/32K | 975 / 1,062 / 1,061 tok/s | 2,241 / 2,412 / 2,413 tok/s |
| Single decode code/prose/copy | 64.6 / 55.3 / 104.5 tok/s | 117.6 / 99.5 / 187.7 tok/s |
| Multi-slot B2/B3/B4 aggregate | 63.7 / 79.6 / 90.2 tok/s | 96.7 / 129.1 / 149.4 tok/s |
| Spec @100 % B2K2/B2K3/B4K1 | 101.9 / 108.3 / 110.9 tok/s | 188.5 / 216.0 / 206.8 tok/s |
| 4×192K | — | 4/4, wall 451.3 s, peak 18.38 GiB |

Quality: MMLU 232/300, GSM 97/100, agentic 22/22, needles 7/7+multi-hop 32K–260K, formats 45/45 at 16K, sessions 5/5; raw data in `evals/`.

## Rejected / research only

- Prefill tuning rejected by quality gates: `chunk=4096`, `HX_PREFILL_TOPK=6`, `HX_QSA_TOPP=64`.
- `ENGINE_DENSE_SQ=2`/LUT2-G32, expert pruning, HC cascade, EAGLE-3, NVMe expert streaming: research/bench only or rejected.

## Workflow

```sh
make -j
bash hx/run.sh qwen
bash hx/core.py <model> --check
bash hx/trial.sh <label> qwen --reps 6 --tasks code,prose,copy --sizes 6200
```

Configure `MODEL_DIR`, `ENGRAM`, `MMPROJ`, `CACHE_DIR`, `CTX`, `HX_MEM_BUDGET_MIB`; systemd template in `hx/shifter-gfx11@.service`. `hx/eval.py`, `hx/eval_agentic.py` and `evals/run_suite.py` cover quality, needles, formats and sessions.
