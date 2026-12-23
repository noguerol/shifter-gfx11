# Upstreaming notes — `busterwood/shifter-780m`

Fork base: `877746f`; reviewed against upstream `origin/master` `39d3646`.

Already integrated from upstream: `/slots` compatibility (#52) and Alpine/RADV
Dockerfile (#56).

## Generic PRs opened / candidates

- **Opened:** `--chunk` / `--engine-chunk` pass-through (`shifter_serve`), `layersPerSubmit=4` default, bounded attention partial scratch, exact AVX-512 sampler, and live Vulkan memory accounting (`VK_EXT_memory_budget` + `/debug/memory`).
- **Next candidates:** EXL3 2.0/2.5-bpw trellis decoders (loader/shader + argmax/KL tests); suffix-lookup exact drafts (`HX_LOOKUP`, opt-in, verification-only); Q4 KV cache opt-in if maintainers want it (needs needles/quality gate); multi-slot continuous batching only after a design issue (large feature; upstream has no active-slot `decode_batch`).

## Keep fork-specific (do not upstream as-is)

- Calibrated checkpoint `qwen4-e1-smooth12`, `LUT3-G64` / `LUT2-G32` dense packs, `E5-6K` top-6/z8 routers, retrained MTP drafter, Q4 KV/QSA defaults.
- `hx/` power/guard scripts, HX 370 tuning flags, EAGLE-3/Tier-2 experiments, fork-only docs/benchmarks/banner.

## Checklist

- One purpose per PR; no private plans, benchmark artifacts or machine paths; include `LICENSE`/`NOTICE` compatibility.
- Minimal regression test; `bash scripts/check_release.sh`.
- State validation honestly: `gfx1150` verified on HX 370; `gfx1103`/`gfx1151` pending.
- Engine/kernel changes: before/after correctness evidence (argmax/KL, multi-slot parity, RAM).
- No broad quality claim from the small MMLU/GSM sample.
