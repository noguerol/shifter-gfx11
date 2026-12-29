# Evaluation artifacts — Q2-PRO 2.0 bpw (v0.4.0)

Protocol: greedy/`temperature=0`, thinking off, seed `1234`, one request at a time; scripts `hx/eval.py`, `hx/eval_agentic.py`, `evals/eval_long.py`, `eval_formats.py`, `evals/eval_sessions.py`. Historical baseline artifacts are kept for comparison; `q2pro-2bpw/` is the only published checkpoint.

## Quality (`qwen4-q2pro`)

| Benchmark | Result | Rate | 95 % Wilson CI | Truncated | No-format |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMLU-300 | 232/300 | **77.33 %** | 72.27–81.71 % | 3 | 18 |
| GSM8K-100 | 97/100 | **97.0 %** | 91.55–98.97 % | 1 | 1 |
| Combined | 329/400 | **82.25 %** | 78.20–85.68 % | — | — |
| Agentic (22 cases) | 22/22 | **100 %** | — | — | — |

Comparison (same protocol): stock `shifter-780m` 231/300 + 97/100 + 22/22; `llama.cpp` b13327 226/300 + 96/100 + 22/22. Small sample: ~2–3 pp differences overlap CIs; parity within noise, not a broad win. Agentic: 10/10 tool calls, 6/6 JSON, 6/6 code edits.

## Long context, formats, sessions

- **Needles (`eval_long.py`):** 7 positions (2–98 %) + HUB + DEPLOY multi-hop: **7/7 + multi-hop at 32K, 64K, 98K, 130K and 260K** (260,023-token single-slot full test: prefill 878 tok/s, decode 59.9 tok/s, 0 malformed/truncated).
- **Formats (`eval_formats.py`):** 9 cases × 5 depths at 16K: **45/45**, 0 malformed/truncated. Full-slot 260K: `agentic_edit_file` 1/1 pass; `qwen_tool_xml` 0/1 model tag drift (`<path>` instead of `<parameter=path>`), documented limitation, not a parser bug.
- **Sessions (`eval_sessions.py`, 30K):** **5/5 checkpoints**, cache isolation **2/2**, concurrent isolation **2/2**, no malformed.
- **Strix Halo (`gfx1151`, 26 GiB budget, 80 W):** same quality/needles/formats/sessions parity (MMLU 232/300, GSM 97/100, agentic 22/22, formats 45/45, sessions 5/5).

## Speed summary

| Metric | HX 370 35 W, 32 GB | Strix Halo 80 W, 26 GiB |
| --- | ---: | ---: |
| Single decode — code / prose / copy | 64.6 / 55.3 / 104.5 tok/s | 117.6 / 99.5 / 187.7 tok/s |
| Cold prefill — 4K / 16K / 32K | 975 / 1,062 / 1,061 tok/s | 2,241 / 2,412 / 2,413 tok/s |
| Long prefill — 130K / 192K | — | 2,301 / 2,209 tok/s |
| Multi-slot B2 / B3 / B4 aggregate | 63.7 / 79.6 / 90.2 tok/s | 96.7 / 129.1 / 149.4 tok/s |
| Spec @100 % B2K2 / B2K3 / B4K1 | 101.9 / 108.3 / 110.9 tok/s | 188.5 / 216.0 / 206.8 tok/s |
| 4×192K concurrent | — | 4/4, 451.3 s, peak 18.38 GiB |

HX 370 rows refreshed 2026-12-28; Strix Halo 2026-12-29. Raw files: `speed-*20261228.jsonl`, `speed-*-strixhalo-20261229.{json,jsonl}`, `long-multislot-qwen4-q2pro-strixhalo.json`.

## Memory / slot profiles (Q2-PRO + Q4 KV)

| RAM | Verified / cap-sim | Notes |
| --- | --- | --- |
| 32 GB | **4×192K** (peak 18.81 GiB), 1×256K (14.56 GiB), 2×128K, 4×64K/70K, 4×128K | Verified on 32 GB HX 370 |
| 24 GB cap-sim | **4×192K** (180K/slot, 17.97 GiB), **1×1M** (971K, 18.31 GiB), 1×768K/512K/256K, 4×128K | 20 GiB cap + unified RADV heap; real hardware pending |
| 16 GB cap-sim | cap12: 1×16K chunk512; cap12.25–12.5: 1×32–64K chunk512, 1×116–128K chunk128; cap13: ~1×147–175K | Real hardware pending; UMA=512 MB; chunk128 ~2× slower |
| 16 GB candidate rejected | cap12 chunk128 ~56K prompt → HTTP 503 | Guard enforces cap + 2×state overhead |

Profile raw summary: `profiles-16-24gb-20261229.json`. Memory accounting: 7,040 B/token (27.5 MiB/4096-token block) + 63.1 MiB state/slot; base 12.72 GiB (`chunk2048`) / 11.75 GiB (`chunk512`). Real 16/24 GB hardware validation pending.

## Datasets and reproducibility

- `cais/mmlu` test parquet SHA-256 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`
- `openai/gsm8k` test parquet SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`

```sh
python3 evals/run_suite.py qwen4-q2pro http://127.0.0.1:8081/v1 \
  --outdir evals --tokenizer /path/to/qwen4-q2pro/tokenizer.json \
  --contexts 32768,65536,98304,130000 --formats-context 16384 \
  --formats-depths 0,25,50,75,100 --sessions-target 32768
```

## Key files

- Quality: `mmlu300-gsm100-qwen4-q2pro.{json,raw.jsonl}`, `agentic-qwen4-q2pro.{json,raw.jsonl}`
- Long/formats/sessions: `long-context-matrix-qwen4-q2pro*.{json,raw.jsonl}`, `formats-depth-*qwen4-q2pro*.{json,raw.jsonl}`, `sessions-long-qwen4-q2pro.{json,raw.jsonl}`, `eval-suite-qwen4-q2pro.json`
- Profiles/speed: `profiles-16-24gb-20261229.json`, `long-multislot-qwen4-q2pro*.json`, `context-memory-qwen4-q2pro.json`, `speed-qwen4-q2pro*.json*`
- Historical baseline artifacts: `*qwen4-e1-smooth12*`, `*shifter-780m*`, `*llama-b13327*` (reference only).
