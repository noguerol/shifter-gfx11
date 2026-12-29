# Quality and agentic evaluation artifacts — `qwen4-q2pro` (Q2-PRO 2.0 bpw)

Release evaluation runs against the 35 W `shifter-gfx11` service.
All results below use the same protocol (`hx/eval.py`, `hx/eval_agentic.py`, `evals/eval_long.py`,
`evals/eval_formats.py`, `evals/eval_sessions.py`, seed `1234`, greedy/`temperature=0`,
`chat_template_kwargs.enable_thinking=false`, one request at a time).
`qwen4-q2pro` + `mtp3-q2pro-ft` is the current checkpoint (`q2pro-2bpw/` on HF). Historical
baseline artifacts (`qwen4-e1-smooth12`, `shifter-780m`, `llama.cpp`) are kept only for comparison;
the legacy checkpoint is no longer published.

## Summary — current primary `qwen4-q2pro`

| Benchmark | Correct | Rate | 95% Wilson CI | Truncated | No-format |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MMLU-300** | 232/300 | **77.33%** | 72.27–81.71% | 3 | 18 |
| **GSM8K-100** | 97/100 | **97.0%** | 91.55–98.97% | 1 | 1 |
| **Combined (400)** | 329/400 | **82.25%** | 78.20–85.68% | — | — |
| **Agentic (22 cases)** | 22/22 | **100%** | — | — | — |

### Baseline / checkpoint comparison (same protocol, datasets and seed)

| Runtime / checkpoint | MMLU-300 | GSM8K-100 | Combined | Agentic |
| --- | ---: | ---: | ---: | ---: |
| **`shifter-gfx11` Q2-PRO 2.0 bpw** | **232/300 (77.33%)** | **97/100 (97.0%)** | **329/400 (82.25%)** | **22/22** |
| `shifter-780m` stock | 231/300 (77.0%) | 97/100 (97.0%) | 328/400 (82.0%) | 22/22 |
| `llama.cpp` b13327 | 226/300 (75.33%) | 96/100 (96.0%) | 322/400 (80.5%) | 22/22 |

CIs, trunc/no-fmt counts and dataset hashes are in each summary JSON. Differences of
~2–3 pp have overlapping 95% Wilson CIs; treat this as indicative parity, not a broad win.

### Agentic smoke suite (`hx/eval_agentic.py`) — Q2-PRO

| Category | Correct | Rate | Avg latency |
| --- | ---: | ---: | ---: |
| Tool calling (OpenAI `tools` / Qwen4 XML) | 10/10 | 100% | 1.08 s |
| JSON schema output | 6/6 | 100% | 0.81 s |
| Python code edits (hidden assertions, subprocess) | 6/6 | 100% | 0.85 s |
| **Total** | **22/22** | **100%** | — |

Small deterministic suite (not a broad tool-use benchmark).

## Long-context needles (`evals/eval_long.py`)

Each context gets seven unique vault-code records at **2 / 10 / 25 / 50 / 75 / 90 / 98%**,
an early HUB record, and a late deployment registry with three distractor codenames; one answer must
return all seven codes, the HUB codename and the matching region (cross-position multi-hop).

Q2-PRO matrix (`long-context-matrix-qwen4-q2pro.json`):

| Target / actual prompt tokens | Needles | Multi-hop | TTFT | Prefill | Decode |
| ---: | ---: | :---: | ---: | ---: | ---: |
| 32,768 / 32,790 | **7/7** | OK | 31.9 s | 1,027 tok/s | 67.8 tok/s |
| 65,536 / 65,557 | **7/7** | OK | 65.1 s | 1,007 tok/s | 69.3 tok/s |
| 98,304 / 98,327 | **7/7** | OK | 100.2 s | 981 tok/s | 64.7 tok/s |
| 130,000 / 130,021 | **7/7** | OK | 135.1 s | 963 tok/s | 65.1 tok/s |

**4/4 requests passed, 28/28 needles, 4/4 multi-hop, 0 malformed/truncated.**

Full-slot single-slot 32 GB check (`long-context-matrix-qwen4-q2pro-256k.json`):
260,023 prompt tokens → **7/7 needles + multi-hop**, 0 malformed/truncated; TTFT **296.3 s**,
prefill **878 tok/s**, decode **59.9 tok/s**. 128K+ context uses block-shared KV/QSA (7,040 B/token, 256K ≈ 1.72 GiB).

## Format / malformedness matrix (`evals/eval_formats.py`)

Places one `[[[TASK]]]` block at **0 / 25 / 50 / 75 / 100%** of a long document and validates nine
use cases: OpenAI tool calls (read/edit/run), strict JSON, two Python code tasks with hidden
assertions, Spanish prose, strict XML, and raw Qwen4 `<function=...>` tool-call XML. Each item records
`correct`, `malformed`, `truncated` and malformed flags (empty, control-token leak, replacement char,
repetition loop, invalid JSON/XML, invalid/unbalanced tool-call XML, syntax/runtime failure, markdown
fence, etc.).

- **16K matrix** (`formats-depth-qwen4-q2pro.json`): **45/45 passed, 0 malformed, 0 truncated**
  (9 cases × 5 depths; every depth 9/9; tool calls 15/15, code 10/10, JSON 5/5, prose 5/5, XML 5/5,
  raw tool XML 5/5).
- **Full-slot 260K check** (`formats-depth-fullctx-qwen4-q2pro.json`): selected depth-50% cases at
  260K prompt tokens: **agentic_edit_file 1/1 pass** (260,412 prompt tokens, valid edit_file tool call);
  **qwen_tool_xml 0/1** — residual model format drift at full context: emitted
  `<function=edit_file><path>README.md</path><parameter=target>...` instead of `<parameter=path>...`
  (malformed `missing_path`, not a runtime/parser bug; the same case passes 5/5 at 16K).
- Historical legacy `qwen4-e1-smooth12` artifacts kept for reference (not a published checkpoint).

### Bugs fixed during v0.3.0 smoke testing

1. **JSON-fenced tool-call fallback (`serve.py`):** in a long session the model can answer a tool
   request with a fenced/bare JSON object holding exactly one tool's arguments instead of Qwen XML.
   `parse_tool_calls` now recovers it as `tool_calls` only when the complete JSON object matches
   exactly one provided tool schema (all keys known, all required keys present); prose/arbitrary JSON
   is untouched. Unit tests in `tests/test_tool_calls.py`.
2. **Session harness history (`evals/eval_sessions.py`):** after a successful tool call the harness
   appended only plain text and dropped `tool_calls`/`tool_call_id`; it now preserves the assistant
   tool call and an explicit tool result in the transcript. Sessions pass **5/5 checkpoints, cache
   isolation 2/2, concurrent isolation 2/2**.
3. **Q2-PRO HF metadata:** preserved `response_template`/`model_input_names` in
   `tokenizer_config.json` and integer `bits: 3` for HF schema compatibility (per-tensor rates remain
   2.0/2.5/3.0 experts).
4. `scripts/check_release.sh`: **134 tests OK (1 skipped)** + static invariants OK.

### Long sessions, cache and concurrency (`evals/eval_sessions.py`)

Q2-PRO (`sessions-long-qwen4-q2pro.json`): **5/5 checkpoints passed** (JSON recall, tool call, XML
recall, code facts, long structured generation), **cache isolation 2/2**, **concurrent isolation 2/2**,
no malformed outputs.

## Long multislot and memory profiles (Q2-PRO)

Measured on the 32 GB HX 370 / Radeon 890M test machine at 35 W with Q2-PRO + `mtp3-q2pro-ft`; active multi-batch
slots are capped at **4** in `serve.py` (extra `--session-slots` are parked conversations).

| RAM profile | Slots × context | Tokens total | Result / memory |
| --- | --- | ---: | --- |
| 32 GB | **4 × 192K** | 768K | **4/4** unique code recall, wall 934 s, peak **18.81 GiB**, ≥1.96 GiB free |
| 32 GB | **1 × 256K** | 260K | 260,023 tokens **7/7 needles + multi-hop** |
| 32 GB | 2×128K, 4×64K/70K, 4×128K | 256–512K | validated earlier (Q2-PRO has more margin) |
| 24 GB cap (17.5 GiB) | **4 × 128K** | 512K | **4/4**, wall 602 s, peak **16.65 GiB** (<17.5 GiB cap), ≥4.43 GB free |
| 24 GB cap | **1 × 256K** / 2×128K / 1×128K / 2×64K | 128–260K | verified under cap; real 24 GB hardware pending |
| 16 GB cap-sim (12 GiB) | **1 × 8K** (chunk512, capacity8192) | 8K | **1/1**, prompt 8,023 tok, idle 11.73 GiB, final ~11.9 GiB; real 16 GB hardware not validated |

Memory accounting: Q2-PRO resident 12.72 GiB (arenas 11.07 + runtime 1.65);
KV/QSA 7,040 B/token in shared 4096-token blocks + 63.1 MiB state per active slot; block refcount
snapshots V2 (`SHFTKVK2`), shared-prefix disk load ~0.03 s, restored prompt ~0.56 s.

## Strix Halo validation — `gfx1151`, 26 GiB budget (32 GB-equivalent), performance 80 W

Measured on Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), 128 GB host constrained to
`MemoryMax=26G` + `MemorySwapMax=0` + `HX_MEM_BUDGET_MIB=26624`, `platform_profile=performance`,
PPT 80/80/80 W (observed 78.7 W mean / 80.1 W max prefill; 78.5 / 79.6 W decode; max 80 °C),
`CTX=196608`, same Q2-PRO + `mtp3-q2pro-ft` + QSA window profile:

- Single-slot decode 12 samples/task: **117.6 / 99.5 / 187.7 tok/s** (code/prose/copy).
- Cold prefill HTTP 4K/16K/32K: **2,241 / 2,412 / 2,413 tok/s**; 130K **2,301**, 192K **2,209 tok/s**.
- Multi-slot `decode_batch` B2/B3/B4: **96.7 / 129.1 / 149.4** agg tok/s; spec @100 %:
  **188.5 / 216.0 / 206.8** (B2K2/B2K3/B4K1).
- 4×192K concurrent: **4/4**, wall **451.3 s**, peak allocated **18.38 GiB**; min host
  `mem_available` 26.5 GiB; budget cap 26 GiB respected.
- Memory: resident 12.71 GiB; 1×192K peak 14.31 GiB (KV/QSA 1.26 GiB); 1×256K peak 14.56 GiB;
  4×192K peak 18.38 GiB. Quality/needles/formats/sessions identical to HX 370 35 W
  (MMLU 232/300, GSM 97/100, agentic 22/22, needles 7/7+multi-hop 32K–260K, formats 45/45,
  sessions 5/5, vision OK).

## Speed summary — Q2-PRO + `mtp3-q2pro-ft` (35 W, 32 GB)

- Single-slot HTTP 12 samples/task, refreshed **2026-12-28** on current main build
  (`0a5a3e93…`): **64.6 / 55.3 / 104.5 tok/s** (code/prose/copy); previous 2026-12-24 campaign
  62.9 / 54.8 / 104.8.
- Cold prefill 4K/16K/32K (2026-12-28): **975 / 1,062 / 1,061 tok/s** (previous 986 / 1,067 / 1,065).
- Direct single decode without MTP: 38.3 tok/s (EXL3 2.0/2.5/3.0 kernels parity).
- Multi-slot `decode_batch` B2/B3/B4 (2026-12-28): **63.7 / 79.6 / 90.2** agg tok/s; spec @100 %:
  **101.9 / 108.3 / 110.9** (B2K2/B2K3/B4K1; conditional).
- Files: `speed-qwen4-q2pro.json`, `speed-single-qwen4-q2pro-20261228.jsonl`,
  `speed-prefill-qwen4-q2pro-20261228.jsonl`, `speed-multislot-qwen4-q2pro-20261228.jsonl`,
  `speed-multislot-spec-qwen4-q2pro-20261228.jsonl`, `long-multislot-qwen4-q2pro.json`,
  `context-memory-qwen4-q2pro.json`.
- Strix Halo files: `speed-qwen4-q2pro-strixhalo-20261229.json`,
  `speed-single-qwen4-q2pro-strixhalo-20261229.jsonl`,
  `speed-prefill-qwen4-q2pro-strixhalo-20261229.jsonl`,
  `speed-multislot-qwen4-q2pro-strixhalo-20261229.jsonl`,
  `speed-multislot-spec-qwen4-q2pro-strixhalo-20261229.jsonl`,
  `long-multislot-qwen4-q2pro-strixhalo.json`.

## Datasets and reproducibility

- `cais/mmlu`: `all/test-00000-of-00001.parquet` — SHA-256 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`
- `openai/gsm8k`: `main/test-00000-of-00001.parquet` — SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`

```sh
python3 evals/run_suite.py qwen4-q2pro http://127.0.0.1:8081/v1 \
  --outdir evals --tokenizer /path/to/qwen4-q2pro/tokenizer.json \
  --contexts 32768,65536,98304,130000 --formats-context 16384 \
  --formats-depths 0,25,50,75,100 --sessions-target 32768
```

## Files

### Q2-PRO (current primary)

- `mmlu300-gsm100-qwen4-q2pro.{json,raw.jsonl}`, `agentic-qwen4-q2pro.{json,raw.jsonl}`
- `long-context-matrix-qwen4-q2pro.{json,raw.jsonl}`, `long-context-matrix-qwen4-q2pro-256k.{json,raw.jsonl}`
- `formats-depth-qwen4-q2pro.{json,raw.jsonl}`, `formats-depth-fullctx-qwen4-q2pro.{json,raw.jsonl}`
- `sessions-long-qwen4-q2pro.{json,raw.jsonl}`, `eval-suite-qwen4-q2pro.json`
- `long-multislot-qwen4-q2pro.json`, `context-memory-qwen4-q2pro.json`, `speed-qwen4-q2pro.json`
- `speed-qwen4-q2pro-strixhalo-20261229.json`, `speed-*-qwen4-q2pro-strixhalo-20261229.jsonl`, `long-multislot-qwen4-q2pro-strixhalo.json`

### Historical baseline artifacts (reference only; legacy checkpoint no longer published)

- `mmlu300-gsm100-qwen4-e1-smooth12.{json,raw.jsonl}`, `agentic-qwen4-e1-smooth12.{json,raw.jsonl}`
- `long-context-matrix-qwen4-e1-smooth12*.{json,raw.jsonl}`, `formats-depth-*qwen4-e1-smooth12*.{json,raw.jsonl}`
- `sessions-long-qwen4-e1-smooth12.{json,raw.jsonl}`, `long-multislot-qwen4-e1-smooth12.json`
- baseline artifacts for `shifter-780m` and `llama.cpp` b13327 (same protocol).

*Small 300/100 sample; indicative only. Raw JSONL and dataset hashes are checked in.*
