# Quality and agentic evaluation artifacts — `qwen4-e1-smooth12`

Release evaluation run against the 35 W `shifter-gfx11` service.
All results below were obtained with the same protocol (`hx/eval.py` and
`hx/eval_agentic.py`, seed `1234`, greedy, `temperature=0`,
`chat_template_kwargs.enable_thinking=false`, one request at a time).

## Summary

| Benchmark | Correct | Rate | 95% Wilson CI | Truncated | No-format |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MMLU-300** | 234/300 | **78.0%** | 72.97–82.32% | 1 | 8 |
| **GSM8K-100** | 96/100 | **96.0%** | 90.16–98.43% | 0 | 1 |
| **Combined (400)** | 330/400 | **82.5%** | 78.47–85.91% | — | — |
| **Agentic (22 cases)** | 22/22 | **100%** | — | — | — |

### Baseline comparison (same protocol, datasets and seed)

| Runtime | MMLU-300 | GSM8K-100 | Combined | Agentic |
| --- | ---: | ---: | ---: | ---: |
| `shifter-gfx11` | 234/300 (78.0%) | 96/100 (96.0%) | 330/400 (82.5%) | 22/22 |
| `shifter-780m` stock | 231/300 (77.0%) | 97/100 (97.0%) | 328/400 (82.0%) | 22/22 |
| `llama.cpp` b13327 | 226/300 (75.33%) | 96/100 (96.0%) | 322/400 (80.5%) | 22/22 |

CIs, trunc/no-fmt counts and dataset hashes are in each summary JSON. Differences of
~2–3 pp have overlapping 95% Wilson CIs; treat this as indicative parity, not a
broad win.

### MMLU-300

- Uses `max_tokens=32`, `stop=["\n"]` and a strict answer parser (single letter first,
  or explicit `Answer: X`), and reports both `trunc` and `no_fmt`.
- Result: **234/300 (78.0%)**, `mmlu_trunc=0`, `mmlu_no_fmt=8` (model answered with
  reasoning/another value instead of a single letter), `154 s`, 44,194 prompt tokens,
  620 completion tokens.
- No-format cases are recorded with their raw output in the JSONL; they count as wrong.

### GSM8K-100

- Uses `max_tokens=1024` and the strict `#### number` parser.
- Result: **96/100 (96.0%)**, `gsm_trunc=0`, `gsm_no_fmt=1`, `327 s`.
- The one no-format case is recorded in the raw JSONL and counts as wrong.

### Agentic evaluation (`hx/eval_agentic.py`)

Small deterministic suite separated from MMLU/GSM8K:

| Category | Correct | Rate | Avg latency |
| --- | ---: | ---: | ---: |
| Tool calling (OpenAI `tools` / Qwen4 XML) | 10/10 | 100% | 0.96 s |
| JSON schema output | 6/6 | 100% | 0.74 s |
| Python code edits (hidden assertions, subprocess) | 6/6 | 100% | 0.82 s |
| **Total** | **22/22** | **100%** | — |

This is a **small deterministic suite** (not a broad tool-use benchmark). It validates
that the release service returns well-formed tool calls/JSON/code on the tested cases;
it should be expanded before drawing general claims.

## Long-context, malformedness and deep-session suites

These suites use the same live OpenAI-compatible server and greedy/no-thinking protocol. Prompt
filler comes from `~/ctx-corpus/*.txt` (Gutenberg-style text); `--tokenizer` defaults to
`models/qwen4/tokenizer.json` (run from the repo root) and `--corpus` defaults to `~/ctx-corpus`.

### Needle-in-a-haystack (`eval_long.py`)

Each context length gets seven unique vault-code records at **2 / 10 / 25 / 50 / 75 / 90 / 98%**
of the document, an early HUB record, and a late deployment registry with three distractor
codenames. One answer must return all seven codes, the HUB codename and the matching deployment
region (cross-position multi-hop). Codes, corpus slice and source offset are unique per request so
cache/priors cannot answer.

Result `qwen4-e1-smooth12` (`long-context-matrix-qwen4-e1-smooth12.json`):

| Target / actual prompt tokens | Needles | Multi-hop | TTFT | Prefill | Decode |
| ---: | ---: | :---: | ---: | ---: | ---: |
| 32,768 / 32,790 | **7/7** | OK | 31.6 s | 1,039 tok/s | 69.7 tok/s |
| 65,536 / 65,557 | **7/7** | OK | 64.6 s | 1,014 tok/s | 71.2 tok/s |
| 98,304 / 98,327 | **7/7** | OK | 99.1 s | 992 tok/s | 66.4 tok/s |
| 130,000 / 130,021 | **7/7** | OK | 134.4 s | 968 tok/s | 65.2 tok/s |

**4/4 requests passed, 28/28 needles, 4/4 multi-hop, 0 malformed, 0 truncated.**

A filled **260,000 / 260,023-token** prompt passes on the 32 GB machine
(`long-context-matrix-qwen4-e1-smooth12-256k.json`): **7/7 needles + multi-hop**, TTFT **294.90 s**,
prefill **882 tok/s**, decode **60.55 tok/s**, 0 malformed/truncated. A 259,921-token single-slot
run reaches peak engine allocation **16.43 GiB** of the **20.67 GiB** Vulkan device-local heap
(4.34 GiB free).

**24 GB profile (17.5 GiB allocation cap on 32 GB, `HX_MEM_BUDGET_MIB=17920`):**
- 1×128K (127,918 tokens): code recall **1/1**, wall 128.98 s.
- 2×64K (63,922 tokens each): unique code recall **2/2**, wall 142.50 s.
- 260,000 tokens: **clean HTTP 503** before prefill in 1.28 s (no OOM, no worker restart).
- Real 24 GB hardware validation is still pending; use `--capacity 131072` on 24 GB.

The script accepts `--contexts`/`--positions` for larger contexts.

### Format / malformedness depth matrix (`eval_formats.py`)

Places one `[[[TASK]]]` block at **0 / 25 / 50 / 75 / 100%** of a 16K document and validates
nine use cases: OpenAI tool calls (read/edit/run), strict JSON, two Python code tasks with hidden
assertions executed in an isolated subprocess, Spanish prose, strict XML, and a raw Qwen4
`<function=...>` tool-call block. Each item records `correct`, `malformed`, `truncated` and
malformed flags (empty, control-token leak, replacement char, repetition loop, invalid
JSON/XML, invalid/unbalanced tool-call XML, syntax/runtime failure, markdown fence, etc.).

Result `qwen4-e1-smooth12` (`formats-depth-qwen4-e1-smooth12.json`):

- **16K matrix:** **45/45 passed, 0 malformed, 0 truncated** (9 cases × 5 depths; every depth
  9/9; tool calls 15/15, code 10/10, JSON 5/5, prose 5/5, XML 5/5, raw tool XML 5/5).
- **64K deep check** (`formats-depth-deep-qwen4-e1-smooth12.json`, depth 50%): **9/9 passed**.
- **130K full-context check** (`formats-depth-fullctx-qwen4-e1-smooth12.json`, depth 50%;
  agentic edit, code, prose, XML): **4/4 passed**, prompts ~130,023–130,413 tokens, ~135–139 s.

### Long sessions, cache and concurrency (`eval_sessions.py`)

Builds a persistent multi-turn chat with immutable project facts stated only at the start,
grows the history through six tool-output chunks to ~30K prompt tokens, and checks: strict JSON
fact recall at ~10K, a tool call using the initial module path at ~20K, XML recall and a Python
function using initial facts at ~29.9K, a 13-line structured maintenance generation at ~30K,
plus same-prefix/different-suffix cache isolation and two concurrent unique sessions.

Result `qwen4-e1-smooth12` (`sessions-long-qwen4-e1-smooth12.json`): **5/5 checkpoints passed**,
final prompt 30,070 tokens, cache isolation 2/2, concurrent isolation 2/2, elapsed 109.8 s, no
malformed output. `serve.py` invalidates single-slot live bookkeeping in `_mb_loop`
(`tokens`/`active`/`live_owner`/`fg_saved_tokens`) so multi-batch slots cannot leak across
conversations; regression test `tests/test_regressions.py::test_mb_invalidates_single_slot_live_bookkeeping`.

### Running the full test stack

`evals/run_suite.py` runs quality (MMLU/GSM + agentic), long-context needle matrix, format depth
matrix and sessions, writing summaries/raw JSONL and `eval-suite-<label>.json`. It needs
`pyarrow` for quality and `tokenizers` for the long suites (`evals/requirements.txt`); use
`--python` / `--quality-python` if they live in different venvs.

```sh
PYTHON=/path/to/venv/bin/python
$PYTHON evals/run_suite.py qwen4-e1-smooth12 http://127.0.0.1:8081/v1 --outdir evals
# or individual suites / Makefile targets:
$PYTHON evals/eval_long.py qwen4-e1-smooth12 http://127.0.0.1:8081/v1   --contexts 32768,65536,98304,130000 --out evals/long-context-matrix-qwen4-e1-smooth12.raw.jsonl   > evals/long-context-matrix-qwen4-e1-smooth12.json
$PYTHON evals/eval_formats.py qwen4-e1-smooth12 http://127.0.0.1:8081/v1   --context 16384 --depths 0,25,50,75,100 --out evals/formats-depth-qwen4-e1-smooth12.raw.jsonl   > evals/formats-depth-qwen4-e1-smooth12.json
$PYTHON evals/eval_sessions.py qwen4-e1-smooth12 http://127.0.0.1:8081/v1 --target 32768   --out evals/sessions-long-qwen4-e1-smooth12.raw.jsonl   > evals/sessions-long-qwen4-e1-smooth12.json
make eval-suite URL=http://127.0.0.1:8081/v1 LABEL=qwen4-e1-smooth12
make eval-long  URL=http://127.0.0.1:8081/v1 LABEL=qwen4-e1-smooth12  # etc.
```

## Datasets and reproducibility

Datasets were downloaded from Hugging Face into a local `datasets/` directory (the evaluation scripts default to `~/datasets`):

- `cais/mmlu`: `all/test-00000-of-00001.parquet` — 3,504,718 B — SHA-256 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`
- `openai/gsm8k`: `main/test-00000-of-00001.parquet` — 419,088 B — SHA-256 `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`

Commands (from the repository root, with the service on `127.0.0.1:18091` or the URL below):

```sh
python3 hx/eval.py release http://127.0.0.1:8081/v1 \
  --out evals/mmlu300-gsm100-qwen4-e1-smooth12.raw.jsonl \
  > evals/mmlu300-gsm100-qwen4-e1-smooth12.json
python3 hx/eval_agentic.py agentic http://127.0.0.1:8081/v1 \
  --out evals/agentic-qwen4-e1-smooth12.raw.jsonl \
  > evals/agentic-qwen4-e1-smooth12.json
```

### Long multislot profiles (`long-multislot-qwen4-e1-smooth12.json`)

With `HX_MULTI_BATCH_LONG=1` (default) and 14.03 GiB resident engine:
- **32 GB:** `2×128K` (prompt tokens 127,905/127,906; 2/2 complete, wall 298.45 s), `4×64K` (63,905–63,911; 4/4 complete, wall 295.08 s) and single `1×256K` (259,921 tokens, code recall 1/1, wall 286.21 s, peak 16.43 GiB).
- **17.5 GiB cap (24 GB profile, `HX_MEM_BUDGET_MIB=17920`):** `1×128K` (127,918 tokens; code recall 1/1, wall 128.98 s) and `2×64K` (63,922 tokens each; code recall 2/2, wall 142.50 s).
- Real 24 GB hardware validation remains pending. Prompts use a neutral MEMO/archive-code recall.

## Files

- `eval.py`, `eval_agentic.py` — evaluation scripts (mirrored in `hx/`).
- `mmlu300-gsm100-qwen4-e1-smooth12.raw.jsonl` — per-item raw responses/fields.
- `mmlu300-gsm100-qwen4-e1-smooth12.json` — summary with CIs, dataset hashes, timings, no-format/truncation counts.
- `agentic-qwen4-e1-smooth12.raw.jsonl` — per-case raw agentic outputs/checks.
- `agentic-qwen4-e1-smooth12.json` — summary.
- `mmlu300-gsm100-shifter-780m.{raw.jsonl,json}` — stock upstream baseline.
- `mmlu300-gsm100-llama-b13327-iq3xxs.{raw.jsonl,json}` — llama.cpp baseline.
- `agentic-shifter-780m.{raw.jsonl,json}`, `agentic-llama-b13327-iq3xxs.{raw.jsonl,json}` — baseline agentic runs.
- `longctx.py`, `eval_long.py`, `eval_formats.py`, `eval_sessions.py`, `run_suite.py` — long-context, malformedness, session and orchestration harnesses (`requirements.txt` lists tokenizers/pyarrow/numpy).
- `long-context-matrix-qwen4-e1-smooth12.{json,raw.jsonl}` — 7-needle + multi-hop matrix at 32K/64K/96K/128K.
- `long-context-matrix-qwen4-e1-smooth12-256k.{json,raw.jsonl}` — filled 260K single-slot verification (32 GB).
- `context-memory-qwen4-e1-smooth12.json` — live heap accounting, 260K peak and 24 GB cap checks.
- `long-multislot-qwen4-e1-smooth12.json` — concurrent long-slot profile runs (2×128K, 4×64K, 1×256K, cap 1×128K/2×64K).
- `speed-qwen4-e1-smooth12.json` — speed campaign summary (single decode 12 samples/task, cold prefill two passes, multislot HTTP/direct/spec, quality/needle/long-profile links).
- `formats-depth-qwen4-e1-smooth12.{json,raw.jsonl}`, `formats-depth-deep-qwen4-e1-smooth12.{json,raw.jsonl}`, `formats-depth-fullctx-qwen4-e1-smooth12.{json,raw.jsonl}` — malformedness/format matrices at 16K, 64K and 130K.
- `sessions-long-qwen4-e1-smooth12.{json,raw.jsonl}` — deep session, cache-isolation and concurrency checks.

## Comparability note

This is a small 300/100 sample and should be treated as indicative, not a broad quality
claim. All three runtimes were measured with the exact same protocol, datasets and seed.
