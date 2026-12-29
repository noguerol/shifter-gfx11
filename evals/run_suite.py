#!/usr/bin/env python3
"""Run the full evaluation stack against a live shifter-gfx11 server.

Runs quality (MMLU-300 + GSM8K-100, 22-case agentic smoke), long-context needle
matrix, format/malformedness depth matrix and long-session/cache/concurrency
suites. Writes both raw JSONL and summary JSON into --outdir and a combined
manifest. All scripts are configurable and can be skipped or run individually.

Dependencies:
  - quality scripts: pyarrow (MMLU/GSM8K parquet readers)
  - long-context scripts: tokenizers
  A venv with both (or --quality-python / --python) is recommended.

Example:
  python3 evals/run_suite.py qwen4-e1-smooth12 http://127.0.0.1:8081/v1 \
    --outdir evals --contexts 32768,65536,98304,130000
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sanitize import public_artifact_path, public_cmd, public_url, sanitize_text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:18091/v1")
    ap.add_argument("--outdir", default=str(HERE))
    ap.add_argument("--python", default=sys.executable, help="Python for long/format/session scripts")
    ap.add_argument("--quality-python", default=sys.executable, help="Python for quality eval scripts")
    ap.add_argument("--tokenizer", default="models/qwen4/tokenizer.json")
    ap.add_argument("--corpus", default=os.environ.get("EVAL_CORPUS", str(Path.home() / "corpus")))
    ap.add_argument("--contexts", default="32768,65536,98304,130000")
    ap.add_argument("--formats-context", type=int, default=16384)
    ap.add_argument("--formats-depths", default="0,25,50,75,100")
    ap.add_argument("--sessions-target", type=int, default=32768)
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--skip-formats", action="store_true")
    ap.add_argument("--skip-sessions", action="store_true")
    a = ap.parse_args()

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    label = a.label
    manifest = {
        "label": label,
        "url": public_url(a.url),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runs": {},
    }
    failures = []

    def run_step(name, cmd, summary_path, raw_path, timeout=None):
        print(f"[suite] {name}: {' '.join(map(str, cmd))}", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run([str(x) for x in cmd], text=True, capture_output=True, timeout=timeout)
            dt = round(time.perf_counter() - t0, 1)
            summary_path.write_text(proc.stdout, encoding="utf-8")
            rec = {
                "cmd": public_cmd(cmd, url=a.url),
                "returncode": proc.returncode,
                "elapsed_s": dt,
                "summary": public_artifact_path(summary_path),
                "raw": public_artifact_path(raw_path),
                "stderr_tail": sanitize_text(proc.stderr[-1500:]),
                "ok": proc.returncode == 0,
            }
            if proc.returncode != 0:
                failures.append(name)
            manifest["runs"][name] = rec
            print(f"[suite] {name}: rc={proc.returncode} in {dt}s", file=sys.stderr, flush=True)
            return rec
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 1)
            failures.append(name)
            rec = {"cmd": public_cmd(cmd, url=a.url), "error": f"{type(exc).__name__}: {exc}",
                   "elapsed_s": dt, "summary": public_artifact_path(summary_path),
                   "raw": public_artifact_path(raw_path), "ok": False}
            manifest["runs"][name] = rec
            print(f"[suite] {name}: ERROR {exc}", file=sys.stderr, flush=True)
            return rec

    if not a.skip_quality:
        raw_q = out / f"mmlu300-gsm100-{label}.raw.jsonl"
        sum_q = out / f"mmlu300-gsm100-{label}.json"
        run_step("quality_mmlu_gsm",
                 [a.quality_python, HERE / "eval.py", label, a.url, "--out", raw_q],
                 sum_q, raw_q)
        raw_a = out / f"agentic-{label}.raw.jsonl"
        sum_a = out / f"agentic-{label}.json"
        run_step("quality_agentic",
                 [a.quality_python, HERE / "eval_agentic.py", label, a.url, "--out", raw_a],
                 sum_a, raw_a)

    if not a.skip_long:
        raw_l = out / f"long-context-matrix-{label}.raw.jsonl"
        sum_l = out / f"long-context-matrix-{label}.json"
        run_step("long_needle_matrix",
                 [a.python, HERE / "eval_long.py", label, a.url,
                  "--contexts", a.contexts, "--tokenizer", a.tokenizer, "--corpus", a.corpus,
                  "--out", raw_l],
                 sum_l, raw_l)

    if not a.skip_formats:
        raw_f = out / f"formats-depth-{label}.raw.jsonl"
        sum_f = out / f"formats-depth-{label}.json"
        run_step("formats_depth_matrix",
                 [a.python, HERE / "eval_formats.py", label, a.url,
                  "--context", str(a.formats_context), "--depths", a.formats_depths,
                  "--tokenizer", a.tokenizer, "--corpus", a.corpus, "--out", raw_f],
                 sum_f, raw_f)

    if not a.skip_sessions:
        raw_s = out / f"sessions-long-{label}.raw.jsonl"
        sum_s = out / f"sessions-long-{label}.json"
        run_step("sessions_long",
                 [a.python, HERE / "eval_sessions.py", label, a.url,
                  "--target", str(a.sessions_target), "--tokenizer", a.tokenizer,
                  "--corpus", a.corpus, "--out", raw_s],
                 sum_s, raw_s)

    manifest["ok"] = not failures
    manifest["failures"] = failures
    manifest["elapsed_s"] = round(sum(r.get("elapsed_s", 0) for r in manifest["runs"].values()), 1)
    manifest_path = out / f"eval-suite-{label}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
