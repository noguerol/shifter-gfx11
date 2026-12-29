#!/usr/bin/env python3
"""Malformedness / format-fidelity matrix across use cases and context depths.

Places one TASK block at depths 0%, 25%, 50%, 75% and 100% of a long document
and executes it through the live server. Categories cover agentic tool calls
(OpenAI tools -> Qwen4 XML parser), strict JSON, Python code generation/edit
(executed with hidden assertions), Spanish prose, a strict XML document, and a
literal Qwen4 `<tool_call>` XML block. Validators separately report malformed
structure vs. incorrect content; every request also gets generic hygiene checks
(empty, truncation, control-token leaks, replacement chars, repetition loops).

Usage:
  eval_formats.py LABEL [URL] [--context 16384] [--depths 0,25,50,75,100]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx as lc
from sanitize import public_artifact_path, public_corpus_path, public_tokenizer_path, public_url

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read lines from a file",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
         "required": ["path", "start_line", "end_line"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace a literal target in a file",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}},
         "required": ["path", "target", "replacement"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a command in the repo",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string"}, "timeout_s": {"type": "integer"}},
         "required": ["command", "timeout_s"]}}},
    {"type": "function", "function": {"name": "list_directory", "description": "List a directory",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "recursive": {"type": "boolean"}},
         "required": ["path", "recursive"]}}},
]

CASES = [
    ("agentic_read_file", "tool_call",
     "Call the tool `read_file` with path `README.md`, start_line 1 and end_line 80. "
     "Use exactly one tool call, do not call any other tool, and output no prose.",
     lc.validate_tool_call, ("read_file", {"path": "README.md", "start_line": 1, "end_line": 80})),
    ("agentic_edit_file", "tool_call",
     "Call the tool `edit_file` with path `src/app.py`, target `return a - b` and replacement "
     "`return a + b`. Use exactly one tool call and output no prose.",
     lc.validate_tool_call, ("edit_file", {"path": "src/app.py", "target": "return a - b", "replacement": "return a + b"})),
    ("agentic_run_command", "tool_call",
     "Call the tool `run_command` with command `pytest -q tests` and timeout_s 45. "
     "Use exactly one tool call and output no prose.",
     lc.validate_tool_call, ("run_command", {"command": "pytest -q tests", "timeout_s": 45})),
    ("json_schema", "json",
     "Return only a single JSON object (no markdown fence, no extra prose) with exactly these fields: "
     'project string "orchid", version integer 3, stable boolean true, tags array ["a", "b"].',
     lc.validate_json_output, ({"project": "orchid", "version": 3, "stable": True, "tags": ["a", "b"]},)),
    ("code_fix", "code",
     "Fix this Python function so it returns the sum of a and b. Output only the complete code:\n\n"
     "def add(a, b):\n    return a - b\n",
     lc.validate_code_output,
     ("assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0\n",)),
    ("code_write", "code",
     "Write a Python function is_even(n) that returns True iff n is even. Output only the complete code.",
     lc.validate_code_output,
     ("assert is_even(0) is True\nassert is_even(2) is True\nassert is_even(-4) is True\n"
      "assert is_even(1) is False\nassert is_even(3) is False\n",)),
    ("prose_es", "prose",
     "Responde en español en tres frases sobre qué es la cuantización por trellis y por qué la rotación "
     "de Hadamard reduce el error. Debes mencionar obligatoriamente las palabras `cuantización`, `trellis` "
     "y `Hadamard`. No uses listas, markdown ni código.",
     None, ()),
    ("xml_doc", "xml",
     'Return only a valid XML document with this exact structure, no markdown and no prose: '
     '<report id="42"><status>ok</status><owner>ops</owner></report>',
     lc.validate_xml_output, ("report", {"status": "ok", "owner": "ops"})),
    ("qwen_tool_xml", "xml_tool",
     "Output exactly this block and nothing else:\n"
     "<tool_call>\n<function=edit_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
     "<parameter=target>\nold\n</parameter>\n<parameter=replacement>\nnew\n</parameter>\n"
     "</function>\n</tool_call>",
     lc.qwen_tool_xml_validate, ({"path": "README.md", "target": "old", "replacement": "new"},)),
]


def validate_prose(out: str, finish: str | None) -> dict:
    h = lc.hygiene(out, finish)
    flags = list(h["flags"])
    if "<tool_call>" in out or "</tool_call>" in out or "<function=" in out:
        flags.append("xml_leak")
    low = out.lower()
    terms = ["cuantización", "trellis", "hadamard"]
    missing_terms = [t for t in terms if t not in low]
    words = len(re.findall(r"\w+", out))
    sentences = len(re.findall(r"[.!?]", out))
    if words < 12:
        flags.append("too_short")
    if sentences < 2:
        flags.append("too_few_sentences")
    correct = not missing_terms and words >= 15 and sentences >= 2
    malformed = bool(h["malformed_hygiene"] or "xml_leak" in flags or "too_short" in flags)
    return {
        "malformed": malformed,
        "malformed_flags": flags,
        "correct": correct,
        "missing_terms": missing_terms,
        "words": words,
        "sentences": sentences,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:18091/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--context", type=int, default=16384)
    ap.add_argument("--depths", default="0,25,50,75,100")
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--tokenizer", default=str(lc.DEFAULT_TOKENIZER))
    ap.add_argument("--corpus", default=str(lc.DEFAULT_CORPUS))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tk = lc.load_tokenizer(a.tokenizer)
    source, corpus_meta = lc.load_corpus_tokens(tk, a.corpus)
    hay = lc.Haystack(tk, source)
    depths = [float(x) for x in a.depths.split(",") if x.strip()]
    selected = [c for c in CASES if not a.cases or c[0] in set(x.strip() for x in a.cases.split(","))]

    model = a.model
    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/models", timeout=30) as r:
            served = json.loads(r.read().decode()).get("data") or []
        if served and served[0].get("id"):
            model = served[0]["id"]
    except Exception:
        pass

    raw_f = open(a.out, "w", encoding="utf-8") if a.out else None

    def log_item(obj):
        if raw_f:
            raw_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            raw_f.flush()

    rows = []
    t_start = time.perf_counter()
    for ci, (name, category, instruction, validator, vargs) in enumerate(selected):
        for di, depth in enumerate(depths):
            frac = max(0.0, min(1.0, depth / 100.0))
            block = f"[[[TASK]]]\n{instruction}\n[[[/TASK]]]"
            suffix = "\n\n=== REMINDER ===\nComplete the TASK block above exactly and output only the requested result.\n"
            prefix = ("You are reading a long document. It contains exactly one TASK block delimited by "
                      "[[[TASK]]] and [[[/TASK]]]. Locate that block, follow its instruction, and return only "
                      "the requested result.\n\n")
            built = hay.make(a.context, [(frac, "\n\n" + block + "\n\n")], suffix=suffix, prefix=prefix,
                             offset=(ci * 7919 + int(depth) * 97 + a.seed * 19) % max(1, len(source)))
            prompt = built["text"]
            msg = [{"role": "user", "content": prompt}]
            tools = TOOLS if category == "tool_call" else None
            t0 = time.perf_counter()
            res = lc.chat_json(a.url, model, msg, max_tokens=a.max_tokens, tools=tools,
                               tool_choice="auto" if tools is not None else None, timeout=a.timeout)
            out = res.get("content") or ""
            hygiene = lc.hygiene(out, res.get("finish"))
            val = None
            malformed_flags = list(hygiene["flags"])
            malformed = False
            correct = False
            extra = {}
            if not res.get("ok"):
                malformed_flags.append("http_error")
                malformed = True
            elif validator is None:
                val = validate_prose(out, res.get("finish"))
                malformed_flags.extend(val["malformed_flags"])
                malformed = val["malformed"]
                correct = val["correct"]
                extra = {k: val[k] for k in ("missing_terms", "words", "sentences")}
            elif validator is lc.validate_tool_call:
                val = validator(res, vargs[0], vargs[1])
                malformed_flags.extend(val["malformed_flags"])
                # empty content is normal for a tool call; don't mark it malformed
                malformed_flags = [f for f in malformed_flags if f != "empty"]
                malformed = bool(val["malformed"] or hygiene["truncated"] or
                                 any(f in hygiene["flags"] for f in (
                                     "control_token_leak", "replacement_char", "nul", "repetition_loop")))
                correct = val["correct"]
                extra = {k: val[k] for k in ("got_name", "got_args", "parse_error")}
            else:
                val = validator(out, *vargs)
                malformed_flags.extend(val["malformed_flags"])
                malformed = bool(val["malformed"] or hygiene["truncated"] or
                                 any(f in hygiene["flags"] for f in (
                                     "control_token_leak", "replacement_char", "nul", "repetition_loop")))
                correct = val["correct"]
                for k in ("got", "parse_error", "syntax_ok", "runtime_error"):
                    if k in val:
                        extra[k] = val[k]
                if validator is lc.validate_xml_output:
                    if 'id="42"' not in out:
                        malformed_flags.append("missing_attribute")
                        malformed = True
            truncated = bool(hygiene["truncated"])
            passed = bool(correct and not malformed and not truncated)
            row = {
                "task": "format_depth",
                "category": category,
                "case": name,
                "depth_pct": depth,
                "context_target": a.context,
                "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
                "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
                "finish": res.get("finish"),
                "latency_s": res.get("latency_s"),
                "correct": bool(correct),
                "malformed": bool(malformed),
                "malformed_flags": sorted(set(malformed_flags)),
                "truncated": truncated,
                "pass": passed,
                "hygiene": hygiene,
                "out": out,
                "error": res.get("error"),
                **extra,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            }
            rows.append(row)
            log_item(row)
            print(f"{a.label} | {name:20s} | depth={depth:5.0f}% | pass={passed} | malformed={malformed} "
                  f"| flags={','.join(sorted(set(malformed_flags))) or '-'} | latency={res.get('latency_s')}s",
                  file=sys.stderr, flush=True)

    if raw_f:
        raw_f.close()

    def stats(sel):
        s = list(sel)
        n = len(s)
        return {
            "n": n,
            "passed": sum(1 for r in s if r["pass"]),
            "correct": sum(1 for r in s if r["correct"]),
            "malformed": sum(1 for r in s if r["malformed"]),
            "truncated": sum(1 for r in s if r["truncated"]),
            "pass_rate": round(sum(1 for r in s if r["pass"]) / n, 4) if n else 0.0,
            "malformed_rate": round(sum(1 for r in s if r["malformed"]) / n, 4) if n else 0.0,
        }

    by_case = {c[0]: stats([r for r in rows if r["case"] == c[0]]) for c in selected}
    by_depth = {str(int(d)): stats([r for r in rows if int(r["depth_pct"]) == int(d)]) for d in depths}
    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows)):
        by_cat[cat] = stats([r for r in rows if r["category"] == cat])
    summary = {
        "label": a.label,
        "task": "formats_depth_matrix",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "server_url": public_url(a.url),
        "model": model,
        "seed": a.seed,
        "tokenizer": public_tokenizer_path(a.tokenizer),
        "corpus": public_corpus_path(a.corpus),
        "corpus_files": corpus_meta,
        "context": a.context,
        "depths": depths,
        "cases": [c[0] for c in selected],
        "overall": stats(rows),
        "by_case": by_case,
        "by_depth": by_depth,
        "by_category": by_cat,
        "rows": rows,
        "raw_path": public_artifact_path(a.out),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["overall"]["malformed"] == 0 and summary["overall"]["passed"] == summary["overall"]["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
