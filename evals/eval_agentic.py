#!/usr/bin/env python3
"""Agentic / tool-calling evaluation.

Covers three deterministic categories, all greedy / no thinking, one request at a time:
- tool_calls: OpenAI `tools` API / Qwen4 XML tool calls, exact function + required args.
- json_schema: strict JSON object output matching an expected object.
- code_edit: small Python edits checked by executing hidden assertions in an isolated subprocess.

Usage: eval_agentic.py LABEL [URL] [--out RAW_JSONL] [--timeout S]
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanitize import public_artifact_path, public_url

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("url", nargs="?", default="http://127.0.0.1:18091/v1")
ap.add_argument("--model", default="qwen4")
ap.add_argument("--out", default="")
ap.add_argument("--code-max-tokens", type=int, default=512)
a = ap.parse_args()
raw_f = open(a.out, "w", encoding="utf-8") if a.out else None


def log_item(obj):
    if raw_f:
        raw_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        raw_f.flush()


def ask(body):
    req = urllib.request.Request(a.url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    ch = data["choices"][0]
    return ch, data.get("usage") or {}


try:
    with urllib.request.urlopen(a.url + "/models", timeout=30) as r:
        served = json.loads(r.read()).get("data") or []
    served_model = served[0]["id"] if served and served[0].get("id") else a.model
except Exception:
    served_model = a.model

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                       "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                    "required": ["city", "unit"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from disk",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}},
                    "required": ["path", "max_lines"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write text to a file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run a test command",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}},
                    "required": ["command", "timeout_s"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search code by term",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "case_sensitive": {"type": "boolean"}},
                    "required": ["query", "case_sensitive"]}}},
    {"type": "function", "function": {"name": "create_calendar_event", "description": "Create a calendar event",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"},
                                                       "duration_minutes": {"type": "integer"}},
                    "required": ["title", "date", "duration_minutes"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"]}}},
    {"type": "function", "function": {"name": "git_commit", "description": "Create a git commit",
     "parameters": {"type": "object", "properties": {"message": {"type": "string"}, "files": {"type": "array", "items": {"type": "string"}}},
                    "required": ["message", "files"]}}},
    {"type": "function", "function": {"name": "fetch_url", "description": "Fetch a URL",
     "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "method": {"type": "string", "enum": ["GET", "POST"]}},
                    "required": ["url", "method"]}}},
    {"type": "function", "function": {"name": "list_directory", "description": "List a directory",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "recursive": {"type": "boolean"}},
                    "required": ["path", "recursive"]}}},
]

TOOL_TASKS = [
    ("get_weather", "What is the weather in Paris? Use celsius.", {"city": "Paris", "unit": "celsius"}),
    ("read_file", "Read the first 80 lines of README.md.", {"path": "README.md", "max_lines": 80}),
    ("write_file", "Write the text hello world to notes/hello.txt; the content argument must be exactly hello world with no trailing newline.", {"path": "notes/hello.txt", "content": "hello world"}),
    ("run_tests", "Run `pytest -q tests/test_eval.py` with a 60 second timeout.", {"command": "pytest -q tests/test_eval.py", "timeout_s": 60}),
    ("search_code", "Search for the case-sensitive string Todo in src/.", {"query": "Todo", "case_sensitive": True}),
    ("create_calendar_event", "Create an event called 'Release review' on 2026-12-24 lasting 45 minutes.", {"title": "Release review", "date": "2026-12-24", "duration_minutes": 45}),
    ("send_email", "Send an email to ops@example.com with subject 'Deploy' and body 'Done'.", {"to": "ops@example.com", "subject": "Deploy", "body": "Done"}),
    ("git_commit", "Commit only README.md with the message 'docs: clarify setup'.", {"message": "docs: clarify setup", "files": ["README.md"]}),
    ("fetch_url", "Fetch https://example.com/status using GET.", {"url": "https://example.com/status", "method": "GET"}),
    ("list_directory", "List the directory docs recursively.", {"path": "docs", "recursive": True}),
]

# Tool schema names must match the expected function names.
TOOLS = [t for t in TOOLS if t["function"]["name"] != "write_file"] + [
    {"type": "function", "function": {"name": "write_file", "description": "Write text to a file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
]

JSON_TASKS = [
    ("Return only a JSON object with keys city (exact string 'Paris'), temperature_c (integer 21), and unit (exact lowercase string 'celsius') for: Paris is 21 degrees Celsius.",
     {"city": "Paris", "temperature_c": 21, "unit": "celsius"}),
    ("Return only a JSON object with keys name (exact string 'Rust'), stable (boolean true), and year (integer 2015) for: Rust became stable in 2015.",
     {"name": "Rust", "stable": True, "year": 2015}),
    ("Return only a JSON object with keys status (exact string 'ok') and ok (boolean true) for: the health check succeeded.",
     {"status": "ok", "ok": True}),
    ("Return only a JSON object with status exactly 'ok' and items exactly [{\"id\":1,\"name\":\"alpha\"},{\"id\":2,\"name\":\"beta\"}].",
     {"status": "ok", "items": [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}]}),
    ("Return only a JSON object with action exactly 'delete', count exactly 3, and paths exactly ['a.txt','b.txt','c.txt'].",
     {"action": "delete", "count": 3, "paths": ["a.txt", "b.txt", "c.txt"]}),
    ("Return only a JSON object with language exactly lowercase 'python' and runtime_s exactly 1.5.",
     {"language": "python", "runtime_s": 1.5}),
]

CODE_TASKS = [
    ("fix_add", "Fix this Python function so it returns the sum of a and b. Output only the complete code:\n\ndef add(a, b):\n    return a - b\n",
     "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0\n"),
    ("write_is_even", "Write a Python function is_even(n) that returns True iff n is even. Output only the complete code.\n",
     "assert is_even(0) is True\nassert is_even(2) is True\nassert is_even(-4) is True\nassert is_even(1) is False\nassert is_even(3) is False\n"),
    ("fix_reverse", "Fix this Python function so it returns the reversed string. Output only the complete code:\n\ndef reverse(s):\n    return s\n",
     "assert reverse('abc') == 'cba'\nassert reverse('') == ''\nassert reverse('x') == 'x'\n"),
    ("write_clamp", "Write a Python function clamp(x, lo, hi) returning x limited to [lo, hi]. Output only the complete code.\n",
     "assert clamp(5, 0, 3) == 3\nassert clamp(-1, 0, 3) == 0\nassert clamp(2, 0, 3) == 2\n"),
    ("write_count_words", "Write a Python function count_words(text) returning a dict with lowercase whitespace-separated word counts. Output only the complete code.\n",
     "assert count_words('Hello hello world') == {'hello': 2, 'world': 1}\nassert count_words('') == {}\nassert count_words('a b a') == {'a': 2, 'b': 1}\n"),
    ("write_fib", "Write a Python function fib(n) returning the nth Fibonacci number with fib(0)=0 and fib(1)=1. Output only the complete code.\n",
     "assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]\n"),
]

def normalize_expected(expected, got):
    """Compare semantically: allow bool/int scalar coercion from XML strings, but record raw got."""
    if not isinstance(expected, dict) or not isinstance(got, dict):
        return got == expected
    out = dict(got)
    for k, v in expected.items():
        if k not in got:
            continue
        gv = got[k]
        if isinstance(v, bool) and isinstance(gv, str):
            if gv.lower() in ("true", "1", "yes"):
                out[k] = True
            elif gv.lower() in ("false", "0", "no"):
                out[k] = False
        elif isinstance(v, int) and not isinstance(v, bool) and isinstance(gv, str):
            try:
                out[k] = int(gv)
            except ValueError:
                pass
    return out == expected

results = []

# ---- Tool calls ----
t_tool0 = time.time()
for idx, (name, prompt, expected) in enumerate(TOOL_TASKS):
    body = dict(model=a.model, messages=[dict(role="user", content=prompt)], tools=TOOLS,
                tool_choice="auto", max_tokens=256, temperature=0, stream=False,
                chat_template_kwargs={"enable_thinking": False})
    t0 = time.time()
    try:
        ch, usage = ask(body)
        msg = ch.get("message") or {}
        calls = msg.get("tool_calls") or []
        got_name = None
        got_args = None
        err = None
        if len(calls) != 1:
            err = f"expected 1 tool call, got {len(calls)}"
        else:
            fn = calls[0].get("function") or {}
            got_name = fn.get("name")
            raw_args = fn.get("arguments") or "{}"
            try:
                got_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception as exc:
                err = f"arguments not JSON: {exc}"
            if got_name != name:
                err = f"function {got_name!r} != {name!r}"
            elif got_args is not None and not normalize_expected(expected, got_args):
                norm = normalize_expected(expected, got_args)
                for k, v in expected.items():
                    if norm.get(k) != v:
                        err = f"arg {k!r}: {got_args.get(k)!r} != {v!r}"
                        break
        ok = err is None
        row = dict(task="tool_call", category="tool_calls", idx=idx, case=name, ok=ok, error=err,
                   expected={"name": name, "arguments": expected}, got={"name": got_name, "arguments": got_args},
                   out=msg.get("content") or "", finish=ch.get("finish_reason"),
                   prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                   latency_s=round(time.time() - t0, 3))
    except Exception as exc:
        ok = False
        row = dict(task="tool_call", category="tool_calls", idx=idx, case=name, ok=False, error=f"{type(exc).__name__}: {exc}",
                   expected={"name": name, "arguments": expected}, got=None, latency_s=round(time.time() - t0, 3))
    results.append(row)
    log_item(row)

# ---- JSON schema ----
for idx, (prompt, expected) in enumerate(JSON_TASKS):
    body = dict(model=a.model, messages=[dict(role="user", content=prompt)], max_tokens=256, temperature=0,
                stream=False, chat_template_kwargs={"enable_thinking": False})
    t0 = time.time()
    out = ""
    try:
        ch, usage = ask(body)
        out = (ch.get("message") or {}).get("content") or ""
        clean = out.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", clean, re.S | re.I)
        if fence:
            clean = fence.group(1).strip()
        got = json.loads(clean)
        ok = got == expected
        err = None if ok else f"got {got!r} != expected {expected!r}"
        row = dict(task="json_schema", category="json_schema", idx=idx, ok=ok, error=err,
                   expected=expected, got=got, out=out, finish=ch.get("finish_reason"),
                   prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                   latency_s=round(time.time() - t0, 3))
    except Exception as exc:
        ok = False
        row = dict(task="json_schema", category="json_schema", idx=idx, ok=False, error=f"{type(exc).__name__}: {exc}",
                   expected=expected, out=out, latency_s=round(time.time() - t0, 3))
    results.append(row)
    log_item(row)

# ---- Code edits ----
for idx, (case, prompt, tests) in enumerate(CODE_TASKS):
    body = dict(model=a.model, messages=[dict(role="user", content=prompt)], max_tokens=a.code_max_tokens,
                temperature=0, stream=False, chat_template_kwargs={"enable_thinking": False})
    t0 = time.time()
    out = ""
    err = None
    usage = {}
    try:
        ch, usage = ask(body)
        out = (ch.get("message") or {}).get("content") or ""
        clean = out.strip()
        fence = re.search(r"```(?:python)?\s*(.*?)```", clean, re.S | re.I)
        code = (fence.group(1) if fence else clean).strip()
        script = code + "\n\n" + tests + "\nprint('AGENTIC_OK')\n"
        with tempfile.TemporaryDirectory(prefix="agentic_eval_") as td:
            proc = subprocess.run([sys.executable, "-I", "-c", script], cwd=td, input="",
                                  text=True, capture_output=True, timeout=5)
        if proc.returncode != 0 or "AGENTIC_OK" not in proc.stdout:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-300:]
        ok = err is None
        row = dict(task="code_edit", category="code_edit", idx=idx, case=case, ok=ok, error=err,
                   prompt=prompt, out=out, finish=ch.get("finish_reason"),
                   prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                   latency_s=round(time.time() - t0, 3))
    except Exception as exc:
        ok = False
        row = dict(task="code_edit", category="code_edit", idx=idx, case=case, ok=False,
                   error=f"{type(exc).__name__}: {exc}", prompt=prompt, out=out,
                   latency_s=round(time.time() - t0, 3))
    results.append(row)
    log_item(row)

if raw_f:
    raw_f.close()

def cat_stats(cat):
    rows = [r for r in results if r["category"] == cat]
    n = len(rows)
    k = sum(1 for r in rows if r["ok"])
    return dict(n=n, correct=k, ok=(k / n) if n else 0)

summary = dict(label=a.label,
               timestamp_utc=datetime.now(timezone.utc).isoformat(), server_url=public_url(a.url), model=served_model,
               tool_calls=cat_stats("tool_calls"), json_schema=cat_stats("json_schema"),
               code_edit=cat_stats("code_edit"),
               total=cat_stats("tool_calls") | {"n": len(results),
                                                 "correct": sum(1 for r in results if r["ok"]),
                                                 "ok": sum(1 for r in results if r["ok"]) / len(results) if results else 0})
summary["tool_calls"]["avg_s"] = round(sum(r["latency_s"] for r in results if r["category"] == "tool_calls") / max(1, summary["tool_calls"]["n"]), 3)
summary["json_schema"]["avg_s"] = round(sum(r["latency_s"] for r in results if r["category"] == "json_schema") / max(1, summary["json_schema"]["n"]), 3)
summary["code_edit"]["avg_s"] = round(sum(r["latency_s"] for r in results if r["category"] == "code_edit") / max(1, summary["code_edit"]["n"]), 3)
summary["raw_path"] = public_artifact_path(a.out)
print(json.dumps(summary, ensure_ascii=False))
