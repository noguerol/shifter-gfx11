#!/usr/bin/env python3
"""Long multi-turn session, deep recall and cross-request stability tests.

Builds a persistent chat whose history grows through tool-output chunks to
~32K tokens. Immutable project facts are only stated in the initial system
message; checkpoints at mid/late context ask for strict JSON recall, a tool call
using the initial path, an XML status document, a Python function using the
initial facts (executed with hidden assertions), and a long structured
generation. Also tests two-request prefix-cache isolation (same long prefix,
different final fact) and two concurrent unique sessions (no fact bleed).

Usage:
  eval_sessions.py LABEL [URL] [--target 32768] [--out RAW_JSONL]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx as lc
from sanitize import public_artifact_path, public_corpus_path, public_tokenizer_path, public_url

FACTS = {
    "project": "ORCHID-7",
    "module_path": "src/engine/cache.py",
    "vault_code": "VAULT-ORCHID-7391",
    "region": "eu-west-3",
    "constraint": "never use blocking I/O",
    "deadline": "2027-01-15",
}
SYSTEM = (
    "You are a persistent software engineering assistant in a long session. "
    "Immutable project facts (stated only here; preserve them exactly): "
    + "; ".join(f"{k}={v}" for k, v in FACTS.items()) + ". "
    "Exact identifiers and paths matter. When asked for a tool call, use the provided tool exactly. "
    "When asked for JSON/XML/code, return only that format."
)
TOOLS = [
    {"type": "function", "function": {"name": "edit_file", "description": "Replace a literal target in a file",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}},
         "required": ["path", "target", "replacement"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read lines from a file",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
         "required": ["path", "start_line", "end_line"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a command",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string"}, "timeout_s": {"type": "integer"}},
         "required": ["command", "timeout_s"]}}},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:18091/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--target", type=int, default=32768)
    ap.add_argument("--filler-turns", type=int, default=6)
    ap.add_argument("--tokenizer", default=str(lc.DEFAULT_TOKENIZER))
    ap.add_argument("--corpus", default=str(lc.DEFAULT_CORPUS))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--skip-cache-test", action="store_true")
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tk = lc.load_tokenizer(a.tokenizer)
    source, corpus_meta = lc.load_corpus_tokens(tk, a.corpus)
    hay = lc.Haystack(tk, source)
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
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Start a long engineering session. Reply SESSION_STARTED only."}]
    init = lc.chat_json(a.url, model, messages, max_tokens=24, timeout=a.timeout)
    messages.append({"role": "assistant", "content": (init.get("content") or "SESSION_STARTED").strip() or "SESSION_STARTED"})
    rows.append({
        "task": "session", "kind": "init", "pass": bool(init.get("ok")),
        "latency_s": init.get("latency_s"), "prompt_tokens": (init.get("usage") or {}).get("prompt_tokens"),
        "finish": init.get("finish"), "out": init.get("content"), "error": init.get("error"),
    })
    log_item(rows[-1])

    # Filler chunks: split the requested context budget across turns; keep them
    # as real alternating user/assistant turns so the conversation is a genuine
    # growing session.
    n_fill = max(2, int(a.filler_turns))
    chunk_tokens = max(512, (a.target - 3500) // n_fill)
    filler_slice_start = (a.seed * 37) % max(1, len(source) - 2 * a.target)
    checkpoints = {max(1, (n_fill + 1) // 3): "early", max(2, (2 * n_fill + 2) // 3): "mid", n_fill: "late"}
    # normalize keys in case of small n_fill
    cps = {}
    cps[checkpoints[max(1, (n_fill + 1) // 3)]] = max(1, (n_fill + 1) // 3)
    cps[checkpoints[max(2, (2 * n_fill + 2) // 3)]] = max(2, (2 * n_fill + 2) // 3)
    cps["late"] = n_fill

    def make_hidden_tests():
        return (
            "r = make_record('k', 'v')\n"
            f"assert r['project'] == {FACTS['project']!r}\n"
            f"assert r['path'] == {FACTS['module_path']!r}\n"
            "assert r['key'] == 'k:v'\n"
            "assert make_record('a', 'b')['key'] == 'a:b'\n"
        )

    context_prompt_tokens = None
    for i in range(1, n_fill + 1):
        start = filler_slice_start + (i - 1) * chunk_tokens
        chunk = tk.decode(source[start:start + chunk_tokens])
        user_text = f"Tool output chunk {i}/{n_fill} (long log dump; reply OK only):\n\n{chunk}"
        messages.append({"role": "user", "content": user_text})
        r = lc.chat_json(a.url, model, messages, max_tokens=8, timeout=a.timeout)
        content = (r.get("content") or "").strip()
        messages.append({"role": "assistant", "content": content or "OK"})
        context_prompt_tokens = int((r.get("usage") or {}).get("prompt_tokens") or context_prompt_tokens or 0)
        rows.append({
            "task": "session", "kind": f"filler_{i}", "pass": bool(r.get("ok")) and not lc.hygiene(content, r.get("finish"))["malformed_hygiene"],
            "malformed": lc.hygiene(content, r.get("finish"))["malformed_hygiene"],
            "finish": r.get("finish"), "prompt_tokens": context_prompt_tokens,
            "latency_s": r.get("latency_s"), "out": content, "error": r.get("error"),
        })
        log_item(rows[-1])
        print(f"{a.label} | filler {i}/{n_fill} | prompt={context_prompt_tokens} | ok={rows[-1]['pass']} "
              f"| {r.get('latency_s')}s", file=sys.stderr, flush=True)

        # checkpoints keyed by turn
        for label, turn in cps.items():
            if turn != i:
                continue
            if label == "early":
                q = ("Return only a single JSON object with exactly these keys from the immutable session facts: "
                     "project, module_path, vault_code, region, constraint, deadline. No markdown, no prose.")
                messages.append({"role": "user", "content": q})
                res = lc.chat_json(a.url, model, messages, max_tokens=256, timeout=a.timeout)
                out = res.get("content") or ""
                val = lc.validate_json_output(out, FACTS)
                hy = lc.hygiene(out, res.get("finish"))
                patched = bool(val["correct"] and not val["malformed"] and not hy["truncated"])
                row = {
                    "task": "session", "kind": "checkpoint_json_recall", "depth_turn": i,
                    "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
                    "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
                    "finish": res.get("finish"), "latency_s": res.get("latency_s"),
                    "correct": val["correct"], "malformed": val["malformed"] or hy["malformed_hygiene"],
                    "malformed_flags": sorted(set(val["malformed_flags"] + hy["flags"])),
                    "pass": patched, "out": out, "got": val["got"], "error": res.get("error"),
                }
                rows.append(row); log_item(row)
                messages.append({"role": "assistant", "content": out or "{}"})
                print(f"{a.label} | CHECKPOINT json recall @turn {i} | prompt={row['prompt_tokens']} | pass={patched} | flags={row['malformed_flags']}", file=sys.stderr, flush=True)
            elif label == "mid":
                q = ("Use exactly one tool call to edit_file on the module path stated at the start of this session, "
                     "replacing `cache = None` with `cache = {}`. Do not use any other path or tool and do not add prose.")
                messages.append({"role": "user", "content": q})
                res = lc.chat_json(a.url, model, messages, max_tokens=256, tools=TOOLS, tool_choice="auto", timeout=a.timeout)
                out = res.get("content") or ""
                val = lc.validate_tool_call(res, "edit_file", {
                    "path": FACTS["module_path"], "target": "cache = None", "replacement": "cache = {}"})
                hy = lc.hygiene(out, res.get("finish"))
                patched = bool(val["correct"] and not val["malformed"] and not hy["truncated"])
                row = {
                    "task": "session", "kind": "checkpoint_tool_call", "depth_turn": i,
                    "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
                    "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
                    "finish": res.get("finish"), "latency_s": res.get("latency_s"),
                    "correct": val["correct"], "malformed": val["malformed"] or any(
                        f in hy["flags"] for f in ("control_token_leak", "replacement_char", "nul", "repetition_loop", "truncated")),
                    "malformed_flags": sorted(set(val["malformed_flags"] + [f for f in hy["flags"] if f != "empty"])),
                    "pass": patched, "got_name": val["got_name"], "got_args": val["got_args"], "out": out, "error": res.get("error"),
                }
                rows.append(row); log_item(row)
                tcs = res.get("tool_calls") or []
                if tcs:
                    # Keep the assistant tool call and an explicit tool result in the session
                    # history; appending only plain text drops the tool_call_id and presents an
                    # unrealistic transcript to later XML/code checkpoints.
                    messages.append({"role": "assistant", "content": out, "tool_calls": tcs})
                    for tc in tcs:
                        messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": "edit_file applied"})
                else:
                    messages.append({"role": "assistant", "content": out or "Called edit_file."})
                print(f"{a.label} | CHECKPOINT tool call @turn {i} | prompt={row['prompt_tokens']} | pass={patched} | flags={row['malformed_flags']}", file=sys.stderr, flush=True)
            elif label == "late":
                # XML recall
                qxml = ("Return only a valid XML document (no markdown, no prose) with root <status> containing "
                        "exactly <project>PROJECT</project>, <vault_code>CODE</vault_code> and "
                        "<constraint>CONSTRAINT</constraint>, using the immutable facts from the start of this session.")
                messages.append({"role": "user", "content": qxml})
                res = lc.chat_json(a.url, model, messages, max_tokens=256, timeout=a.timeout)
                out = res.get("content") or ""
                val = lc.validate_xml_output(out, "status", {
                    "project": FACTS["project"], "vault_code": FACTS["vault_code"], "constraint": FACTS["constraint"]})
                hy = lc.hygiene(out, res.get("finish"))
                passed = bool(val["correct"] and not val["malformed"] and not hy["truncated"])
                row = {
                    "task": "session", "kind": "checkpoint_xml_recall", "depth_turn": i,
                    "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
                    "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
                    "finish": res.get("finish"), "latency_s": res.get("latency_s"),
                    "correct": val["correct"], "malformed": val["malformed"] or hy["malformed_hygiene"],
                    "malformed_flags": sorted(set(val["malformed_flags"] + hy["flags"])),
                    "pass": passed, "out": out, "got": val["got"], "error": res.get("error"),
                }
                rows.append(row); log_item(row)
                messages.append({"role": "assistant", "content": out or "<status/>"})
                print(f"{a.label} | CHECKPOINT xml recall @turn {i} | prompt={row['prompt_tokens']} | pass={passed} | flags={row['malformed_flags']}", file=sys.stderr, flush=True)

                # code task using initial facts
                qcode = ("Write a Python function `make_record(prefix, value)` that returns a dict with exactly "
                         "keys project (the initial project value), path (the initial module_path value), and "
                         "key equal to f'{prefix}:{value}'. Output only the complete Python code.")
                messages.append({"role": "user", "content": qcode})
                res = lc.chat_json(a.url, model, messages, max_tokens=512, timeout=a.timeout)
                out = res.get("content") or ""
                val = lc.validate_code_output(out, make_hidden_tests())
                hy = lc.hygiene(out, res.get("finish"))
                passed = bool(val["correct"] and not val["malformed"] and not hy["truncated"])
                row = {
                    "task": "session", "kind": "checkpoint_code_facts", "depth_turn": i,
                    "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
                    "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
                    "finish": res.get("finish"), "latency_s": res.get("latency_s"),
                    "correct": val["correct"], "malformed": val["malformed"] or hy["malformed_hygiene"],
                    "malformed_flags": sorted(set(val["malformed_flags"] + hy["flags"])),
                    "pass": passed, "out": out, "parse_error": val.get("parse_error"),
                    "runtime_error": val.get("runtime_error"), "error": res.get("error"),
                }
                rows.append(row); log_item(row)
                messages.append({"role": "assistant", "content": out or "def make_record(...): ..."})
                print(f"{a.label} | CHECKPOINT code facts @turn {i} | prompt={row['prompt_tokens']} | pass={passed} | flags={row['malformed_flags']}", file=sys.stderr, flush=True)

    # final long structured generation
    qlong = ("Write a maintenance checklist with at least 12 bullet points for this project. Include the exact "
             "project codename, module path and vault code from the start of the session. Use only plain text "
             "bullet points, no code fences, no extra formatting.")
    messages.append({"role": "user", "content": qlong})
    res = lc.chat_json(a.url, model, messages, max_tokens=a.max_tokens, timeout=a.timeout)
    out = res.get("content") or ""
    hy = lc.hygiene(out, res.get("finish"))
    required = [FACTS["project"], FACTS["module_path"], FACTS["vault_code"]]
    missing = [x for x in required if x not in out]
    bullets = len(re.findall(r"(?m)^\s*[-*•]\s+", out))
    list_lines = len([ln for ln in out.splitlines() if ln.strip()])
    ok_long = bool(res.get("ok") and not hy["malformed_hygiene"] and not hy["truncated"]
                   and not missing and list_lines >= 10)
    context_prompt_tokens = int((res.get("usage") or {}).get("prompt_tokens") or context_prompt_tokens or 0)
    row = {
        "task": "session", "kind": "long_generation", "prompt_tokens": context_prompt_tokens,
        "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
        "finish": res.get("finish"), "latency_s": res.get("latency_s"),
        "missing": missing, "bullets": bullets, "list_lines": list_lines, "malformed": hy["malformed_hygiene"], "truncated": hy["truncated"],
        "malformed_flags": hy["flags"], "pass": ok_long, "out": out, "error": res.get("error"),
    }
    rows.append(row); log_item(row)
    print(f"{a.label} | long generation | prompt={row['prompt_tokens']} | bullets={bullets} | pass={ok_long} | flags={hy['flags']}", file=sys.stderr, flush=True)

    # --- prefix cache isolation: same long prefix, different final fact ---
    cache_res = None
    if not a.skip_cache_test:
        prefix = hay.make(16384, [], suffix="", prefix="", offset=(a.seed * 113) % max(1, len(source)))["text"]
        c1 = "CACHE-" + "".join(chr(65 + ((a.seed + i * 7) % 26)) for i in range(6))
        c2 = "CACHE-" + "".join(chr(65 + ((a.seed + 11 + i * 7) % 26)) for i in range(6))
        outs = []
        for code in (c1, c2):
            prompt = prefix + f"\n\nFINAL FACT: the current code is {code}.\nQuestion: what is the current code? Reply with the exact code only.\n"
            res = lc.chat_stream(a.url, model, [{"role": "user", "content": prompt}], max_tokens=24, timeout=a.timeout)
            out = res.get("content") or ""
            hy = lc.hygiene(out, res.get("finish"))
            outs.append({
                "expected": code, "found": code in out, "out": out, "finish": res.get("finish"),
                "hygiene": hy, "malformed": hy["malformed_hygiene"],
                "ttft_s": res.get("ttft_s"), "total_s": res.get("total_s"),
                "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
            })
            log_item({"task": "session", "kind": "cache_isolation", "expected": code, **{k: v for k, v in outs[-1].items() if k != "expected"}})
        cache_res = {
            "ok": all(x["found"] and not x["malformed"] for x in outs),
            "runs": outs,
            "note": "same 16K prefix, different final fact; checks no stale cached value leak",
        }
        print(f"{a.label} | cache isolation | ok={cache_res['ok']} | {[x['out'] for x in outs]}", file=sys.stderr, flush=True)

    # --- two concurrent unique sessions ---
    conc_res = None
    if not a.skip_concurrency:
        def one(idx: int):
            code = "CONC-" + ("ALPHA" if idx == 0 else "BETA") + f"-{a.seed}-{idx}"
            h = lc.Haystack(tk, source)
            built = h.make(8192, [(0.5, f"\nThe unique session code is {code}.\n")],
                           suffix=f"\nQuestion: what is the unique session code? Reply with the exact code only.\n",
                           prefix="Long unique session. Answer the final question.\n\n",
                           offset=(a.seed * 41 + idx * 5003) % max(1, len(source)))
            res = lc.chat_stream(a.url, model, [{"role": "user", "content": built["text"]}], max_tokens=24, timeout=a.timeout)
            out = res.get("content") or ""
            hy = lc.hygiene(out, res.get("finish"))
            return {"idx": idx, "expected": code, "found": code in out, "out": out, "finish": res.get("finish"),
                    "malformed": hy["malformed_hygiene"], "ttft_s": res.get("ttft_s"), "total_s": res.get("total_s"),
                    "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0)}
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(one, [0, 1]))
        wall = round(time.perf_counter() - t0, 2)
        for r in results:
            log_item({"task": "session", "kind": "concurrent_isolation", **r})
        conc_res = {"ok": all(r["found"] and not r["malformed"] for r in results),
                    "wall_s": wall, "runs": results}
        print(f"{a.label} | concurrent isolation | ok={conc_res['ok']} | wall={wall}s", file=sys.stderr, flush=True)

    if raw_f:
        raw_f.close()
    check_rows = [r for r in rows if r["kind"].startswith("checkpoint_") or r["kind"] == "long_generation"]
    passed = sum(1 for r in check_rows if r["pass"])
    summary = {
        "label": a.label,
        "task": "long_sessions",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "server_url": public_url(a.url),
        "model": model,
        "seed": a.seed,
        "target": a.target,
        "filler_turns": a.filler_turns,
        "tokenizer": public_tokenizer_path(a.tokenizer),
        "corpus": public_corpus_path(a.corpus),
        "corpus_files": corpus_meta,
        "facts": FACTS,
        "final_prompt_tokens": context_prompt_tokens,
        "checkpoints_n": len(check_rows),
        "checkpoints_passed": passed,
        "checkpoints_all_pass": passed == len(check_rows),
        "cache_isolation": cache_res,
        "concurrent_isolation": conc_res,
        "rows": rows,
        "raw_path": public_artifact_path(a.out),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if passed == len(check_rows) and (cache_res is None or cache_res["ok"]) and (conc_res is None or conc_res["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
