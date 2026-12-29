#!/usr/bin/env python3
"""Shared long-context prompt construction, HTTP client and output validators.

Used by eval_long.py (needle-in-a-haystack), eval_formats.py (malformedness at
context depths) and eval_sessions.py (long multi-turn sessions). No model or GPU
dependency: it only needs a Hugging Face tokenizer (tokenizers) for token-exact
haystack assembly and a reachable OpenAI-compatible server.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CORPUS = Path(os.environ.get("EVAL_CORPUS", str(Path.home() / "corpus")))
DEFAULT_TOKENIZER = Path("models/qwen4/tokenizer.json")
CONTROL_TOKENS = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>",
    "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<|audio_start|>",
    "<|audio_end|>",
)


def load_tokenizer(path: Path | str):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def corpus_files(corpus_dir: Path | str) -> list[Path]:
    p = Path(corpus_dir).expanduser()
    files = sorted(p.glob("*.txt")) if p.is_dir() else []
    if not files:
        raise SystemExit(
            f"no .txt corpus files in {p}; put Gutenberg-style text files there or pass --corpus")
    return files


def load_corpus_tokens(tk, corpus_dir: Path | str) -> tuple[list[int], list[dict]]:
    files = corpus_files(corpus_dir)
    parts, meta = [], []
    for f in files:
        data = f.read_bytes()
        parts.append(data.decode("utf-8", errors="ignore"))
        meta.append({
            "path": f.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    ids = tk.encode("\n\n".join(parts)).ids
    return ids, meta


class Haystack:
    """Token-exact filler + inserted records + question builder."""

    def __init__(self, tk, source_ids: list[int]):
        self.tk = tk
        self.source = source_ids

    def make(self, target_tokens: int, inserts: list[tuple[float, str]],
             suffix: str = "", prefix: str = "", offset: int | None = None,
             seed: int = 0) -> dict:
        """Return {'text', 'content_tokens', 'insert_offsets', 'offset'}.

        `inserts` are (fraction_of_filler, text) pairs. All token accounting is
        done on token ids before decoding; the server chat template adds a few
        tokens and the actual usage is recorded by the caller.
        """
        pre_ids = self.tk.encode(prefix).ids if prefix else []
        suf_ids = self.tk.encode(suffix).ids if suffix else []
        ins_pairs = []
        for frac, text in inserts:
            ids = self.tk.encode(text).ids
            ins_pairs.append((float(frac), ids))
        ins_pairs.sort(key=lambda x: x[0])
        ins_total = sum(len(x[1]) for x in ins_pairs)
        filler_len = target_tokens - len(pre_ids) - len(suf_ids) - ins_total
        if filler_len <= 0:
            raise ValueError(f"target_tokens={target_tokens} too small for inserts/suffix/prefix")
        if offset is None:
            offset = (seed * 104729 + target_tokens * 31) % max(1, len(self.source) - 1)
        offset = int(offset) % max(1, len(self.source))
        if offset + filler_len <= len(self.source):
            filler = self.source[offset:offset + filler_len]
        else:
            # wrap around the corpus deterministically
            need = filler_len
            filler = []
            pos = offset
            while need > 0:
                take = min(need, len(self.source) - pos)
                filler.extend(self.source[pos:pos + take])
                need -= take
                pos = 0
        # insertion indices in the filler token stream
        groups: list[tuple[int, list[int]]] = []
        for frac, ids in ins_pairs:
            idx = max(0, min(len(filler), int(round(frac * len(filler)))))
            if groups and groups[-1][0] == idx:
                groups[-1][1].extend(ids)
            else:
                groups.append((idx, list(ids)))
        out_ids = list(pre_ids)
        cursor = 0
        for idx, ids in groups:
            out_ids.extend(filler[cursor:idx])
            out_ids.extend(ids)
            cursor = idx
        out_ids.extend(filler[cursor:])
        out_ids.extend(suf_ids)
        off_meta = [int(round(frac * filler_len)) + len(pre_ids) for frac, _ in ins_pairs]
        text = self.tk.decode(out_ids)
        content_ids = self.tk.encode(text).ids
        return {
            "text": text,
            "target_tokens": target_tokens,
            "content_tokens_requested": len(out_ids),
            "content_tokens_reencoded": len(content_ids),
            "insert_offsets": off_meta,
            "source_offset": offset,
            "filler_tokens": filler_len,
        }


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return req


def chat_json(url: str, model: str, messages: list[dict], *, max_tokens: int = 256,
              temperature: float = 0.0, tools: list[dict] | None = None,
              stop: list[str] | None = None, timeout: float = 1200.0,
              tool_choice: str | None = None) -> dict:
    """Non-streaming chat completion; returns message, finish, usage, latency."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools is not None:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    if stop:
        body["stop"] = stop
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(_post(url, body, timeout), timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return {
            "ok": True, "message": msg, "content": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish": ch.get("finish_reason"), "usage": data.get("usage") or {},
            "latency_s": round(dt, 3), "raw": data,
        }
    except Exception as exc:
        return {
            "ok": False, "error": f"{type(exc).__name__}: {exc}",
            "message": {}, "content": "", "tool_calls": [], "finish": None,
            "usage": {}, "latency_s": round(time.perf_counter() - t0, 3), "raw": None,
        }


def chat_stream(url: str, model: str, messages: list[dict], *, max_tokens: int = 256,
                temperature: float = 0.0, timeout: float = 1200.0) -> dict:
    """Streaming chat completion; records TTFT and decode timings plus usage."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    first = None
    usage: dict = {}
    content = ""
    finish = None
    reasoning = False
    try:
        with urllib.request.urlopen(_post(url, body, timeout), timeout=timeout) as r:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                msg = json.loads(data)
                usage = msg.get("usage") or usage
                for c in msg.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("reasoning_content") or d.get("reasoning"):
                        reasoning = True
                    piece = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                    if piece:
                        if first is None:
                            first = time.perf_counter()
                        content += piece
                    finish = c.get("finish_reason") or finish
        end = time.perf_counter()
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        ttft = (first - t0) if first is not None else None
        decode_s = (end - first) if first is not None else None
        return {
            "ok": True, "content": content, "finish": finish, "usage": usage,
            "reasoning": reasoning,
            "latency_s": round(end - t0, 3),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
            "total_s": round(end - t0, 3),
            "prefill_tok_s": round(pt / ttft) if ttft and ttft > 0 and pt else None,
            "decode_tok_s": round((ct - 1) / decode_s, 2) if decode_s and decode_s > 0 and ct > 1 else None,
        }
    except Exception as exc:
        return {
            "ok": False, "error": f"{type(exc).__name__}: {exc}", "content": "",
            "finish": None, "usage": {}, "latency_s": round(time.perf_counter() - t0, 3),
            "ttft_s": None, "total_s": round(time.perf_counter() - t0, 3),
            "prefill_tok_s": None, "decode_tok_s": None,
        }


def rep_8gram(text: str) -> float:
    words = text.split()
    if len(words) < 16:
        return 0.0
    grams = [tuple(words[i:i + 8]) for i in range(len(words) - 7)]
    return round(100.0 * (1.0 - len(set(grams)) / max(1, len(grams))), 2)


def hygiene(text: str, finish: str | None = None) -> dict:
    """Generic malformedness flags applicable to any output."""
    t = text or ""
    flags = []
    if not t.strip():
        flags.append("empty")
    if any(tok in t for tok in CONTROL_TOKENS):
        flags.append("control_token_leak")
    if "\ufffd" in t:
        flags.append("replacement_char")
    if "\x00" in t:
        flags.append("nul")
    if finish == "length":
        flags.append("truncated")
    r8 = rep_8gram(t)
    if r8 > 20.0:
        flags.append("repetition_loop")
    return {
        "empty": not bool(t.strip()),
        "control_token_leak": "control_token_leak" in flags,
        "replacement_char": "replacement_char" in flags,
        "nul": "nul" in flags,
        "truncated": "truncated" in flags,
        "rep8_pct": r8,
        "flags": flags,
        "malformed_hygiene": any(f in flags for f in (
            "empty", "control_token_leak", "replacement_char", "nul",
            "repetition_loop")),
    }


def normalize_tool_args(expected: dict, got: dict) -> dict:
    """Allow XML/string coercion for int/bool scalar args, like eval_agentic."""
    if not isinstance(expected, dict) or not isinstance(got, dict):
        return got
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
    return out


def validate_tool_call(res: dict, expected_name: str, expected_args: dict) -> dict:
    """Validate an OpenAI-style tool call message and detect malformed shapes."""
    msg = res.get("message") or {}
    calls = res.get("tool_calls") or msg.get("tool_calls") or []
    content = res.get("content") or msg.get("content") or ""
    malformed = []
    if not res.get("ok"):
        malformed.append("http_error")
    if len(calls) != 1:
        malformed.append("tool_call_count")
    if content and any(tok in content for tok in ("<tool_call>", "</tool_call>", "<function=", "</function>")):
        malformed.append("xml_leak_in_content")
    got_name, got_args, parse_error = None, None, None
    if len(calls) == 1:
        fn = calls[0].get("function") or {}
        got_name = fn.get("name")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                got_args = json.loads(raw_args)
            except Exception as exc:
                parse_error = str(exc)
                malformed.append("invalid_json_arguments")
        elif isinstance(raw_args, dict):
            got_args = raw_args
        else:
            malformed.append("missing_arguments")
        if got_args is not None and not isinstance(got_args, dict):
            malformed.append("arguments_not_object")
    correct = False
    if len(calls) == 1 and got_name == expected_name and isinstance(got_args, dict):
        correct = normalize_tool_args(expected_args, got_args) == expected_args
    # a syntactically valid single tool call with the wrong function/args is
    # incorrect but not malformed; invalid shape/json is malformed
    return {
        "malformed": bool(malformed),
        "malformed_flags": malformed,
        "correct": correct,
        "got_name": got_name,
        "got_args": got_args,
        "parse_error": parse_error,
        "content": content,
    }


def validate_json_output(text: str, expected: Any) -> dict:
    clean = (text or "").strip()
    malformed = []
    wrapped = False
    if not clean:
        malformed.append("empty")
    fence = re.search(r"```(?:json)?\s*(.*?)```", clean, re.S | re.I)
    if fence:
        wrapped = True
        clean = fence.group(1).strip()
    got = None
    try:
        got = json.loads(clean)
    except Exception as exc:
        malformed.append("invalid_json")
        parse_error = str(exc)
    else:
        parse_error = None
    if wrapped:
        malformed.append("markdown_fence")
    correct = got == expected
    return {
        "malformed": bool(malformed),
        "malformed_flags": malformed,
        "correct": correct,
        "got": got,
        "parse_error": parse_error,
    }


def validate_xml_output(text: str, expected_root: str, expected: dict[str, str]) -> dict:
    import xml.etree.ElementTree as ET
    clean = (text or "").strip()
    malformed = []
    wrapped = False
    if not clean:
        malformed.append("empty")
    fence = re.search(r"```(?:xml)?\s*(.*?)```", clean, re.S | re.I)
    if fence:
        wrapped = True
        clean = fence.group(1).strip()
    root = None
    parse_error = None
    try:
        root = ET.fromstring(clean)
    except Exception as exc:
        malformed.append("invalid_xml")
        parse_error = str(exc)
    if wrapped:
        malformed.append("markdown_fence")
    got = {}
    if root is not None:
        if root.tag != expected_root:
            malformed.append("wrong_root")
        for k, v in expected.items():
            el = root.find(k)
            got[k] = el.text if el is not None else None
            if el is None:
                malformed.append(f"missing_{k}")
            elif (el.text or "") != v:
                pass  # value mismatch is incorrect, not malformed
    correct = root is not None and all(got.get(k) == v for k, v in expected.items())
    return {
        "malformed": bool(malformed),
        "malformed_flags": malformed,
        "correct": correct,
        "got": got,
        "parse_error": parse_error,
    }


def extract_code(text: str) -> str:
    clean = (text or "").strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", clean, re.S | re.I)
    return (fence.group(1) if fence else clean).strip()


def validate_code_output(text: str, tests: str, timeout: float = 8.0) -> dict:
    code = extract_code(text)
    malformed = []
    syntax_ok = False
    try:
        ast.parse(code)
        syntax_ok = True
    except Exception as exc:
        malformed.append("syntax_error")
        parse_error = str(exc)
    else:
        parse_error = None
    runtime_error = None
    ok = False
    if syntax_ok:
        script = code + "\n\n" + tests + "\nprint('EVAL_OK')\n"
        try:
            with tempfile.TemporaryDirectory(prefix="longctx_code_") as td:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", script], cwd=td, input="",
                    text=True, capture_output=True, timeout=timeout)
            if proc.returncode != 0 or "EVAL_OK" not in proc.stdout:
                runtime_error = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-400:]
                malformed.append("runtime_or_test_failure")
            else:
                ok = True
        except subprocess.TimeoutExpired:
            runtime_error = "timeout"
            malformed.append("timeout")
        except Exception as exc:
            runtime_error = f"{type(exc).__name__}: {exc}"
            malformed.append("exec_error")
    return {
        "malformed": bool(malformed),
        "malformed_flags": malformed,
        "correct": ok,
        "syntax_ok": syntax_ok,
        "parse_error": parse_error,
        "runtime_error": runtime_error,
        "code": code,
    }


def qwen_tool_xml_validate(text: str, expected: dict[str, str]) -> dict:
    """Validate a raw Qwen4 tool-call block.

    The model may emit either the full `<tool_call><function=...>...</function></tool_call>`
    wrapper or the inner `<function=...>` block in no-tools mode; both must be
    cleanly delimited, have balanced tags and exactly the expected parameters.
    """
    t = (text or "").strip()
    malformed = []
    has_wrapper = False
    inner = t
    if t.startswith("<tool_call>") or t.endswith("</tool_call>"):
        has_wrapper = True
        if not t.startswith("<tool_call>"):
            malformed.append("missing_open")
        if not t.endswith("</tool_call>"):
            malformed.append("missing_close")
        if t.count("<tool_call>") != 1 or t.count("</tool_call>") != 1:
            malformed.append("unbalanced_tool_call_tags")
        m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", t, re.S)
        if m:
            inner = m.group(1).strip()
            if m.start() != 0 or m.end() != len(t):
                malformed.append("extra_text_outside_xml")
        else:
            malformed.append("missing_wrapper_body")
    if not re.search(r"^<function=[A-Za-z0-9_]+>", inner):
        malformed.append("missing_function_open")
    if not re.search(r"</function>$", inner):
        malformed.append("missing_function_close")
    if inner.count("<function=") != 1 or inner.count("</function>") != 1:
        malformed.append("unbalanced_function_tags")
    if inner.count("<parameter=") != inner.count("</parameter>"):
        malformed.append("unbalanced_parameter_tags")
    if "<parameter=" not in inner:
        malformed.append("no_parameters")
    got = {}
    for m in re.finditer(r"<parameter=([A-Za-z0-9_]+)>\s*(.*?)\s*</parameter>", inner, re.S):
        got[m.group(1)] = m.group(2)
    # reject extra text before/after the function block
    fm = re.search(r"<function=[A-Za-z0-9_]+>.*</function>", inner, re.S)
    if fm and (fm.start() != 0 or fm.end() != len(inner)):
        malformed.append("extra_text_outside_xml")
    if not all(got.get(k) == v for k, v in expected.items()):
        for k in expected:
            if k not in got:
                malformed.append(f"missing_{k}")
    correct = bool(all(got.get(k) == v for k, v in expected.items()))
    return {
        "malformed": bool(malformed),
        "malformed_flags": malformed,
        "correct": correct,
        "got": got,
        "has_wrapper": has_wrapper,
    }

def get_sysfs_stats(proc_root: str = "/proc") -> dict:
    """Optional best-effort memory stats (works when run on the server host)."""
    out = {}
    try:
        for line in Path(proc_root, "meminfo").read_text().splitlines():
            if line.startswith(("MemAvailable:", "MemFree:")):
                k = line.split(":")[0]
                out[k] = int(line.split()[1]) // 1024
    except Exception:
        pass
    return out
