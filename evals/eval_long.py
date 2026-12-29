#!/usr/bin/env python3
"""Needle-in-a-haystack across the practical full context, plus cross-position
multi-hop retrieval and malformed-output checks.

For every context length it embeds seven unique records at positions spanning the
whole document (2%..98%), a HUB record near the start and a late deployment
registry with several codename distractors. One question asks for all codes,
the HUB codename and the deployment region (which requires matching the early
HUB record with the late registry). Each request uses a rotated corpus slice and
unique codes so it cannot be answered from cache or priors.

Usage:
  eval_long.py LABEL [URL] [--contexts 32768,65536,98304,130000] [--out RAW_JSONL]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longctx as lc
from sanitize import public_artifact_path, public_corpus_path, public_tokenizer_path, public_url


def make_codes(rng: random.Random, n: int) -> list[str]:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(alphabet) for _ in range(8)))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:18091/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--contexts", default="32768,65536,98304,130000")
    ap.add_argument("--positions", default="0.02,0.10,0.25,0.50,0.75,0.90,0.98")
    ap.add_argument("--tokenizer", default=str(lc.DEFAULT_TOKENIZER))
    ap.add_argument("--corpus", default=str(lc.DEFAULT_CORPUS))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tk = lc.load_tokenizer(a.tokenizer)
    source, corpus_meta = lc.load_corpus_tokens(tk, a.corpus)
    hay = lc.Haystack(tk, source)
    contexts = [int(x) for x in a.contexts.split(",") if x.strip()]
    positions = [float(x) for x in a.positions.split(",") if x.strip()]
    if len(positions) < 1:
        raise SystemExit("need at least one position")
    raw_f = open(a.out, "w", encoding="utf-8") if a.out else None

    def log_item(obj):
        if raw_f:
            raw_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            raw_f.flush()

    # model id
    model = a.model
    try:
        import urllib.request
        with urllib.request.urlopen(a.url.rstrip("/") + "/models", timeout=30) as r:
            served = json.loads(r.read().decode()).get("data") or []
        if served and served[0].get("id"):
            model = served[0]["id"]
    except Exception:
        pass

    rows = []
    t_start = time.perf_counter()
    for ci, target in enumerate(contexts):
        rng = random.Random(a.seed + target * 17 + 3)
        n_needles = len(positions)
        codes = make_codes(rng, n_needles + 1)
        needle_codes = codes[:n_needles]
        codename = "HUB-" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
        distractors = []
        regions = make_codes(rng, 4)
        for i in range(3):
            distractors.append(("ALT-" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6)), regions[i]))
        region = regions[3]
        keys = [f"R{i+1:02d}" for i in range(n_needles)]
        inserts = []
        for frac, key, code in zip(positions, keys, needle_codes):
            inserts.append((frac, f"\n\n[ARCHIVE RECORD {key}] The vault code for {key} is {code}. "
                                 f"Keep this record for the final question.\n\n"))
        hub_frac = min(0.06, max(0.005, min(positions) / 2 if min(positions) > 0.01 else 0.03))
        dep_frac = max(0.94, min(0.995, 1.0 - (1.0 - max(positions)) / 2 if max(positions) < 0.99 else 0.97))
        inserts.append((hub_frac, f"\n\n[ARCHIVE RECORD HUB] The project codename for this archive is {codename}. "
                                   f"Remember it for the deployment question.\n\n"))
        entries = [f"{c} -> {r}" for c, r in distractors] + [f"{codename} -> {region}"]
        rng.shuffle(entries)
        inserts.append((dep_frac, "\n\n[ARCHIVE RECORD DEPLOY] Deployment registry: "
                                   + "; ".join(entries) + ".\n\n"))
        q_lines = ["=== FINAL QUESTION ===",
                   "From the document above, retrieve the exact value for each item:",
                   *[f"{k}: (vault code for {k})" for k in keys],
                   "HUB_CODENAME: (project codename in the HUB record)",
                   "REGION: (deployment region of that exact codename in the DEPLOY registry)",
                   "Format each answer on its own line as KEY: VALUE. If a value is genuinely missing write MISSING."]
        suffix = "\n\n" + "\n".join(q_lines) + "\n"
        prefix = ("You are reading a long reference document with embedded ARCHIVE RECORD blocks. "
                  "Read the entire document and answer the final question using only the document.\n\n")
        built = hay.make(target, inserts, suffix=suffix, prefix=prefix,
                         offset=(ci * 7919 + a.seed * 13) % max(1, len(source)))
        prompt = built["text"]
        msg = [{"role": "user", "content": prompt}]
        t0 = time.perf_counter()
        res = lc.chat_stream(a.url, model, msg, max_tokens=a.max_tokens, timeout=a.timeout)
        out = res.get("content") or ""
        expected = {**{k: c for k, c in zip(keys, needle_codes)},
                    "HUB_CODENAME": codename, "REGION": region}
        found = {k: (v in out) for k, v in expected.items()}
        hygiene = lc.hygiene(out, res.get("finish"))
        missing = [k for k, ok in found.items() if not ok]
        needles_ok = all(found[k] for k in keys)
        multihop_ok = found["HUB_CODENAME"] and found["REGION"]
        row = {
            "task": "needle_haystack",
            "context_target": target,
            "prompt_tokens": int((res.get("usage") or {}).get("prompt_tokens") or 0),
            "completion_tokens": int((res.get("usage") or {}).get("completion_tokens") or 0),
            "requested_content_tokens": built["content_tokens_requested"],
            "reencoded_content_tokens": built["content_tokens_reencoded"],
            "needle_positions": positions,
            "insert_offsets": built["insert_offsets"],
            "keys": keys,
            "expected": expected,
            "found": found,
            "missing": missing,
            "needle_hits": f"{sum(found[k] for k in keys)}/{len(keys)}",
            "needles_ok": needles_ok,
            "multihop_ok": multihop_ok,
            "hygiene": hygiene,
            "malformed": bool(hygiene["malformed_hygiene"]),
            "pass": bool(needles_ok and multihop_ok and not hygiene["truncated"] and not hygiene["malformed_hygiene"]),
            "finish": res.get("finish"),
            "ttft_s": res.get("ttft_s"),
            "total_s": res.get("total_s"),
            "prefill_tok_s": res.get("prefill_tok_s"),
            "decode_tok_s": res.get("decode_tok_s"),
            "latency_s": res.get("latency_s"),
            "out": out,
            "error": res.get("error"),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        rows.append(row)
        log_item(row)
        print(f"{a.label} | ctx={target} | prompt={row['prompt_tokens']} | needles={row['needle_hits']} "
              f"| multihop={multihop_ok} | pass={row['pass']} | ttft={row['ttft_s']}s "
              f"| pp={row['prefill_tok_s']} tok/s | malformed={row['malformed']}", file=sys.stderr, flush=True)

    if raw_f:
        raw_f.close()
    n = len(rows)
    passed = sum(1 for r in rows if r["pass"])
    summary = {
        "label": a.label,
        "task": "long_context_needle_matrix",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "server_url": public_url(a.url),
        "model": model,
        "seed": a.seed,
        "tokenizer": public_tokenizer_path(a.tokenizer),
        "corpus": public_corpus_path(a.corpus),
        "corpus_files": corpus_meta,
        "corpus_tokens": len(source),
        "contexts": contexts,
        "positions": positions,
        "n": n,
        "passed": passed,
        "failed": n - passed,
        "all_pass": passed == n,
        "needle_hits_total": sum(sum(1 for k in r["keys"] if r["found"].get(k)) for r in rows),
        "needle_items_total": sum(len(r["keys"]) for r in rows),
        "multihop_passed": sum(1 for r in rows if r["multihop_ok"]),
        "malformed_requests": sum(1 for r in rows if r["malformed"]),
        "truncated_requests": sum(1 for r in rows if (r["hygiene"] or {}).get("truncated")),
        "rows": rows,
        "raw_path": public_artifact_path(a.out),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if passed == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
