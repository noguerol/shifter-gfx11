#!/usr/bin/env python3
"""Quality evaluation through the server: MMLU (multiple choice) and GSM8K (arithmetic).

Protocol:
- MMLU: greedy, no thinking, 32-token budget, stop at the first newline, strict answer parser.
- GSM8K: greedy, no thinking, 1024-token budget, requires the final "#### number" line.
- Records dataset file hashes/versions, per-item raw JSONL fields, truncation/no-format counts and
  Wilson 95% confidence intervals.

Usage: eval.py LABEL [URL] [--mmlu N] [--gsm N] [--out RAW_JSONL]
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sanitize import public_artifact_path, public_url

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("url", nargs="?", default="http://127.0.0.1:18091/v1")
ap.add_argument("--mmlu", type=int, default=300)
ap.add_argument("--gsm", type=int, default=100)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--mmlu-max-tokens", type=int, default=32)
ap.add_argument("--gsm-max-tokens", type=int, default=1024)
ap.add_argument("--model", default="qwen4")
ap.add_argument("--data-root", default=str(Path.home() / "datasets"))
ap.add_argument("--out", default="", help="Optional JSONL path to save raw per-item responses")
a = ap.parse_args()

root = Path(a.data_root)
raw_f = open(a.out, "w", encoding="utf-8") if a.out else None


def log_item(obj):
    if raw_f:
        raw_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        raw_f.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson interval, returned as percentage [lo, hi]."""
    if n <= 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (centre - half), 2), round(100 * (centre + half), 2)]


def ask(prompt, max_tokens, stop=None):
    body = dict(model=a.model, messages=[dict(role="user", content=prompt)], max_tokens=max_tokens,
                temperature=0, stream=False, chat_template_kwargs={"enable_thinking": False})
    if stop:
        body["stop"] = stop
    req = urllib.request.Request(a.url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    ch = data["choices"][0]
    msg = ch.get("message") or {}
    return msg.get("content") or "", ch.get("finish_reason", ""), data.get("usage") or {}


def load_all_parquets(paths):
    import pyarrow.parquet as pq  # eval dependency (pyarrow)
    out = []
    for p in paths:
        for b in pq.ParquetFile(p).iter_batches(batch_size=1000):
            out.extend(b.to_pylist())
    return out


def parse_mmlu(text: str):
    """Strict answer parser for a single-letter MMLU response."""
    t = (text or "").strip()
    if not t:
        return None
    first = t.splitlines()[0].strip()
    bare = re.sub(r"[*_`\"'()\[\]]", "", first).strip()
    m = re.match(r"^([ABCD])(?:\b|[\.\:\-]|$)", bare.upper())
    if m:
        return m.group(1)
    m = re.search(r"\b(?:ANSWER|OPTION|CHOICE)\b\s*(?:IS|:)?\s*([ABCD])\b", first.upper())
    if m:
        return m.group(1)
    return None


mmlu_paths = sorted((root / "mmlu").rglob("*.parquet"))
gsm_paths = sorted((root / "gsm8k").rglob("*.parquet"))
assert mmlu_paths and gsm_paths, "datasets missing"

datasets_meta = {
    "mmlu": [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
             for p in mmlu_paths],
    "gsm8k": [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
              for p in gsm_paths],
}

# Model id actually served (falls back to --model).
try:
    with urllib.request.urlopen(a.url + "/models", timeout=30) as r:
        served = json.loads(r.read()).get("data") or []
    if served and served[0].get("id"):
        served_model = served[0]["id"]
    else:
        served_model = a.model
except Exception:
    served_model = a.model

rng = random.Random(a.seed)
M = load_all_parquets(mmlu_paths)
M = rng.sample(M, min(a.mmlu, len(M)))
letters = "ABCD"
hits = 0
mmlu_trunc = 0
mmlu_no_fmt = 0
mmlu_prompt_tokens = 0
mmlu_completion_tokens = 0
per_subject = {}
mmlu_t0 = time.time()
for idx, r in enumerate(M):
    choices = [r["choices"][i] for i in range(4)]
    q = (f"{r['subject'].replace('_', ' ')} question:\n{r['question']}\n"
         + "".join(f"{letters[i]}. {c}\n" for i, c in enumerate(choices))
         + "Answer with a single letter (A, B, C or D) only.")
    out, reason_code, usage = ask(q, a.mmlu_max_tokens, ["\n"])
    pred = parse_mmlu(out)
    gold = letters[int(r["answer"])]
    ok = bool(pred is not None and pred == gold)
    truncated = (reason_code == "length")
    if truncated:
        mmlu_trunc += 1
    if pred is None:
        mmlu_no_fmt += 1
    hits += ok
    mmlu_prompt_tokens += int(usage.get("prompt_tokens") or 0)
    mmlu_completion_tokens += int(usage.get("completion_tokens") or 0)
    per_subject.setdefault(r["subject"], [0, 0])
    per_subject[r["subject"]][1] += 1
    per_subject[r["subject"]][0] += ok
    log_item(dict(task="mmlu", idx=idx, subject=r["subject"], gold=gold, pred=pred, ok=ok,
                  reason=reason_code, truncated=truncated,
                  prompt_tokens=usage.get("prompt_tokens"),
                  completion_tokens=usage.get("completion_tokens"), out=out))
mmlu_seconds = round(time.time() - mmlu_t0)
mmlu_n = len(M)

G = load_all_parquets(gsm_paths)
G = rng.sample(G, min(a.gsm, len(G)))
hits_g = 0
gsm_trunc = 0
gsm_no_fmt = 0
gsm_prompt_tokens = 0
gsm_completion_tokens = 0
gsm_t0 = time.time()
for idx, r in enumerate(G):
    out, reason_code, usage = ask(
        r["question"] + '\n\nSolve it step by step and end with the final numeric answer on its own line as "#### number".',
        a.gsm_max_tokens)
    clean_out = out.replace(",", "")
    hash_m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", clean_out)
    fallback_nums = re.findall(r"-?\d+(?:\.\d+)?", clean_out)
    gold_nums = re.findall(r"-?\d+(?:\.\d+)?", r["answer"].split("####")[-1].replace(",", ""))
    pred_s = hash_m.group(1) if hash_m else None
    truncated = (reason_code == "length")
    if truncated:
        gsm_trunc += 1
    if not hash_m:
        gsm_no_fmt += 1
    ok = bool(pred_s is not None and gold_nums and abs(float(pred_s) - float(gold_nums[-1])) < 1e-3)
    hits_g += ok
    gsm_prompt_tokens += int(usage.get("prompt_tokens") or 0)
    gsm_completion_tokens += int(usage.get("completion_tokens") or 0)
    log_item(dict(task="gsm8k", idx=idx, gold=gold_nums[-1] if gold_nums else None, pred=pred_s,
                  fallback=fallback_nums[-1] if fallback_nums else None, ok=ok, reason=reason_code,
                  truncated=truncated, prompt_tokens=usage.get("prompt_tokens"),
                  completion_tokens=usage.get("completion_tokens"), out=out))
gsm_seconds = round(time.time() - gsm_t0)
gsm_n = len(G)

if raw_f:
    raw_f.close()

res = dict(
    label=a.label,
    timestamp_utc=datetime.now(timezone.utc).isoformat(),
    server_url=public_url(a.url),
    model=served_model,
    seed=a.seed,
    dataset_files=datasets_meta,
    mmlu_shards=len(mmlu_paths),
    mmlu_n=mmlu_n,
    mmlu_correct=hits,
    mmlu=hits / mmlu_n if mmlu_n else 0,
    mmlu_ci95=wilson(hits, mmlu_n),
    mmlu_trunc=mmlu_trunc,
    mmlu_no_fmt=mmlu_no_fmt,
    mmlu_max_tokens=a.mmlu_max_tokens,
    mmlu_stop=["\n"],
    mmlu_prompt_tokens=mmlu_prompt_tokens,
    mmlu_completion_tokens=mmlu_completion_tokens,
    mmlu_seconds=mmlu_seconds,
    gsm_shards=len(gsm_paths),
    gsm_n=gsm_n,
    gsm_correct=hits_g,
    gsm=hits_g / gsm_n if gsm_n else 0,
    gsm_ci95=wilson(hits_g, gsm_n),
    gsm_trunc=gsm_trunc,
    gsm_no_fmt=gsm_no_fmt,
    gsm_max_tokens=a.gsm_max_tokens,
    gsm_prompt_tokens=gsm_prompt_tokens,
    gsm_completion_tokens=gsm_completion_tokens,
    gsm_seconds=gsm_seconds,
    combined_correct=hits + hits_g,
    combined_n=mmlu_n + gsm_n,
    combined=(hits + hits_g) / (mmlu_n + gsm_n) if (mmlu_n + gsm_n) else 0,
    combined_ci95=wilson(hits + hits_g, mmlu_n + gsm_n),
    raw_path=public_artifact_path(a.out),
    mmlu_by_subject={k: f"{v[0]}/{v[1]}" for k, v in sorted(per_subject.items())},
)
print(json.dumps(res, ensure_ascii=False))
