#!/usr/bin/env python3
"""Local single-lever ablation bench for the Qwen4 shifter-gfx11 stack.

Runs the engine directly (no HTTP/serve lookup path) on a local discrete GPU for relative deltas;
memory allocation matches the HX 370 logs for the same model/overlays. One process measures a
4,096-token prefill + 16-token decode/spec-decode per configuration.

Usage: ablation_local.py --model PATH --engine build/engine --out ablation.json
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--engine", default="build/engine")
ap.add_argument("--lut3", default=os.environ.get("HX_LUT3_PACK", "lut3g64-v2.bin"))
ap.add_argument("--router", default=os.environ.get("HX_ROUTER_PACK", "e5_routers_top6_z8.bin"))
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--gen", type=int, default=16)
ap.add_argument("--out", default="")
a = ap.parse_args()

rng = random.Random(42)
prefill_ids = ",".join(str(rng.randrange(1000, 200000)) for _ in range(4096))

BASE_ENV = {
    "ENGINE_DENSE_SQ": "3",
    "HX_LUT3_PACK": a.lut3,
    "HX_ROUTER_PACK": a.router,
    "HX_SPEC_TOPK": "6",
    "HX_TOPK_MASS_PRESERVE": "1",
    "HX_HC_UP_I4": "1",
    "HX_HEAD_CASCADE": "0",
    "HX_QSA_TOPP": "128",
    "ENGINE_KV_Q4": "1",
}

CONFIGS = [
    ("final", "Final stack: dense SQ3+LUT3, E5-6K routers top-6 mass-preserve, HC I4, QSA top-p, KV Q4, MTP K=4", {}, 4),
    ("no_lut3", "Disable LUT3/dense SQ3 (dense INT8 core path)", {"ENGINE_DENSE_SQ": "0", "HX_LUT3_PACK": None}, 4),
    ("top8", "Top-8 baseline: no top-6, no E5-6K router pack, no mass preserve", {"HX_ROUTER_PACK": None, "HX_SPEC_TOPK": None, "HX_TOPK_MASS_PRESERVE": None}, 4),
    ("top6_orig_routers", "Top-6 with original routers (no E5-6K pack), mass preserve on", {"HX_ROUTER_PACK": None}, 4),
    ("no_mass_preserve", "Top-6 + E5-6K without top-8 mass preservation", {"HX_TOPK_MASS_PRESERVE": None}, 4),
    ("kv_q8", "KV Q8 instead of Q4", {"ENGINE_KV_Q4": None}, 4),
    ("hc_fp16", "Disable HX_HC_UP_I4 (FP16/HC path)", {"HX_HC_UP_I4": None}, 4),
    ("no_qsa_topp", "Disable HX_QSA_TOPP=128 pruning", {"HX_QSA_TOPP": None}, 4),
    ("no_mtp", "Disable MTP speculative decode (K=0)", {}, 0),
]

results = []
for name, desc, overrides, spec_k in CONFIGS:
    env = os.environ.copy()
    for k, v in BASE_ENV.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    for k, v in overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    cmd = [a.engine, "--model", a.model, "--capacity", "32768", "--chunk", str(a.chunk),
           "--mtp-vocab", "65536", "--prefill", "--ids", prefill_ids, "--gen", str(a.gen)]
    if spec_k > 0:
        cmd += ["--spec-k", str(spec_k)]
    p = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=180)
    log = p.stdout + "\n" + p.stderr
    row = {"config": name, "description": desc, "returncode": p.returncode,
           "env_overrides": {k: v for k, v in overrides.items()},
           "spec_k": spec_k}
    m = re.search(r"resident ([\d.]+) GiB.*?kv ([\d.]+) MiB", log)
    if m:
        row["resident_gib"] = float(m.group(1))
        row["kv_mib"] = float(m.group(2))
    m = re.search(r"arenas=([\d.]+) GiB", log)
    if m:
        row["arenas_gib"] = float(m.group(1))
    m = re.search(r"prefill \d+ tokens ([\d.]+) s \(([\d.]+) tok/s\)", log)
    if m:
        row["prefill_s"] = float(m.group(1))
        row["prefill_tok_s"] = float(m.group(2))
    m = re.search(r"spec decode \(K=(\d+), vocab=\d+\): (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", log)
    if m:
        row["decode_k"] = int(m.group(1))
        row["decode_tokens"] = int(m.group(2))
        row["decode_s"] = float(m.group(3))
        row["decode_tok_s"] = float(m.group(4))
        acc = re.search(r"accept=(\d+)/(\d+)", log)
        if acc:
            row["accept"] = f"{acc.group(1)}/{acc.group(2)}"
    elif spec_k == 0:
        pos_ms = [float(x) for x in re.findall(r"^pos \d+\s+([\d.]+) ms", log, re.M)]
        if pos_ms:
            # exclude prefill position 0 if present
            row["decode_tok_s"] = round(1000.0 / (sum(pos_ms[1:]) / len(pos_ms[1:])), 2) if len(pos_ms) > 1 else None
            row["pos_ms_avg"] = round(sum(pos_ms[1:]) / max(1, len(pos_ms) - 1), 2)
    results.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)

out = {"model": a.model, "engine": a.engine, "hardware_note": "local discrete GPU (RADV NAVI31) bench; same model/overlays/MTP; memory allocation matches HX370 logs; prefill/decode absolute tok/s not HX370",
       "chunk": a.chunk, "prompt_tokens": 4096, "gen_tokens": a.gen, "rows": results}
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
print("WROTE", a.out)
