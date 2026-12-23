#!/usr/bin/env python3
"""GPU-accelerated (ROCm/CUDA PyTorch) Hessian-GPTQ calibrator & packer for shifter-gfx11 LUT2-G32.

Runs across all visible GPUs (e.g., 2x AMD Radeon AI PRO R9700 via
ROCR_VISIBLE_DEVICES=1,2 HIP_VISIBLE_DEVICES=0,1).

Produces a single binary pack consumed directly by shifter-gfx11 (exl3_loader.cpp via HX_LUT2_PACK):
  Magic: b"UL2G32\\x01\\x00" (8 B)
  uint32 count
  For each matrix:
    uint32 nameLen, char name[nameLen]
    uint32 N, K, codesBytes, scaleBytes, signsBytes
    bytes codes, scale, signs

Input directory (--dump-dir) produced by shifter-gfx11 with HX_DUMP_DENSE=<dir>:
  manifest.jsonl   (one JSON line per dense matrix: name, n, k, w_file, x_file, x_rows)
  <idx>.w.bin      float32 [N, K]
  <idx>.x.bin      float32 [M, K]  (optional; falls back to PTQ if missing)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

LUT_PACK = 0x7F26DA81
LUT_LEVELS_CPU = (-127.0, -38.0, 38.0, 127.0)
LUT_RATIO = 1.5104 / 127.0
GROUP_SIZE = 32
FWHT_BLOCK = 512
CLIP_FACTORS = (0.70, 0.80, 0.90, 0.95, 1.00, 1.08, 1.15, 1.25, 1.40)
MAGIC = b"UL2G32\x01\x00"


def deterministic_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")


def dq_signs_torch(k: int, seed: int, device: torch.device) -> torch.Tensor:
    """Exact xorshift64* +/-1 sign generator matching exl3_loader.cpp:dq_signs."""
    mask = (1 << 64) - 1
    x = (seed * 0x9E3779B97F4A7C15 + 0x2545F4914F6CDD1D) & mask
    vals = []
    for _ in range(k):
        x ^= (x >> 12) & mask
        x ^= (x << 25) & mask
        x ^= (x >> 27) & mask
        v = (x * 0x2545F4914F6CDD1D) & mask
        vals.append(-1.0 if (v >> 63) else 1.0)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def make_hadamard(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized Sylvester-Hadamard matrix H_n (self-inverse orthogonal)."""
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).to(dtype)


def rotate_fwht(x: torch.Tensor, signs: torch.Tensor, h512: torch.Tensor) -> torch.Tensor:
    """Apply signs along K then normalized FWHT-512 in blocks of 512 (exact match to quant.comp)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    assert k % FWHT_BLOCK == 0
    y = (x * signs).reshape(-1, k // FWHT_BLOCK, FWHT_BLOCK)
    y = y @ h512
    return y.reshape(orig_shape)


def f32_to_bf16_u16(x: torch.Tensor) -> torch.Tensor:
    """FP32 -> raw BF16 uint16 bit pattern (round-to-nearest-even)."""
    return x.to(torch.bfloat16).view(torch.uint16)


def bf16_u16_to_f32(b: torch.Tensor) -> torch.Tensor:
    return b.view(torch.bfloat16).to(torch.float32)


def pack_lut2_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8/int64 codes [N, K] in {0,1,2,3} -> uint32 [N, K//16] (LE)."""
    n, k = codes.shape
    c = codes.to(torch.int64).reshape(n, k // 16, 16)
    shifts = (torch.arange(16, device=codes.device, dtype=torch.int64) * 2).reshape(1, 1, 16)
    packed = torch.zeros((n, k // 16), device=codes.device, dtype=torch.int64)
    for j in range(16):
        packed |= (c[:, :, j] << (j * 2))
    return packed.to(torch.uint32)


def best_group32_scale_codes(
    gp: torch.Tensor,
    lut: torch.Tensor,
    clip_factors: Tuple[float, ...] = CLIP_FACTORS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find best BF16 scale + 2-bit codes for groups [N, 32] minimizing squared error."""
    sigma = torch.sqrt(torch.mean(gp * gp, dim=1))
    base_s = torch.where(sigma > 0.0, sigma * LUT_RATIO, torch.ones_like(sigma))

    n = gp.shape[0]
    best_err = torch.full((n,), float("inf"), device=gp.device, dtype=torch.float32)
    best_s = base_s.clone()
    best_codes = torch.zeros((n, GROUP_SIZE), device=gp.device, dtype=torch.uint8)

    for f in clip_factors:
        s = (base_s * f).to(torch.bfloat16).to(torch.float32)
        thr = (82.5 * s).unsqueeze(1)
        c = torch.where(gp < -thr, 0, torch.where(gp < 0.0, 1, torch.where(gp < thr, 2, 3))).to(torch.uint8)
        recon = lut[c.long()] * s.unsqueeze(1)
        err = torch.sum((gp - recon) ** 2, dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
        best_codes = torch.where(better.unsqueeze(1), c, best_codes)

    zero = sigma <= 0.0
    if zero.any():
        best_s = torch.where(zero, torch.ones_like(best_s), best_s)
        best_codes[zero] = 0
    return best_codes, f32_to_bf16_u16(best_s)


@torch.no_grad()
def quantize_ptq_gpu(
    w_rot: torch.Tensor,
    lut: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = w_rot.shape
    groups = k // GROUP_SIZE
    codes = torch.empty((n, k), dtype=torch.uint8, device=w_rot.device)
    scales = torch.empty((n, groups), dtype=torch.uint16, device=w_rot.device)
    for g in range(groups):
        c, sb = best_group32_scale_codes(w_rot[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE], lut)
        codes[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE] = c
        scales[:, g] = sb
    s_f32 = bf16_u16_to_f32(scales)
    wq_rot = (lut[codes.long()].reshape(n, groups, GROUP_SIZE) * s_f32.unsqueeze(2)).reshape(n, k)
    return codes, scales, wq_rot


@torch.no_grad()
def quantize_gptq_gpu(
    w_rot: torch.Tensor,
    x_rot: torch.Tensor,
    lut: torch.Tensor,
    damp: float = 0.01,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cholesky-damped GPTQ in rotated FWHT-512 LUT2-G32 space on GPU."""
    n, k = w_rot.shape
    device = w_rot.device
    m = max(1, x_rot.shape[0])

    # Accumulate Hessian in float32 (or float64 for small K)
    xr = x_rot.to(torch.float32)
    h = (2.0 / m) * (xr.T @ xr)
    dead = torch.diag(h) == 0.0
    h[dead, dead] = 1.0
    wq = w_rot.clone().to(torch.float32)
    wq[:, dead] = 0.0

    diag_mean = torch.mean(torch.diag(h)).clamp(min=1e-8)
    idx = torch.arange(k, device=device)
    # Escalate damping automatically if Cholesky fails on rank-deficient activations
    h_inv_u = None
    cur_damp = damp
    for _ in range(6):
        h_d = h.clone()
        h_d[idx, idx] += cur_damp * diag_mean
        try:
            chol = torch.linalg.cholesky(h_d.double())
            h_inv = torch.cholesky_inverse(chol)
            h_inv_u = torch.linalg.cholesky(h_inv, upper=True).float()
            break
        except RuntimeError:
            cur_damp *= 10.0
    if h_inv_u is None:
        return quantize_ptq_gpu(w_rot, lut)

    groups = k // GROUP_SIZE
    codes = torch.empty((n, k), dtype=torch.uint8, device=device)
    scales = torch.empty((n, groups), dtype=torch.uint16, device=device)
    lut_d = lut.float()

    for i1 in range(0, k, block_size):
        i2 = min(i1 + block_size, k)
        cnt = i2 - i1
        w1 = wq[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = h_inv_u[i1:i2, i1:i2]

        cur_s = None
        cur_thr = None
        for i in range(cnt):
            col = i1 + i
            if col % GROUP_SIZE == 0:
                g_idx = col // GROUP_SIZE
                _, sb = best_group32_scale_codes(w1[:, i : i + GROUP_SIZE], lut_d)
                scales[:, g_idx] = sb
                cur_s = bf16_u16_to_f32(sb)
                cur_thr = 82.5 * cur_s

            wc = w1[:, i]
            d = hinv1[i, i].clamp(min=1e-8)
            c = torch.where(wc < -cur_thr, 0, torch.where(wc < 0.0, 1, torch.where(wc < cur_thr, 2, 3))).to(torch.uint8)
            q = lut_d[c.long()] * cur_s
            codes[:, col] = c
            q1[:, i] = q
            err = (wc - q) / d
            w1[:, i:] -= err.unsqueeze(1) * hinv1[i, i:].unsqueeze(0)
            err1[:, i] = err

        wq[:, i1:i2] = q1
        if i2 < k:
            wq[:, i2:] -= err1 @ h_inv_u[i1:i2, i2:]

    s_f32 = bf16_u16_to_f32(scales)
    wq_rot = (lut[codes.long()].reshape(n, groups, GROUP_SIZE) * s_f32.unsqueeze(2)).reshape(n, k)
    return codes, scales, wq_rot


@torch.no_grad()
def eval_metrics(w_rot: torch.Tensor, wq_rot: torch.Tensor, x_rot: torch.Tensor) -> Dict[str, float]:
    y = x_rot @ w_rot.T
    yq = x_rot @ wq_rot.T
    y_norm = torch.linalg.norm(y).item()
    e_norm = torch.linalg.norm(y - yq).item()
    rel_l2 = e_norm / max(y_norm, 1e-12)
    snr_db = 20.0 * math.log10(max(y_norm, 1e-12) / max(e_norm, 1e-12))
    cos = (torch.sum(y * yq) / (max(y_norm * torch.linalg.norm(yq).item(), 1e-12))).item()
    return {"out_rel_l2": round(rel_l2, 5), "out_snr_db": round(snr_db, 3), "out_cos": round(cos, 6)}


def process_one(
    item: dict,
    dump_dir: Path,
    device_idx: int,
    damp: float,
    block_size: int,
    mode: str,
) -> Tuple[str, int, int, bytes, bytes, bytes, dict]:
    dev = torch.device(f"cuda:{device_idx}")
    name = item["name"]
    n, k = int(item["n"]), int(item["k"])
    w = torch.from_file(str(dump_dir / item["w_file"]), shared=False, size=n * k, dtype=torch.float32).reshape(n, k).to(dev)
    signs = dq_signs_torch(k, deterministic_seed(name), dev)
    h512 = make_hadamard(FWHT_BLOCK, dev)
    lut = torch.tensor(LUT_LEVELS_CPU, dtype=torch.float32, device=dev)

    w_rot = rotate_fwht(w, signs, h512)
    x_file = item.get("x_file")
    if mode == "gptq" and x_file and (dump_dir / x_file).exists():
        m = int(item["x_rows"])
        x = torch.from_file(str(dump_dir / x_file), shared=False, size=m * k, dtype=torch.float32).reshape(m, k).to(dev)
        x_rot = rotate_fwht(x, signs, h512)
        _, _, wq_ptq = quantize_ptq_gpu(w_rot, lut)
        m_ptq = eval_metrics(w_rot, wq_ptq, x_rot)
        codes, scales, wq_gptq = quantize_gptq_gpu(w_rot, x_rot, lut, damp=damp, block_size=block_size)
        m_gptq = eval_metrics(w_rot, wq_gptq, x_rot)
        report = {"name": name, "gpu": device_idx, "mode": "gptq", "m": m, "ptq": m_ptq, "gptq": m_gptq,
                  "snr_gain_db": round(m_gptq["out_snr_db"] - m_ptq["out_snr_db"], 3)}
    else:
        codes, scales, _ = quantize_ptq_gpu(w_rot, lut)
        report = {"name": name, "gpu": device_idx, "mode": "ptq"}

    packed = pack_lut2_codes(codes).cpu().numpy().tobytes()
    sc_bytes = scales.cpu().numpy().tobytes()
    sg_bytes = f32_to_bf16_u16(signs).cpu().numpy().tobytes()
    return name, n, k, packed, sc_bytes, sg_bytes, report


def run_selftest(damp: float, block_size: int) -> int:
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No ROCm/CUDA GPUs visible"
    t0 = time.perf_counter()
    results = []
    for gi in range(n_gpus):
        dev = torch.device(f"cuda:{gi}")
        torch.manual_seed(42 + gi)
        n, k, m = 4096, 2048, 4096
        w = torch.randn((n, k), device=dev) * 0.03
        x = torch.randn((m, k), device=dev)
        out_ch = torch.randperm(k, device=dev)[:16]
        x[:, out_ch] *= 20.0
        x += 1.5 * (torch.randn((m, 32), device=dev) @ torch.randn((32, k), device=dev))
        signs = dq_signs_torch(k, deterministic_seed(f"selftest.{gi}"), dev)
        h512 = make_hadamard(FWHT_BLOCK, dev)
        lut = torch.tensor(LUT_LEVELS_CPU, device=dev)
        w_rot = rotate_fwht(w, signs, h512)
        x_rot = rotate_fwht(x, signs, h512)
        _, _, wq_ptq = quantize_ptq_gpu(w_rot, lut)
        t1 = time.perf_counter()
        codes, scales, wq_gptq = quantize_gptq_gpu(w_rot, x_rot[:2048], lut, damp=damp, block_size=block_size)
        torch.cuda.synchronize(gi)
        dt = time.perf_counter() - t1
        mp = eval_metrics(w_rot, wq_ptq, x_rot[2048:])
        mg = eval_metrics(w_rot, wq_gptq, x_rot[2048:])
        results.append({
            "gpu": f"cuda:{gi} ({torch.cuda.get_device_name(gi)})",
            "shape": [n, k],
            "gptq_s": round(dt, 3),
            "ptq": mp,
            "gptq": mg,
            "snr_gain_db": round(mg["out_snr_db"] - mp["out_snr_db"], 3),
        })
    print(json.dumps({"selftest": "OK", "gpus": n_gpus, "elapsed_s": round(time.perf_counter() - t0, 3), "results": results}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-GPU ROCm GPTQ calibrator/packer for shifter-gfx11 LUT2-G32")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dump-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mode", choices=("gptq", "ptq"), default="gptq")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--block-size", type=int, default=128)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(args.damp, args.block_size)
    if not args.dump_dir or not args.out:
        ap.error("--dump-dir and --out are required unless --selftest is given")

    manifest = [json.loads(line) for line in (args.dump_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]
    n_gpus = max(1, torch.cuda.device_count())
    t0 = time.perf_counter()
    packed_items = []
    reports = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
        futs = [
            ex.submit(process_one, item, args.dump_dir, i % n_gpus, args.damp, args.block_size, args.mode)
            for i, item in enumerate(manifest)
        ]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            packed_items.append(res[:-1])
            reports.append(res[-1])

    packed_items.sort(key=lambda r: r[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(packed_items)))
        for name, n, k, c_b, s_b, sg_b in packed_items:
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIIII", n, k, len(c_b), len(s_b), len(sg_b)))
            f.write(c_b)
            f.write(s_b)
            f.write(sg_b)

    gptq_reps = [r for r in reports if "snr_gain_db" in r]
    avg_gain = round(sum(r["snr_gain_db"] for r in gptq_reps) / max(1, len(gptq_reps)), 3)
    print(json.dumps({
        "out": str(args.out),
        "count": len(packed_items),
        "gptq_calibrated": len(gptq_reps),
        "avg_snr_gain_db": avg_gain,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "size_mb": round(args.out.stat().st_size / 1e6, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
