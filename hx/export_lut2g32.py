#!/usr/bin/env python3
"""Exporter & Hessian-aware GPTQ quantizer for shifter-gfx11 LUT2-G32 (2.50 bpw).

Matches the exact memory layout and math of:
  - shifter-gfx11/src/shaders/gemv_lut2_b.comp
  - shifter-gfx11/src/exl3_loader.cpp (quantize_lut2_rot, fwht_inplace, dq_signs)

Format specification (LUT2-G32):
  - Codebook: int8 {-127, -38, +38, +127} packed as 0x7F26DA81u (optimal 4-level Gaussian)
  - Rotation: per-512-col block, multiply by +/-1 signs then normalized FWHT-512
  - Group size: 32 weights -> 2 x uint32 codes (8 B) + 1 x BF16 scale (2 B) = 2.50 bpw
  - Exported tensors per matrix <name>:
      <name>.dq        : uint32 [N, K // 16]   (16 x 2-bit codes LE per uint32)
      <name>.dq_scale  : uint16 [N, K // 32]   (raw BF16 scale bits)
      <name>.dq_signs  : uint16 [K]            (raw BF16 +/-1 rotation signs)

Note: C++ std::hash<std::string> is not portable across compilers/languages,
so this exporter always stores <name>.dq_signs explicitly.

Usage:
  /usr/bin/python3 hx/export_lut2g32.py --selftest
  /usr/bin/python3 hx/export_lut2g32.py --in model.safetensors --out model-lut2g32.npz --mode gptq
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

LUT_PACK = 0x7F26DA81
LUT_LEVELS = np.array([-127.0, -38.0, 38.0, 127.0], dtype=np.float32)
LUT_RATIO = 1.5104 / 127.0  # Gaussian optimal max/sigma scaling
GROUP_SIZE = 32
FWHT_BLOCK = 512
CLIP_FACTORS = (0.80, 0.95, 1.10, 1.25)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16 bit pattern."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lzb = (u >> 16) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lzb
    return ((u + bias) >> 16).astype(np.uint16)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    """BF16 uint16 bit pattern -> FP32."""
    u = np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


def deterministic_seed(name: str) -> int:
    """Portable 64-bit seed from tensor name (SHA-256 prefix)."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")


def dq_signs(k: int, seed: int) -> np.ndarray:
    """Exact xorshift64* +/-1 sign generator matching exl3_loader.cpp:dq_signs."""
    mask = (1 << 64) - 1
    x = (seed * 0x9E3779B97F4A7C15 + 0x2545F4914F6CDD1D) & mask
    out = np.empty(k, dtype=np.float32)
    for i in range(k):
        x ^= (x >> 12) & mask
        x ^= (x << 25) & mask
        x ^= (x >> 27) & mask
        v = (x * 0x2545F4914F6CDD1D) & mask
        out[i] = -1.0 if (v >> 63) else 1.0
    return out


def fwht_blocks_inplace(x: np.ndarray, block: int = FWHT_BLOCK) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis in blocks of 512."""
    assert x.shape[-1] % block == 0, f"K={x.shape[-1]} must be divisible by {block}"
    y = x.reshape(*x.shape[:-1], x.shape[-1] // block, block).astype(np.float32, copy=True)
    h = 1
    while h < block:
        y = y.reshape(*y.shape[:-1], block // (2 * h), 2, h)
        u = y[..., 0, :].copy()
        v = y[..., 1, :].copy()
        y[..., 0, :] = u + v
        y[..., 1, :] = u - v
        y = y.reshape(*x.shape[:-1], x.shape[-1] // block, block)
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(block))
    return y.reshape(x.shape)


def pack_lut2_codes(codes_2b: np.ndarray) -> np.ndarray:
    """Pack uint8 codes [N, K] in {0,1,2,3} into uint32 [N, K // 16] (LE, matching gemv_lut2_b.comp)."""
    n, k = codes_2b.shape
    assert k % 16 == 0
    c = codes_2b.astype(np.uint32).reshape(n, k // 16, 16)
    shifts = (np.arange(16, dtype=np.uint32) * 2).reshape(1, 1, 16)
    return np.bitwise_or.reduce(c << shifts, axis=2)


def unpack_lut2_codes(packed: np.ndarray) -> np.ndarray:
    """Unpack uint32 [N, K // 16] into uint8 codes [N, K] in {0,1,2,3}."""
    n, w = packed.shape
    shifts = (np.arange(16, dtype=np.uint32) * 2).reshape(1, 1, 16)
    return ((packed[..., None] >> shifts) & np.uint32(3)).astype(np.uint8).reshape(n, w * 16)


def dequantize_lut2_rot(
    packed: np.ndarray,
    scales_bf16: np.ndarray,
    signs_bf16: np.ndarray,
) -> np.ndarray:
    """Exact round-trip dequantization back to original unrotated weight space [N, K]."""
    codes = unpack_lut2_codes(packed)
    scales = bf16_bits_to_f32(scales_bf16)  # [N, K // 32]
    signs = bf16_bits_to_f32(signs_bf16)    # [K]
    n, k = codes.shape
    wq_rot = (LUT_LEVELS[codes].reshape(n, k // GROUP_SIZE, GROUP_SIZE) * scales[..., None]).reshape(n, k)
    # FWHT is self-inverse when normalized by 1/sqrt(block)
    return fwht_blocks_inplace(wq_rot, FWHT_BLOCK) * signs[None, :]


def _quantize_group32_best(gp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Select best BF16 scale among CLIP_FACTORS for a batch of groups [N, 32].

    Returns:
        codes [N, 32] uint8 in {0,1,2,3}
        scales_bf16 [N] uint16
    """
    sigma = np.sqrt(np.mean(gp * gp, axis=1))
    base_s = np.where(sigma > 0.0, sigma * LUT_RATIO, 1.0).astype(np.float32)

    n = gp.shape[0]
    best_err = np.full(n, np.inf, dtype=np.float32)
    best_sb = f32_to_bf16_bits(base_s)
    best_codes = np.zeros((n, GROUP_SIZE), dtype=np.uint8)

    for f in CLIP_FACTORS:
        sb = f32_to_bf16_bits(base_s * np.float32(f))
        s = bf16_bits_to_f32(sb)
        thr = (82.5 * s)[:, None]  # midpoint between 38*s and 127*s
        c = np.where(gp < -thr, 0, np.where(gp < 0.0, 1, np.where(gp < thr, 2, 3))).astype(np.uint8)
        recon = LUT_LEVELS[c] * s[:, None]
        err = np.sum((gp - recon) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sb = np.where(better, sb, best_sb)
        best_codes = np.where(better[:, None], c, best_codes)

    zero = sigma <= 0.0
    if np.any(zero):
        best_codes[zero] = 0
        best_sb[zero] = f32_to_bf16_bits(np.ones(np.sum(zero), dtype=np.float32))
    return best_codes, best_sb


def quantize_ptq_lut2_rot(
    w: np.ndarray,
    signs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Baseline group-32 Lloyd-Max PTQ matching exl3_loader.cpp:quantize_lut2_rot."""
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    assert k % FWHT_BLOCK == 0
    w_rot = fwht_blocks_inplace(w * signs[None, :], FWHT_BLOCK)
    groups = k // GROUP_SIZE
    codes = np.empty((n, k), dtype=np.uint8)
    scales_bf16 = np.empty((n, groups), dtype=np.uint16)
    for g in range(groups):
        c, sb = _quantize_group32_best(w_rot[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE])
        codes[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE] = c
        scales_bf16[:, g] = sb
    return pack_lut2_codes(codes), scales_bf16, f32_to_bf16_bits(signs)


def quantize_gptq_lut2_rot(
    w: np.ndarray,
    x_cal: np.ndarray,
    signs: np.ndarray,
    damp: float = 0.01,
    block_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hessian-aware GPTQ in the exact rotated FWHT-512 LUT2-G32 space.

    Args:
        w: FP32 weight matrix [N, K]
        x_cal: calibration activations [M, K] (unrotated; transformed by signs + FWHT-512 here)
        signs: +/-1 vector [K]
        damp: relative diagonal damping for Hessian inversion (percdamp)
        block_size: column block size for lazy Hessian update (multiple of GROUP_SIZE=32)
    """
    assert block_size % GROUP_SIZE == 0
    w = np.asarray(w, dtype=np.float32)
    x_cal = np.asarray(x_cal, dtype=np.float32)
    n, k = w.shape
    assert x_cal.shape[1] == k and k % FWHT_BLOCK == 0

    # Rotate weights and calibration activations identically: W' x' = W x
    wq = fwht_blocks_inplace(w * signs[None, :], FWHT_BLOCK).astype(np.float64)
    xr = fwht_blocks_inplace(x_cal * signs[None, :], FWHT_BLOCK).astype(np.float64)

    # Hessian H = (2 / M) * X'^T X'
    m = max(1, xr.shape[0])
    h = (2.0 / m) * (xr.T @ xr)
    dead = np.diag(h) == 0.0
    h[dead, dead] = 1.0
    wq[:, dead] = 0.0

    diag_mean = float(np.mean(np.diag(h)))
    h[np.arange(k), np.arange(k)] += max(damp * diag_mean, 1e-8)

    # Compute Cholesky inverse factor Hinv (GPTQ standard upper-triangular form)
    chol = np.linalg.cholesky(h)
    h_inv = np.linalg.inv(chol)
    h_inv = h_inv.T @ h_inv
    # Upper Cholesky of H^{-1}
    h_inv_u = np.linalg.cholesky(h_inv).T

    groups = k // GROUP_SIZE
    codes = np.empty((n, k), dtype=np.uint8)
    scales_bf16 = np.empty((n, groups), dtype=np.uint16)

    for i1 in range(0, k, block_size):
        i2 = min(i1 + block_size, k)
        cnt = i2 - i1
        w1 = wq[:, i1:i2].copy()
        q1 = np.zeros_like(w1)
        err1 = np.zeros_like(w1)
        hinv1 = h_inv_u[i1:i2, i1:i2]

        for i in range(cnt):
            col = i1 + i
            if col % GROUP_SIZE == 0:
                # Fit group-32 BF16 scale against the current Hessian-compensated slice
                g_idx = col // GROUP_SIZE
                slice_f32 = w1[:, i : i + GROUP_SIZE].astype(np.float32)
                _, sb = _quantize_group32_best(slice_f32)
                scales_bf16[:, g_idx] = sb
                cur_s = bf16_bits_to_f32(sb).astype(np.float64)
                cur_thr = 82.5 * cur_s

            wc = w1[:, i]
            d = hinv1[i, i]
            c = np.where(wc < -cur_thr, 0, np.where(wc < 0.0, 1, np.where(wc < cur_thr, 2, 3))).astype(np.uint8)
            q = LUT_LEVELS[c].astype(np.float64) * cur_s
            codes[:, col] = c
            q1[:, i] = q
            err = (wc - q) / d
            w1[:, i:] -= err[:, None] * hinv1[i, i:][None, :]
            err1[:, i] = err

        wq[:, i1:i2] = q1
        if i2 < k:
            wq[:, i2:] -= err1 @ h_inv_u[i1:i2, i2:]

    return pack_lut2_codes(codes), scales_bf16, f32_to_bf16_bits(signs)


def metrics(w: np.ndarray, wq: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    """Compute weight & activation-space relative L2 error, SNR (dB), and cosine similarity."""
    y = x @ w.T
    yq = x @ wq.T
    y_norm = float(np.linalg.norm(y))
    err_norm = float(np.linalg.norm(y - yq))
    rel_l2 = err_norm / max(y_norm, 1e-12)
    snr_db = 20.0 * math.log10(max(y_norm, 1e-12) / max(err_norm, 1e-12))
    cos = float(np.sum(y * yq) / max(y_norm * float(np.linalg.norm(yq)), 1e-12))
    w_rel = float(np.linalg.norm(w - wq) / max(float(np.linalg.norm(w)), 1e-12))
    return {
        "w_rel_l2": round(w_rel, 5),
        "out_rel_l2": round(rel_l2, 5),
        "out_snr_db": round(snr_db, 3),
        "out_cos": round(cos, 6),
    }


def load_tensors(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file
        return load_file(str(path))
    if path.suffix == ".npz":
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    raise ValueError(f"Unsupported input format: {path}")


def save_tensors(path: Path, tensors: Dict[str, np.ndarray], meta: Dict[str, str]) -> None:
    if path.suffix == ".safetensors":
        from safetensors.numpy import save_file
        save_file(tensors, str(path), metadata=meta)
    else:
        np.savez(path, **tensors, __meta__=np.array(json.dumps(meta)))


def run_selftest() -> int:
    rng = np.random.default_rng(42)
    n, k, m = 256, 512, 1024
    # Correlated weights + heavy-tailed outlier activation channels (realistic LLM stress test)
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.05
    # Strongly anisotropic activation spectrum with 8 outlier channels (20x scale)
    x = rng.standard_normal((m, k)).astype(np.float32)
    outliers = rng.choice(k, size=8, replace=False)
    x[:, outliers] *= 20.0
    # Add low-rank correlation across channels
    u = rng.standard_normal((m, 16)).astype(np.float32)
    v = rng.standard_normal((16, k)).astype(np.float32)
    x += 2.0 * (u @ v)

    # Split calibration vs held-out evaluation activations
    x_cal, x_eval = x[:512], x[512:]
    signs = dq_signs(k, deterministic_seed("test.proj.weight"))

    p_ptq, s_ptq, sg_ptq = quantize_ptq_lut2_rot(w, signs)
    p_gptq, s_gptq, sg_gptq = quantize_gptq_lut2_rot(w, x_cal, signs, damp=0.01)

    # Round-trip checks
    assert p_ptq.dtype == np.uint32 and p_ptq.shape == (n, k // 16)
    assert s_ptq.dtype == np.uint16 and s_ptq.shape == (n, k // 32)
    assert sg_ptq.dtype == np.uint16 and sg_ptq.shape == (k,)
    assert np.array_equal(sg_ptq, sg_gptq)

    wq_ptq = dequantize_lut2_rot(p_ptq, s_ptq, sg_ptq)
    wq_gptq = dequantize_lut2_rot(p_gptq, s_gptq, sg_gptq)

    bpw = (p_gptq.nbytes + s_gptq.nbytes) * 8.0 / (n * k)
    m_ptq = metrics(w, wq_ptq, x_eval)
    m_gptq = metrics(w, wq_gptq, x_eval)

    # Verify packer/unpacker bijectivity
    raw_codes = rng.integers(0, 4, size=(16, 512), dtype=np.uint8)
    assert np.array_equal(raw_codes, unpack_lut2_codes(pack_lut2_codes(raw_codes)))

    # Verify FWHT-512 self-inverse property
    test_v = rng.standard_normal((4, 512)).astype(np.float32)
    rt_v = fwht_blocks_inplace(fwht_blocks_inplace(test_v))
    assert float(np.max(np.abs(test_v - rt_v))) < 1e-4

    print(json.dumps({
        "selftest": "OK",
        "shape": [n, k],
        "codebook": f"0x{LUT_PACK:08X}",
        "bpw": round(bpw, 4),
        "ptq": m_ptq,
        "gptq": m_gptq,
        "snr_gain_db": round(m_gptq["out_snr_db"] - m_ptq["out_snr_db"], 3),
        "rel_l2_reduction_pct": round(100.0 * (1.0 - m_gptq["out_rel_l2"] / m_ptq["out_rel_l2"]), 2),
    }, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="shifter-gfx11 LUT2-G32 exporter/quantizer (2.50 bpw)")
    ap.add_argument("--selftest", action="store_true", help="Run round-trip & PTQ vs GPTQ selftest")
    ap.add_argument("--in", dest="inp", type=Path, help="Input .safetensors or .npz file")
    ap.add_argument("--out", dest="out", type=Path, help="Output .safetensors or .npz file")
    ap.add_argument("--act", type=Path, default=None, help="Optional .npz of calibration activations keyed by tensor name")
    ap.add_argument("--mode", choices=("ptq", "gptq"), default="gptq")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--min-k", type=int, default=FWHT_BLOCK, help="Only quantize 2D matrices with K %% 512 == 0 and K >= min-k")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if not args.inp or not args.out:
        ap.error("--in and --out are required unless --selftest is given")

    src = load_tensors(args.inp)
    acts = load_tensors(args.act) if args.act else {}
    dst: Dict[str, np.ndarray] = {}
    converted = 0
    for name, arr in src.items():
        if arr.ndim == 2 and arr.shape[1] >= args.min_k and arr.shape[1] % FWHT_BLOCK == 0:
            signs = dq_signs(arr.shape[1], deterministic_seed(name))
            if args.mode == "gptq" and name in acts:
                p, s, sg = quantize_gptq_lut2_rot(arr, acts[name], signs, damp=args.damp, block_size=args.block_size)
            else:
                p, s, sg = quantize_ptq_lut2_rot(arr, signs)
            dst[f"{name}.dq"] = p
            dst[f"{name}.dq_scale"] = s
            dst[f"{name}.dq_signs"] = sg
            converted += 1
        else:
            dst[name] = arr

    meta = {
        "format": "shifter-gfx11-lut2-g32-v1",
        "codebook": f"0x{LUT_PACK:08X}",
        "group_size": str(GROUP_SIZE),
        "fwht_block": str(FWHT_BLOCK),
        "bpw": "2.50",
        "mode": args.mode,
        "converted": str(converted),
    }
    save_tensors(args.out, dst, meta)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
