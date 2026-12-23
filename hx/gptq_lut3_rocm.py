#!/usr/bin/env python3
"""Multi-GPU ROCm Hessian-GPTQ calibrator & packer for shifter-gfx11 LUT3-G64 (3.25 bpw).

Matches:
  - shifter-gfx11/src/shaders/gemv_lut3_b.comp
  - shifter-gfx11/src/exl3_loader.cpp (ENGINE_DENSE_SQ=3, HX_LUT3_PACK)

Format (UL3G64 v1):
  - Codebook: 8 optimal Gaussian Lloyd-Max int8 levels {-127,-79,-45,-14,14,45,79,127}
      LUT_LO = 0xF2D3B181u (codes 0..3), LUT_HI = 0x7F4F2D0Eu (codes 4..7)
  - Rotation: signs * normalized FWHT-512 per 512-col block
  - Group size: 64 weights -> 6 uint32 codes (24 B) + 1 BF16 scale (2 B) = 3.25 bpw
    Each 32-weight sub-block packs 32 x 3-bit codes into 3 uint32 words (96 bits LE).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import struct
import sys
import time
from pathlib import Path
from typing import Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gptq_lut2_rocm as G

MAGIC = b"UL3G64\x01\x00"
LUT8_I8_CPU = (-127.0, -79.0, -45.0, -14.0, 14.0, 45.0, 79.0, 127.0)
LUT8_RATIO = 2.1519 / 127.0
GROUP_SIZE = 64
CLIP_FACTORS = (0.80, 0.90, 0.95, 1.00, 1.05, 1.12, 1.20)


def pack_lut3_codes_32(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8/int64 codes [N, K] in 0..7 -> uint32 [N, (K // 32) * 3] (96-bit LE per 32 weights)."""
    n, k = codes.shape
    assert k % 32 == 0
    nb = k // 32
    c = codes.to(torch.int64).reshape(n, nb, 32)
    out = torch.zeros((n, nb, 3), dtype=torch.int64, device=codes.device)
    for j in range(32):
        bit = j * 3
        wi = bit >> 5
        bo = bit & 31
        val = c[:, :, j] & 7
        out[:, :, wi] |= (val << bo) & 0xFFFFFFFF
        if bo + 3 > 32:
            out[:, :, wi + 1] |= (val >> (32 - bo)) & 0xFFFFFFFF
    return out.reshape(n, nb * 3).to(torch.uint32)


@torch.no_grad()
def best_g64_scale(gp: torch.Tensor, lut: torch.Tensor, mids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find best BF16 scale + 3-bit codes for groups [N, 64] minimizing squared error."""
    sigma = torch.sqrt(torch.mean(gp * gp, dim=1)).clamp(min=1e-8)
    base_s = sigma * LUT8_RATIO
    n = gp.shape[0]
    best_e = torch.full((n,), float("inf"), device=gp.device, dtype=torch.float32)
    best_s = base_s.clone()
    best_c = torch.zeros_like(gp, dtype=torch.long)
    for f in CLIP_FACTORS:
        s = (base_s * f).to(torch.bfloat16).to(torch.float32)
        mb = mids[None, None, :] * s[:, None, None]
        c = (gp[:, :, None] > mb).sum(dim=-1)
        rec = lut[c] * s[:, None]
        e = ((gp - rec) ** 2).sum(dim=1)
        bm = e < best_e
        best_e = torch.where(bm, e, best_e)
        best_s = torch.where(bm, s, best_s)
        best_c = torch.where(bm[:, None], c, best_c)
    return best_c, G.f32_to_bf16_u16(best_s)


@torch.no_grad()
def quantize_gptq_lut3_gpu(
    w_rot: torch.Tensor,
    x_rot: torch.Tensor,
    lut: torch.Tensor,
    mids: torch.Tensor,
    damp: float = 0.01,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = w_rot.shape
    device = w_rot.device
    m = max(1, x_rot.shape[0])
    xr = x_rot.float()
    h = (2.0 / m) * (xr.T @ xr)
    dead = torch.diag(h) == 0.0
    h[dead, dead] = 1.0
    wq = w_rot.clone().float()
    wq[:, dead] = 0.0
    dm = torch.mean(torch.diag(h)).clamp(min=1e-8)
    idx = torch.arange(k, device=device)

    h_inv_u = None
    cur_damp = damp
    for _ in range(6):
        hd = h.clone()
        hd[idx, idx] += cur_damp * dm
        try:
            chol = torch.linalg.cholesky(hd.double())
            h_inv = torch.cholesky_inverse(chol)
            h_inv_u = torch.linalg.cholesky(h_inv, upper=True).float()
            break
        except RuntimeError:
            cur_damp *= 10.0

    groups = k // GROUP_SIZE
    codes = torch.empty((n, k), dtype=torch.uint8, device=device)
    scales = torch.empty((n, groups), dtype=torch.uint16, device=device)

    if h_inv_u is None:
        for g in range(groups):
            c, sb = best_g64_scale(wq[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE], lut, mids)
            codes[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE] = c.to(torch.uint8)
            scales[:, g] = sb
    else:
        for i1 in range(0, k, block_size):
            i2 = min(i1 + block_size, k)
            w1 = wq[:, i1:i2].clone()
            q1 = torch.zeros_like(w1)
            e1 = torch.zeros_like(w1)
            hi1 = h_inv_u[i1:i2, i1:i2]
            cur_s = None
            cur_m = None
            for i in range(i2 - i1):
                col = i1 + i
                if col % GROUP_SIZE == 0:
                    g_idx = col // GROUP_SIZE
                    _, sb = best_g64_scale(w1[:, i : i + GROUP_SIZE], lut, mids)
                    scales[:, g_idx] = sb
                    cur_s = G.bf16_u16_to_f32(sb)
                    cur_m = mids[None, :] * cur_s[:, None]
                wc = w1[:, i]
                c = (wc.unsqueeze(1) > cur_m).sum(dim=-1)
                q = lut[c] * cur_s
                codes[:, col] = c.to(torch.uint8)
                q1[:, i] = q
                err = (wc - q) / hi1[i, i].clamp(min=1e-8)
                w1[:, i:] -= err.unsqueeze(1) * hi1[i, i:].unsqueeze(0)
                e1[:, i] = err
            wq[:, i1:i2] = q1
            if i2 < k:
                wq[:, i2:] -= e1 @ h_inv_u[i1:i2, i2:]

    s_f32 = G.bf16_u16_to_f32(scales)
    wq_rot = (lut[codes.long()].reshape(n, groups, GROUP_SIZE) * s_f32.unsqueeze(2)).reshape(n, k)
    return codes, scales, wq_rot


def process_one(item: dict, dump_dir: Path, device_idx: int, damp: float, block_size: int):
    dev = torch.device(f"cuda:{device_idx}")
    name = item["name"]
    n, k = int(item["n"]), int(item["k"])
    w = torch.from_file(str(dump_dir / item["w_file"]), shared=False, size=n * k, dtype=torch.float32).reshape(n, k).to(dev)
    signs = G.dq_signs_torch(k, G.deterministic_seed(name), dev)
    h512 = G.make_hadamard(G.FWHT_BLOCK, dev)
    lut = torch.tensor(LUT8_I8_CPU, dtype=torch.float32, device=dev)
    mids = 0.5 * (lut[:-1] + lut[1:])
    wr = G.rotate_fwht(w, signs, h512)

    if item.get("x_file") and (dump_dir / item["x_file"]).exists():
        m = int(item["x_rows"])
        x = torch.from_file(str(dump_dir / item["x_file"]), shared=False, size=m * k, dtype=torch.float32).reshape(m, k).to(dev)
        xr = G.rotate_fwht(x, signs, h512)
        codes, scales, wq = quantize_gptq_lut3_gpu(wr, xr, lut, mids, damp=damp, block_size=block_size)
        mg = G.eval_metrics(wr, wq, xr)
        rep = {"name": name, "gpu": device_idx, "mode": "gptq", **mg}
    else:
        groups = k // GROUP_SIZE
        codes = torch.empty((n, k), dtype=torch.uint8, device=dev)
        scales = torch.empty((n, groups), dtype=torch.uint16, device=dev)
        for g in range(groups):
            c, sb = best_g64_scale(wr[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE], lut, mids)
            codes[:, g * GROUP_SIZE : (g + 1) * GROUP_SIZE] = c.to(torch.uint8)
            scales[:, g] = sb
        rep = {"name": name, "gpu": device_idx, "mode": "ptq"}

    packed = pack_lut3_codes_32(codes).cpu().numpy().tobytes()
    sc_b = scales.cpu().numpy().tobytes()
    sg_b = G.f32_to_bf16_u16(signs).cpu().numpy().tobytes()
    return name, n, k, packed, sc_b, sg_b, rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--block-size", type=int, default=128)
    args = ap.parse_args()

    manifest = [json.loads(l) for l in (args.dump_dir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    n_gpus = max(1, torch.cuda.device_count())
    t0 = time.perf_counter()
    items, reports = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
        futs = [ex.submit(process_one, it, args.dump_dir, i % n_gpus, args.damp, args.block_size)
                for i, it in enumerate(manifest)]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            items.append(r[:-1])
            reports.append(r[-1])

    items.sort(key=lambda r: r[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(items)))
        for name, n, k, c_b, s_b, sg_b in items:
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIIII", n, k, len(c_b), len(s_b), len(sg_b)))
            f.write(c_b); f.write(s_b); f.write(sg_b)

    g_reps = [r for r in reports if "out_snr_db" in r]
    avg_snr = round(sum(r["out_snr_db"] for r in g_reps) / max(1, len(g_reps)), 3)
    avg_rel = round(sum(r["out_rel_l2"] for r in g_reps) / max(1, len(g_reps)), 5)
    avg_cos = round(sum(r["out_cos"] for r in g_reps) / max(1, len(g_reps)), 6)
    print(json.dumps({
        "out": str(args.out),
        "count": len(items),
        "gptq_calibrated": len(g_reps),
        "avg_out_snr_db": avg_snr,
        "avg_out_rel_l2": avg_rel,
        "avg_out_cos": avg_cos,
        "size_mb": round(args.out.stat().st_size / 1e6, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
