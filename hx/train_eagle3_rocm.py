#!/usr/bin/env python3
"""Train & export an ultra-light EAGLE-3-style drafter for shifter-gfx11 (Qwen4-35B-A3B) on R9700 (ROCm).

Architecture (~23M params at vocab=32768, d=512 -> ~12 MB INT4 / ~23 MB INT8 / ~46 MB FP16):
  - Input: [emb(tok_t), hid_t] (4096 -> d=512) + RMSNorm
  - 2x SwiGLU residual MLP blocks (d=512, ffn=1024)
  - Auxiliary hidden predictor: Linear(512 -> 2048) (for multi-step chaining)
  - Draft token head: Linear(512 -> shortlist_V)

Usage (inside ROCm10 container):
  python3 hx/train_eagle3_rocm.py --data /eagle --out /eagle/eagle3-draft.pt --epochs 15
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLUBlock(nn.Module):
    def __init__(self, d: int, ffn: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.w_gu = nn.Linear(d, ffn * 2, bias=False)
        self.w_dn = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        g, u = self.w_gu(h).chunk(2, dim=-1)
        return x + self.w_dn(F.silu(g) * u)


class Eagle3Lite(nn.Module):
    def __init__(self, h_dim: int, d: int, ffn: int, vocab_size: int, n_blocks: int = 2):
        super().__init__()
        self.enorm = RMSNorm(h_dim)
        self.hnorm = RMSNorm(h_dim)
        self.in_proj = nn.Linear(h_dim * 2, d, bias=False)
        self.blocks = nn.ModuleList([SwiGLUBlock(d, ffn) for _ in range(n_blocks)])
        self.out_norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.hid_proj = nn.Linear(d, h_dim, bias=False)

    def forward(self, emb: torch.Tensor, hid: torch.Tensor):
        x = torch.cat([self.enorm(emb), self.hnorm(hid)], dim=-1)
        z = self.in_proj(x)
        for blk in self.blocks:
            z = blk(z)
        z = self.out_norm(z)
        return self.head(z), self.hid_proj(z)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-vocab", type=int, default=32768)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--export-bin", type=Path, default=None, help="Export compact INT8 UEAGLE3 binary pack")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    toks = np.fromfile(args.data / "tokens.u32", dtype=np.uint32)
    n_tok = len(toks)
    h_dim = 2048
    emb = np.fromfile(args.data / "emb.f32", dtype=np.float32).reshape(n_tok, h_dim)
    hid = np.fromfile(args.data / "hid.f32", dtype=np.float32).reshape(n_tok, h_dim)

    # Build top-frequency shortlist mapping (same concept as MTP 32K shortlist)
    uniq, counts = np.unique(toks, return_counts=True)
    order = np.argsort(-counts)[: args.max_vocab]
    shortlist = uniq[order]
    id2sl = {int(t): i for i, t in enumerate(shortlist)}
    targets = np.array([id2sl.get(int(t), -1) for t in toks[1:]], dtype=np.int64)
    valid = np.where(targets >= 0)[0]

    # Pair (emb[t+1], hid[t]) -> token[t+1] (matching MTP exact conditioning: next token emb + prev hid)
    # Wait: for *drafting* token t+1 at inference, we only know (emb[t], hid[t])!
    emb_x = torch.from_numpy(emb[:-1][valid]).to(dev, dtype=torch.bfloat16)
    hid_x = torch.from_numpy(hid[:-1][valid]).to(dev, dtype=torch.bfloat16)
    hid_y = torch.from_numpy(hid[1:][valid]).to(dev, dtype=torch.bfloat16)
    y_tok = torch.from_numpy(targets[valid]).to(dev)

    # Strict contiguous document-tail validation split (NO leaking tokens from val into train!)
    n_all = len(valid)
    n_val = max(512, int(n_all * args.val_frac))
    n_tr = n_all - n_val
    tr_idx = torch.arange(0, n_tr, device=dev)
    va_idx = torch.arange(n_tr, n_all, device=dev)

    vocab_size = len(shortlist)
    model = Eagle3Lite(h_dim, args.d, args.ffn, vocab_size, n_blocks=args.blocks).to(dev, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    # Note: runtime only needs head+in_proj+blocks+norms (hid_proj is optional if chaining via hid)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    t0 = time.perf_counter()
    best_top1 = 0.0
    best_metrics = {}
    for ep in range(1, args.epochs + 1):
        model.train()
        shuf = tr_idx[torch.randperm(n_tr, device=dev)]
        tr_loss = 0.0
        for s in range(0, n_tr, args.batch):
            idx = shuf[s : s + args.batch]
            opt.zero_grad(set_to_none=True)
            logits, h_pred = model(emb_x[idx], hid_x[idx])
            ce = F.cross_entropy(logits.float(), y_tok[idx])
            hloss = F.smooth_l1_loss(h_pred.float(), hid_y[idx].float())
            loss = ce + 0.1 * hloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(idx)
        sched.step()

        if ep in (1, 5, 10, args.epochs) or ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                logits_v, hp_v = model(emb_x[va_idx], hid_x[va_idx])
                yv = y_tok[va_idx]
                top1 = (logits_v.argmax(dim=-1) == yv).float().mean().item()
                top3 = (logits_v.topk(3, dim=-1).indices == yv.unsqueeze(-1)).any(dim=-1).float().mean().item()
                top5 = (logits_v.topk(5, dim=-1).indices == yv.unsqueeze(-1)).any(dim=-1).float().mean().item()
                hcos = F.cosine_similarity(hp_v.float(), hid_y[va_idx].float(), dim=-1).mean().item()
                if top1 >= best_top1:
                    best_top1 = top1
                    best_metrics = {"epoch": ep, "top1": round(top1, 4), "top3": round(top3, 4),
                                    "top5": round(top5, 4), "hid_cos": round(hcos, 4)}
            print(f"ep {ep:2d}/{args.epochs}: loss={tr_loss/n_tr:.3f} val top1={top1:.3f} top3={top3:.3f} top5={top5:.3f} hid_cos={hcos:.3f}", flush=True)

    # Size & latency budget on target APU (~103 GB/s LPDDR5X-7500)
    int4_mb = n_params * 0.5 / 1e6
    int8_mb = n_params * 1.0 / 1e6
    fp16_mb = n_params * 2.0 / 1e6
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "shortlist": shortlist,
        "config": {"h_dim": h_dim, "d": args.d, "ffn": args.ffn, "blocks": args.blocks, "vocab": vocab_size},
        "metrics": best_metrics,
    }, args.out)
    print(json.dumps({
        "out": str(args.out),
        "tokens_total": int(n_tok),
        "train_n": int(n_tr),
        "val_n": int(n_val),
        "shortlist_vocab": int(vocab_size),
        "params_M": round(n_params / 1e6, 2),
        "size_mb": {"int4": round(int4_mb, 2), "int8": round(int8_mb, 2), "fp16": round(fp16_mb, 2)},
        "est_draft_ms_103gbs": {
            "int4": round(int4_mb / 103.0, 3),
            "int8": round(int8_mb / 103.0, 3),
            "fp16": round(fp16_mb / 103.0, 3),
        },
        "best_val": best_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2))

    if args.export_bin is not None:
        import struct
        def write_i8_rowwise(f, w: torch.Tensor):
            wf = w.detach().float().cpu()
            amax = wf.abs().amax(dim=1).clamp(min=1e-8)
            scale = (amax / 127.0).contiguous()
            q = torch.round(wf / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
            f.write(scale.numpy().tobytes())
            f.write(q.numpy().tobytes())

        args.export_bin.parent.mkdir(parents=True, exist_ok=True)
        with open(args.export_bin, "wb") as f:
            f.write(b"UEAGLE3\x01")
            f.write(struct.pack("<IIIII", h_dim, args.d, args.ffn, args.blocks, vocab_size))
            f.write(shortlist.astype(np.uint32).tobytes())
            f.write(model.enorm.weight.detach().float().cpu().numpy().tobytes())
            f.write(model.hnorm.weight.detach().float().cpu().numpy().tobytes())
            write_i8_rowwise(f, model.in_proj.weight)
            for blk in model.blocks:
                f.write(blk.norm.weight.detach().float().cpu().numpy().tobytes())
                write_i8_rowwise(f, blk.w_gu.weight)
                write_i8_rowwise(f, blk.w_dn.weight)
            f.write(model.out_norm.weight.detach().float().cpu().numpy().tobytes())
            write_i8_rowwise(f, model.head.weight)
            write_i8_rowwise(f, model.hid_proj.weight)
        print(json.dumps({
            "exported_bin": str(args.export_bin),
            "size_mb": round(args.export_bin.stat().st_size / 1e6, 2),
        }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
