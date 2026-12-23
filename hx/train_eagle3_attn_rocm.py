#!/usr/bin/env python3
"""Train & evaluate EAGLE-3 Causal Attention drafter on R9700 (ROCm).

Apples-to-apples comparison against context-free Eagle3Lite MLP on the exact same
strict contiguous unseen-document split (74.txt + 84.txt tail).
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


def apply_rope(q: torch.Tensor, k: torch.Tensor, seq_len: int, head_dim: int):
    # q, k: [B, H, T, D]
    half = head_dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=q.device, dtype=torch.float32) / half)
    pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
    ang = pos[:, None] * freqs[None, :]
    cos = ang.cos()[None, None, :, :].to(q.dtype)
    sin = ang.sin()[None, None, :, :].to(q.dtype)

    def rot(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return rot(q), rot(k)


class CausalAttnBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 8, n_kv: int = 2, ffn: int = 1024, drop: float = 0.15):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.hd = d // n_heads
        self.norm1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(d, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.norm2 = RMSNorm(d)
        self.w_gu = nn.Linear(d, ffn * 2, bias=False)
        self.w_dn = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(b, t, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(h).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(h).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, k, t, self.hd)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.hd ** -0.5)
        mask = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(v.dtype)
        probs = self.drop(probs)
        attn = torch.matmul(probs, v)
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop(self.wo(attn))
        h2 = self.norm2(x)
        g, u = self.w_gu(h2).chunk(2, dim=-1)
        return x + self.drop(self.w_dn(F.silu(g) * u))


class Eagle3CausalAttn(nn.Module):
    def __init__(self, h_dim: int, d: int, ffn: int, vocab_size: int, n_layers: int = 1, drop: float = 0.15):
        super().__init__()
        self.enorm = RMSNorm(h_dim)
        self.hnorm = RMSNorm(h_dim)
        self.in_proj = nn.Linear(h_dim * 2, d, bias=False)
        self.in_drop = nn.Dropout(drop)
        self.layers = nn.ModuleList([CausalAttnBlock(d, 8, 2, ffn, drop=drop) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.hid_proj = nn.Linear(d, h_dim, bias=False)

    def forward(self, emb: torch.Tensor, hid: torch.Tensor):
        x = torch.cat([self.enorm(emb), self.hnorm(hid)], dim=-1)
        z = self.in_drop(self.in_proj(x))
        for lyr in self.layers:
            z = lyr(z)
        z = self.out_norm(z)
        return self.head(z), self.hid_proj(z)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-vocab", type=int, default=32768)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    toks = np.fromfile(args.data / "tokens.u32", dtype=np.uint32)
    n_tok = len(toks)
    h_dim = 2048
    emb = np.fromfile(args.data / "emb.f32", dtype=np.float32).reshape(n_tok, h_dim)
    hid = np.fromfile(args.data / "hid.f32", dtype=np.float32).reshape(n_tok, h_dim)

    uniq, counts = np.unique(toks, return_counts=True)
    order = np.argsort(-counts)[: args.max_vocab]
    shortlist = uniq[order]
    id2sl = {int(t): i for i, t in enumerate(shortlist)}
    targets = np.array([id2sl.get(int(t), -100) for t in toks[1:]], dtype=np.int64)

    n_all = n_tok - 1
    n_val = int(n_all * args.val_frac)
    n_tr = n_all - n_val

    # Build contiguous sequence chunks strictly within train and strictly within val
    S = args.seq
    n_tr_seq = n_tr // S
    n_va_seq = n_val // S

    def slice_seqs(arr_x, arr_h, arr_y, start, n_seq):
        end = start + n_seq * S
        ex = torch.from_numpy(arr_x[start:end].reshape(n_seq, S, h_dim)).to(dev, dtype=torch.bfloat16)
        hx = torch.from_numpy(arr_h[start:end].reshape(n_seq, S, h_dim)).to(dev, dtype=torch.bfloat16)
        hy = torch.from_numpy(arr_h[start + 1 : end + 1].reshape(n_seq, S, h_dim)).to(dev, dtype=torch.bfloat16)
        yy = torch.from_numpy(arr_y[start:end].reshape(n_seq, S)).to(dev)
        return ex, hx, hy, yy

    tr_e, tr_h, tr_hy, tr_y = slice_seqs(emb, hid, targets, 0, n_tr_seq)
    va_e, va_h, va_hy, va_y = slice_seqs(emb, hid, targets, n_tr, n_va_seq)

    vocab_size = len(shortlist)
    model = Eagle3CausalAttn(h_dim, args.d, args.ffn, vocab_size, n_layers=args.layers, drop=args.drop).to(dev, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    t0 = time.perf_counter()
    best = {"top1": 0.0}
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr_seq, device=dev)
        tr_loss = 0.0
        for s in range(0, n_tr_seq, args.batch):
            idx = perm[s : s + args.batch]
            opt.zero_grad(set_to_none=True)
            logits, hp = model(tr_e[idx], tr_h[idx])
            ce = F.cross_entropy(logits.float().view(-1, vocab_size), tr_y[idx].view(-1), ignore_index=-100, label_smoothing=0.05)
            hloss = F.smooth_l1_loss(hp.float(), tr_hy[idx].float())
            loss = ce + 0.1 * hloss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(idx)
        sched.step()

        if ep in (1, 5, 10, 15, 20, args.epochs):
            model.eval()
            with torch.no_grad():
                lv, hpv = model(va_e, va_h)
                flat_l = lv.view(-1, vocab_size)
                flat_y = va_y.view(-1)
                mask = flat_y >= 0
                fl, fy = flat_l[mask], flat_y[mask]
                top1 = (fl.argmax(dim=-1) == fy).float().mean().item()
                top3 = (fl.topk(3, dim=-1).indices == fy.unsqueeze(-1)).any(dim=-1).float().mean().item()
                top5 = (fl.topk(5, dim=-1).indices == fy.unsqueeze(-1)).any(dim=-1).float().mean().item()
                hcos = F.cosine_similarity(hpv.float(), va_hy.float(), dim=-1).mean().item()
                if top1 >= best["top1"]:
                    best = {"epoch": ep, "top1": round(top1, 4), "top3": round(top3, 4),
                            "top5": round(top5, 4), "hid_cos": round(hcos, 4)}
            print(f"L={args.layers} ep {ep:2d}/{args.epochs}: loss={tr_loss/n_tr_seq:.3f} val top1={top1:.3f} top3={top3:.3f} top5={top5:.3f} hid_cos={hcos:.3f}", flush=True)

    int8_mb = n_params / 1e6
    print(json.dumps({
        "layers": args.layers,
        "seq": args.seq,
        "params_M": round(n_params / 1e6, 2),
        "int8_mb": round(int8_mb, 2),
        "est_draft_ms_103gbs": round(int8_mb / 103.0, 3),
        "train_seqs": n_tr_seq,
        "val_seqs": n_va_seq,
        "best_val": best,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
