#!/usr/bin/env python3
"""Output-aware QAT/STE optimizer for shifter-gfx11 LUT2-G32 packs (PyTorch CUDA/ROCm).

Modes:
  --eval-pack PATH --dump-dir DIR   evaluate existing pack output SNR vs calibration dump
  --dump-dir DIR --out PATH         train/emit a new LUT2-G32 pack
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, math, struct, time
from pathlib import Path
from typing import Dict, Tuple
import torch

LUT_PACK = 0x7F26DA81
LUT_LEVELS = (-127.0, -38.0, 38.0, 127.0)
LUT_RATIO = 1.5104 / 127.0
GROUP_SIZE = 32
FWHT_BLOCK = 512
CLIP_FACTORS = (0.70, 0.80, 0.90, 0.95, 1.00, 1.08, 1.15, 1.25, 1.40)
MAGIC = b"UL2G32\x01\x00"

def deterministic_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")

def dq_signs_torch(k: int, seed: int, device):
    mask = (1 << 64) - 1
    x = (seed * 0x9E3779B97F4A7C15 + 0x2545F4914F6CDD1D) & mask
    vals = []
    for _ in range(k):
        x ^= (x >> 12) & mask; x ^= (x << 25) & mask; x ^= (x >> 27) & mask
        v = (x * 0x2545F4914F6CDD1D) & mask
        vals.append(-1.0 if (v >> 63) else 1.0)
    return torch.tensor(vals, dtype=torch.float32, device=device)

def make_hadamard(n: int, device):
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)

def rotate_fwht(x, signs, h512):
    shape = x.shape; k = shape[-1]
    y = (x * signs).reshape(-1, k // FWHT_BLOCK, FWHT_BLOCK)
    return (y @ h512).reshape(shape)

def f32_to_bf16_u16(x): return x.to(torch.bfloat16).view(torch.uint16)
def bf16_u16_to_f32(b): return b.view(torch.bfloat16).to(torch.float32)

def pack_codes(codes):
    n, k = codes.shape
    c = codes.to(torch.int64).reshape(n, k // 16, 16)
    shifts = (torch.arange(16, device=codes.device, dtype=torch.int64) * 2)
    packed = torch.zeros((n, k // 16), device=codes.device, dtype=torch.int64)
    for j in range(16): packed |= (c[:, :, j] << int(shifts[j]))
    return packed.to(torch.uint32)

def unpack_codes(packed, n, k, device):
    p = torch.frombuffer(bytearray(packed), dtype=torch.uint32).to(device).reshape(n, k // 16)
    shifts = ((torch.arange(16, device=device, dtype=torch.int64) * 2).to(torch.uint32).reshape(1,1,16))
    return ((p[..., None] >> shifts) & 3).to(torch.uint8).reshape(n, k)

@torch.no_grad()
def quantize_groups(w, lut):
    n, k = w.shape; groups = k // GROUP_SIZE
    gp = w.reshape(n, groups, GROUP_SIZE)
    sigma = torch.sqrt(torch.mean(gp * gp, dim=2))
    base_s = torch.where(sigma > 0, sigma * LUT_RATIO, torch.ones_like(sigma))
    best_err = torch.full((n, groups), float('inf'), device=w.device)
    best_s = base_s.clone(); best_c = torch.zeros((n, groups, GROUP_SIZE), dtype=torch.uint8, device=w.device)
    for f in CLIP_FACTORS:
        s = (base_s * f).to(torch.bfloat16).to(torch.float32)
        thr = (82.5 * s).unsqueeze(-1)
        c = torch.where(gp < -thr, 0, torch.where(gp < 0, 1, torch.where(gp < thr, 2, 3))).to(torch.uint8)
        recon = lut[c.long()] * s.unsqueeze(-1)
        err = torch.sum((gp - recon) ** 2, dim=2)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
        best_c = torch.where(better.unsqueeze(-1), c, best_c)
    zero = sigma <= 0
    if zero.any():
        best_s = torch.where(zero, torch.ones_like(best_s), best_s)
        best_c[zero] = 0
    scales = f32_to_bf16_u16(best_s)
    sf = bf16_u16_to_f32(scales)
    wq = (lut[best_c.long()] * sf.unsqueeze(-1)).reshape(n, k)
    return best_c.reshape(n, k), scales, wq

def metric(w_rot, wq, x_rot):
    y = x_rot @ w_rot.T; yq = x_rot @ wq.T
    yn = torch.linalg.norm(y).item(); en = torch.linalg.norm(y - yq).item()
    return {"out_snr_db": round(20*math.log10(max(yn,1e-12)/max(en,1e-12)),3),
            "out_rel": round(en/max(yn,1e-12),5),
            "cos": round((torch.sum(y*yq)/(max(yn*torch.linalg.norm(yq).item(),1e-12))).item(),6)}

def train_one(item, dump_dir, dev, steps, lr, m_subset, weight_anchor, out_pack=None, eval_pack=None):
    name=item['name']; n=int(item['n']); k=int(item['k'])
    w=torch.from_file(str(dump_dir/item['w_file']), shared=False, size=n*k, dtype=torch.float32).reshape(n,k).to(dev)
    xf=item.get('x_file')
    if not xf or not (dump_dir/xf).exists():
        signs=dq_signs_torch(k, deterministic_seed(name), dev); h=make_hadamard(FWHT_BLOCK, dev)
        w_rot=rotate_fwht(w,signs,h); lut=torch.tensor(LUT_LEVELS, device=dev)
        c,s,wq=quantize_groups(w_rot,lut)
        return name,n,k,pack_codes(c).cpu().numpy().tobytes(),s.cpu().numpy().tobytes(),f32_to_bf16_u16(signs).cpu().numpy().tobytes(),{"name":name,"mode":"ptq"}
    m=int(item['x_rows'])
    x=torch.from_file(str(dump_dir/xf), shared=False, size=m*k, dtype=torch.float32).reshape(m,k).to(dev)
    signs=dq_signs_torch(k, deterministic_seed(name), dev); h=make_hadamard(FWHT_BLOCK, dev)
    w_rot=rotate_fwht(w,signs,h); x_rot=rotate_fwht(x,signs,h)
    lut=torch.tensor(LUT_LEVELS, device=dev)
    c0,s0,wq0=quantize_groups(w_rot,lut)
    m0=metric(w_rot,wq0,x_rot)
    existing=None
    if eval_pack is not None and name in eval_pack:
        ec,es,esg=eval_pack[name]
        esf=bf16_u16_to_f32(torch.frombuffer(bytearray(es),dtype=torch.uint16).to(dev).reshape(n,k//GROUP_SIZE))
        ewq=(torch.tensor(LUT_LEVELS,device=dev)[ec.to(dev).long().reshape(n,k//GROUP_SIZE,GROUP_SIZE)]*esf.unsqueeze(-1)).reshape(n,k)
        existing=metric(w_rot,ewq,x_rot)
    # output-aware STE optimization
    if steps <= 0:
        c,s,wq=c0,s0,wq0
        rep={"name":name,"mode":"ptq","ptq":m0,"existing_pack":existing}
    else:
        y_full=x_rot @ w_rot.T if m_subset<=0 or m_subset>=m else None
        master=w_rot.clone()
        opt_m=torch.zeros_like(master); opt_v=torch.zeros_like(master)
        b1,b2,eps=0.9,0.999,1e-8
        gen=torch.Generator(device=dev); gen.manual_seed(deterministic_seed(name)&0xffffffff)
        if y_full is not None:
            y_norm2=torch.mean(y_full*y_full).clamp(min=1e-12)
        for st in range(1,steps+1):
            if y_full is not None:
                X=x_rot; Y=y_full
            else:
                idx=torch.randint(0,m,(min(m_subset,m),),device=dev,generator=gen)
                X=x_rot[idx]; Y=X @ w_rot.T
                y_norm2=torch.mean(Y*Y).clamp(min=1e-12)
            c,s,wq=quantize_groups(master,lut)
            Yq=X @ wq.T
            E=Yq-Y
            # d mean(E^2)/dWq = 2/M * E^T X, normalized by mean(Y^2)
            g=(2.0/X.shape[0])*(E.T @ X)/y_norm2
            if weight_anchor>0:
                g=g + (2.0*weight_anchor/(n*k))*(wq-w_rot)/ (torch.mean(w_rot*w_rot).clamp(min=1e-12))
            # cosine lr
            lr_t=lr*(0.5*(1+math.cos(math.pi*(st-1)/steps)))+lr*0.05
            opt_m.mul_(b1).add_(g, alpha=1-b1)
            opt_v.mul_(b2).addcmul_(g,g,value=1-b2)
            mh=opt_m/(1-b1**st); vh=opt_v/(1-b2**st)
            master.addcdiv_(mh, vh.sqrt()+eps, value=-lr_t)
        c,s,wq=quantize_groups(master,lut)
        mf=metric(w_rot,wq,x_rot)
        rep={"name":name,"mode":"qat","steps":steps,"ptq":m0,"qat":mf,
             "gain_db":round(mf["out_snr_db"]-m0["out_snr_db"],3),"existing_pack":existing}
    if out_pack is not None:
        return name,n,k,pack_codes(c).cpu().numpy().tobytes(),s.cpu().numpy().tobytes(),f32_to_bf16_u16(signs).cpu().numpy().tobytes(),rep
    return name,n,k,None,None,None,rep

def load_pack(path):
    d={}
    with open(path,'rb') as f:
        if f.read(8)!=MAGIC: raise ValueError('bad magic')
        cnt=struct.unpack('<I',f.read(4))[0]
        for _ in range(cnt):
            nl=struct.unpack('<I',f.read(4))[0]; name=f.read(nl).decode()
            n,k,cb,sb,sgb=struct.unpack('<IIIII',f.read(20))
            codes=f.read(cb); scales=f.read(sb); signs=f.read(sgb)
            # unpack codes to uint8 tensor lazily on demand (cpu)
            p=torch.frombuffer(bytearray(codes),dtype=torch.uint32).to(torch.int64).reshape(n,k//16)
            sh=(torch.arange(16,dtype=torch.int64)*2).reshape(1,1,16)
            cu=((p[...,None]>>sh)&3).to(torch.uint8).reshape(n,k)
            d[name]=(cu,scales,signs)
    return d

def write_pack(path,items):
    items=sorted(items,key=lambda r:r[0])
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'wb') as f:
        f.write(MAGIC); f.write(struct.pack('<I',len(items)))
        for name,n,k,cb,sb,sg in items:
            nb=name.encode(); f.write(struct.pack('<I',len(nb))); f.write(nb)
            f.write(struct.pack('<IIIII',n,k,len(cb),len(sb),len(sg)))
            f.write(cb); f.write(sb); f.write(sg)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dump-dir',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--eval-pack',type=Path,default=None)
    ap.add_argument('--steps',type=int,default=0)
    ap.add_argument('--lr',type=float,default=2e-3)
    ap.add_argument('--m-subset',type=int,default=512)
    ap.add_argument('--weight-anchor',type=float,default=0.01)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--report',type=Path,default=None)
    a=ap.parse_args()
    manifest=[json.loads(l) for l in (a.dump_dir/'manifest.jsonl').read_text().splitlines() if l.strip()]
    if a.limit>0: manifest=manifest[:a.limit]
    pack=load_pack(a.eval_pack) if a.eval_pack else None
    dev=torch.device('cuda:0')
    t0=time.perf_counter(); items=[]; reports=[]
    for i,item in enumerate(manifest):
        name,n,k,cb,sb,sg,rep=train_one(item,a.dump_dir,dev,a.steps,a.lr,a.m_subset,a.weight_anchor,a.out if a.out and a.steps>0 else None,pack)
        if a.out and a.steps>0: items.append((name,n,k,cb,sb,sg))
        reports.append(rep)
        if (i+1)%16==0 or i+1==len(manifest):
            print(f'[{i+1}/{len(manifest)}] {name} {rep.get("qat",rep.get("ptq"))} {time.perf_counter()-t0:.1f}s',flush=True)
    if a.out and a.steps>0:
        write_pack(a.out,items)
    if a.report:
        a.report.write_text(json.dumps(reports,indent=2))
    gains=[r['gain_db'] for r in reports if 'gain_db' in r]
    if gains: print(f'mean_gain_db={sum(gains)/len(gains):.3f} min={min(gains):.3f} max={max(gains):.3f}')
    ptq=[r['ptq']['out_snr_db'] for r in reports if 'ptq' in r]
    if ptq: print(f'mean_ptq_snr_db={sum(ptq)/len(ptq):.3f}')
    ex=[r['existing_pack']['out_snr_db'] for r in reports if r.get('existing_pack')]
    if ex: print(f'mean_existing_pack_snr_db={sum(ex)/len(ex):.3f}')
    q=[r['qat']['out_snr_db'] for r in reports if 'qat' in r]
    if q: print(f'mean_qat_snr_db={sum(q)/len(q):.3f}')

if __name__=='__main__': main()
