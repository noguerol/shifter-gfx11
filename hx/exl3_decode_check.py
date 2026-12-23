#!/usr/bin/env python3
"""Decode one expert trellis tile set with the exllamav3 reference layout and compare two bitrates.
Usage: exl3_decode_check.py FILE3 FILE25 PREFIX  (e.g. prefix model.language_model.layers.0.mlp.experts.5.gate_proj)"""
import json, struct, sys
import numpy as np

def load(d, name):
    idx = json.load(open(f'{d}/model.safetensors.index.json'))['weight_map']
    f = idx[name + '.trellis']
    h = open(f'{d}/{f}', 'rb')
    if True:
        n = struct.unpack('<Q', h.read(8))[0]
        head = json.loads(h.read(n))
    def get(sfx):
        m = head[name + sfx]; a, b = m['data_offsets']
        h.seek(8 + n + a); return h.read(b - a), m
    tr, mt = get('.trellis'); su, _ = get('.suh'); sv, _ = get('.svh')
    return np.frombuffer(tr, dtype=np.uint16).astype(np.uint32), mt['shape'], np.frombuffer(su, dtype=np.float32), np.frombuffer(sv, dtype=np.float32)

MUL = 0x83DCD12D
def mul1(w):  # w: uint32 16-bit windows -> uint8
    p = (w & 0xFFFF) * MUL & 0xFFFFFFFF
    b = ((p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF) + 3) >> 2
    return b.astype(np.uint8)

def decode_int(words, KT, NT, bits):
    # words: I16 per tile -> u32 (two I16); tile t = (kt*NT + nb); per lane L window k
    w32 = words.reshape(-1, 2)[:, 0] | (words.reshape(-1, 2)[:, 1] << 16)  # little-endian pairs
    per = bits * 8
    tiles = w32.reshape(-1, per)
    lanes = np.arange(32); t0 = lanes << 3
    b1 = (t0 + 257) * bits; b0 = b1 - 16; b2 = b1 + bits * 7
    i0 = (b0 >> 5) % per; i1 = ((b2 - 1) >> 5) % per; s0 = (-b2) & 31
    a = tiles[:, i0].astype(np.uint64); b = tiles[:, i1].astype(np.uint64)
    m = (a << 32) | b
    out = np.zeros((tiles.shape[0], 32, 8), dtype=np.uint32)
    for k in range(8):
        out[:, :, 7 - k] = (m >> ((s0 + bits * k).astype(np.uint64))) & 0xFFFF
    return mul1(out).reshape(KT, NT, 32, 8)

def decode_half(words, KT, NT, KA):
    bits2 = 2 * KA + 1; per = 4 * bits2; gspan = 18 + 3 * KA
    w32 = words.reshape(-1, 2)[:, 0] | (words.reshape(-1, 2)[:, 1] << 16)
    tiles = w32.reshape(-1, per)
    lanes = np.arange(32); t0 = lanes << 3
    e7 = ((t0 >> 1) + 4) * bits2 + 128 * bits2; e3 = e7 - 2 * bits2
    out = np.zeros((tiles.shape[0], 32, 8), dtype=np.uint32)
    for e, ks in ((e7, (7, 6, 5, 4)), (e3, (3, 2, 1, 0))):
        hi = ((e - 1) >> 5) % per; lo = ((e - gspan) >> 5) % per; s = (-e) & 31
        m = (tiles[:, lo].astype(np.uint64) << 32) | tiles[:, hi].astype(np.uint64)
        t = m >> s.astype(np.uint64)[None, :]
        shifts = (0, KA + 1, 2 * KA + 1, 3 * KA + 2)
        for k, sh in zip(ks, shifts):
            out[:, :, k] = (t >> sh) & 0xFFFF
    return mul1(out).reshape(KT, NT, 32, 8)

d3, d25, name = sys.argv[1:4]
w3, s3, suh3, svh3 = load(d3, name)
w25, s25, suh25, svh25 = load(d25, name)
KT, NT = s3[0], s3[1]
W3 = decode_int(w3, KT, NT, 3).astype(np.float32) - 127.5
W25 = decode_half(w25, KT, NT, 2).astype(np.float32) - 127.5
c = np.corrcoef(W3.ravel(), W25.ravel())[0, 1]
print(f'{name}: shape {s3} vs {s25}; correlation of decoded int8 weights (3 bpw vs 2.5 bpw): {c:.3f}')
print('  per-lane-window correlation:', ' '.join(f'{np.corrcoef(W3[:, :, :, k].ravel(), W25[:, :, :, k].ravel())[0, 1]:.2f}' for k in range(8)))
print('  mean|W| 3bpw %.1f, 2.5bpw %.1f' % (np.abs(W3).mean(), np.abs(W25).mean()))
