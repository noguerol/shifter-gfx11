#!/usr/bin/env python3
"""Build a hybrid EXL3 checkpoint dir: experts from SRC (lower bitrate), everything else from DENSE
(the known-good 3.17 file). Only the index is rewritten plus one extra safetensors file."""
import json, struct, sys
from pathlib import Path
src, dense, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(exist_ok=True)
def tensors(d):
    idx = json.load(open(d / 'model.safetensors.index.json'))['weight_map']
    res = {}
    for f in sorted(set(idx.values())):
        with open(d / f, 'rb') as h:
            n = struct.unpack('<Q', h.read(8))[0]
            head = json.loads(h.read(n))
        res[f] = head
    return idx, res
sidx, shead = tensors(src)
didx, dhead = tensors(dense)
# names to take from DENSE: everything that is not an expert tensor and exists in both
take = [n for n in sidx if 'mlp.experts.' not in n and n in didx]
extra = {}
blobs = []
off = 0
with open(out / 'dense.safetensors', 'wb') as o:
    body = bytearray()
    for n in take:
        f = didx[n]; meta = dhead[f][n]
        a, b = meta['data_offsets']
        with open(dense / f, 'rb') as h:
            h.seek(struct.unpack('<Q', h.read(8))[0] + 8 + a)
            data = h.read(b - a)
        extra[n] = dict(dtype=meta['dtype'], shape=meta['shape'], data_offsets=[off, off + len(data)])
        body += data; off += len(data)
    header = json.dumps(extra, separators=(',', ':')).encode()
    pad = (8 - len(header) % 8) % 8
    o.write(struct.pack('<Q', len(header) + pad) + header + b' ' * pad + body)
for n in take: sidx[n] = 'dense.safetensors'
json.dump(dict(metadata=sidx.get('__metadata__'), weight_map={k: v for k, v in sidx.items() if k != '__metadata__'}),
          open(out / 'model.safetensors.index.json', 'w'))
for f in ['config.json', 'quantization_config.json', 'tokenizer_config.json', 'generation_config.json', 'tokenizer.json',
          'chat_template.jinja', 'merges.txt', 'vocab.json', 'tiktoken.model', 'mtp3.safetensors']:
    if (src / f).exists() and not (out / f).exists():
        (out / f).symlink_to(src.resolve() / f)
for f in sorted(set(sidx.values())):
    if f != 'dense.safetensors' and not (out / f).exists():
        (out / f).symlink_to(src.resolve() / f)
print('hybrid in', out, ':', len(take), 'dense tensors from', dense.name, ', experts from', src.name)
