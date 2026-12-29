#!/usr/bin/env python3
"""Long-context request through the HTTP server: prefill (TTFT) and decode time.
Usage: ctx_http.py SIZE[,SIZE...] [URL] [GEN]"""
import json, os, sys, time, urllib.request
from pathlib import Path
from tokenizers import Tokenizer
sizes = [int(x) for x in sys.argv[1].split(',')]
url = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8081/v1'
gen = int(sys.argv[3]) if len(sys.argv) > 3 else 32
def tokenizer_path():
    candidates = []
    if os.getenv('TOKENIZER'):
        candidates.append(Path(os.environ['TOKENIZER']))
    if os.getenv('MODEL_DIR'):
        candidates.append(Path(os.environ['MODEL_DIR']) / 'tokenizer.json')
    candidates.append(Path('models/qwen4/tokenizer.json'))
    candidates.extend(sorted(Path('models').glob('*/tokenizer.json')))
    for p in candidates:
        if p.is_file():
            return p
    raise SystemExit('ctx_http.py: tokenizer.json not found; set MODEL_DIR or TOKENIZER')
tk = Tokenizer.from_file(str(tokenizer_path()))
corpus_dir = Path(os.environ.get('EVAL_CORPUS', str(Path.home() / 'corpus')))
source = tk.encode('\n\n'.join(f.read_text(errors='ignore') for f in sorted(corpus_dir.glob('*.txt')))).ids
for size in sizes:
    text = tk.decode(source[:size]) + '\n\nEn una frase, resume de qué trata el texto anterior.'
    body = dict(model='qwen4', messages=[dict(role='user', content=text)], max_tokens=gen, temperature=0,
                stream=True, stream_options={'include_usage': True})
    req = urllib.request.Request(url + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.perf_counter(); first = None; usage = {}; out = ''
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b'data:'): continue
            d = line[5:].strip()
            if d == b'[DONE]': break
            m = json.loads(d)
            usage = m.get('usage') or usage
            for c in m.get('choices', []):
                piece = (c.get('delta') or {}).get('content') or ''
                if piece and first is None: first = time.perf_counter()
                out += piece
    end = time.perf_counter()
    pt, ct = usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0)
    print(json.dumps(dict(prompt_tokens=pt, ttft_s=round(first - t0, 1), prefill_tok_s=round(pt / (first - t0)),
                          out_tokens=ct, decode_s=round(end - first, 1), decode_tok_s=round((ct - 1) / (end - first), 1),
                          text=out[:90]), ensure_ascii=False), flush=True)
