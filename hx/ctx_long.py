#!/usr/bin/env python3
"""Long-context probe: feed N real-text tokens, time prefill and a short decode.
Usage: ctx_long.py CAPACITY SIZE[,SIZE...] [GEN]   (engine from ENGINE, default build/engine)"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve

capacity, sizes = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')]
gen = int(sys.argv[3]) if len(sys.argv) > 3 else 32
model = 'models/qwen4'
books = [1342, 84, 2701, 1661, 98, 11, 5200, 74]  # Project Gutenberg plain-text UTF-8
corpus_dir = Path(os.environ.get('EVAL_CORPUS', str(Path.home() / 'corpus')))
corpus_dir.mkdir(exist_ok=True)
texts = []
for b in books:
    f = corpus_dir / f'{b}.txt'
    if not f.exists():
        try:
            data = urllib.request.urlopen(f'https://www.gutenberg.org/files/{b}/{b}-0.txt', timeout=60).read()
            f.write_bytes(data)
        except Exception as e:  # offline or missing book: skip
            print(f'skip book {b}: {e}', file=sys.stderr)
    if f.exists():
        texts.append(f.read_text(errors='ignore'))
from tokenizers import Tokenizer
tk = Tokenizer.from_file(model + '/tokenizer.json')
source = tk.encode('\n\n'.join(texts)).ids
print(f'corpus tokens: {len(source)}', file=sys.stderr)
engram = os.getenv('ENGRAM', os.path.expanduser('~/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf'))
cmd = [os.getenv('ENGINE', 'build/engine'), '--model', model, '--capacity', str(capacity), '--chunk', '4096',
       '--layers-per-submit', '2', '--engram', engram, '--spec-k', os.getenv('K', '3'), '--mtp-vocab', '65536']
p = subprocess.Popen(cmd + ['--serve'], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
def call(op, **kw):
    print(json.dumps(dict(op=op, **kw)), file=p.stdin, flush=True)
    while True:
        msg = json.loads(p.stdout.readline())
        if 'error' in msg: raise RuntimeError(msg)
        if not msg.get('progress'): return msg
def mem():
    return int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:'))) // 1024
try:
    hello = json.loads(p.stdout.readline()); assert hello['ready']
    print(f"engine ready: capacity {hello['capacity']}", file=sys.stderr)
    start = '<|im_start|>user\n'; end = '<|im_end|>\n<|im_start|>assistant\n\n'
    for size in sizes:
        if size > len(source) - 64:
            print(json.dumps(dict(n=size, error='corpus too short'))); continue
        query = '\n\nEn una frase, resume de qué trata el texto anterior.\n'
        pre = tk.encode(start + 'Lee este texto y responde al final.\n').ids
        post = tk.encode(query + end).ids
        ids = pre + source[:size - len(pre) - len(post)] + post
        assert call('reset')['pos'] == 0
        low = mem(); t0 = time.perf_counter()
        last = [t0]
        def prog(done, total):
            pass
        feed = call('feed', ids=ids)  # blocking; progress lines are skipped by call()
        dt = time.perf_counter() - t0
        low = min(low, mem())
        call('begin', temperature=0, stop=list(serve.QWEN_EOS))
        t1 = time.perf_counter(); out = []
        while len(out) < gen:
            m = call('next_spec', max=gen - len(out)); out.extend(m['toks'])
            if not all(m['consumed']): break
        dg = time.perf_counter() - t1
        print(json.dumps(dict(capacity=capacity, n=len(ids), feed_s=round(dt, 1), pp=round(len(ids) / dt), gen=len(out),
                              decode_s=round(dg, 2), tg=round(len(out) / dg, 1), min_free_mib=low,
                              text=tk.decode(out)[:80])), flush=True)
finally:
    p.stdin.close(); p.wait(timeout=60)
