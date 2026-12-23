#!/usr/bin/env python3
"""Measure the stdio engine, reset KV per prompt, and compare emitted IDs."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from http_bench import prompt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import serve

ap = argparse.ArgumentParser()
ap.add_argument('model',choices=['qwen','inkling'])
ap.add_argument('--sizes',default='2048,4096,16384')
ap.add_argument('--tasks',default='code,prose')
ap.add_argument('--reps',type=int,default=2)
ap.add_argument('--n',type=int,default=128)
ap.add_argument('--timing',action='store_true')
ap.add_argument('--cold',action='store_true',help='Advise eviction of this Engram only, before each first pass')
ap.add_argument('--check',action='store_true')
ap.add_argument('--serial',action='store_true',help='One token per step with the same model loaded')
a=ap.parse_args()
model=(os.getenv('MODEL_DIR') or 'models/qwen4') if a.model=='qwen' else 'models/inkling2/Inkling-2-Mini-SHI4.gguf'
if a.model=='qwen':
    if not Path(model).is_dir() or not (Path(model)/'config.json').is_file():
        sys.exit(f'Invalid MODEL_DIR (missing dir or config.json): {model}')
    model=str(Path(model).resolve(strict=True))
    print(f'[hx/core.py] qwen model={model}', file=sys.stderr)
cmd=[os.getenv('ENGINE','build/engine'),'--model',model,'--capacity',os.getenv('CTX','32768'),
     '--chunk',os.getenv('CHUNK','4096'),'--layers-per-submit',os.getenv('LPS','2')]
if a.model=='qwen':
    from tokenizers import Tokenizer
    tk=Tokenizer.from_file(model+'/tokenizer.json')
    engram=os.getenv('ENGRAM',os.path.expanduser('~/models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf'))
    cmd+=['--engram',engram,'--spec-k',os.getenv('K','3'),'--mtp-vocab',os.getenv('SHORTLIST','65536')]
    eos=serve.QWEN_EOS
else:
    g=serve.sqref.Gguf(model); tk=serve._load_tokenizer(g,model)
    cmd+=['--draft','models/inkling2/Inkling-2-Mini-DSpark.gguf','--spec-k',os.getenv('K','7')]
    eos=serve.INKLING_EOS
if a.timing: cmd+=['--timing']
print(' '.join(cmd),file=sys.stderr)
if a.check:
    ids=tk.encode(prompt('code',6200,0)).ids[:256]
    result=subprocess.run(cmd+['--ids',','.join(map(str,ids)),'--check-verify'],text=True,stdout=subprocess.PIPE,check=True)
    print(result.stdout)
    expected = 8 if a.model=='qwen' else 14
    if result.stdout.count('argmax=OK') != expected: sys.exit(1)
    sys.exit(0)

p=subprocess.Popen(cmd+['--serve'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def call(op,**kw):
    print(json.dumps(dict(op=op,**kw)),file=p.stdin,flush=True)
    while True:
        msg=json.loads(p.stdout.readline())
        if 'error' in msg: raise RuntimeError(msg)
        if not msg.get('progress'): return msg

try:
    hello=json.loads(p.stdout.readline()); assert hello['ready']
    print(hello,file=sys.stderr)
    for size in map(int,a.sizes.split(',')):
        for task in a.tasks.split(','):
            text=prompt(task,0,0)
            if a.model=='qwen':
                start='<|im_start|>user\n'; end='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            else:
                # Plain completion for core timing. Chat quality is measured over HTTP.
                start=''; end='\n\nAnswer:\n'
            pre=tk.encode(start+text+'\n').ids; post=tk.encode('\n'+text+end).ids
            source=tk.encode(prompt(task,52000,0)).ids
            assert len(pre)+len(post)<size<=len(source)
            ids=pre+source[:size-len(pre)-len(post)]+post
            if a.cold and a.model=='qwen':
                with open(engram,'rb') as f: os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            if os.getenv('HX_DUMP_IDS'):
                with open(os.getenv('HX_DUMP_IDS'), 'w') as f: json.dump(ids, f)
            for rep in range(a.reps):
                assert call('reset')['pos']==0
                feed=call('feed',ids=ids); assert feed['pos']==size
                call('begin',temperature=0,stop=list(eos) if not isinstance(eos,int) else [eos])
                start_time=time.perf_counter(); gen=[]; rounds=drafted=accepted=copied=0
                while len(gen)<a.n:
                    rounds+=1
                    if a.serial:
                        msg=call('next'); gen.append(msg['tok'])
                        if not msg['consumed']: break
                    else:
                        msg=call('next_spec',max=a.n-len(gen)); gen.extend(msg['toks'])
                        copied+=int(msg.get('lookup',False)); drafted+=msg['drafted']; accepted+=msg['accepted']
                        if not all(msg['consumed']): break
                duration=time.perf_counter()-start_time
                print(json.dumps(dict(model=a.model,task=task,rep=rep,n=size,gen=len(gen),pp=size/feed['seconds'],tg=len(gen)/duration,
                    rounds=rounds,drafted=drafted,accepted=accepted,lookup=copied,ids=gen,
                    digest=hashlib.sha256(json.dumps(gen).encode()).hexdigest()[:16],text=tk.decode(gen)[:110]),ensure_ascii=False),flush=True)
finally:
    p.stdin.close(); p.wait(timeout=30)
