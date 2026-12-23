#!/usr/bin/env python3
"""One client, one request at a time. Never count SSE chunks as tokens."""
import argparse, json, time, urllib.request, urllib.error
from pathlib import Path


# Several unrelated requests per task: greedy outputs diverge at near-ties, and
# decode speed depends on what is being generated, so one prompt is one sample.
QUERIES = {
    'code': [
        'Write a Python program to parse the benchmark tables in these notes and rank models by generation speed. Include type hints, tests and error handling. Output code only.',
        'Escribe una función en Rust que calcule el consumo de memoria de un modelo a partir de estas notas, con pruebas unitarias. Devuelve solo código.',
        'Write a TypeScript CLI that searches these notes for a term and prints matching lines with context. Include error handling and a test. Output code only.',
        'Escribe un script de shell que measure el tiempo de prefill y decode según estas notas y guarde el resultado en CSV. Solo código.',
        'Write a C++20 program that reads whitespace-separated integers from stdin and prints the running median. Include tests. Output code only.',
        'Escribe una clase en Python que represente una tabla de estas notas y ordene las filas por velocidad. Con type hints y pruebas. Solo código.',
    ],
    'prose': [
        'Explica en español cómo separar el coste de memoria, cómputo y almacenamiento en estas mediciones. Incluye seis ejemplos concretos y un plan de validación en detalle.',
        'Explain in English, for a reader new to local AI, what these notes reveal about running large models on integrated graphics. Give examples and a validation plan.',
        'Redacta en español una guía breve para elegir entre los runtimes descritos en estas notas según el tipo de trabajo, con ventajas, riesgos y recomendaciones.',
        'Describe in English the main trade-offs between quantization formats mentioned in these notes, with concrete scenarios and a checklist for reproducible benchmarks.',
        'Escribe en español un informe de una página sobre los cuellos de botella que aparecen en estas notas y proposes tres mejoras priorizadas con su justificación.',
        'Explain in Spanish, step by step, how you would design a fair benchmark for these runtimes, covering hardware limits, prompts, warm-up and statistics.',
    ],
    'copy': [
        'Copy the first 25 lines of the following technical notes verbatim, without a preamble or formatting changes.',
        'Copy the first 40 lines of the following technical notes verbatim, without a preamble or formatting changes.',
        'Reproduce exactly, character for character, the table that appears in the following technical notes. Output only the table.',
        'Copy the opening paragraph of each section of the following technical notes verbatim, separated by blank lines.',
        'Repeat the following technical notes verbatim starting from the third line and stopping after 600 words. No preamble.',
        'Copy the following technical notes verbatim, starting at the line that contains the word Vulkan and continuing for 30 lines.',
    ],
}


def prompt(task, size, rep):
    corpus = '\n'.join(Path(p).read_text() for p in ['PERFORMANCE.md','ARCHITECTURE.md','INT4.md','docs/qwen4.md','docs/inkling2.md','SERVING.md'])
    if task == 'math':
        query = 'Responde solo con el resultado en cifras: 17 por 23.'
    else:
        query = QUERIES[task][rep % len(QUERIES[task])]
    assert 0 <= size <= len(corpus)
    return f'{rep}-{task}: {query}\n\n' + corpus[:size] + ('\n\n'+query if size else '')


def request(url, model, text, n, temperature=0, seed=None):
    body = dict(model=model, messages=[dict(role='user', content=text)], max_tokens=n,
                temperature=temperature, stream=True, stream_options={'include_usage':True},
                chat_template_kwargs={'enable_thinking':False})
    if seed is not None: body['seed'] = seed
    if model in ('Qwen/Qwen4-35B-A3B','Inkling-2-Mini'):
        body['enable_thinking']=False
        body['reasoning_effort']='none'  # Also ask at top level; verify actual stream.
    req = urllib.request.Request(url+'/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    usage, first, output, finish = {}, None, '', None
    reasoning = False
    t0 = time.perf_counter()
    try:
        stream = urllib.request.urlopen(req,timeout=240)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:512]) from e
    with stream:
        for line in stream:
            if not line.startswith(b'data:'): continue
            data = line[5:].strip()
            if data == b'[DONE]': break
            msg = json.loads(data)
            if 'error' in msg: raise RuntimeError(msg['error'])
            usage = msg.get('usage') or usage
            for c in msg.get('choices',[]):
                d = c.get('delta') or {}
                reasoning |= bool(d.get('reasoning_content') or d.get('reasoning'))
                piece = d.get('content') or d.get('reasoning_content') or d.get('reasoning')
                if piece:
                    if first is None: first = time.perf_counter()
                    output += piece
                finish = c.get('finish_reason') or finish
    end = time.perf_counter()
    if first is None or not usage: raise RuntimeError((output[:100],usage,finish))
    pt, ct = usage['prompt_tokens'], usage['completion_tokens']
    return dict(usage=usage, ttft=first-t0, total=end-t0, pp_est=pt/(first-t0),
                temperature=temperature, seed=seed, reasoning=reasoning,
                tg_est=(ct-1)/(end-first) if ct>=16 else None, finish=finish, text=output)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('label'); ap.add_argument('--port', type=int, default=18091); ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--n',type=int,default=128); ap.add_argument('--reps',type=int,default=3)
    ap.add_argument('--tasks',default='code,prose'); ap.add_argument('--sizes',default='6200,13000')
    ap.add_argument('--temperature', type=float, default=0.0); ap.add_argument('--seed',type=int)
    a=ap.parse_args(); url=f'http://{a.host}:{a.port}/v1'
    model=json.load(urllib.request.urlopen(url+'/models',timeout=30))['data'][0]['id']
    def run(task,size,rep):
        row=request(url,model,prompt(task,size,rep),a.n if task != 'math' else 24,a.temperature,a.seed)
        print(json.dumps(dict(label=a.label,model=model,task=task,chars=size,rep=rep,**row),ensure_ascii=False),flush=True)
    run('math',0,0)
    for r in range(a.reps):
        for size in map(int,a.sizes.split(',')):
            for task in a.tasks.split(','): run(task,size,r)
