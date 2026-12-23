#!/usr/bin/env python3
"""Small checkable probe: exact-answer questions, greedy, no thinking. Prints score and misses."""
import json, re, sys, urllib.request
url = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:18091') + '/v1/chat/completions'
Q = [
    ('¿Cuánto es 17 por 23?', r'\b391\b'),
    ('¿Cuánto es 144 dividido entre 12?', r'\b12\b'),
    ('¿Cuál es la capital de Australia?', r'canberra'),
    ('¿Cuántos lados tiene un hexágono?', r'\b6\b|seis'),
    ('¿En qué año terminó la Segunda Guerra Mundial?', r'1945'),
    ('¿Cuál es el elemento químico con símbolo Fe?', r'hierro|iron'),
    ('Escribe una función de una línea en Python que devuelva el cuadrado de x. Solo el código.', r'def\s+\w+\s*\(\s*x\s*\)\s*:\s*return\s+x\s*\*\*\s*2|lambda\s+x\s*:\s*x\s*\*\*\s*2|x\s*\*\s*x'),
    ('¿Cuánto es 2 elevado a 10?', r'\b1024\b'),
    ('¿Cuál es el río más largo de Sudamérica?', r'amazonas|amazon'),
    ('Ordena de menor a mayor: 7, 3, 11, 2. Responde solo con los números.', r'2\s*,\s*3\s*,\s*7\s*,\s*11'),
    ('¿Cuántos segundos hay en un minuto?', r'\b60\b'),
    ('Escribe en JSON un objeto con la clave "nombre" y el valor "Ana".', r'\{\s*"nombre"\s*:\s*"Ana"\s*\}'),
]
ok = 0
for q, pat in Q:
    body = dict(model='qwen4', messages=[dict(role='user', content=q)], max_tokens=60, temperature=0,
                chat_template_kwargs={'enable_thinking': False}, stream=False)
    r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=300)
    out = json.loads(r.read())['choices'][0]['message']['content']
    hit = bool(re.search(pat, out, re.I))
    ok += hit
    if not hit: print('  MISS', q[:50], '->', out[:80].replace('\n', ' '))
print(f'score {ok}/{len(Q)}')
