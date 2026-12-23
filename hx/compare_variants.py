#!/usr/bin/env python3
"""Compare two core.py records (same prompts): speed and where the generated text diverges."""
import difflib, json, sys
a = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
b = [json.loads(l) for l in open(sys.argv[2]) if l.startswith('{')]
print('task\tn\tA tok/s\tB tok/s\tB/A\tcommon prefix (tokens)\ttext similarity')
for x, y in zip(a, b):
    assert (x['task'], x['n'], x['rep']) == (y['task'], y['n'], y['rep'])
    pre = next((i for i, (p, q) in enumerate(zip(x['ids'], y['ids'])) if p != q), min(len(x['ids']), len(y['ids'])))
    sim = difflib.SequenceMatcher(None, x['text'], y['text']).ratio()
    print(f"{x['task']}\t{x['n']}\t{x['tg']:.1f}\t{y['tg']:.1f}\t{y['tg']/x['tg']:.2f}\t{pre}\t{sim:.2f}")
print('\n--- B sample (prose):')
print(next(r['text'] for r in b if r['task'] == 'prose')[:400])
