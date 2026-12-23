#!/usr/bin/env python3
"""Summarize like-for-like HTTP requests only. No averages of peak speeds."""
import collections, json, statistics, sys
from pathlib import Path

print('trial\ttask\tchars\truns\tprompt\tttft_s\tpp_mean\tpp_min\ttg_mean\ttg_min\ttg_max\ttotal_mean')
for arg in sys.argv[1:]:
    groups = collections.defaultdict(list)
    for row in map(json.loads, Path(arg).read_text().splitlines()):
        if row.get('task')=='math': continue
        u=row['usage']; cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
        n,c=u['prompt_tokens'],u['completion_tokens']
        if c<16 or not 0 < row['ttft'] < row['total']: raise ValueError(f'bad timing {arg}')
        if row['finish']!='length' and c<16: raise ValueError('short completion')
        groups[row['label'],row['task'],row['chars']].append((n,row['ttft'],(n-cached)/row['ttft'],(c-1)/(row['total']-row['ttft']),row['total']))
    for key, rows in groups.items():
        cols=list(zip(*rows))
        print(*key,len(rows),f'{statistics.fmean(cols[1]):.2f}',f'{statistics.fmean(cols[2]):.1f}',f'{min(cols[2]):.1f}',
              f'{statistics.fmean(cols[3]):.2f}',f'{min(cols[3]):.2f}',f'{max(cols[3]):.2f}',f'{statistics.fmean(cols[4]):.2f}',sep='\t')
