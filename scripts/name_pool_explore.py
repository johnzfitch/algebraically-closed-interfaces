"""Exploration only: how the pool size depends on the lexical threshold, token pattern and name shape."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from build_name_pool import analyse, load_tokenizers  # noqa: E402
from algenv.names import CODE_BLOCKLIST, RESERVED, candidates  # noqa: E402
from wordfreq import zipf_frequency  # noqa: E402

LANGS = ('en', 'de', 'fr', 'es', 'it', 'pt', 'nl')
toks, info = load_tokenizers()
rows = []
for shape in ('CVC', 'CVCV', 'CVCVC'):
    cands = candidates((shape,))
    if shape == 'CVCVC':
        import random
        random.Random(0).shuffle(cands)
        cands = cands[:6000]
    for n in cands:
        if n in RESERVED or n in CODE_BLOCKLIST:
            continue
        zen = zipf_frequency(n, 'en')
        zmax = max(zipf_frequency(n, lang) for lang in LANGS)
        pat, inv = [], True
        firsts = []
        for t, enc in toks.items():
            ids, ok = analyse(n, enc)
            inv &= ok
            pat.append(len(ids))
            firsts.append(ids[0])
        rows.append({'n': n, 'shape': shape, 'zen': zen, 'zmax': zmax, 'pat': tuple(pat), 'inv': inv,
                     'firsts': firsts})
for shape in ('CVC', 'CVCV', 'CVCVC'):
    for th in (1.5, 2.0, 2.5, 3.0):
        sel = [r for r in rows if r['shape'] == shape and r['inv'] and r['zmax'] < th]
        pats = Counter(r['pat'] for r in sel).most_common(4)
        # greedy distinct-first-subtoken pool size for the top pattern
        best = pats[0][0] if pats else None
        seen = [set() for _ in toks]
        k = 0
        for r in sel:
            if r['pat'] != best:
                continue
            if any(r['firsts'][i] in seen[i] for i in range(len(toks))):
                continue
            for i in range(len(toks)):
                seen[i].add(r['firsts'][i])
            k += 1
        print(f'{shape:6s} zmax<{th}: n={len(sel):5d} top patterns {pats}  distinct-first pool for {best}: {k}')
ones = [r for r in rows if r['inv'] and r['pat'] == (1, 1, 1, 1)]
print('single-token everywhere:', len(ones))
for r in sorted(ones, key=lambda r: r['zmax'])[:60]:
    print(f"  {r['n']:6s} zen={r['zen']:.2f} zmax={r['zmax']:.2f}")
json.dump([{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows],
          open(os.path.join(os.path.dirname(__file__), '..', 'data', 'name_explore.json'), 'w'))
