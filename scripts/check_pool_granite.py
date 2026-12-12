"""Does the existing name pool satisfy the pool constraints under granite-4.1-3b-base's tokenizer, and do the
92 names of each generated world? Also the boundary and U/L/X parity checks of check_tokenization.py on k2..dense
items. Writes data/granite_tokenization_report.json."""
import json
import os
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from transformers import AutoTokenizer  # noqa: E402

from algenv.data import read_jsonl  # noqa: E402
from algenv.world import World  # noqa: E402
from build_name_pool import analyse  # noqa: E402

tok = AutoTokenizer.from_pretrained('ibm-granite/granite-4.1-3b-base')
enc = lambda s: tok(s, add_special_tokens=False)['input_ids']  # noqa: E731
pool = json.load(open(os.path.join(ROOT, 'data', 'name_pool.json'), encoding='utf-8'))
names = pool['names']
res = {n: analyse(n, enc) for n in names}
inv = [n for n in names if res[n][1]]
counts = Counter(len(res[n][0]) for n in names)
firsts = Counter(res[n][0][0] for n in names)
rep = {'pool_size': len(names), 'invariant': len(inv), 'token_counts': dict(counts),
       'names_sharing_first_token': sum(c for c in firsts.values() if c > 1),
       'special': {'bos': tok.bos_token_id, 'eos': tok.eos_token_id, 'pad': tok.pad_token_id,
                   'adds_bos': tok('a')['input_ids'][:1] == [tok.bos_token_id]}}
worlds = {}
for seed in (900, 901, 902):
    w = World.from_json(open(os.path.join(ROOT, 'data', 'exp1', f'seed{seed}', 'world.json'), encoding='utf-8').read())
    wn = w.all_names()
    f = Counter(res[n][0][0] for n in wn)
    worlds[seed] = {'non_invariant': [n for n in wn if not res[n][1]],
                    'counts': dict(Counter(len(res[n][0]) for n in wn)),
                    'shared_first': [n for n in wn if f[res[n][0][0]] > 1]}
rep['worlds'] = worlds
problems, lens = [], Counter()
for seed in (900, 901, 902):
    for cov in ('k2', 'k3', 'sparse', 'dense'):
        d = os.path.join(ROOT, 'data', 'exp1', f'seed{seed}', cov)
        for fn in sorted(os.listdir(d)):
            rows = read_jsonl(os.path.join(d, fn))
            if fn.startswith('train'):
                rows = rows[:600]
            for it in rows:
                p = enc(it['prompt'])
                cnt = {}
                for arm, tgt in it['targets'].items():
                    ids = enc(tgt)
                    if enc(it['prompt'] + tgt) != p + ids:
                        problems.append(f'{seed} {cov} {it["id"]} {arm} boundary')
                    cnt[arm] = len(ids)
                    lens[arm] = max(lens[arm], len(ids))
                if not cnt['U'] == cnt['L'] == cnt['X']:
                    problems.append(f'{seed} {cov} {it["id"]} ULX {cnt}')
rep['item_problems'] = problems[:100]
rep['n_item_problems'] = len(problems)
rep['max_target_tokens'] = dict(lens)
with open(os.path.join(ROOT, 'data', 'granite_tokenization_report.json'), 'w', encoding='utf-8') as fh:
    json.dump(rep, fh, indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != 'item_problems'}, indent=1)[:2500])
print(problems[:10])
