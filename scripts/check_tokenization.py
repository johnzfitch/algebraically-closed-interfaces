"""Stage 0 tokenization checks on real generated items, for all four pretrained tokenizers.

Run in WSL (needs tml-renderers for Inkling):
    ~/venvs/algenv-tinker/bin/python scripts/check_tokenization.py --seeds 900 901 902

Checks, for every item of every split and coverage:
  1. local models: encode(prompt + target) == encode(prompt) + encode(target)  (the boundary does not merge)
  2. local models: target token counts are equal in U, L and X
  3. Inkling: the rendered supervised example (effort 0) has equal total length in U, L and X, the weighted
     part is exactly [model header tokens] + encode(target) + [end tokens], and the prompt part is identical
     across arms
Writes data/tokenization_report.json and exits non-zero on any violation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.dirname(__file__))

from algenv.data import read_jsonl  # noqa: E402
from build_name_pool import HF_TOKENIZERS, INKLING  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', default='exp1')
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--train-file', default='train_n2000.jsonl')
    a = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    hf = {}
    for short, repo in HF_TOKENIZERS.items():
        path = snapshot_download(repo, allow_patterns=['tokenizer*', 'special_tokens_map.json', '*.model',
                                                         'tokenizer_config.json', 'config.json'])
        hf[short] = AutoTokenizer.from_pretrained(path)

    from tinker_cookbook.renderers import Message
    from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    itok = get_tokenizer(INKLING)
    rend = TmlV0Renderer(itok)

    def ienc(s):
        try:
            return list(itok.encode(s, add_special_tokens=False))
        except TypeError:
            return list(itok.encode(s))

    problems = []
    lengths = defaultdict(list)       # (tokenizer, arm) -> target lengths
    n_items = 0
    special = {k: {'bos': t.bos_token_id, 'eos': t.eos_token_id, 'bos_tok': t.bos_token, 'eos_tok': t.eos_token,
                   'adds_bos': t('a')['input_ids'][:1] == [t.bos_token_id] if t.bos_token_id is not None else False}
               for k, t in hf.items()}
    ink_header = ink_tail = None
    for seed in a.seeds:
        for cov in ('k2', 'k3', 'sparse', 'dense'):
            d = os.path.join(ROOT, 'data', a.study, f'seed{seed}', cov)
            files = sorted(f for f in os.listdir(d) if f.startswith('test_')) + [a.train_file]
            for fn in files:
                rows = read_jsonl(os.path.join(d, fn))
                if fn.startswith('train'):
                    rows = rows[:600]
                for it in rows:
                    n_items += 1
                    for k, t in hf.items():
                        enc = lambda s: t(s, add_special_tokens=False)['input_ids']
                        p = enc(it['prompt'])
                        cnt = {}
                        for arm, tgt in it['targets'].items():
                            ids = enc(tgt)
                            if enc(it['prompt'] + tgt) != p + ids:
                                problems.append(f'{k} seed{seed} {cov} {it["id"]} {arm}: prompt/target boundary merges')
                            cnt[arm] = len(ids)
                            lengths[(k, arm)].append(len(ids))
                        if not cnt['U'] == cnt['L'] == cnt['X']:
                            problems.append(f'{k} seed{seed} {cov} {it["id"]}: U/L/X lengths {cnt}')
                    # Inkling, rendered
                    tot, prompts = {}, set()
                    for arm, tgt in it['targets'].items():
                        msgs = [Message(role='user', content=it['prompt']), Message(role='assistant', content=tgt)]
                        mi, w = rend.build_supervised_example(msgs, effort=0.0)
                        ids = mi.to_ints()
                        wl = w.tolist()
                        first = wl.index(1.0)
                        assert all(x == 1.0 for x in wl[first:]), 'weights not a suffix'
                        prompts.add(tuple(ids[:first]))
                        weighted = ids[first:]
                        body = ienc(tgt)
                        head = weighted[:len(weighted) - len(body) - 2]
                        tail = weighted[len(weighted) - 2:]
                        if weighted[len(head):len(head) + len(body)] != body:
                            problems.append(f'inkling seed{seed} {cov} {it["id"]} {arm}: weighted part != header+target+end')
                        ink_header = ink_header or head
                        ink_tail = ink_tail or tail
                        if head != ink_header or tail != ink_tail:
                            problems.append(f'inkling {it["id"]} {arm}: header/tail differ {head} {tail}')
                        tot[arm] = len(ids)
                        lengths[('inkling-2-mini', arm)].append(len(body))
                    if len(prompts) != 1:
                        problems.append(f'inkling {it["id"]}: prompt part differs across arms')
                    if not tot['U'] == tot['L'] == tot['X']:
                        problems.append(f'inkling seed{seed} {cov} {it["id"]}: U/L/X rendered lengths {tot}')
    summary = {k[0] + ':' + k[1]: {'mean': sum(v) / len(v), 'max': max(v), 'min': min(v)} for k, v in lengths.items()}
    report = {'seeds': a.seeds, 'items_checked': n_items, 'n_problems': len(problems), 'problems': problems[:200],
              'target_token_lengths': summary, 'local_special_tokens': special,
              'inkling_model_header_ids': ink_header, 'inkling_end_ids': ink_tail,
              'inkling_header_decoded': [itok.decode([t]) for t in (ink_header or [])],
              'inkling_end_decoded': [itok.decode([t]) for t in (ink_tail or [])]}
    name = 'tokenization_report.json' if not os.path.exists(os.path.join(ROOT, 'data', 'tokenization_report.json')) \
        else f'tokenization_report_seeds{min(a.seeds)}-{max(a.seeds)}_{time.strftime("%Y%m%d-%H%M%S")}.json'
    with open(os.path.join(ROOT, 'data', name), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ('items_checked', 'n_problems', 'local_special_tokens',
                                             'inkling_header_decoded', 'inkling_end_decoded')}, indent=1))
    for k in sorted(summary):
        print(k, summary[k])
    for p in problems[:20]:
        print('PROBLEM', p)
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
