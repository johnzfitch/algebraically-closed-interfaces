"""Build the frozen invented-name pool (data/name_pool.json) from the lexical filter and four tokenizers.

Run in WSL (the Inkling tokenizer comes from tml-renderers, which has no Windows wheel):
    ~/venvs/algenv-tinker/bin/python scripts/build_name_pool.py

A name is kept when, for every tokenizer:
  * its tokenization with a leading space is the same in every context a name can occupy in a target
    (the context fragments below), so arms differ only in which names appear, never in how they split;
  * its token count equals the count chosen for that tokenizer (the count with the largest joint pool);
  * its first sub-token is not shared with any other kept name (greedy, in a fixed random order).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algenv.names import candidates, lexical_filter  # noqa: E402

HF_TOKENIZERS = {
    'qwen3.5-2b-base': 'Qwen/Qwen3.5-2B-Base',
    'gemma-4-e2b': 'google/gemma-4-E2B',
    # A Granite pool was built once on 2026-12-08 (data/name_pool.granite.json) when Gemma looked like a
    # throughput outlier; the slowness was a memory spill fixed by micro-batching, and Gemma was kept.
    'smollm3-3b-base': 'HuggingFaceTB/SmolLM3-3B-Base',
}
INKLING = 'thinkingmachines/Inkling-2-Mini'

# (left, right) fragments around a name in the targets of all four arms, plus the prompt boundary.
CONTEXTS = [(' (', ' :'), (' .', ' )'), (' .', ' ;'), (' ;', ' ('), (' |', ' |'), (' |', ''), (' .', ''),
            ('Program:', ' ('), ('Program:', ' |'), (' :', ' )')]


def load_tokenizers():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    toks, info = {}, {}
    for short, repo in HF_TOKENIZERS.items():
        path = snapshot_download(repo, allow_patterns=['tokenizer*', 'special_tokens_map.json', '*.model',
                                                         'tokenizer_config.json', 'config.json'])
        tok = AutoTokenizer.from_pretrained(path)
        toks[short] = lambda s, t=tok: t(s, add_special_tokens=False)['input_ids']
        info[short] = {'repo': repo, 'revision': os.path.basename(path), 'class': type(tok).__name__,
                       'vocab': len(tok)}
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    itok = get_tokenizer(INKLING)

    def enc_ink(s, t=itok):
        try:
            return list(t.encode(s, add_special_tokens=False))
        except TypeError:
            return list(t.encode(s))
    toks['inkling-2-mini'] = enc_ink
    info['inkling-2-mini'] = {'repo': INKLING, 'class': type(itok).__name__, 'source': 'tinker_cookbook.get_tokenizer'}
    return toks, info


def analyse(name, enc):
    """(token ids of ' name', context-invariant?)"""
    ids = enc(' ' + name)
    for left, right in CONTEXTS:
        whole = enc(left + ' ' + name + right)
        if whole != enc(left) + ids + (enc(right) if right else []):
            return ids, False
    return ids, True


SHAPE = 'CVCVC'          # 3-letter names were too often real words or code tokens (see name_pool_explore.py)
N_SAMPLE = 12000         # deterministic sample of the 102,400 CVCVC strings; ample for a pool of several hundred


def main():
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(out_dir, exist_ok=True)
    allc = candidates((SHAPE,))
    srng = np.random.default_rng(1208)
    cands = sorted(allc[i] for i in srng.choice(len(allc), size=N_SAMPLE, replace=False))
    kept, dropped = lexical_filter(cands)
    toks, info = load_tokenizers()

    per = {}
    for n in kept:
        row = {}
        for short, enc in toks.items():
            ids, inv = analyse(n, enc)
            row[short] = {'ids': ids, 'invariant': inv}
        per[n] = row

    inv_ok = [n for n in kept if all(per[n][t]['invariant'] for t in toks)]
    for n in kept:
        if n not in inv_ok:
            dropped[n] = 'context-dependent tokenization in ' + ','.join(t for t in toks if not per[n][t]['invariant'])
    patterns = Counter(tuple(len(per[n][t]['ids']) for t in toks) for n in inv_ok)
    best, _ = patterns.most_common(1)[0]
    chosen_counts = dict(zip(toks, best))
    pool_pre = [n for n in inv_ok if tuple(len(per[n][t]['ids']) for t in toks) == best]
    for n in inv_ok:
        if n not in pool_pre:
            dropped[n] = f'token-count pattern {tuple(len(per[n][t]["ids"]) for t in toks)} != {best}'

    rng = np.random.default_rng(20261208)
    order = [pool_pre[i] for i in rng.permutation(len(pool_pre))]
    first_seen = {t: set() for t in toks}
    pool = []
    for n in order:
        firsts = {t: per[n][t]['ids'][0] for t in toks}
        if any(firsts[t] in first_seen[t] for t in toks):
            dropped[n] = 'shares a first sub-token with a kept name'
            continue
        for t in toks:
            first_seen[t].add(firsts[t])
        pool.append(n)
    pool.sort()
    body = json.dumps(pool)
    sha = hashlib.sha256(body.encode()).hexdigest()
    result = {
        'names': pool, 'sha256': sha, 'n': len(pool), 'token_counts': chosen_counts,
        'token_ids': {n: {t: per[n][t]['ids'] for t in toks} for n in pool},
        'tokenizers': info, 'contexts': CONTEXTS, 'candidate_pattern': SHAPE, 'n_sample': N_SAMPLE,
        'lexical_filter': {'max_zipf': 1.5, 'langs': ['en', 'de', 'fr', 'es', 'it', 'pt', 'nl']},
        'pattern_sizes': {str(k): v for k, v in patterns.most_common()},
    }
    for fn in ('name_pool.json', 'name_pool_report.json'):
        if os.path.exists(os.path.join(out_dir, fn)):
            raise RuntimeError(f'{fn} exists; archive it (e.g. as {fn[:-5]}.v4.json) before rebuilding')
    with open(os.path.join(out_dir, 'name_pool.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(out_dir, 'name_pool_report.json'), 'w', encoding='utf-8') as f:
        json.dump({'n_candidates': len(cands), 'n_lexical_kept': len(kept), 'n_invariant': len(inv_ok),
                   'n_pattern': len(pool_pre), 'n_pool': len(pool), 'dropped': dropped}, f, indent=1)
    print(json.dumps({'candidates': len(cands), 'lexical_kept': len(kept), 'context_invariant': len(inv_ok),
                      'chosen_pattern': chosen_counts, 'pattern_sizes_top': patterns.most_common(6),
                      'pool': len(pool), 'sha256': sha}, indent=1))


if __name__ == '__main__':
    main()
