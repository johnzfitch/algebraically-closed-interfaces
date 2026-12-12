"""Loader for the exploratory tables written by explore_build.py (post hoc analysis; read-only)."""
import glob
import json
import os

import numpy as np
import pandas as pd

SPLITS = ['atomic', 'iid', 'pair', 'pair_d2', 'atomic_only', 'depth', 'depth_pair']
ARMS = ['U', 'L', 'X', 'P']
KEYS = ['inc', 'dec', 'double', 'negate', 'square', 'halve', 'mod3', 'abs', 'reverse', 'sort_asc', 'sort_desc',
        'rotl', 'rotr', 'swap_ends', 'swap_pairs', 'cumsum', 'cummax', 'add_index', 'diff_prev', 'sub_from_max',
        'drop_first', 'drop_last', 'take3', 'last3', 'even_pos', 'keep_even', 'keep_pos', 'dedupe', 'dup_each',
        'append_len']


def steps(d, final_only=False):
    out = []
    for f in sorted(glob.glob(os.path.join(d, 'steps_*_seed*.npz'))):
        arm, seed = os.path.basename(f)[6:-4].split('_seed')
        z = np.load(f)
        df = pd.DataFrame(z['data'], columns=[str(c) for c in z['cols']])
        if final_only:
            df = df[df.step == df.step.max()]
        df['arm'], df['seed'] = arm, int(seed)
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    for c in ['step', 'split', 'k', 'i', 'depth', 'tgt', 'prev', 'junction', 'atomic_here', 'phr', 'top1_prim',
              'comp_id', 'comp_bound', 'other_id', 'item_exact', 'gen_ok_here', 'gen_here']:
        df[c] = df[c].astype(int)
    df['split'] = df['split'].map(lambda i: SPLITS[i])
    return df


def items(d, step=None):
    out = []
    for f in sorted(glob.glob(os.path.join(d, 'items_*_seed*.jsonl'))):
        arm, seed = os.path.basename(f)[6:-6].split('_seed')
        for l in open(f, encoding='utf-8'):
            r = json.loads(l)
            if step is None or r['step'] == step:
                r['arm'], r['seed'] = arm, int(seed)
                out.append(r)
    return pd.DataFrame(out)


def per_seed(df, value, by='arm'):
    """Mean of `value` per (by, seed), then a table of seeds with the mean over seeds."""
    t = df.groupby([by, 'seed'])[value].mean().unstack('seed')
    t['mean'] = t.mean(1)
    return t
