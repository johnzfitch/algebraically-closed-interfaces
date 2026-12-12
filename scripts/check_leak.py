"""Check on the generated files (not the generator) that no held-out junction appears adjacent in training,
and report how many trained successors each primitive has, plus the longest target lengths per split."""
import collections
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from algenv.data import read_jsonl  # noqa: E402
from algenv.world import World  # noqa: E402

for seed in sys.argv[1:] or ['900']:
    sd = os.path.join(ROOT, 'data', 'exp1', f'seed{seed}')
    world = World.from_json(open(os.path.join(sd, 'world.json'), encoding='utf-8').read())
    for cov in ('k2', 'k3', 'sparse', 'dense'):
        d = os.path.join(sd, cov)
        train = read_jsonl(os.path.join(d, 'train_n2000.jsonl'))
        adj = collections.Counter((p[i], p[i + 1]) for it in train for p in [it['prog']] for i in range(len(p) - 1))
        held = set(map(tuple, world.heldout(cov)))
        trained = set(map(tuple, world.trained(cov)))
        leak = held & set(adj)
        untrained_in_train = set(adj) - trained
        test_pair = read_jsonl(os.path.join(d, 'test_pair.jsonl'))
        test_junctions = {(it['prog'][i], it['prog'][i + 1]) for it in test_pair for i in range(len(it['prog']) - 1)}
        test_new = test_junctions - set(adj)
        succ = collections.Counter(a for (a, b) in adj)
        maxlen = {}
        for fn in sorted(os.listdir(d)):
            if fn.startswith('test_'):
                rows = read_jsonl(os.path.join(d, fn))
                maxlen[fn] = max(len(it['targets']['X'].split()) for it in rows)
        print(json.dumps({'seed': seed, 'cov': cov, 'n_train': len(train), 'distinct_train_junctions': len(adj),
                          'heldout_in_train': len(leak), 'train_junctions_not_in_trained_set': len(untrained_in_train),
                          'test_pair_junctions_unseen_in_train': len(test_new),
                          'successors_per_prim_min_max': [min(succ.values()), max(succ.values())],
                          'min_train_count_of_a_junction': min(adj.values()),
                          'max_words_X_target': maxlen}))
