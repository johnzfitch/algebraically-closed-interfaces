"""Training and test items for one world and coverage level. Items are arm-independent latent programs.

Item fields: id, split, depth, prog (primitive ids), phr (phrasing index per step), prompt, heldout_pos
(junction indices j meaning the pair (prog[j], prog[j+1]) is held out), atomic_pos (step indices of
atomic-only primitives), targets (arm -> target text).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .primitives import PRIMITIVES
from .programs import ARMS, compile_program
from .world import World, _purpose_rng

DEPTH_MIX = {1: 0.10, 2: 0.30, 3: 0.60}
TEST_SIZES = {
    'atomic': None,          # every primitive x phrasing (90)
    'iid': 300,
    'pair': 300,             # depth 3, half with the held-out pair at junction 0, half at junction 1
    'pair_d2': 150,
    'atomic_only': 180,      # 5 position types x 36
    'depth': 100,            # per depth 4..8
    'depth_pair': 100,       # per depth 4..8
}
DEEP = (4, 5, 6, 7, 8)


def prompt_text(prog, phr) -> str:
    steps = [PRIMITIVES[p].phrasings[k] for p, k in zip(prog, phr)]
    return 'Task: ' + ', then '.join(steps) + '.\nProgram:'


@dataclass
class Graph:
    trained: set
    heldout: set
    succ: dict
    pred: dict
    composed: list


def graph(world: World, coverage: str) -> Graph:
    t = world.trained(coverage)
    succ = {a: sorted(b for (x, b) in t if x == a) for a in world.composed}
    pred = {b: sorted(a for (a, y) in t if y == b) for b in world.composed}
    return Graph(t, world.heldout(coverage), succ, pred, list(world.composed))


def depth3_trained_chains(g: Graph) -> list[tuple[int, int, int]]:
    return [(a, b, c) for a in g.composed for b in g.succ[a] for c in g.succ[b]]


def _item(world, iid, split, prog, phr, g: Graph):
    prog = [int(p) for p in prog]
    heldout_pos = [j for j in range(len(prog) - 1) if (prog[j], prog[j + 1]) not in g.trained]
    atomic_pos = [i for i, p in enumerate(prog) if p in world.atomic_only]
    return {
        'id': iid, 'split': split, 'depth': len(prog), 'prog': prog, 'phr': [int(k) for k in phr],
        'prompt': prompt_text(prog, phr), 'heldout_pos': heldout_pos, 'atomic_pos': atomic_pos,
        'targets': {arm: compile_program(world, prog, arm) for arm in ARMS},
    }


def _phr(rng, d):
    return [int(k) for k in rng.integers(0, 3, size=d)]


def make_tests(world: World, coverage: str) -> dict[str, list[dict]]:
    """Test sets. The IID chains are returned so training can exclude them."""
    rng = _purpose_rng(world.study, world.seed, f'tests_{coverage}')
    g = graph(world, coverage)
    out = {}

    out['atomic'] = [_item(world, f'atomic-{p:02d}-{k}', 'atomic', [p], [k], g)
                     for p in range(len(PRIMITIVES)) for k in range(3)]

    chains = depth3_trained_chains(g)
    if len(chains) >= 4 * TEST_SIZES['iid']:
        # sparse and dense: 300 distinct chains (unchanged from v4)
        pick = rng.choice(len(chains), size=TEST_SIZES['iid'], replace=False)
        out['iid'] = [_item(world, f'iid-{i:04d}', 'iid', chains[j], _phr(rng, 3), g) for i, j in enumerate(pick)]
    else:
        # low coverage (k2: 108 chains, k3: 243): hold out a quarter of the chains, then 300 items over them
        # with random phrasings, each chain used as evenly as possible; training excludes these chains
        # Phrasings are drawn without replacement within a chain (27 combinations), so no prompt repeats.
        # The effective sample is the number of chains (k2: 27, k3: 60), not 300; analyses cluster by chain.
        n_ch = len(chains) // 4
        held_ch = [chains[j] for j in rng.choice(len(chains), size=n_ch, replace=False)]
        combos = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]
        perms = [rng.permutation(len(combos)) for _ in range(n_ch)]
        rows = []
        for i in range(TEST_SIZES['iid']):
            k, r = i % n_ch, i // n_ch
            rows.append((held_ch[k], list(combos[perms[k][r]])))
        out['iid'] = [_item(world, f'iid-{i:04d}', 'iid', ch, ph, g) for i, (ch, ph) in enumerate(rows)]

    held = sorted(g.heldout)
    # pair, depth 3: chains with exactly one held-out junction, half at each junction position
    items = []
    n_half = TEST_SIZES['pair'] // 2
    c0 = [(a, b, c) for (a, b) in held for c in g.succ[b]]                 # held-out at junction 0
    c1 = [(a, b, c) for (b, c) in held for a in g.pred[b]]                 # held-out at junction 1
    for pos, pool in ((0, c0), (1, c1)):
        sel = rng.choice(len(pool), size=n_half, replace=False)
        for j in sel:
            items.append(pool[j])
    rng.shuffle(items)
    out['pair'] = [_item(world, f'pair-{i:04d}', 'pair', ch, _phr(rng, 3), g) for i, ch in enumerate(items)]

    sel = rng.choice(len(held), size=min(TEST_SIZES['pair_d2'], len(held)), replace=False)
    out['pair_d2'] = [_item(world, f'paird2-{i:04d}', 'pair_d2', held[j], _phr(rng, 2), g)
                      for i, j in enumerate(sel)]

    # atomic-only: one atomic-only primitive, balanced over 5 position types; other junction trained
    items = []
    per = TEST_SIZES['atomic_only'] // 5
    comp = g.composed
    trained_list = sorted(g.trained)
    for ptype in ('d2p0', 'd2p1', 'd3p0', 'd3p1', 'd3p2'):
        for _ in range(per):
            c = int(rng.choice(world.atomic_only))
            if ptype == 'd2p0':
                ch = (c, int(rng.choice(comp)))
            elif ptype == 'd2p1':
                ch = (int(rng.choice(comp)), c)
            elif ptype == 'd3p0':
                a, b = trained_list[rng.integers(len(trained_list))]
                ch = (c, a, b)
            elif ptype == 'd3p1':
                ch = (int(rng.choice(comp)), c, int(rng.choice(comp)))
            else:
                a, b = trained_list[rng.integers(len(trained_list))]
                ch = (a, b, c)
            items.append((ptype, ch))
    out['atomic_only'] = [dict(_item(world, f'atomonly-{i:04d}', 'atomic_only', ch, _phr(rng, len(ch)), g),
                               atomic_ptype=pt) for i, (pt, ch) in enumerate(items)]

    # depth 4..8 on trained junctions: uniform random walks (uniform over walks in a regular graph)
    items = []
    for d in DEEP:
        for _ in range(TEST_SIZES['depth']):
            ch = [int(rng.choice(comp))]
            while len(ch) < d:
                ch.append(int(rng.choice(g.succ[ch[-1]])))
            items.append(ch)
    out['depth'] = [_item(world, f'depth-{i:04d}', 'depth', ch, _phr(rng, len(ch)), g) for i, ch in enumerate(items)]

    # depth 4..8 with exactly one held-out junction at a uniform position
    items = []
    for d in DEEP:
        for _ in range(TEST_SIZES['depth_pair']):
            j = int(rng.integers(0, d - 1))
            a, b = held[rng.integers(len(held))]
            left, right = [a], [b]
            while len(left) < j + 1:
                left.insert(0, int(rng.choice(g.pred[left[0]])))
            while len(left) + len(right) < d:
                right.append(int(rng.choice(g.succ[right[-1]])))
            items.append(left + right)
    out['depth_pair'] = [_item(world, f'depthpair-{i:04d}', 'depth_pair', ch, _phr(rng, len(ch)), g)
                         for i, ch in enumerate(items)]
    return out


def make_train(world: World, coverage: str, n_composed: int, tests: dict) -> list[dict]:
    """Training items: depth mix over composed primitives on trained pairs, plus the atomic-only top-up.

    The top-up gives each atomic-only primitive as many occurrences as a composed primitive gets in
    expectation: n_composed * (0.1*1 + 0.3*2 + 0.6*3) / 27.
    """
    rng = _purpose_rng(world.study, world.seed, f'train_{coverage}_{n_composed}')
    g = graph(world, coverage)
    iid_chains = {tuple(it['prog']) for it in tests['iid']}
    chains3 = [c for c in depth3_trained_chains(g) if c not in iid_chains]
    pairs = sorted(g.trained)
    comp = g.composed
    n1 = round(n_composed * DEPTH_MIX[1])
    n2 = round(n_composed * DEPTH_MIX[2])
    n3 = n_composed - n1 - n2
    progs = []
    progs += [[int(rng.choice(comp))] for _ in range(n1)]
    progs += [list(pairs[j]) for j in rng.integers(0, len(pairs), size=n2)]
    progs += [list(chains3[j]) for j in rng.integers(0, len(chains3), size=n3)]
    occ = sum(DEPTH_MIX[d] * d for d in DEPTH_MIX) * n_composed / len(comp)
    n_top = int(round(occ))
    for c in world.atomic_only:
        for r in range(n_top):
            progs.append([c])
    phrs = []
    for prog in progs:
        if len(prog) == 1 and prog[0] in world.atomic_only:
            phrs.append(None)   # filled below so phrasings are exactly balanced
        else:
            phrs.append(_phr(rng, len(prog)))
    counters = {c: 0 for c in world.atomic_only}
    for i, prog in enumerate(progs):
        if phrs[i] is None:
            c = prog[0]
            phrs[i] = [counters[c] % 3]
            counters[c] += 1
    order = rng.permutation(len(progs))
    return [_item(world, f'train-{i:05d}', 'train', progs[j], phrs[j], g) for i, j in enumerate(order)]


def write_jsonl(path, rows):
    import os
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
