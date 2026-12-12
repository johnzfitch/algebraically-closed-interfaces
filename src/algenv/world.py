"""A seed's world: invented names, atomic-only primitives, nested junction graphs, hidden inputs.

Everything is derived from (study, seed) through numpy SeedSequence children, one per purpose, so adding a
purpose never changes the draws of the others.

Graphs. Among the 27 composed primitives, the dense graph is an exactly 20-regular directed graph with no
self-loops. It is decomposed into 20 perfect matchings (each a fixed-point-free permutation), and the sparse
graph is the union of 7 of them, so sparse is exactly 7-regular and a subgraph of dense.
v5 adds the low levels k2 and k3: the first 2 and 3 matchings of the same random order, so
k2 < k3 < sparse < dense are nested and the sparse and dense graphs are unchanged.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .primitives import KEYS, N_PRIMITIVES

N_ATOMIC_ONLY = 3
COVERAGE_K = {'k2': 2, 'k3': 3, 'sparse': 7, 'dense': 20}
N_HIDDEN_INPUTS = 16

_PURPOSES = ('names', 'atomic', 'graph', 'decompose', 'inputs', 'data_sparse', 'data_dense', 'phrasing_probe')


def _purpose_rng(study: str, seed: int, purpose: str) -> np.random.Generator:
    salt = int.from_bytes(hashlib.sha256(f'{study}|{purpose}'.encode()).digest()[:8], 'little')
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([salt, seed])))


def random_regular_digraph(n: int, k: int, rng: np.random.Generator, swaps_per_edge: int = 50) -> set[tuple[int, int]]:
    """An exactly k-regular directed graph on n nodes without self-loops, randomised by degree-preserving swaps."""
    assert 0 < k < n
    edges = [(i, (i + d) % n) for i in range(n) for d in range(1, k + 1)]
    eset = set(edges)
    m = len(edges)
    target = swaps_per_edge * m
    done = tries = 0
    while done < target and tries < 50 * target:
        tries += 1
        i, j = rng.integers(m), rng.integers(m)
        (a, b), (c, d) = edges[i], edges[j]
        if a == c or b == d or a == d or c == b:
            continue
        if (a, d) in eset or (c, b) in eset:
            continue
        eset.discard((a, b)); eset.discard((c, d))
        eset.add((a, d)); eset.add((c, b))
        edges[i], edges[j] = (a, d), (c, b)
        done += 1
    _check_regular(eset, n, k)
    return eset


def _check_regular(eset, n, k):
    outd = [0] * n
    ind = [0] * n
    for a, b in eset:
        assert a != b, 'self-loop'
        outd[a] += 1
        ind[b] += 1
    assert all(d == k for d in outd) and all(d == k for d in ind), (outd, ind)


def _perfect_matching(adj: dict[int, list[int]], n: int, rng: np.random.Generator) -> dict[int, int]:
    """Kuhn's augmenting-path matching on the bipartite (out-copy, in-copy) graph, randomised order."""
    match_in: dict[int, int] = {}

    def try_assign(u, seen):
        nbrs = list(adj[u])
        rng.shuffle(nbrs)
        for v in nbrs:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_in or try_assign(match_in[v], seen):
                match_in[v] = u
                return True
        return False

    order = list(range(n))
    rng.shuffle(order)
    for u in order:
        if not try_assign(u, set()):
            raise RuntimeError('no perfect matching (graph not regular?)')
    return {u: v for v, u in match_in.items()}


def decompose_into_matchings(eset: set[tuple[int, int]], n: int, rng: np.random.Generator) -> list[list[tuple[int, int]]]:
    """Split a k-regular digraph into k perfect matchings (Koenig's theorem guarantees they exist)."""
    remaining = set(eset)
    out = []
    while remaining:
        adj = {u: [] for u in range(n)}
        for a, b in remaining:
            adj[a].append(b)
        m = _perfect_matching(adj, n, rng)
        pairs = sorted(m.items())
        out.append(pairs)
        remaining -= set(pairs)
    return out


@dataclass
class World:
    study: str
    seed: int
    prim_names: list[str]                 # surface name of primitive id i
    in_fields: list[str]                  # bespoke input field of primitive i (L, X)
    out_fields: list[str]                 # bespoke output field of primitive i (L, X)
    shared_in: str                        # U's shared input field
    shared_out: str                       # U's shared output field
    atomic_only: list[int]                # primitive ids trained at depth 1 only
    composed: list[int]                   # the other 27 primitive ids
    trained_pairs: dict[str, list[list[int]]]   # coverage -> list of [a, b] primitive-id pairs
    hidden_inputs: list[list[int]]
    name_pool_sha256: str
    meta: dict = field(default_factory=dict)

    # ---- derived helpers -------------------------------------------------
    def trained(self, coverage: str) -> set[tuple[int, int]]:
        return {tuple(p) for p in self.trained_pairs[coverage]}

    def heldout(self, coverage: str) -> set[tuple[int, int]]:
        t = self.trained(coverage)
        return {(a, b) for a in self.composed for b in self.composed if a != b and (a, b) not in t}

    def all_names(self) -> list[str]:
        return self.prim_names + self.in_fields + self.out_fields + [self.shared_in, self.shared_out]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s: str) -> 'World':
        return World(**json.loads(s))


def make_world(study: str, seed: int, name_pool: list[str], name_pool_sha256: str) -> World:
    n_names = 3 * N_PRIMITIVES + 2
    if len(name_pool) < n_names:
        raise ValueError(f'name pool has {len(name_pool)} names, need {n_names}')
    rng = _purpose_rng(study, seed, 'names')
    picked = [name_pool[i] for i in rng.permutation(len(name_pool))[:n_names]]
    prim_names = picked[:N_PRIMITIVES]
    in_fields = picked[N_PRIMITIVES:2 * N_PRIMITIVES]
    out_fields = picked[2 * N_PRIMITIVES:3 * N_PRIMITIVES]
    shared_in, shared_out = picked[3 * N_PRIMITIVES:]

    rng = _purpose_rng(study, seed, 'atomic')
    atomic_only = sorted(int(i) for i in rng.choice(N_PRIMITIVES, size=N_ATOMIC_ONLY, replace=False))
    composed = [i for i in range(N_PRIMITIVES) if i not in atomic_only]
    nc = len(composed)

    rng = _purpose_rng(study, seed, 'graph')
    dense_local = random_regular_digraph(nc, COVERAGE_K['dense'], rng)
    rng = _purpose_rng(study, seed, 'decompose')
    matchings = decompose_into_matchings(dense_local, nc, rng)
    assert len(matchings) == COVERAGE_K['dense']
    order = rng.permutation(len(matchings))
    sparse_local = set()
    for idx in order[:COVERAGE_K['sparse']]:
        sparse_local |= set(matchings[idx])
    _check_regular(sparse_local, nc, COVERAGE_K['sparse'])
    assert sparse_local <= dense_local
    low = {}
    for name in ('k2', 'k3'):
        es = set()
        for idx in order[:COVERAGE_K[name]]:
            es |= set(matchings[idx])
        _check_regular(es, nc, COVERAGE_K[name])
        assert es <= sparse_local
        low[name] = es
    assert low['k2'] <= low['k3']

    def to_global(es):
        return sorted([composed[a], composed[b]] for a, b in es)

    rng = _purpose_rng(study, seed, 'inputs')
    hidden = []
    for _ in range(N_HIDDEN_INPUTS):
        length = int(rng.integers(5, 9))
        hidden.append([int(v) for v in rng.integers(-9, 10, size=length)])

    return World(
        study=study, seed=seed, prim_names=prim_names, in_fields=in_fields, out_fields=out_fields,
        shared_in=shared_in, shared_out=shared_out, atomic_only=atomic_only, composed=composed,
        trained_pairs={'sparse': to_global(sparse_local), 'dense': to_global(dense_local),
                       'k2': to_global(low['k2']), 'k3': to_global(low['k3'])},
        hidden_inputs=hidden, name_pool_sha256=name_pool_sha256,
        meta={'prim_keys': list(KEYS), 'coverage_k': COVERAGE_K},
    )
