"""Generate and save worlds, test sets and training sets.

    python scripts/make_data.py --seeds 900 901 --n-composed 2000 [--coverages sparse dense]

Layout (data/ is not in git; everything here is regenerable from the seed, name pool hash and source hash):
    data/<study>/seed<k>/world.json
    data/<study>/seed<k>/<coverage>/test_<split>.jsonl
    data/<study>/seed<k>/<coverage>/train_n<N>.jsonl
    data/<study>/seed<k>/manifest.json      sha256 of every file plus generator source hashes
Existing files are never overwritten with different content: a mismatch is an error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from algenv import data as D  # noqa: E402
from algenv.world import World, make_world  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_hashes():
    out = {}
    for rel in ('src/algenv/primitives.py', 'src/algenv/world.py', 'src/algenv/data.py', 'src/algenv/programs.py',
                'src/algenv/names.py', 'scripts/make_data.py', 'data/name_pool.json'):
        out[rel] = sha256_file(os.path.join(ROOT, rel))
    return out


def load_pool():
    with open(os.path.join(ROOT, 'data', 'name_pool.json'), encoding='utf-8') as f:
        pool = json.load(f)
    return pool['names'], pool['sha256']


def write_once(path, rows):
    """Write rows as JSONL; if the file exists it must be byte-identical to what would be written."""
    tmp = path + '.new'
    D.write_jsonl(tmp, rows)
    if os.path.exists(path):
        if sha256_file(path) != sha256_file(tmp):
            os.remove(tmp)
            raise RuntimeError(f'{path} exists with different content; generator changed? refusing to overwrite')
        os.remove(tmp)
    else:
        os.replace(tmp, path)


def seed_dir(study, seed):
    return os.path.join(ROOT, 'data', study, f'seed{seed}')


def build(study, seed, n_composed_list, coverages):
    names, pool_sha = load_pool()
    sd = seed_dir(study, seed)
    os.makedirs(sd, exist_ok=True)
    world = make_world(study, seed, names, pool_sha)
    wpath = os.path.join(sd, 'world.json')
    text = world.to_json()
    if os.path.exists(wpath):
        with open(wpath, encoding='utf-8') as f:
            old = f.read()
        if old != text:
            # v5 only adds coverage levels. Accept the change only if removing them gives the v4 file back;
            # keep the v4 file as world.v4.json (never overwritten) and write the superset.
            new = json.loads(text)
            v4 = json.loads(text)
            for k in ('k2', 'k3'):
                v4['trained_pairs'].pop(k, None)
                v4['meta']['coverage_k'].pop(k, None)
            if json.loads(old) != v4:
                raise RuntimeError(f'{wpath} differs from regenerated world beyond the added coverage levels')
            arch = os.path.join(sd, 'world.v4.json')
            if not os.path.exists(arch):
                os.replace(wpath, arch)
            with open(wpath + '.tmp', 'w', encoding='utf-8', newline='\n') as f:
                f.write(text)
            os.replace(wpath + '.tmp', wpath)
            assert json.loads(open(wpath, encoding='utf-8').read()) == new
    else:
        with open(wpath + '.tmp', 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        os.replace(wpath + '.tmp', wpath)
    for cov in coverages:
        cd = os.path.join(sd, cov)
        os.makedirs(cd, exist_ok=True)
        tests = D.make_tests(world, cov)
        for split, rows in tests.items():
            write_once(os.path.join(cd, f'test_{split}.jsonl'), rows)
        for n in n_composed_list:
            write_once(os.path.join(cd, f'train_n{n}.jsonl'), D.make_train(world, cov, n, tests))
    files = {}
    for dp, _, fs in os.walk(sd):
        for fn in fs:
            if fn == 'manifest.json':
                continue
            p = os.path.join(dp, fn)
            files[os.path.relpath(p, sd).replace(os.sep, '/')] = sha256_file(p)
    manifest = {'study': study, 'seed': seed, 'name_pool_sha256': pool_sha, 'sources': source_hashes(),
                'files': dict(sorted(files.items()))}
    with open(os.path.join(sd, 'manifest.json.tmp'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=1)
    os.replace(os.path.join(sd, 'manifest.json.tmp'), os.path.join(sd, 'manifest.json'))
    return world


def load_world(study, seed) -> World:
    with open(os.path.join(seed_dir(study, seed), 'world.json'), encoding='utf-8') as f:
        return World.from_json(f.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', default='exp1')
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--n-composed', type=int, nargs='+', default=[2000])
    ap.add_argument('--coverages', nargs='+', default=['k2', 'k3', 'sparse', 'dense'])
    a = ap.parse_args()
    for s in a.seeds:
        build(a.study, s, a.n_composed, a.coverages)
        print('seed', s, 'ok')


if __name__ == '__main__':
    main()
