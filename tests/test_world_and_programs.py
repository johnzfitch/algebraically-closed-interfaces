"""Stage 0 checks of the generator, compilers, parser, interpreter and scorer (no tokenizers, no models)."""
import itertools
import random

import pytest

from algenv import data as D
from algenv.names import candidates
from algenv.primitives import PRIMITIVES, run
from algenv.programs import ARMS, classify, compile_program, execute, parse_program
from algenv.world import COVERAGE_K, make_world

POOL = [n for n in candidates() if n not in {'x'}][:400]


@pytest.fixture(scope='module', params=[0, 1, 7])
def world(request):
    return make_world('test', request.param, POOL, 'testpool')


def test_primitive_phrasings_unique_and_clean():
    phr = [s for p in PRIMITIVES for s in p.phrasings]
    assert len(phr) == len(set(phr)) == 90
    for s in phr:
        assert ',' not in s and ' then ' not in f' {s} ' and s == s.strip()
    assert len({p.key for p in PRIMITIVES}) == 30


def test_world_deterministic_and_distinct_names(world):
    again = make_world('test', world.seed, POOL, 'testpool')
    assert again.to_json() == world.to_json()
    names = world.all_names()
    assert len(names) == len(set(names)) == 92
    assert len(world.atomic_only) == 3 and len(world.composed) == 27


def test_graphs_regular_nested(world):
    for cov, k in COVERAGE_K.items():
        t = world.trained(cov)
        assert len(t) == 27 * k
        for a in world.composed:
            assert sum(1 for (x, _) in t if x == a) == k
            assert sum(1 for (_, y) in t if y == a) == k
        assert all(a != b and a in world.composed and b in world.composed for a, b in t)
    assert world.trained('sparse') <= world.trained('dense')
    assert len(world.heldout('sparse')) == 27 * 26 - 27 * 7
    assert len(world.heldout('dense')) == 27 * 26 - 27 * 20


@pytest.mark.parametrize('arm', ARMS)
def test_roundtrip_every_arm(world, arm):
    rng = random.Random(world.seed)
    for _ in range(400):
        d = rng.randint(1, 8)
        prog = [rng.randrange(30) for _ in range(d)]
        text = compile_program(world, prog, arm)
        assert text.startswith(' ') and '  ' not in text
        parsed = parse_program(text, arm)
        assert parsed.ok, (text, parsed)
        outs, err, _ = execute(text, world, arm, world.hidden_inputs)
        assert err is None
        assert outs == [run(prog, xs) for xs in world.hidden_inputs]
        assert classify(text, prog, world, arm, 'sparse')['exact']


def test_token_parity_whitespace_level(world):
    """U, L and X have the same number of whitespace tokens for every program."""
    rng = random.Random(3)
    for _ in range(200):
        prog = [rng.randrange(30) for _ in range(rng.randint(1, 8))]
        n = {arm: len(compile_program(world, prog, arm).split()) for arm in 'ULX'}
        assert n['U'] == n['L'] == n['X'], n


def test_example_format(world):
    w = world
    prog = [0, 1, 2]
    n = w.prim_names
    assert compile_program(w, prog, 'P') == f' {n[0]} | {n[1]} | {n[2]}'
    assert compile_program(w, prog, 'X') == (
        f' {n[0]} ( {w.in_fields[0]} : x ) ; {n[1]} ( {w.in_fields[1]} : @ . {w.out_fields[0]} ) ; '
        f'{n[2]} ( {w.in_fields[2]} : @ . {w.out_fields[1]} ) ; return @ . {w.out_fields[2]}')
    assert compile_program(w, prog, 'L') == (
        f' {n[0]} ( {w.in_fields[0]} : x ) . {w.out_fields[0]} ; {n[1]} ( {w.in_fields[1]} : @ ) . '
        f'{w.out_fields[1]} ; {n[2]} ( {w.in_fields[2]} : @ ) . {w.out_fields[2]} ; return @')
    assert compile_program(w, prog, 'U') == (
        f' {n[0]} ( {w.shared_in} : x ) ; {n[1]} ( {w.shared_in} : @ . {w.shared_out} ) ; '
        f'{n[2]} ( {w.shared_in} : @ . {w.shared_out} ) ; return @ . {w.shared_out}')


def test_classifier_catches_errors(world):
    w = world
    cov = 'sparse'
    trained = w.trained(cov)
    # a depth-3 chain whose second step has a trained predecessor other than the first step
    a, b = next(iter(sorted(trained)))
    c = next(y for (x, y) in sorted(trained) if x == b)
    prog = [a, b, c]
    good = compile_program(w, prog, 'X')
    # wrong previous-output field: use the output field of another trained predecessor of b
    other = next(x for (x, y) in sorted(trained) if y == b and x != a)
    bad = good.replace(f'@ . {w.out_fields[a]} )', f'@ . {w.out_fields[other]} )')
    r = classify(bad, prog, w, 'X', cov)
    assert not r['exact'] and r['first_error']['cls'] == 'wrong_prev_out_trained_pred' and r['first_error']['step'] == 1
    _, err, _ = execute(bad, w, 'X', w.hidden_inputs)
    assert err == 'bad_previous_field'
    # own output field instead of the previous one
    bad = good.replace(f'@ . {w.out_fields[a]} )', f'@ . {w.out_fields[b]} )')
    assert classify(bad, prog, w, 'X', cov)['first_error']['cls'] == 'wrong_prev_out_own'
    # swapped order
    swapped = compile_program(w, [b, a, c], 'X')
    assert classify(swapped, prog, w, 'X', cov)['first_error']['cls'] == 'wrong_order'
    # wrong length
    assert classify(compile_program(w, [a, b], 'X'), prog, w, 'X', cov)['first_error']['cls'] == 'wrong_length'
    # wrong return field
    bad = good.rsplit('.', 1)[0] + f'. {w.out_fields[a]}'
    assert classify(bad, prog, w, 'X', cov)['first_error']['cls'] == 'wrong_return_field'
    # unparseable
    assert classify(' garbage', prog, w, 'X', cov)['first_error']['cls'] == 'unparseable'
    # L: wrong own output field
    goodL = compile_program(w, prog, 'L')
    badL = goodL.replace(f') . {w.out_fields[b]}', f') . {w.out_fields[a]}')
    assert classify(badL, prog, w, 'L', cov)['first_error']['cls'] == 'wrong_own_out_field'
    # U: bespoke field where the shared one belongs
    goodU = compile_program(w, prog, 'U')
    badU = goodU.replace(f'( {w.shared_in} : @', f'( {w.in_fields[b]} : @', 1)
    assert classify(badU, prog, w, 'U', cov)['first_error']['cls'] == 'wrong_in_field'
    # wrong primitive in the pipe arm
    badP = compile_program(w, [a, c, c], 'P')
    assert classify(badP, prog, w, 'P', cov)['first_error']['cls'] == 'wrong_primitive'


@pytest.mark.parametrize('coverage', ['sparse', 'dense'])
def test_splits(world, coverage):
    tests = D.make_tests(world, coverage)
    train = D.make_train(world, coverage, 2000, tests)
    trained = world.trained(coverage)
    atomic = set(world.atomic_only)

    def pairs(prog):
        return list(zip(prog, prog[1:]))

    # training: only trained pairs, atomic-only primitives only at depth 1, no IID chain
    iid = {tuple(it['prog']) for it in tests['iid']}
    for it in train:
        assert all(p in trained for p in pairs(it['prog']))
        if it['depth'] > 1:
            assert not (set(it['prog']) & atomic)
        assert tuple(it['prog']) not in iid
    # exposure: every primitive occurs (nearly) equally often
    counts = {p: 0 for p in range(30)}
    for it in train:
        for p in it['prog']:
            counts[p] += 1
    comp_mean = sum(counts[p] for p in world.composed) / 27
    for p in atomic:
        assert abs(counts[p] - comp_mean) / comp_mean < 0.02, (counts[p], comp_mean)
    # every composed primitive within 25% of the mean (sampling noise at 2,000 examples)
    for p in world.composed:
        assert abs(counts[p] - comp_mean) / comp_mean < 0.25
    # test sets
    assert len(tests['atomic']) == 90
    assert len(tests['iid']) == 300 and len(iid) == 300
    for it in tests['iid']:
        assert it['depth'] == 3 and it['heldout_pos'] == [] and not it['atomic_pos']
    pos = [it['heldout_pos'] for it in tests['pair']]
    assert len(pos) == 300 and all(len(p) == 1 for p in pos)
    assert sum(p == [0] for p in pos) == 150 and sum(p == [1] for p in pos) == 150
    assert all(it['depth'] == 3 for it in tests['pair'])
    assert all(len(it['heldout_pos']) == 1 and it['depth'] == 2 for it in tests['pair_d2'])
    assert len(tests['atomic_only']) == 180
    for it in tests['atomic_only']:
        assert len(it['atomic_pos']) == 1
        others = [(a, b) for (a, b) in pairs(it['prog']) if a not in atomic and b not in atomic]
        assert all(p in trained for p in others)
    from collections import Counter
    assert set(Counter(it['atomic_ptype'] for it in tests['atomic_only']).values()) == {36}
    for it in tests['depth']:
        assert 4 <= it['depth'] <= 8 and it['heldout_pos'] == []
    for it in tests['depth_pair']:
        assert 4 <= it['depth'] <= 8 and len(it['heldout_pos']) == 1 and not it['atomic_pos']
    assert len(tests['depth']) == len(tests['depth_pair']) == 500
    # same latent items in every arm: targets present for all arms
    for it in tests['pair'][:20]:
        assert set(it['targets']) == set(ARMS)


def test_prompt_identical_across_arms(world):
    tests = D.make_tests(world, 'sparse')
    it = tests['pair'][0]
    assert it['prompt'].startswith('Task: ') and it['prompt'].endswith('.\nProgram:')
    assert it['prompt'].count(', then ') == 2
