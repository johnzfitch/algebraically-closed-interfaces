"""Compile latent programs into the four arms, parse model output back, execute it, classify failures.

A latent program is a tuple of primitive ids. Every target text starts with a space, and every token of the
syntax is space-separated, so each name is always preceded by a space (see PLAN.md, tokenization rules).

    P  pipe               " zor | mep | vuk"
    U  uniform            " zor ( kiv : x ) ; mep ( kiv : @ . tul ) ; vuk ( kiv : @ . tul ) ; return @ . tul"
    L  bespoke, local     " zor ( kiv : x ) . tul ; mep ( dap : @ ) . fos ; vuk ( jeb : @ ) . wuf ; return @"
    X  bespoke, crossing  " zor ( kiv : x ) ; mep ( dap : @ . tul ) ; vuk ( jeb : @ . fos ) ; return @ . wuf"
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

from .primitives import PRIMITIVES
from .world import World

ARMS = ('P', 'U', 'L', 'X')
SEP = ';'


# ---------------------------------------------------------------------------- compile
def compile_program(world: World, prog, arm: str) -> str:
    names = [world.prim_names[p] for p in prog]
    if arm == 'P':
        return ' ' + ' | '.join(names)
    stmts = []
    for i, p in enumerate(prog):
        if arm == 'U':
            fin, prev_out = world.shared_in, world.shared_out
        else:
            fin = world.in_fields[p]
            prev_out = world.out_fields[prog[i - 1]] if i > 0 else None
        if arm in ('U', 'X'):
            arg = 'x' if i == 0 else f'@ . {prev_out}'
            stmts.append(f'{names[i]} ( {fin} : {arg} )')
        elif arm == 'L':
            arg = 'x' if i == 0 else '@'
            stmts.append(f'{names[i]} ( {fin} : {arg} ) . {world.out_fields[p]}')
        else:
            raise ValueError(arm)
    if arm == 'U':
        stmts.append(f'return @ . {world.shared_out}')
    elif arm == 'X':
        stmts.append(f'return @ . {world.out_fields[prog[-1]]}')
    else:
        stmts.append('return @')
    return ' ' + f' {SEP} '.join(stmts)


# ---------------------------------------------------------------------------- parse
@dataclass
class Step:
    prim: str                       # surface name as written
    in_field: Optional[str] = None  # field inside the parentheses (U, L, X)
    ref: Optional[str] = None       # 'x' or '@'
    ref_field: Optional[str] = None # field read from @ (U, X), None for step 1 and for L
    out_field: Optional[str] = None # trailing '. f' after the call (L only)


@dataclass
class Parsed:
    ok: bool
    steps: list = field(default_factory=list)
    return_field: Optional[str] = None   # U, X: field after 'return @ .'; L: None
    error: Optional[str] = None          # parse error description
    error_stmt: Optional[int] = None     # statement index of the parse error

    def to_dict(self):
        d = asdict(self)
        return d


def parse_program(text: str, arm: str) -> Parsed:
    toks = text.split()
    if arm == 'P':
        if not toks:
            return Parsed(False, error='empty')
        segs, cur = [], []
        for t in toks:
            if t == '|':
                segs.append(cur); cur = []
            else:
                cur.append(t)
        segs.append(cur)
        steps = []
        for i, s in enumerate(segs):
            if len(s) != 1:
                return Parsed(False, steps=steps, error=f'segment {i} has {len(s)} tokens', error_stmt=i)
            steps.append(Step(prim=s[0]))
        return Parsed(True, steps=steps)

    stmts, cur = [], []
    for t in toks:
        if t == SEP:
            stmts.append(cur); cur = []
        else:
            cur.append(t)
    stmts.append(cur)
    if len(stmts) < 2:
        return Parsed(False, error='no return statement', error_stmt=0)
    *calls, ret = stmts
    steps = []
    for i, s in enumerate(calls):
        st = _parse_call(s, arm, first=(i == 0))
        if st is None:
            return Parsed(False, steps=steps, error=f'bad call statement {s!r}', error_stmt=i)
        steps.append(st)
    if arm in ('U', 'X'):
        if len(ret) == 4 and ret[0] == 'return' and ret[1] == '@' and ret[2] == '.':
            return Parsed(True, steps=steps, return_field=ret[3])
    elif arm == 'L':
        if ret == ['return', '@']:
            return Parsed(True, steps=steps)
    return Parsed(False, steps=steps, error=f'bad return statement {ret!r}', error_stmt=len(calls))


def _parse_call(s, arm, first):
    # U/X first: N ( F : x )         U/X later: N ( F : @ . G )
    # L first:   N ( F : x ) . G     L later:   N ( F : @ ) . G
    if len(s) < 6 or s[1] != '(' or s[3] != ':' or s[0] in ('return', '@', 'x'):
        return None
    name, fin = s[0], s[2]
    rest = s[4:]
    if arm in ('U', 'X'):
        if rest == ['x', ')']:
            return Step(prim=name, in_field=fin, ref='x')
        if len(rest) == 4 and rest[0] == '@' and rest[1] == '.' and rest[3] == ')':
            return Step(prim=name, in_field=fin, ref='@', ref_field=rest[2])
        return None
    if arm == 'L':
        if len(rest) == 4 and rest[0] in ('x', '@') and rest[1] == ')' and rest[2] == '.':
            return Step(prim=name, in_field=fin, ref=rest[0], out_field=rest[3])
        return None
    raise ValueError(arm)


# ---------------------------------------------------------------------------- interfaces and execution
class InterfaceError(Exception):
    def __init__(self, kind, step):
        super().__init__(f'{kind} at step {step}')
        self.kind, self.step = kind, step


def _lookup(world: World):
    return {n: i for i, n in enumerate(world.prim_names)}


def resolve(parsed: Parsed, world: World, arm: str) -> list[int]:
    """Check a parsed program against the arm's interface; return primitive ids or raise InterfaceError.

    This is the interpreter's static part: unknown primitive, wrong input-parameter name, wrong reference,
    reading a field the previous result does not have, wrong field on the result object.
    """
    if not parsed.ok:
        raise InterfaceError('unparseable', parsed.error_stmt)
    by_name = _lookup(world)
    ids = []
    for i, st in enumerate(parsed.steps):
        if st.prim not in by_name:
            raise InterfaceError('unknown_primitive', i)
        p = by_name[st.prim]
        if arm != 'P':
            want_in = world.shared_in if arm == 'U' else world.in_fields[p]
            if st.in_field != want_in:
                raise InterfaceError('bad_input_field', i)
            if st.ref != ('x' if i == 0 else '@'):
                raise InterfaceError('bad_reference', i)
            if arm in ('U', 'X') and i > 0:
                prev = ids[-1]
                have = world.shared_out if arm == 'U' else world.out_fields[prev]
                if st.ref_field != have:
                    raise InterfaceError('bad_previous_field', i)
            if arm == 'L' and st.out_field != world.out_fields[p]:
                raise InterfaceError('bad_output_field', i)
        ids.append(p)
    if arm in ('U', 'X'):
        have = world.shared_out if arm == 'U' else world.out_fields[ids[-1]]
        if parsed.return_field != have:
            raise InterfaceError('bad_return_field', len(ids))
    return ids


def execute(text: str, world: World, arm: str, inputs: list[list[int]]):
    """Run model output on inputs. Returns (outputs or None, error kind or None, error step or None)."""
    parsed = parse_program(text, arm)
    try:
        ids = resolve(parsed, world, arm)
    except InterfaceError as e:
        return None, e.kind, e.step
    outs = []
    for xs in inputs:
        v = list(xs)
        for p in ids:
            v = PRIMITIVES[p].fn(v)
        outs.append(v)
    return outs, None, None


# ---------------------------------------------------------------------------- scoring
def classify(text: str, prog, world: World, arm: str, coverage: str) -> dict:
    """Exact match plus every structural error, each located by step, and the first error.

    Classes: unparseable, wrong_length, wrong_order, wrong_primitive, wrong_in_field, wrong_reference,
    wrong_prev_out_trained_pred (the field of a trained predecessor of this step), wrong_prev_out_own
    (this step's own output field), wrong_prev_out_other, wrong_own_out_field (L), wrong_return_field.
    """
    target = compile_program(world, prog, arm)
    exact = text.split() == target.split()
    parsed = parse_program(text, arm)
    errors = []
    if exact:
        return {'exact': True, 'errors': [], 'first_error': None, 'parse_ok': True}
    if not parsed.ok:
        errors.append({'cls': 'unparseable', 'step': parsed.error_stmt, 'detail': parsed.error})
        return {'exact': False, 'errors': errors, 'first_error': errors[0], 'parse_ok': False}

    by_name = _lookup(world)
    pred_ids = [by_name.get(st.prim, -1) for st in parsed.steps]
    tgt = list(prog)
    if len(pred_ids) != len(tgt):
        errors.append({'cls': 'wrong_length', 'step': min(len(pred_ids), len(tgt)),
                       'detail': f'{len(pred_ids)} steps, want {len(tgt)}'})
    n = min(len(pred_ids), len(tgt))
    if pred_ids[:n] != tgt[:n] or len(pred_ids) != len(tgt):
        if len(pred_ids) == len(tgt) and sorted(pred_ids) == sorted(tgt):
            first = next(i for i in range(n) if pred_ids[i] != tgt[i])
            errors.append({'cls': 'wrong_order', 'step': first})
        else:
            for i in range(n):
                if pred_ids[i] != tgt[i]:
                    errors.append({'cls': 'wrong_primitive', 'step': i,
                                   'detail': {'pred': parsed.steps[i].prim, 'want': world.prim_names[tgt[i]]}})
    if arm != 'P':
        trained = world.trained(coverage)
        for i in range(n):
            st, p = parsed.steps[i], tgt[i]
            want_in = world.shared_in if arm == 'U' else world.in_fields[p]
            if st.in_field != want_in:
                errors.append({'cls': 'wrong_in_field', 'step': i, 'detail': {'pred': st.in_field, 'want': want_in}})
            if st.ref != ('x' if i == 0 else '@'):
                errors.append({'cls': 'wrong_reference', 'step': i, 'detail': {'pred': st.ref}})
            if arm in ('U', 'X') and i > 0:
                want = world.shared_out if arm == 'U' else world.out_fields[tgt[i - 1]]
                f = st.ref_field
                if f != want:
                    errors.append({'cls': _prev_out_class(f, p, tgt[i - 1], world, arm, trained), 'step': i,
                                   'detail': {'pred': f, 'want': want}})
            if arm == 'L' and st.out_field != world.out_fields[p]:
                errors.append({'cls': 'wrong_own_out_field', 'step': i,
                               'detail': {'pred': st.out_field, 'want': world.out_fields[p]}})
        if arm in ('U', 'X') and len(pred_ids) == len(tgt):
            want = world.shared_out if arm == 'U' else world.out_fields[tgt[-1]]
            if parsed.return_field != want:
                errors.append({'cls': 'wrong_return_field', 'step': len(tgt),
                               'detail': {'pred': parsed.return_field, 'want': want}})
    errors.sort(key=lambda e: (e['step'] if e['step'] is not None else 1 << 30))
    return {'exact': False, 'errors': errors, 'first_error': errors[0] if errors else
            {'cls': 'other', 'step': None}, 'parse_ok': True}


def _prev_out_class(f, p, prev, world, arm, trained):
    if arm == 'U':
        return 'wrong_prev_out_other'
    if f == world.out_fields[p]:
        return 'wrong_prev_out_own'
    preds = {a for (a, b) in trained if b == p and a != prev}
    if f in {world.out_fields[a] for a in preds}:
        return 'wrong_prev_out_trained_pred'
    return 'wrong_prev_out_other'
