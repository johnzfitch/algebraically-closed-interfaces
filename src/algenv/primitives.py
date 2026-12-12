"""The 30 primitives: pure list-to-list functions, each with three English phrasings.

Primitive identity is its key (a stable string). Invented surface names are assigned per seed in world.py.
Phrasings contain no commas and never the word "then", because steps are joined with ", then ".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Primitive:
    key: str
    group: str
    fn: Callable[[list[int]], list[int]]
    phrasings: tuple[str, str, str]


def _halve(xs):
    return [x // 2 for x in xs]


def _swap_ends(xs):
    if len(xs) < 2:
        return list(xs)
    return [xs[-1]] + list(xs[1:-1]) + [xs[0]]


def _swap_pairs(xs):
    out = list(xs)
    for i in range(0, len(out) - 1, 2):
        out[i], out[i + 1] = out[i + 1], out[i]
    return out


def _cumsum(xs):
    out, s = [], 0
    for x in xs:
        s += x
        out.append(s)
    return out


def _cummax(xs):
    out, m = [], None
    for x in xs:
        m = x if m is None else max(m, x)
        out.append(m)
    return out


def _diff_prev(xs):
    return [x if i == 0 else x - xs[i - 1] for i, x in enumerate(xs)]


def _sub_from_max(xs):
    if not xs:
        return []
    m = max(xs)
    return [m - x for x in xs]


def _dedupe(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


PRIMITIVES: tuple[Primitive, ...] = (
    # element-wise maps (8)
    Primitive('inc', 'map', lambda xs: [x + 1 for x in xs],
              ('add one to each', 'increment every element', 'increase each number by one')),
    Primitive('dec', 'map', lambda xs: [x - 1 for x in xs],
              ('subtract one from each', 'decrement every element', 'decrease each number by one')),
    Primitive('double', 'map', lambda xs: [2 * x for x in xs],
              ('double each', 'multiply every element by two', 'make each number twice as large')),
    Primitive('negate', 'map', lambda xs: [-x for x in xs],
              ('negate each', 'flip the sign of every element', 'multiply each number by minus one')),
    Primitive('square', 'map', lambda xs: [x * x for x in xs],
              ('square each', 'raise every element to the power two', 'multiply each number by itself')),
    Primitive('halve', 'map', _halve,
              ('halve each rounding down', 'divide every element by two and floor it',
               'take half of each number rounded down')),
    Primitive('mod3', 'map', lambda xs: [x % 3 for x in xs],
              ('take each modulo three', 'replace every element by its remainder mod three',
               'reduce each number mod three')),
    Primitive('abs', 'map', lambda xs: [abs(x) for x in xs],
              ('take the absolute value of each', 'drop the sign of every element',
               'replace each number by its magnitude')),
    # reorderings (7)
    Primitive('reverse', 'order', lambda xs: list(reversed(xs)),
              ('reverse the list', 'put the elements in backwards order', 'flip the order of the items')),
    Primitive('sort_asc', 'order', lambda xs: sorted(xs),
              ('sort ascending', 'order the elements from smallest to largest',
               'arrange the items in increasing order')),
    Primitive('sort_desc', 'order', lambda xs: sorted(xs, reverse=True),
              ('sort descending', 'order the elements from largest to smallest',
               'arrange the items in decreasing order')),
    Primitive('rotl', 'order', lambda xs: list(xs[1:]) + list(xs[:1]),
              ('rotate left by one', 'move the first element to the end',
               'shift every item one place to the left with wraparound')),
    Primitive('rotr', 'order', lambda xs: list(xs[-1:]) + list(xs[:-1]),
              ('rotate right by one', 'move the last element to the front',
               'shift every item one place to the right with wraparound')),
    Primitive('swap_ends', 'order', _swap_ends,
              ('swap the first and last', 'exchange the first element with the last element',
               'trade places between the opening and closing items')),
    Primitive('swap_pairs', 'order', _swap_pairs,
              ('swap adjacent pairs', 'exchange each element with its neighbour two at a time',
               'flip every consecutive pair of items')),
    # positional and cumulative (5)
    Primitive('cumsum', 'cumulative', _cumsum,
              ('take the running sum', 'replace each element by the total so far', 'compute prefix sums')),
    Primitive('cummax', 'cumulative', _cummax,
              ('take the running maximum', 'replace each element by the largest value so far',
               'compute prefix maxima')),
    Primitive('add_index', 'cumulative', lambda xs: [x + i for i, x in enumerate(xs)],
              ('add its position to each', 'increase every element by its index',
               'add the zero based index to each number')),
    Primitive('diff_prev', 'cumulative', _diff_prev,
              ('take the difference from the previous element',
               'replace each element after the first by its change from the one before',
               'compute successive differences keeping the first item')),
    Primitive('sub_from_max', 'cumulative', _sub_from_max,
              ('subtract each from the maximum', 'replace every element by how far it is below the largest',
               'compute the gap from the top value for each number')),
    # slices (5)
    Primitive('drop_first', 'slice', lambda xs: list(xs[1:]),
              ('drop the first', 'remove the opening element', 'discard the leading item')),
    Primitive('drop_last', 'slice', lambda xs: list(xs[:-1]),
              ('drop the last', 'remove the closing element', 'discard the trailing item')),
    Primitive('take3', 'slice', lambda xs: list(xs[:3]),
              ('keep the first three', 'retain only the opening three elements',
               'truncate to the leading three items')),
    Primitive('last3', 'slice', lambda xs: list(xs[-3:]),
              ('keep the last three', 'retain only the closing three elements',
               'truncate to the trailing three items')),
    Primitive('even_pos', 'slice', lambda xs: list(xs[::2]),
              ('keep elements at even positions', 'retain every other element starting with the first',
               'drop the items at odd indices')),
    # filters (3)
    Primitive('keep_even', 'filter', lambda xs: [x for x in xs if x % 2 == 0],
              ('keep even numbers', 'remove every odd element', 'filter to the numbers divisible by two')),
    Primitive('keep_pos', 'filter', lambda xs: [x for x in xs if x > 0],
              ('keep positive numbers', 'remove every element that is zero or negative',
               'filter to the numbers above zero')),
    Primitive('dedupe', 'filter', _dedupe,
              ('remove duplicates', 'drop every repeated element keeping first occurrences',
               'make the items unique preserving order')),
    # growing (2)
    Primitive('dup_each', 'grow', lambda xs: [y for x in xs for y in (x, x)],
              ('repeat each element twice', 'write every element two times in a row',
               'duplicate each item in place')),
    Primitive('append_len', 'grow', lambda xs: list(xs) + [len(xs)],
              ('append the length', 'add the number of elements at the end',
               'put the item count after the last item')),
)

N_PRIMITIVES = len(PRIMITIVES)
KEYS = tuple(p.key for p in PRIMITIVES)
BY_KEY = {p.key: p for p in PRIMITIVES}


def run(keys_or_ids, xs: list[int]) -> list[int]:
    """Apply a chain of primitives (keys or integer ids) left to right."""
    out = list(xs)
    for k in keys_or_ids:
        p = PRIMITIVES[k] if isinstance(k, int) else BY_KEY[k]
        out = p.fn(out)
    return out
