"""Shared arithmetic for the offline checks and figures. No run files or external packages."""
from collections import Counter
import json
import math
from statistics import mean, stdev

CONTRASTS = {"closure": "XU", "wiring": "XL", "vocabulary": "LU", "brevity": "PU"}
T975 = {7: 2.364624251592785, 19: 2.093024054408263}
ARMS = "ULXP"


def require(ok, where):
    if not ok:
        raise ValueError(where)


def close(actual, reference, where):
    require(math.isclose(actual, reference, rel_tol=0, abs_tol=1e-8),
            f"{where} differs, got {actual} vs {reference}")


def read_json(path):
    return json.loads(path.read_bytes())


def count(rate, n):
    value = round(rate * n)
    require(0 <= value <= n, "invalid rate")
    close(value / n, rate, "rate does not recover an integer count")
    return value


def interval(x):
    m = mean(x)
    delta = T975[len(x) - 1] * stdev(x) / math.sqrt(len(x))
    return m, m - delta, m + delta


def flip_p(counts):
    # Count all sign patterns, including ties, without enumerating the full matrix.
    mass = Counter({0: 1})
    for x in counts:
        nxt = Counter()
        for total, n in mass.items():
            nxt[total + x] += n
            nxt[total - x] += n
        mass = nxt
    threshold = abs(sum(counts))
    return sum(n for t, n in mass.items() if abs(t) >= threshold) / (2 ** len(counts))
