from fractions import Fraction as F
from itertools import product
from math import prod

import numpy as np

from scripts.round_audit import run
from src.protocol import head


def test_two_objectives_disagree_with_positive_laws():
    d = run(F(1, 100))
    assert d["distribution"]["full"] == {
        6: F(147, 200),
        9: F(5047, 20000),
        10: F(253, 20000),
    }
    assert d["distribution"]["short"] == {
        5: F(49, 100),
        6: F(49, 5000),
        9: F(2501, 5000),
    }
    assert d["expected_calls"][9] == {"full": F(547, 200), "short": F(149, 50)}


def test_top_k_with_ties():
    rng = np.random.default_rng(79)
    for n in (1, 2, 33, 1024, 152064):
        for maxv in (1, 11, 2**32):
            p = rng.integers(maxv, size=n, dtype=np.uint32)
            sorted_ids = np.argsort(~p, kind="stable")
            for k in (0, 1, 2, 7, 16, 256):
                assert head(p, k) == sorted_ids[:k].tolist()


def test_stability_on_exact_trees():
    def accepted(p, q, l):
        value = F(0)
        for k in range(1, l + 1):
            for y in product((0, 1), repeat=k):
                laws = [(p[y[:i]][a], q[y[:i]][a]) for i, a in enumerate(y)]
                value += min(
                    prod(r if i < j else u for i, (u, r) in enumerate(laws))
                    for j in range(k + 1)
                )
        return value

    rng = np.random.default_rng(7071)
    for _ in range(64):
        p, q, p2, q2 = {}, {}, {}, {}
        l = 4
        for j in range(l):
            for h in product((0, 1), repeat=j):
                for x, y, a in ((p, p2, 1), (q, q2, 3)):
                    r = int(rng.integers(21))
                    r2 = max(0, min(20, r + int(rng.integers(-a, a + 1))))
                    x[h] = (F(r, 20), 1 - F(r, 20))
                    y[h] = (F(r2, 20), 1 - F(r2, 20))
        for i in range(1, l + 1):
            v = accepted(p, q, i)
            b = F(i * (i + 1), 40)
            assert abs(v - accepted(p2, q, i)) <= b
            assert abs(v - accepted(p, q2, i)) <= 3 * b
            assert abs(v - accepted(p2, q2, i)) <= 4 * b
