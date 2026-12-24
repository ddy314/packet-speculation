from itertools import product

import numpy as np
import pytest

from src.grid import grid, reference, units
from src.race import TOTAL


def test_each_offset_has_exact_expectation():
    # All complete intervals in the original integer scale have equal length.
    for p in product(range(3), repeat=4):
        n = sum(p)
        if not n:
            continue
        for budget in (1, 2, 3, 17, TOTAL):
            a = np.stack(
                [
                    grid(np.asarray(p) / 2, None, budget, offset=(u << 1073))
                    for u in range(n)
                ]
            )
            assert (a.sum(1) == budget).all()
            assert a.sum(0).tolist() == [v * budget for v in p]


def test_extreme_exponents_and_last_bit_boundaries():
    rng = np.random.default_rng(1219)
    tiny = np.nextafter(0.0, 1.0)
    shapes = [
        [tiny, 0.0, tiny, tiny],
        [1.0, 1 / 3, 1 / 7, 1 / 12, 1.0, 2.0],
        [tiny, 1.0, 0.0, tiny],
        [1.0, 2.0**-64, 2.0**-65, 2.0**-63, tiny],
        [np.ldexp(1.0, j) for j in range(-1074, 2)],
    ]
    for j in range(40):
        shapes.append(np.ldexp(rng.random(77), rng.integers(-1074, 1, size=77)))
    for p in shapes:
        w = units(p)
        den = sum(w)
        for budget in [1, 7, 65535, TOTAL]:
            for shift in [
                0,
                1,
                den - 1,
                den // 2,
                den // 3,
                *[(-budget * sum(w[: i + 1])) % den for i in (0, 1, 2)],
            ]:
                a = grid(p, None, budget, offset=shift)
                b = reference(p, budget, None, shift)
                np.testing.assert_array_equal(a, b)
                assert int(a.sum()) == budget
                assert all(
                    abs(int(x) * den - c * budget) < den
                    for x, c in zip(a, w, strict=True)
                )


def test_large_vocabulary_and_invalid_weights():
    rng = np.random.default_rng(212)
    x = rng.lognormal(0, 7, 151936)
    x /= x.sum()
    a = grid(x, np.random.default_rng(3444))
    b = reference(x, TOTAL, np.random.default_rng(3444))
    np.testing.assert_array_equal(a, b)
    for bad in ([], [0, 0], [np.nan, 1], [np.inf], [-1.0, 1.0], [2.1], [[0, 1]]):
        with pytest.raises(ValueError):
            grid(bad, rng)


def test_randomized_boundaries_against_reference():
    r = np.random.default_rng(9021)
    for i in range(240):
        n = int(r.integers(1, 200))
        p = np.ldexp(r.random(n), r.integers(-1074, 2, size=n))
        if not p.any():
            p[0] = np.nextafter(0.0, 1.0)
        d = int(r.integers(1, 2**32))
        a = grid(p, np.random.default_rng(i), d)
        b = reference(p, d, np.random.default_rng(i))
        np.testing.assert_array_equal(a, b)
