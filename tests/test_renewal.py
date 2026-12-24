from functools import lru_cache

import numpy as np

from src.renewal import renew


def brute(d, g, w, L, n):
    @lru_cache(None)
    def rec(t, left, j):
        if t >= n:
            return 0.0
        # At a block boundary a call is paid. A bonus consumes one position.
        if not left:
            return rec(t + 1, L, 0)
        call = float(left == L)
        nxt = rec(t + 1, L, 0)
        if j < len(d):
            safe = w[t]
            used = d[j][t] - w[t]
            return (
                call
                + safe * rec(t + 1, left - 1, j)
                + used * rec(t + 1, left - 1, j + 1)
                + (1 - safe - used) * nxt
            )
        return call + g[t] * rec(t + 1, left - 1, j) + (1 - g[t]) * nxt

    return rec(0, L, 0)


def test_renewal_order_and_boundary():
    rng = np.random.default_rng(564)
    lengths = np.array([1, 2, 3, 4, 5, 9, 21, 29])
    v = np.sort(rng.random((4, len(lengths), max(lengths))), axis=0)
    w, g, b, a = v
    for L in (1, 2, 4, 7):
        got, start = renew([a, b], lengths, L, base=g, keep=w)
        for i, n in enumerate(lengths):
            assert abs(got[i] - brute([a[i], b[i]], g[i], w[i], L, n)) < 1e-10
        assert np.all(start <= 1 + 1e-10)
        bad = renew(g, lengths, L)[0]
        better = renew(a, lengths, L)[0]
        assert np.all(got <= bad + 1e-10) and np.all(better <= got + 1e-10)
        assert np.all(got <= renew([a, b], lengths, L, base=g, keep=w * 0.5)[0] + 1e-10)
        assert np.allclose(renew(0 * a, lengths, L)[0], lengths)
        assert np.allclose(renew(1 + 0 * a, lengths, L)[0], np.ceil(lengths / (L + 1)))


def test_advantages():
    from src.value import decompose, value

    rng = np.random.default_rng(66)
    lengths = np.array([1, 2, 3, 4, 5, 9, 21, 29])
    w, g, b, a = np.sort(rng.random((4, len(lengths), max(lengths))), axis=0)
    for L in (1, 2, 4, 7):
        v, x, y = value([a, b, g], w, lengths, L)
        assert np.allclose(v, renew([a, b], lengths, L, base=g, keep=w)[0])
        assert x.min() >= -1.0e-12 and x.max() <= 1.0 + 1.0e-12
        assert np.all(x >= y - 1.0e-12) and y.min() >= -1.0e-12
        assert decompose(g, a, lengths, L).min() >= -1.0e-12
        decompose(g, rng.random(g.shape), lengths, L)
