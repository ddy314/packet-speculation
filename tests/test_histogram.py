import math
from itertools import combinations_with_replacement

import numpy as np

from src.histogram import (
    DIV,
    STEPS,
    Counts,
    capacity,
    decode,
    encode,
    residual,
    retained,
    schedule,
)
from src.protocol import Protocol, head, inspect, make_packet
from src.race import BASE, TOTAL, counts, rng_for


def test_all_small_multisets():
    for n in (8, 12, 40):
        size = 1
        m = capacity(n, size)
        assert math.comb(n + m, m) <= 256 < math.comb(n + m + 1, m + 1)
        for k in range(m + 1):
            for ids in combinations_with_replacement(range(n), k):
                assert decode(n, encode(n, size, ids)) == list(ids)
    assert [capacity(151936, 7 * i - 1) for i in (1, 3, 4, 8)] == [2, 10, 14, 32]


def test_clock_decisions():
    rng = np.random.default_rng(9782)
    for seed in range(80):
        p = counts(rng.dirichlet([0.2] * 11))
        clock = Counts(len(p), seed)
        valid = set(clock.candidates(p, TOTAL))
        for i, pi in enumerate(p):
            words = rng_for(seed, 21, i).integers(BASE, size=79, dtype=np.uint32)
            u = (np.r_[clock.first[i], words].astype(np.float64) + 0.5) / BASE
            sd = -np.log1p(-u).cumsum()
            if pi:
                expected = np.ceil(sd * DIV * TOTAL / int(pi))
                expected = expected[expected <= STEPS].astype(int).tolist()
            else:
                expected = []
            if expected:
                assert i in valid
            assert expected == list(clock.levels(i, pi, TOTAL, 80))
    c = Counts(3, 18)
    c.first[:] = [0, BASE - 1, BASE // 2]
    assert list(c.levels(0, TOTAL, TOTAL, 1)) == [1]
    assert list(c.levels(1, TOTAL, 1, 1)) == [1]
    assert not list(c.levels(1, 1, TOTAL, 1))


def test_exact_primary_header_and_tail():
    rng = np.random.default_rng(572)
    v = 128
    for j in range(40):
        p, q = [counts(rng.dirichlet([0.3] * v)) for _ in range(2)]
        h = j % 3
        ids = head(p, h)
        pkt = make_packet(p, ids, 3, rng, TOTAL, public=j)
        assert len(pkt) == 22
        info = inspect(q, pkt, 3, TOTAL)
        y = residual(q, info, pkt[1 + 7 * h :], j, rng)
        assert y is None or p[y] > q[y]
    for widths in [(8, 4), (3,), (2, 1, 1)]:
        alg = Protocol(widths=widths, histogram=True, feedback=True)
        for seed in range(15):
            qs = [counts(rng.dirichlet([0.3] * v)) for _ in range(4)]
            ps = [counts(rng.dirichlet([0.2] * v)) for _ in range(5)]
            xs = [alg.proposal(q, seed, j) for j, q in enumerate(qs)]
            message = alg.request(qs, xs)
            reply = alg.reply(ps, message, seed, seed + 220)
            r = alg.resolve(qs, xs, reply, seed + 330, seed)
            assert len(message) + len(reply) <= alg.maximum
            assert ps[r.matched][r.final]
            assert r.matched == 4 or xs[r.matched] != r.final


def test_retained_probabilities():
    rng = np.random.default_rng(4010)
    for m in [2, 5, 14, 32]:
        law = np.array(retained(m))
        assert np.isclose(law.sum(), 1.0)
        # At each point the conditional rate is one. The first overflow time
        # and the last grid point before overflow suffice to reconstruct S.
        arrivals = rng.exponential(size=(30000, m + 1)).cumsum(-1)
        last = np.minimum(STEPS, np.floor(DIV * arrivals[:, -1])) / DIV
        freq = np.bincount((arrivals <= last[:, None]).sum(-1), minlength=m + 1) / len(
            last
        )
        np.testing.assert_allclose(freq, law, atol=0.008)


def test_nested_histograms():
    s = {
        "tv": np.array([0.2, 0.4, 0.1, 0.0, 0.01]),
        "full": np.array([1.0, 0.4, 0.25, 0.5, 0.9]),
        "gumbel": np.array([0.9, 0.34, 0.22, 0.5, 0.895]),
    }
    for j in range(1, 9):
        s[f"tail{j}"] = np.array([0.9, 0.2, 0.5, 0.0, 0.1]) ** j
        s[f"miss{j}"] = (1 - s["tv"]) ** (1 + j)
    bigger, smaller = schedule(s, (8, 4), 151936)
    assert np.all(smaller >= s["gumbel"])
    assert np.all(bigger + 1e-12 >= smaller)
    assert np.all(bigger <= s["full"])
