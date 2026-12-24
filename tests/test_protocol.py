import decimal
import itertools

import numpy as np
import pytest

from scripts.exact_audit import run
from src.packing import bits, cost, lattice, sparse_options
from src.protocol import (
    Outcome,
    Protocol,
    balanced,
    head,
    make_packet,
    pair,
    residual,
    unpair,
)
from src.race import BASE, TOTAL, CertifiedRace, FloatRace, counts, neglog, rng_for


def test_rational_grid():
    report = run(4, 3)
    assert report["packet_settings_per_algorithm"] == 2025


def test_log_enclosures():
    with decimal.localcontext() as ctx:
        ctx.prec = 140
        for b in (12, 40, 56, 88, 128):
            for d in (1, 3, 10, 131071, 2**32, 2**64, 2**65 + 1):
                for n in {1, d, max(1, d // 2), max(1, d - 1)}:
                    l, u = neglog(n, d, b)
                    ref = -(decimal.Decimal(n) / d).ln() * 2**b
                    assert l <= ref <= u


def test_race_refines_and_saturates():
    r = CertifiedRace(4, 11)
    r.words[:] = BASE - 1
    assert r.draw(np.array([0, 1, 1, 0], dtype=np.uint32)) in (1, 2)
    assert r.depth >= 2
    r = CertifiedRace(3, 19)
    r.words[:] = [BASE - 2, BASE - 1, BASE - 1]
    assert r.draw(np.array([TOTAL - 2, 1, 1], dtype=np.uint32)) == 0
    r = CertifiedRace(4, 9)
    r.words[:] = 0
    assert 0 <= r.draw(np.ones(4, dtype=np.uint32)) < 4
    assert r.depth >= 2


def test_race_and_coin_vs_float():
    gen = np.random.default_rng(786)
    for k in range(400):
        n = 5 + k % 91
        p, q = [counts(gen.lognormal(0, 3, n)) for _ in range(2)]
        cr, fr = CertifiedRace(n, k), FloatRace(n, k)
        x = cr.draw(q)
        assert x == fr.draw(q)
        assert cr.draw(p) == fr.draw(p)
        assert cr.accepts(x, p[x], q[x]) == fr.accepts(x, p[x], q[x])


def test_grid_and_zero_mass():
    gen = np.random.default_rng(12)
    for n in [3, 12, 151936]:
        p = gen.random(n)
        p[0] = 0
        p = p / p.sum()
        q = counts(p)
        assert q.sum() == TOTAL and q[0] == 0
        assert np.max(np.abs(p - q / TOTAL)) < 1.0001 / TOTAL
    assert counts([0.0, 1.0, 0.0]).tolist() == [0, TOTAL, 0]
    for v in ([-1, 1], [1, np.nan], [0.0, 0.0]):
        with pytest.raises(ValueError):
            counts(v)


def test_costs():
    assert cost(4, (8, 4)) == 128
    assert cost(4, (3,)) == 61
    assert unpair(pair(2**24 - 1, TOTAL)) == (2**24 - 1, TOTAL)
    for v, b, n in (
        (151936, 64, 7),
        (151936, 128, 16),
        (49152, 64, 7),
        (49152, 128, 18),
    ):
        assert lattice(v, b) == n
        for h, j in sparse_options(v, b).items():
            assert (bits(v, h, j) + 7) // 8 * 4 + 8 <= b


def test_wire_and_side_bits():
    gen = np.random.default_rng(123)
    for widths in ((8, 4), (3,), (), (1, 1, 1, 1)):
        proto = Protocol(widths=widths, feedback=True)
        old = Outcome(0, 0)
        for k in range(50):
            v = k + 3
            qs = [counts(gen.exponential(size=v)) for _ in range(4)]
            ps = [counts(gen.exponential(size=v)) for _ in range(5)]
            xs = [proto.proposal(q, k, t) for t, q in enumerate(qs)]
            upload = proto.request(qs, xs, old)
            decoded, entries = proto.parse(upload)
            assert decoded == old and xs == [x for x, _ in entries]
            reply = proto.reply(ps, upload, k, k + 99)
            assert len(reply) + len(upload) <= proto.maximum
            new = proto.resolve(qs, xs, reply, k + 888)
            n = min(4, new.matched + 1)
            assert proto.comparisons(reply, new) == [
                int(qs[t][xs[t]] > ps[t][xs[t]]) for t in range(n)
            ]
            if new.matched < 4:
                assert xs[new.matched] != new.final
            assert ps[new.matched][new.final] > 0
            old = new


def test_wire_trivial_extremes():
    proto = Protocol(feedback=True)
    q, p = counts([1, 0, 0]), counts([0, 1, 0])
    request = proto.request([q] * 4, [0] * 4)
    for k in range(5):
        for a in (q, p):
            reply = proto.reply([a] * 5, request, k, k + 77)
            got = proto.resolve([q] * 4, [0] * 4, reply, 100 + k)
            assert got == (Outcome(4, 0) if a is q else Outcome(0, 1))
    with pytest.raises(ValueError):
        proto.resolve([q] * 4, [0] * 4, b"", 0)


def test_critical_branch_truth_table():
    # Check a marked packet via explicit bytes, including balanced flips and
    # fallback, for all three-bit hit patterns.
    p = np.array([2, 3, 0], dtype=np.uint32)
    q = np.array([2, 0, 3], dtype=np.uint32)
    for bits_ in itertools.product((False, True), repeat=3):
        packet = b"\0" + b"".join(pair(int(h), 0) for h in bits_)
        rng = rng_for(22, 4)
        assert residual(q, packet, 3, rng, 5) == (1 if any(bits_) else None)
        assert balanced(q, 2, False, packet, 3, rng, 5) == int(any(bits_))
        assert balanced(q, 0, True, packet, 3, rng, 5) == int(
            bits_ == (True, False, False)
        )
    for h in range(3):
        packet = make_packet(p, head(p, h), 4, rng, 5)
        assert residual(q, packet, 4, rng, 5) in (1, None)
