from fractions import Fraction
from itertools import product

import numpy as np
import torch

from scripts.tree_audit import audit
from src.blocks import NARROW, WIDE, bounded, count, optimal
from src.credit_stats import credit, states
from src.joint import EMPTY, Block, below, ticket
from src.protocol import Protocol, make_packet
from src.race import counts
from src.statistics import stats


def test_tree():
    doc = audit(4, depth=3, grid=5)
    assert doc["path_registrations"] == 4 * 4 * 81
    assert doc["positive_path_slot_checks"] > 0


def test_actual_ticket_frequencies():
    p = np.array([11, 3, 5, 1], dtype=np.uint32)
    q = np.array([1, 9, 2, 8], dtype=np.uint32)
    rng = np.random.default_rng(3791)
    # A fractional threshold cuts through a unit interval of the vertical mark.
    for s in (Fraction(1), Fraction(3, 5), Fraction(4, 9)):
        for ids in ([], [0]):
            h = len(ids)
            hist = {k: 0 for k in (None, EMPTY, 0, 1, 2, 3)}
            for _ in range(5000):
                data = make_packet(p, ids, 3, rng, 20)
                hist[ticket(q, data, 3, 20, s, rng)] += 1
            v = float(s)
            pos = np.maximum(0, p * v - q)
            c = np.minimum(p * v, q)
            den = 20 - c[ids].sum()
            rho = (c.sum() - c[ids].sum()) / den
            failure = rho ** (3 - h)
            ratios = np.r_[(1 - v) * 20, pos]
            expected = np.r_[failure, (1 - failure) * ratios / ratios.sum()]
            np.testing.assert_allclose(
                np.array(list(hist.values())) / 5000, expected, atol=0.026
            )


def test_large_integer_coin_and_block_invariants():
    rng = np.random.default_rng(12255)
    for n in [1, 3, 2**63 - 1, 2**63, 2**120 + 907, 2**190]:
        assert all(0 <= below(rng, n) < n for _ in range(200))
    for w, compact in product([NARROW, WIDE], [True, False]):
        verifier = Block(w, compact)
        assert verifier.maximum == (63 if w == NARROW else 128)
        for seed in range(16):
            qs = [counts(rng.exponential(size=512)) for _ in range(4)]
            xs = [Protocol().proposal(q, seed, j) for j, q in enumerate(qs)]
            ps = [counts(rng.exponential(size=512)) for _ in range(5)]
            msg = verifier.reply(ps, xs, seed, seed + 825)
            got = verifier.resolve(qs, xs, msg, seed, seed + 122)
            assert ps[got.matched][got.final] > 0
            assert got.matched == 4 or xs[got.matched] != got.final
            ps = [*qs, counts([1.0, *([0.0] * 511)])]
            msg = verifier.reply(ps, xs, seed, seed + 825)
            assert verifier.resolve(qs, xs, msg, seed, seed + 122) == (4, 0)


def test_state_masks_cross_chunk_boundaries():
    ratios = [3.5, 2.0, 0.4, 2.9, 0.001, 0.36, 34.0]
    idx = [({"key": "a"}, t) for t in range(len(ratios))]
    saved = {}
    s = np.vstack(
        [states(idx[:3], ratios[:3], saved), states(idx[3:], ratios[3:], saved)]
    )
    for t in range(len(ratios)):
        for mask in range(8):
            state = 1.0
            for j in range(max(0, t - 3), t):
                if mask & (1 << (t - j - 1)):
                    state = min(1.0, state / ratios[j])
            assert abs(s[t, mask] - state) < 1e-14


def test_conditional_survival_order():
    g = torch.Generator().manual_seed(8134)
    n = 75
    p, q = [
        torch.randn((n, 512), generator=g, dtype=torch.float64).mul(2).softmax(-1)
        for _ in range(2)
    ]
    y = p.multinomial(1, generator=g).flatten()
    index = [({"key": "x"}, t) for t in range(n)]
    results = stats(p, q, y)
    results.update(credit(p, q, y, index, {}, temps=[100]))
    s = {k: v.numpy()[None] for k, v in results.items()}
    full = optimal(s["ratio"])
    lengths = np.array([n])
    for w, compact in product([WIDE, NARROW], [True, False]):
        v = bounded(s, w, 512, compact)
        assert np.all(v <= full + 1e-12)
        assert n / 5 <= count(v, lengths)[0] <= n
        start = np.ones(n)
        for j in range(4):
            start[: n - j] *= s["gumbel"][0, j:]
            assert np.all(start[: n - j] <= v[j, 0, : n - j] + 1e-12)
    assert np.isclose(count(optimal(np.ones((1, 19))), [19])[0], 4.0)
    assert np.isclose(count(optimal(np.zeros((1, 19))), [19])[0], 19.0)


def test_temperature_uses_edited_ratios_and_weights():
    from src.controls import controls
    from src.evaluation import temperature

    g = torch.Generator().manual_seed(97)
    n, v = 39, 512
    p, q = [
        torch.randn((n, v), generator=g, dtype=torch.float64).mul(2).softmax(-1)
        for _ in range(2)
    ]
    y = p.multinomial(1, generator=g).flatten()
    index = [({"key": "x"}, t) for t in range(n)]

    def packed(d):
        return {k: x.numpy()[None] for k, x in d.items()}

    values = stats(p, q, y)
    values.update(controls(p, q, y))
    values.update(credit(p, q, y, index, {}))
    for t in (50, 70, 85):
        edited = temperature(packed(values), t)
        raw = q.pow(100 / t)
        q1 = raw / raw.sum(-1, keepdim=True)
        direct = stats(p, q1, y)
        direct.update(credit(p, q1, y, index, {}, temps=(100,)))
        for w, compact in product((WIDE, NARROW), (True, False)):
            np.testing.assert_allclose(
                bounded(edited, w, v, compact),
                bounded(packed(direct), w, v, compact),
                atol=1e-13,
                rtol=1e-13,
            )
