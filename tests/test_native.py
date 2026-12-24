"""The acceleration is allowed to change work, never a sampled decision."""

import decimal
from unittest.mock import patch

import numpy as np
import pytest

from src import grid, histogram, protocol, race
from src.joint import Block
from src.native import LIB
from src.race import BASE, TOTAL, CertifiedRace, counts

pytestmark = pytest.mark.skipif(
    LIB is None, reason="build the optional integer kernels"
)


def test_first_word_enclosure():
    rng = np.random.default_rng(8266)
    fractions = set(map(int, rng.integers(1, BASE, size=4096)))
    fractions.update(
        (1 << j) + k for j in range(33) for k in (-1, 0, 1) if 0 < (1 << j) + k <= BASE
    )
    with decimal.localcontext() as ctx:
        ctx.prec = 75
        ln2 = decimal.Decimal(2).ln() * 2**56
        assert int(ln2) == 49946518145322873
        for n in fractions:
            lo = LIB.log_floor56(n)
            ref = (decimal.Decimal(BASE) / n).ln() * 2**56
            assert lo <= ref < lo + 256


def test_wire_messages_bitwise():
    r = np.random.default_rng(10245)
    for i in range(30):
        n = (7, 113, 3200)[i % 3]
        ps = [counts(r.lognormal(0, 3, n)) for _ in range(5)]
        qs = [counts(r.lognormal(0, 4, n)) for _ in range(4)]

        def exchange(seed, n=n, qs=qs, ps=ps):
            xs = [CertifiedRace(n, 256 * seed + k).draw(q) for k, q in enumerate(qs)]
            packets = []
            for compact in (False, True):
                rule = Block(compact=compact)
                wire = rule.reply(ps, xs, seed, seed + 2)
                result = rule.resolve(qs, xs, wire, seed, seed + 3)
                packets.extend((wire, result.sync()))
                single = protocol.Protocol(histogram=compact)
                req = single.request(qs, xs)
                wire = single.reply(ps, req, seed, seed + 2)
                result = single.resolve(qs, xs, wire, seed + 3, seed)
                packets.extend((req, wire, result.sync()))
            return packets

        actual = exchange(i)
        with (
            patch.object(race, "LIB", None),
            patch.object(histogram, "LIB", None),
            patch.object(grid, "LIB", None),
            patch.object(protocol, "LIB", None),
            patch("src.native.LIB", None),
        ):
            assert actual == exchange(i)


def test_shorter_clock_screen_equals_full_exposure():
    r = np.random.default_rng(7365)
    for i in range(96):
        n = (9, 201, 4096)[i % 3]
        p = counts(r.lognormal(0, [0.1, 1, 4, 9][i % 4], n))
        source = histogram.Counts(n, i)
        if i % 6 == 0:
            source.first[0] = BASE - 1
        size = (6, 13, 20, 55)[(i // 3) % 4]
        cap = histogram.capacity(n, size)
        pkt = source.send(p, TOTAL, size)
        events = sorted(
            (t, int(i))
            for i in source.candidates(p, TOTAL)
            for t in source.levels(i, p[i], TOTAL, cap + 1)
        )
        cut = histogram.STEPS if len(events) <= cap else events[cap][0] - 1
        ids = [label for t, label in events if t <= cut]
        assert bytes([cut]) + histogram.encode(n, size, ids) == pkt
