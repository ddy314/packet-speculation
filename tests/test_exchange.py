import numpy as np

from src.exchange import EXTRA, METHODS, L, finish, get_upload, reply_size, send, unpack
from src.protocol import Outcome
from src.race import counts


class Synthetic:
    def __init__(self, qs):
        self.qs = qs

    def draft(self, k, select):
        assert k == len(self.qs)
        x, q = zip(*(select(p, i) for i, p in enumerate(self.qs)), strict=True)
        return list(x), list(q)


def test_all_messages():
    rng = np.random.default_rng(1642)
    for mode in (*METHODS, *EXTRA):
        for seed in range(60):
            v = 128
            qs = [rng.dirichlet(np.ones(v) * 0.08) for _ in range(L)]
            ps = [counts(rng.dirichlet(np.ones(v) * 0.1)) for _ in range(L + 1)]
            old = Outcome(seed % 4, seed)
            message, x, q, sc = get_upload(mode, Synthetic(qs), old, seed, seed + 11)
            prev, xs, extra = unpack(mode, message, v)
            assert xs == x and old == prev
            reply, p = send(mode, ps, x, extra, message, seed, seed + 22)
            assert len(reply) == reply_size(mode, reply[0])
            out, grad = finish(mode, x, q, sc, reply, seed + 33, lambda p=p: p, seed)
            assert np.isfinite(grad)
            assert out.matched == L or xs[out.matched] != out.final
            assert ps[out.matched][out.final] > 0
            if mode in {"packet", "small", "sparse", "adaptive"}:
                assert len(reply) + len(message) <= 128
