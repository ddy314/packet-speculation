"""Wire baselines and a common decoder interface. Every release has an exact target law."""

from __future__ import annotations

import math

import numpy as np

from src.blocks import NARROW, WIDE
from src.grid import grid
from src.joint import Block, sparse_block
from src.packing import decode_sparse, encode_sparse, sparse_options
from src.protocol import (
    Outcome,
    Protocol,
    head,
    make_packet,
    put_id,
    read_id,
    residual,
    sample_counts,
)
from src.race import TOTAL, CertifiedRace, rng_for

L = 4
METHODS = (
    "packet",
    "small",
    "shared",
    "sparse",
    "interactive",
    "head_retry",
    "adaptive",
)
JOINT = {
    "block": Block(WIDE, False),
    "block_hist": Block(WIDE, True),
    "block_small": Block(NARROW, False),
    "block_hist_small": Block(NARROW, True),
}
SPARSE = {
    "sparse": (128, 11),
    "sparse_block": (128, 11),
    "sparse_small": (64, 6),
    "sparse_block_small": (64, 6),
}
COUNT_METHODS = ("histogram", "hist_small")
WIDTH = {
    "packet": (8, 4),
    "adaptive": (8, 4),
    "small": (3,),
    "shared": (),
    "histogram": (8, 4),
    "hist_small": (3,),
}
EXTRA = (*COUNT_METHODS, *JOINT, "sparse_block", "sparse_small", "sparse_block_small")
TRIALS = 12


def proto(mode):
    return Protocol(
        widths=WIDTH.get(mode, ()),
        feedback=mode == "adaptive",
        histogram=mode in COUNT_METHODS,
    )


def upload_size(mode):
    if mode in SPARSE:
        return SPARSE[mode][0] - 4
    if mode == "shared" or mode in JOINT:
        return 4 + 3 * L
    return 4 + 7 * L


def reply_size(mode, first):
    if mode in JOINT:
        return JOINT[mode].reply_size
    if mode == "shared" or mode in SPARSE:
        return 4
    if mode in ("interactive", "head_retry"):
        return 4 if first == L else 2 + 7 * TRIALS
    n = sum(bool((first >> (2 * t)) & 3) for t in range(L))
    return 4 + sum(4 + 7 * k for k in WIDTH[mode][:n])


def sparsify(p, cap, k, rng):
    n = sparse_options(len(p), cap)[k]
    ids = head(p, k)
    probs = p[ids]
    raw = probs * (n / probs.sum())
    cells = np.floor(raw).astype(np.int64)
    extras = int(n - cells.sum())
    if extras:
        cells[np.argsort(cells - raw, kind="stable")[:extras]] += 1
    j = sample_counts(cells, rng, n)
    x = ids[j]
    order = np.argsort(ids)
    buf = encode_sparse(
        np.asarray(ids)[order].tolist(), cells[order].tolist(), x, (cap - 8) // L
    )
    return x, buf


def get_upload(mode, net, old, seed, private, weight=0.25, temperature=1.0):
    alg = proto(mode)
    scores = []

    def choose(p, t):
        if temperature != 1.0:
            p = p ** (1.0 / temperature)
            p = p / p.sum()
        if mode in SPARSE:
            return sparsify(p, *SPARSE[mode], rng_for(private, 8, t))
        if mode == "adaptive":
            cold = p * p
            cold /= cold.sum()
            mixed = (1.0 - weight) * p + weight * cold
            q = grid(mixed, rng_for(private, 35, t))
        else:
            q = grid(p, rng_for(private, 35, t))
        if mode in ("interactive", "head_retry"):
            x = sample_counts(q, rng_for(private, 9, t), TOTAL)
        else:
            x = alg.proposal(q, seed, t)
        if mode == "adaptive":
            scores.append((cold[x] - p[x]) / mixed[x])
        return x, q

    xs, qs = net.draft(L, choose)
    if mode in SPARSE:
        record = old.sync() + b"".join(qs)
    elif mode == "shared" or mode in JOINT:
        record = old.sync() + b"".join(map(put_id, xs))
    else:
        record = alg.request(qs, xs, old)
    if len(record) != upload_size(mode):
        raise ValueError("Wrong upload size")
    return record, xs, qs, scores


def unpack(mode, upload, vocab):
    if len(upload) != upload_size(mode):
        raise ValueError("Invalid request")
    old = Outcome(upload[0], read_id(upload, 1))
    if mode == "shared" or mode in JOINT:
        return old, [read_id(upload, 4 + 3 * i) for i in range(L)], None
    if mode in SPARSE:
        cap, k = SPARSE[mode]
        size = (cap - 8) // L
        n = sparse_options(vocab, cap)[k]
        decoded = [
            decode_sparse(upload[j : j + size], vocab, k, n)
            for j in range(4, len(upload), size)
        ]
        return old, [ids[x] for ids, _, x in decoded], decoded
    _, entries = proto(mode).parse(upload)
    return old, [x for x, _ in entries], [qx for _, qx in entries]


def send(mode, ps, xs, extra, upload, seed, private):
    """Return first reply and a hidden correction vector only where refills are allowed."""
    if mode in ("packet", "small", "adaptive", *COUNT_METHODS):
        return proto(mode).reply(ps, upload, seed, private), None
    if mode in JOINT:
        return JOINT[mode].reply(ps, xs, seed, private), None
    rng = rng_for(private, 10)
    if mode in ("sparse_block", "sparse_block_small"):
        return sparse_block(ps, extra, rng).sync(), None
    for t, (p, x) in enumerate(zip(ps[:-1], xs, strict=True)):
        if mode == "shared":
            z = CertifiedRace(len(p), (int(seed) << 8) + t).draw(p)
            if z != x:
                return Outcome(t, z).sync(), None
        elif mode in SPARSE:
            ids, nums, idx = extra[t]
            n = sum(nums)
            if int(rng.integers(TOTAL * nums[idx], dtype=np.uint64)) >= n * int(p[x]):
                mass = p.astype(np.uint64) * n
                scaled = np.asarray(nums, dtype=np.uint64) * TOTAL
                mass[ids] -= np.minimum(mass[ids], scaled)
                z = sample_counts(mass, rng, int(mass.sum()))
                return Outcome(t, z).sync(), None
        elif mode in ("interactive", "head_retry"):
            if rng.integers(extra[t]) >= int(p[x]):
                ids = [] if mode == "interactive" else head(p, 4)
                pkt = make_packet(p, ids, TRIALS, rng, TOTAL)
                return bytes([t]) + pkt, p
        else:
            raise ValueError(mode)
    return Outcome(L, sample_counts(ps[-1], rng, TOTAL)).sync(), None


def finish(mode, xs, qs, scores, reply, private, refill, shared_seed=None):
    if len(reply) != reply_size(mode, reply[0]):
        raise ValueError("Wrong reply size")
    if mode in ("packet", "small", "adaptive", *COUNT_METHODS):
        alg = proto(mode)
        out = alg.resolve(qs, xs, reply, private, shared_seed)
        gradient = 0.0
        if mode == "adaptive":
            signals = alg.comparisons(reply, out)
            gradient = math.fsum(
                (bit - 0.5) * scores[t] for t, bit in enumerate(signals)
            )
        return out, gradient
    if mode in JOINT:
        return JOINT[mode].resolve(qs, xs, reply, shared_seed, private), 0.0
    m = reply[0]
    if mode == "shared" or mode in SPARSE or m == L:
        return Outcome(m, read_id(reply, 1)), 0.0
    r = rng_for(private, 11)
    x = residual(qs[m], reply[1:], TRIALS, r, TOTAL)
    if x is None:
        p = refill()
        mass = (p.astype(np.int64) - qs[m].astype(np.int64)).clip(min=0)
        x = sample_counts(mass, r, int(mass.sum()))
    return Outcome(m, x), 0.0
