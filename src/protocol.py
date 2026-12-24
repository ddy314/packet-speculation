"""One bounded exchange. Neither endpoint is given the other endpoint's tensor.

Tokens occupy three bytes. Counts and vertical marks occupy four bytes. All integers
are little endian. Engine metadata (vocabulary, budget, public seed) is fixed once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from src.native import LIB, vector
from src.packing import cost
from src.race import TOTAL, CertifiedRace, rng_for
from src.renewal import choose_heads


def put_id(x):
    return int(x).to_bytes(3, "little")


def pair(x, c):
    return put_id(x) + int(c).to_bytes(4, "little")


def read_id(buf, i=0):
    if i < 0 or i + 3 > len(buf):
        raise ValueError("Truncated token")
    return int.from_bytes(buf[i : i + 3], "little")


def unpair(buf, i=0):
    if i < 0 or i + 7 > len(buf):
        raise ValueError("Truncated record")
    return read_id(buf, i), int.from_bytes(buf[i + 3 : i + 7], "little")


def sample_counts(p, rng, total):
    if total <= 0:
        raise ValueError("Empty law")
    if vector(p) and total < 2**64:
        r = rng.integers(total, dtype=np.uint64)
        result = LIB.grid_quantile(p.ctypes.data, len(p), r)
        if result == len(p):
            raise ValueError("Invalid total")
        return result
    return int(
        np.searchsorted(
            np.cumsum(p, dtype=np.uint64),
            rng.integers(total, dtype=np.uint64),
            side="right",
        )
    )


def head(p, k):
    # Boundaries are resolved by increasing token ID.
    k = min(len(p), k)
    if not k:
        return []
    if vector(p) and 0 < k <= 256:
        ids = np.empty(k, dtype=np.uint32)
        if LIB.grid_top(p.ctypes.data, len(p), k, ids.ctypes.data):
            raise ValueError("Invalid head request")
        return ids.tolist()
    threshold = np.partition(p, len(p) - k)[len(p) - k]
    ids = np.flatnonzero(p > threshold).tolist()
    ids.extend(np.flatnonzero(p == threshold)[: k - len(ids)].tolist())
    return sorted(ids, key=lambda i: (-float(p[i]), i))


def pick_head(p, widths, j, total, histogram=False):
    # The number of head entries depends on p and unused slots, never on x.
    ids = head(p, max(widths) - 1)
    values = [int(p[i]) for i in ids]
    tails = [total]
    for n in values:
        tails.append(tails[-1] - n)
    tails.extend([0] * (max(widths) - len(tails)))
    if histogram:
        from src.histogram import heads

        h = int(heads(np.array(tails, dtype=float) / total, widths, len(p))[j])
    else:
        h = int(choose_heads(np.array(tails, dtype=float) / total, widths)[j])
    return ids[:h]


def make_packet(p, ids, width, rng, total, public=None):
    """A head table followed by i.i.d. marked draws conditional on the tail."""
    h = len(ids)
    if h >= width:
        raise ValueError("Need a probe")
    data = bytearray([h])
    for i in ids:
        data.extend(pair(i, p[i]))
    tail = p.copy()
    tail[ids] = 0
    cdf = None if public is not None else np.cumsum(tail, dtype=np.uint64)
    n = int(tail.sum() if cdf is None else cdf[-1])
    if n != total - sum(int(p[i]) for i in ids):
        raise ValueError("Unnormalized counts")
    if public is not None:
        from src.histogram import Counts

        data.extend(Counts(len(p), public).send(tail, n, 7 * (width - h) - 1))
    elif n:
        tokens = np.searchsorted(
            cdf, rng.integers(n, size=width - h, dtype=np.uint64), side="right"
        )
        for t in tokens:
            data.extend(pair(t, rng.integers(int(p[t]))))
    else:
        data.extend(bytes(7 * (width - h)))
    return bytes(data)


def inspect(q, data, width, total):
    """Form the residual envelope using only client counts and the head table."""
    if len(data) != 1 + 7 * width or data[0] >= width:
        raise ValueError("Malformed packet")
    ids = []
    tail = total
    for j in range(data[0]):
        i, p = unpair(data, 1 + 7 * j)
        tail -= p
        ids.append((i, max(0, p - int(q[i]))))
    d = sum(z for _, z in ids)
    if tail < 0 or d + tail > total:
        raise ValueError("Bad head")
    return tail, d, ids


def probe(q, data, j, tail, d, ids, rng):
    """Return (token, residual hit). First select head excess or a tail draw."""
    u = int(rng.integers(tail + d))
    if u < d:
        for i, z in ids:
            if u < z:
                return i, True
            u -= z
        raise AssertionError("Head mass mismatch")
    y, w = unpair(data, 1 + 7 * (data[0] + j))
    return y, w >= int(q[y])


def residual(q, data, width, rng, total):
    tail, d, ids = inspect(q, data, width, total)
    if tail + d:
        for j in range(width - data[0]):
            y, hit = probe(q, data, j, tail, d, ids, rng)
            if hit:
                return y
    return None


def balanced(q, x, ordinary, data, width, rng, total):
    """Single-position alternative for a client without shared randomness.

    ordinary is the ordinary acceptance bit from an independent vertical mark.
    In the tail common case, flip exactly when only the first probe is a hit.
    """
    tail, d, ids = inspect(q, data, width, total)
    if ordinary and (x in {i for i, _ in ids} or not tail + d):
        return x
    if not tail + d:
        raise ValueError("Rejection is impossible")
    first, hit = probe(q, data, 0, tail, d, ids, rng)
    if ordinary != hit:
        return first if hit else x
    for j in range(1, width - data[0]):
        y, ok = probe(q, data, j, tail, d, ids, rng)
        if ok:
            return x if ordinary else y
    return first


class Outcome(NamedTuple):
    matched: int
    final: int

    def sync(self):
        return bytes([self.matched]) + put_id(self.final)

    def emitted(self, proposal):
        return list(proposal[: self.matched]) + [self.final]


@dataclass(frozen=True)
class Protocol:
    block: int = 4
    widths: tuple[int, ...] = (8, 4)
    total: int = TOTAL
    race: type = CertifiedRace
    feedback: bool = False
    histogram: bool = False

    def __post_init__(self):
        if not 0 < self.block < 256 or not 0 < self.total <= TOTAL:
            raise ValueError("Invalid block length or total")
        if len(self.widths) > self.block or any(k < 1 or k > 255 for k in self.widths):
            raise ValueError("Invalid packet width")
        if self.feedback and self.block > 6:
            raise ValueError("At most six comparison bits in the terminal field")
        if self.widths != tuple(sorted(self.widths, reverse=True)):
            raise ValueError("Widths should be nonincreasing")

    @property
    def maximum(self):
        return cost(self.block, self.widths)

    def proposal(self, q, seed, t):
        return self.race(len(q), (int(seed) << 8) + t).draw(q)

    def request(self, qs, xs, previous=None):
        if previous is None:
            previous = Outcome(0, 0)
        if len(qs) != self.block or len(xs) != self.block:
            raise ValueError("Bad block")
        return previous.sync() + b"".join(
            pair(x, q[x]) for x, q in zip(xs, qs, strict=True)
        )

    def parse(self, data):
        if len(data) != 4 + 7 * self.block:
            raise ValueError("Incorrect upload length")
        prev = Outcome(data[0], read_id(data, 1))
        return prev, [unpair(data, 4 + 7 * t) for t in range(self.block)]

    def reply(self, ps, req, seed, private_seed):
        """Server scores P at proposed prefixes. Last row supplies the bonus."""
        _, entries = self.parse(req)
        if len(ps) != self.block + 1:
            raise ValueError("Missing target rows")
        control = bytearray((self.block + 3) // 4)
        payload = bytearray()
        j = 0
        final = 0
        signs = 0
        for t, (x, qx) in enumerate(entries):
            p = ps[t]
            if self.feedback:
                if len(p) > 1 << 18:
                    raise ValueError("Feedback needs an 18-bit vocabulary")
                signs |= int(qx > int(p[x])) << t
            race = self.race(len(p), (int(seed) << 8) + t)
            z = race.draw(p)
            if j == len(self.widths):
                if z == x:
                    continue
                flag = 3
                final = z
            else:
                ordinary = race.accepts(x, p[x], qx, self.total)
                flag = int(z != x) + 2 * int(not ordinary)
                if not flag:
                    continue
                hs = pick_head(p, self.widths, j, self.total, self.histogram)
                payload.extend(put_id(z))
                payload.extend(
                    make_packet(
                        p,
                        hs,
                        self.widths[j],
                        rng_for(private_seed, 2, t),
                        self.total,
                        (int(seed) << 8) + t if self.histogram else None,
                    )
                )
                j += 1
            control[t // 4] |= flag << (2 * (t % 4))
            if flag == 3:
                break
        else:
            final = sample_counts(ps[-1], rng_for(private_seed, 3), self.total)
        return bytes(control + payload + put_id(final | (signs << 18)))

    def terminal(self, data):
        v = read_id(data, len(data) - 3)
        return v & ((1 << 18) - 1) if self.feedback else v

    def comparisons(self, data, outcome):
        """Only reached positions are eligible for the feedback update."""
        if not self.feedback:
            raise ValueError("Comparison feedback disabled")
        v = read_id(data, len(data) - 3) >> 18
        return [(v >> t) & 1 for t in range(min(self.block, outcome.matched + 1))]

    def resolve(self, qs, xs, reply, private_seed, shared_seed=None):
        """Client outputs a matched prefix and one correction or bonus."""
        j = 0
        pos = (self.block + 3) // 4
        if not pos + 3 <= len(reply) <= self.maximum - 4 - 7 * self.block:
            raise ValueError("Invalid reply size")
        for t, x in enumerate(xs):
            flag = (reply[t // 4] >> (2 * (t % 4))) & 3
            if not flag:
                continue
            if j == len(self.widths):
                if flag != 3:
                    raise ValueError("Expected a deterministic correction")
                return Outcome(t, self.terminal(reply))
            z = read_id(reply, pos)
            k = self.widths[j]
            pos += 3
            end = pos + 1 + 7 * k
            if end > len(reply) - 3:
                raise ValueError("Truncated packet")
            rng = rng_for(private_seed, 4, t)
            if self.histogram:
                from src.histogram import residual as recover_histogram

                if shared_seed is None:
                    raise ValueError("Histogram decoding requires the shared seed")
                fields = inspect(qs[t], reply[pos:end], k, self.total)
                r = recover_histogram(
                    qs[t],
                    fields,
                    reply[pos + 1 + 7 * reply[pos] : end],
                    (int(shared_seed) << 8) + t,
                    rng,
                )
            else:
                r = residual(qs[t], reply[pos:end], k, rng, self.total)
            y = z if r is None else (x if flag == 1 else r)
            if y != x:
                return Outcome(t, y)
            pos = end
            j += 1
        return Outcome(self.block, self.terminal(reply))
