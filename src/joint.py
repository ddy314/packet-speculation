"""One bounded exchange for joint block verification.

An invocation at state s must return a continuation with probability s.
Its alternative is to return empty to its parent. A packet decides how the
parent can use an empty child. No target row is evaluated beyond the draft.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from src.blocks import WIDE
from src.histogram import Counts
from src.protocol import (
    Outcome,
    make_packet,
    pick_head,
    put_id,
    read_id,
    sample_counts,
    unpair,
)
from src.race import TOTAL, CertifiedRace, rng_for

EMPTY = -1


def below(rng, n):
    """Uniform integer in [0,n), including products wider than a machine word."""
    n = int(n)
    if n <= 0:
        raise ValueError("Invalid random range")
    if n < 1 << 63:
        return int(rng.integers(n))
    k = (n - 1).bit_length()
    while True:
        x = int.from_bytes(rng.bytes((k + 7) // 8), "little") & ((1 << k) - 1)
        if x < n:
            return x


def keep(rng, s):
    return s == 1 or (s > 0 and below(rng, s.denominator) < s.numerator)


def ticket(q, data, width, total, state, rng, public=None):
    """Return None on exhaustion, EMPTY for a null outcome, or a repair ID."""
    if not width:
        return None
    h = data[0]
    if len(data) != 1 + 7 * width or h >= width:
        raise ValueError("Malformed block record")
    u, v = state.numerator, state.denominator
    if not 0 < u <= v:
        raise ValueError("Ticket requires a live node")
    tail = total
    excess = []
    for j in range(h):
        i, p = unpair(data, 1 + 7 * j)
        tail -= p
        excess.append((i, max(0, u * p - v * int(q[i]))))
    null = (v - u) * total
    size = null + sum(w for _, w in excess) + u * tail
    if not size:
        return None
    if tail < 0 or size > v * total:
        raise ValueError("Invalid head mass")
    if not tail:
        marks = [(None, False)]
    elif public is not None:
        # The server encoded the normalized tail. A scaled comparison
        # uses threshold v Q_i /(u T), computed only for recovered labels.
        marks = Counts(len(q), public).recover(
            q, u * tail, data[1 + 7 * h :], multiplier=v
        )
        rng.shuffle(marks)
    else:
        marks = []
        for j in range(h, width):
            y, a = unpair(data, 1 + 7 * j)
            gap = v * int(q[y]) - u * a
            # a indexes a unit interval of the vertical mark. A single
            # remainder draw resolves the fractional threshold inside it.
            hit = gap <= 0 or (gap < u and below(rng, u) >= gap)
            marks.append((y, hit))
    for token, hit in marks:
        idx = below(rng, size)
        if idx < null:
            return EMPTY
        idx -= null
        for i, w in excess:
            if idx < w:
                return i
            idx -= w
        if hit:
            return token
    return None


@dataclass(frozen=True)
class Block:
    widths: tuple[int, ...] = WIDE
    compact: bool = True
    total: int = TOTAL

    def __post_init__(self):
        if not self.widths or any(w < 0 or w > 255 for w in self.widths):
            raise ValueError("Invalid block allocation")
        if not 0 < self.total <= TOTAL:
            raise ValueError("Invalid probability grid")

    @property
    def reply_size(self):
        return 3 + sum(7 + int(w > 0) + 7 * w for w in self.widths)

    @property
    def maximum(self):
        return 4 + 3 * len(self.widths) + self.reply_size

    def reply(self, ps, xs, seed, private):
        if len(xs) != len(self.widths) or len(ps) != len(xs) + 1:
            raise ValueError("Incomplete target block")
        raw = bytearray()
        for j, (x, w) in enumerate(zip(xs, self.widths, strict=True)):
            p = ps[j]
            public = (int(seed) << 8) + j
            z = CertifiedRace(len(p), public).draw(p)
            raw.extend(put_id(z))
            raw.extend(int(p[x]).to_bytes(4, "little"))
            if w:
                ids = pick_head(p, (w,), 0, self.total, self.compact)
                raw.extend(
                    make_packet(
                        p,
                        ids,
                        w,
                        rng_for(private, 31, j),
                        self.total,
                        public if self.compact else None,
                    )
                )
        raw.extend(put_id(sample_counts(ps[-1], rng_for(private, 32), self.total)))
        if len(raw) != self.reply_size:
            raise ValueError("Reply size invariant")
        return bytes(raw)

    def resolve(self, qs, xs, buf, seed, private):
        if (
            len(buf) != self.reply_size
            or len(xs) != len(self.widths)
            or len(qs) != len(xs)
        ):
            raise ValueError("Malformed exchange")

        def visit(j, offset, s):
            if not s:
                return None
            rng = rng_for(private, 33, j)
            if j == len(self.widths):
                return Outcome(j, read_id(buf, offset)) if keep(rng, s) else None
            z, px = unpair(buf, offset)
            w = self.widths[j]
            end = offset + 7 + int(w > 0) + 7 * w
            q = qs[j]
            x = xs[j]
            decision = ticket(
                q,
                buf[offset + 7 : end],
                w,
                self.total,
                s,
                rng,
                (int(seed) << 8) + j if self.compact else None,
            )
            if decision is None:
                if z == x:
                    return visit(j + 1, end, s)
                return Outcome(j, z) if keep(rng, s) else None
            child = min(Fraction(1), s * px / int(q[x]))
            result = visit(j + 1, end, child)
            if result is not None:
                return result
            if decision == EMPTY:
                return None
            if decision == x:
                raise ArithmeticError("A correction coincides with a failed draft")
            return Outcome(j, decision)

        out = visit(0, 0, Fraction(1))
        if out is None:
            raise ArithmeticError("The root cannot return empty")
        return out


def sparse_block(ps, entries, rng, total=TOTAL):
    """Full block verification of a reconstructed sparse draft.

    Every residual is sampled exactly, including its null part. Dense
    arithmetic is needed only for sampling a target label outside the head.
    """

    def visit(j, s):
        if not s:
            return None
        if j == len(entries):
            if keep(rng, s):
                return Outcome(j, sample_counts(ps[-1], rng, total))
            return None
        ids, nums, ix = entries[j]
        n = sum(nums)
        p = ps[j]
        child = min(Fraction(1), s * (n * int(p[ids[ix]])) / (total * nums[ix]))
        result = visit(j + 1, child)
        if result is not None:
            return result
        u, v = s.numerator, s.denominator
        null = (v - u) * total * n
        surplus = [
            max(0, u * n * int(p[i]) - v * total * a)
            for i, a in zip(ids, nums, strict=True)
        ]
        tail = total - sum(int(p[i]) for i in ids)
        z = below(rng, null + sum(surplus) + u * n * tail)
        if z < null:
            return None
        z -= null
        for i, mass in zip(ids, surplus, strict=True):
            if z < mass:
                return Outcome(j, i)
            z -= mass
        rest = p.copy()
        rest[ids] = 0
        return Outcome(j, sample_counts(rest, rng, tail))

    out = visit(0, Fraction(1))
    if out is None:
        raise ArithmeticError("The root cannot return empty")
    return out
