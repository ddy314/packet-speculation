"""Shared Poisson counts. One histogram replaces a list of marked tail probes.

At grid time j/4 the expected total is j/4, independent of the target law.
The encoder takes the last grid time with at most the allowed number of
points. Conditional on this time and the count, the retained heights are
still i.i.d. uniforms in the region under the target, in random order.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np

from src.native import LIB, vector
from src.packing import subset_index, subset_inverse
from src.race import BASE, first_interval, neglog, rng_for

STEPS = 255
DIV = 4


@cache
def capacity(vocab, size):
    """Largest capacity up to 64, with a slack bin for unfilled positions."""
    if size < 1 or vocab < 2:
        raise ValueError("Bad histogram shape")
    lo, hi = 0, 1
    while (math.comb(vocab + hi, hi) - 1).bit_length() <= size * 8:
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if (math.comb(vocab + mid, mid) - 1).bit_length() <= size * 8:
            lo = mid
        else:
            hi = mid
    return min(lo, 64)


def encode(vocab, size, labels):
    m = capacity(vocab, size)
    if len(labels) > m or any(i < 0 or i >= vocab for i in labels):
        raise ValueError("Invalid multiset")
    padded = sorted(labels) + [vocab] * (m - len(labels))
    rank = subset_index([i + j for j, i in enumerate(padded)])
    return int(rank).to_bytes(size, "little")


def decode(vocab, data):
    m = capacity(vocab, len(data))
    ids = subset_inverse(vocab + m, m, int.from_bytes(data, "little"))
    return [i - j for j, i in enumerate(ids) if i - j < vocab]


def pmf(mean, s):
    if not mean:
        return float(s == 0)
    return math.exp(-mean + s * math.log(mean) - math.lgamma(s + 1))


@cache
def retained(m, steps=STEPS, div=DIV):
    """Probabilities of 0 through m retained i.i.d. marks, in this order."""
    u = 1.0 / div
    out = []
    for s in range(m + 1):
        # Compute Pr(Poisson(u)>m-s) by a positive series to avoid cancellation.
        survival = math.fsum(pmf(u, r) for r in range(m - s + 1, m - s + 60))
        value = pmf(steps * u, s) + survival * math.fsum(
            pmf(j * u, s) for j in range(steps)
        )
        out.append(value)
    if abs(math.fsum(out) - 1.0) > 1e-11:
        raise ArithmeticError("Poisson probabilities do not telescope")
    return tuple(x / math.fsum(out) for x in out)


@cache
def bound(m):
    prob = retained(m)
    f = sum(prob[j] * (1.0 - 1.0 / j) ** (j - 1) / j for j in range(1, m + 1))
    return (3 - 2 * math.sqrt(2)) * prob[0], f


def heads(tails, widths, vocab):
    """Lexicographic minimization of the averaged tail bound with nested budgets."""
    choices = []
    prev = 0
    for w in reversed(widths):
        scores = []
        for h in range(w):
            m = capacity(vocab, 7 * (w - h) - 1)
            a, b = bound(m)
            v = np.where(tails[h] > 0, a + b * tails[h], 0.0)
            if choices:
                nested = (choices[-1] <= h) & (h <= choices[-1] + w - prev)
                v = np.where(nested, v, np.inf)
            scores.append(v)
        choices.append(np.argmin(np.stack(scores), axis=0))
        prev = w
    return list(reversed(choices))


def schedule(s, widths, vocab):
    """Conditional diagonal given the eventual emitted label."""
    tails = [np.ones_like(s["tv"])] + [s[f"tail{j}"] for j in range(1, max(widths))]
    out = []
    for w, h in zip(widths, heads(tails, widths, vocab), strict=True):
        fail = np.zeros_like(s["tv"])
        for j in range(w):
            m = capacity(vocab, 7 * (w - j) - 1)
            rho = s[f"miss{j}"] if j else (1 - s["tv"])
            active = (j == h) & (tails[j] > 0)
            fail[active] = np.polynomial.polynomial.polyval(rho[active], retained(m))
        out.append(s["full"] - fail * (s["full"] - s["gumbel"]))
    return out


class Counts:
    """A Poisson clock per label, accessed lazily.

    Ceiling decisions compare sums of log intervals with integer-scaled
    boundaries. Equality at any fixed positive boundary has probability zero.
    """

    def __init__(self, vocab, seed):
        self.seed = int(seed)
        self.vocab = vocab
        self.first = rng_for(seed, 20).integers(BASE, size=vocab, dtype=np.uint32)

    def candidates(self, p, total, steps=STEPS):
        # A label can enter by time STEPS/DIV only if U <= STEPS*p/(DIV*total).
        # Use the lower endpoint of U. Saturate the potentially wide RHS.
        if (
            vector(p)
            and vector(self.first)
            and len(self.first) == len(p)
            and 0 < total < BASE
            and DIV == 4
        ):
            ids = np.empty(len(p), dtype=np.uint32)
            n = LIB.clock_screen(
                self.first.ctypes.data,
                p.ctypes.data,
                len(p),
                total,
                steps,
                ids.ctypes.data,
            )
            return ids[:n]
        scale = (BASE // DIV) * steps
        safe = (2**64 - 1) // scale
        lhs = self.first.astype(np.uint64) * np.uint64(total)
        rhs = p.astype(np.uint64) * np.uint64(scale)
        return np.flatnonzero((p > 0) & ((p > safe) | (lhs <= rhs)))

    def interval(self, i, r, w, depth):
        if depth == 1 and LIB is not None:
            return first_interval(w)
        a = int(w)
        if depth > 1:
            for d in rng_for(self.seed, 22, i, r).integers(
                BASE, size=depth - 1, dtype=np.uint32
            ):
                a = (a << 32) | int(d)
        den = 1 << (32 * depth)
        b = den - a
        bits = 32 * depth + 24
        return neglog(b, den, bits)[0], neglog(b - 1, den, bits)[1] if b > 1 else None

    def levels(self, i, mass, total, limit, steps=STEPS):
        """First grid index admitting each point, stopping on a late point."""
        i, mass, total = int(i), int(mass), int(total)
        if not mass or not limit:
            return
        if not (0 < total and 0 < mass):
            raise ValueError("Invalid threshold")
        # The client may compare q_i > total. A server compares only p_i <= total.
        words = [int(self.first[i])]
        depth = 1
        left = right = 0
        for r, w in enumerate(words):
            lo, hi = self.interval(i, r, w, depth)
            left += lo
            right = right + hi if hi is not None else None
            while True:
                den = mass << (32 * depth + 24)
                a = left * total * DIV // den + 1
                if a > steps:
                    return
                if right is not None:
                    b = (right * total * DIV + den - 1) // den
                    if a == b:
                        yield a
                        break
                depth += 1
                spans = [
                    self.interval(i, k, x, depth) for k, x in enumerate(words[: r + 1])
                ]
                left = sum(l for l, _ in spans)
                right = (
                    sum(h for _, h in spans)
                    if all(h is not None for _, h in spans)
                    else None
                )

            if r == 0 and limit > 1:
                words.extend(
                    rng_for(self.seed, 21, i).integers(
                        BASE, size=limit - 1, dtype=np.uint32
                    )
                )

    def send(self, p, total, size):
        if not total:
            return bytes(size + 1)
        m = capacity(self.vocab, size)
        # The first overflow determines the same packet even if we never
        # materialize arrivals at later exposures. Retry with the same tapes.
        steps = min(STEPS, DIV * (2 * m + 4))
        while True:
            events = []
            for i in self.candidates(p, total, steps):
                events.extend(
                    (j, int(i)) for j in self.levels(i, p[i], total, m + 1, steps)
                )
            if len(events) > m or steps == STEPS:
                break
            steps = min(STEPS, 2 * steps)
        events.sort()
        last = STEPS if len(events) <= m else events[m][0] - 1
        labels = [i for j, i in events if j <= last]
        return bytes([last]) + encode(self.vocab, size, labels)

    def recover(self, q, total, data, multiplier=1):
        """Recover only the joint histogram of each token and its hit indicator."""
        last = data[0]
        labels = decode(self.vocab, data[1:])
        if not last and labels:
            raise ValueError("Points before the first grid time")
        out = []
        start = 0
        while start < len(labels):
            i = labels[start]
            end = start + 1
            while end < len(labels) and labels[end] == i:
                end += 1
            n = end - start
            common = sum(
                j <= last for j in self.levels(i, int(q[i]) * multiplier, total, n)
            )
            out.extend([(i, False)] * common)
            out.extend([(i, True)] * (n - common))
            start = end
        return out


def residual(q, head_info, buf, seed, rng):
    """Private head decisions and a fresh permutation of recovered marks."""
    tail, d, ids = head_info
    if not tail and not d:
        return None
    if tail:
        marks = Counts(len(q), seed).recover(q, tail, buf)
        rng.shuffle(marks)
    else:
        marks = [(None, False)]
    for token, hit in marks:
        u = int(rng.integers(tail + d))
        if u < d:
            for i, c in ids:
                if u < c:
                    return i
                u -= c
            raise ValueError("Head mass mismatch")
        if hit:
            return token
    return None
