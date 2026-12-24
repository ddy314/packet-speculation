"""Shared exponential sampling with integer input masses and certified comparisons.

All decisions in CertifiedRace are made by integer inequalities. A floating-point
guess is used solely to select a convenient candidate for a safe upper bound.
The stochastic specification uses independent infinite streams of fair bits. As
in ordinary sampling code, finite seeds index a reproducible pseudorandom stream.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from src.native import LIB, vector

BASE = 2**32
TOTAL = BASE - 1


def counts(probabilities, total=TOTAL):
    """Round ordered cumulative boundaries. The specified law is the result."""
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 1
        or len(p) == 0
        or np.any(p < 0)
        or not np.isfinite(p).all()
        or not 0 < total <= TOTAL
    ):
        raise ValueError("Expected a finite nonnegative vector and a 32-bit total")
    cdf = np.cumsum(p)
    if cdf[-1] <= 0 or not np.isfinite(cdf[-1]):
        raise ValueError("Empty or unbounded measure")
    cdf = np.rint((cdf / cdf[-1]) * total).astype(np.uint64)
    cdf[-1] = total
    cdf[1:] -= cdf[:-1]
    return cdf.astype(np.uint32)


def _atanh2(num, den, bits):
    """Integer enclosure of 2^bits * 2 atanh(num/den), for 0 <= num/den <= 1/3."""
    if not num:
        return 0, 0
    assert 0 < num and 3 * num <= den
    lo = hi = 0
    pl = (num << bits) // den
    pu = -(-(num << bits) // den)
    a, b = num * num, den * den
    # Remainder <= (3/4)*9^(-terms), before scaling.
    for j in range((bits + 2) // 3):
        lo += (2 * pl) // (2 * j + 1)
        hi += -((-2 * pu) // (2 * j + 1))
        pl = pl * a // b
        pu = -((-pu * a) // b)
    return lo, hi + 1


@cache
def _ln2(bits):
    return _atanh2(1, 3, bits)


def neglog(n, d, bits):
    """Enclose -log(n/d) scaled by 2^bits, reducing n/d to [1/2,1]."""
    if not 0 < n <= d:
        raise ValueError("Logarithm outside (0,1]")
    k = max(0, d.bit_length() - n.bit_length() - 1)
    if (n << (k + 1)) < d:
        k += 1
    a = n << k
    l, u = _atanh2(d - a, d + a, bits)
    l2, u2 = _ln2(bits)
    return k * l2 + l, k * u2 + u


def first_interval(word):
    """Fast enclosure in units of 2^-56 after seeing the first word."""
    a = BASE - int(word)
    return LIB.log_floor56(a), LIB.log_floor56(a - 1) + 256 if a > 1 else None


def rng_for(seed, channel, *indices):
    """Separate streams for race words, refinements, probes and private coins."""
    return np.random.default_rng(
        np.random.SeedSequence(int(seed), spawn_key=(channel, *map(int, indices)))
    )


class CertifiedRace:
    def __init__(self, size, seed):
        self.seed = int(seed)
        self.words = rng_for(seed, 0).integers(BASE, size=size, dtype=np.uint32)
        self.depth = 1

    def digits(self, i, depth):
        value = int(self.words[i])
        if depth > 1:
            for word in rng_for(self.seed, 1, i).integers(
                BASE, size=depth - 1, dtype=np.uint32
            ):
                value = (value << 32) | int(word)
        return value

    def interval(self, i, depth):
        self.depth = max(self.depth, depth)
        if depth == 1 and LIB is not None:
            return first_interval(self.words[i])
        den = 1 << (32 * depth)
        a = den - self.digits(i, depth)
        bits = 32 * depth + 24
        lo = neglog(a, den, bits)[0]
        hi = neglog(a - 1, den, bits)[1] if a > 1 else None
        return lo, hi

    def shortlist(self, mass):
        # With U in [w/B,(w+1)/B], w/B <= -log(1-U) <= (w+1)/(B-w-1).
        # Upper bound from *any* positive-mass index works even on a poor guess.
        w = self.words
        if vector(w) and vector(mass) and len(w) == len(mass):
            out = np.empty(len(w), dtype=np.uint32)
            n = LIB.race_screen(
                w.ctypes.data, mass.ctypes.data, len(w), out.ctypes.data
            )
            if not n:
                raise ValueError("All masses are zero")
            return out[:n]
        hint = np.divide(
            w, mass, out=np.full(len(w), np.inf), where=mass != 0, dtype=np.float64
        )
        j = int(np.argmin(hint))
        if not mass[j]:
            raise ValueError("All masses are zero")
        v = int(w[j]) + 1
        if v == BASE:
            return np.flatnonzero(mass)
        upper = (BASE * v + BASE - v - 1) // (BASE - v)
        lhs = w.astype(np.uint64) * np.uint64(mass[j])
        # Saturate on the right. No overflow is allowed to remove a contender.
        safe = (2**64 - 1) // upper
        rhs = mass.astype(np.uint64) * np.uint64(upper)
        mask = lhs <= rhs
        if safe < TOTAL:
            mask |= mass > safe
        return np.flatnonzero(mask & (mass > 0))

    def draw(self, mass):
        mass = np.asarray(mass, dtype=np.uint32)
        if mass.shape != self.words.shape:
            raise ValueError("Incompatible vocabulary")
        ids = list(map(int, self.shortlist(mass)))
        depth = 1
        while len(ids) > 1:
            candidates = [(i, int(mass[i]), *self.interval(i, depth)) for i in ids]
            best_u, best_n = None, None
            for _, n, _, u in candidates:
                if u is not None and (best_u is None or u * best_n < best_u * n):
                    best_u, best_n = u, n
            if best_u is not None:
                ids = [i for i, n, l, _ in candidates if l * best_n <= best_u * n]
            depth += 1
        return ids[0]

    def accepts(self, x, px, qx, total=TOTAL):
        px, qx, total = int(px), int(qx), int(total)
        if not (0 < qx <= total and 0 <= px <= total):
            raise ValueError("Invalid mass at the proposal")
        if px >= qx:
            return True
        if not px:
            return False
        depth = 1
        while True:
            l, u = self.interval(x, depth)
            a, b = neglog(qx - px, qx, 32 * depth + 24)
            if u is not None and u * total < qx * a:
                return True
            if l * total > qx * b:
                return False
            depth += 1


class FloatRace(CertifiedRace):
    """Numerical comparator for timing audits. Shares the leading 32 bits."""

    def exponentials(self):
        if not hasattr(self, "e"):
            mid = (self.words.astype(np.float64) + 0.5) / BASE
            self.e = -np.log1p(-mid)
        return self.e

    def draw(self, mass):
        x = np.asarray(mass)
        if not x.any():
            raise ValueError("All masses are zero")
        return int(np.argmax(x / self.exponentials()))

    def accepts(self, x, px, qx, total=TOTAL):
        if px >= qx:
            return True
        return bool(
            -np.expm1(-self.exponentials()[x] * int(total) / int(qx)) * int(qx)
            < int(px)
        )
