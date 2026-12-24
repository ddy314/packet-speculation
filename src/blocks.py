"""Conditional replay of joint block verifiers on a fixed target path.

Variables named ratio are uncapped q_y / p_y. State s is the probability
that a recursive verifier produces a nonempty continuation.
"""

from __future__ import annotations

import numpy as np

from src import histogram
from src.renewal import choose_heads

WIDE = (3, 3, 3, 2)
NARROW = (1, 1, 0, 0)


def shift(x, n):
    result = np.zeros_like(x)
    if not n:
        return x
    result[:, :-n] = x[:, n:]
    return result


def uncapped(s):
    # Temperature transforms override the proposal ratio, not the raw mass columns.
    if "ratio" in s:
        return s["ratio"]
    return np.divide(s["q"], s["p"], out=np.zeros_like(s["p"]), where=s["p"] > 0)


def optimal(ratio, block=4):
    """Conditional survival through each slot of full-information block verification."""
    c = np.ones_like(ratio)
    best = c
    out = []
    for j in range(block):
        c = c * shift(ratio, j)
        best = np.minimum(best, c)
        out.append(best)
    return np.stack(out)


def count(survival, lengths, return_starts=False):
    """An all-matched invocation emits a bonus after the last draft."""
    block, b, n = survival.shape
    lengths = np.asarray(lengths)
    move = np.empty((block + 1, b, n))
    move[0] = 1.0 - survival[0]
    move[1:-1] = survival[:-1] - survival[1:]
    move[-1] = survival[-1]
    if np.min(move) < -1.0e-8 or not np.isfinite(move).all():
        raise ValueError("Bad block survival probabilities")
    start = np.zeros((b, n + block + 1))
    start[:, 0] = 1.0
    for t in range(n):
        start[:, t + 1 : t + block + 2] += start[:, t, None] * move[:, :, t].T
    start = start[:, :n] * (np.arange(n)[None, :] < lengths[:, None])
    return (start.sum(1), start) if return_starts else start.sum(1)


def advance(s, r):
    """Return the conditional extension probability and the child's next weight."""
    a = np.divide(r, s, out=np.zeros_like(s), where=s > 0)
    nxt = np.divide(s, r, out=np.ones_like(s), where=r > 0)
    return np.minimum(1.0, a), np.minimum(1.0, nxt)


def heads(s, widths, vocab, compact):
    tails = [np.ones_like(s["p"])] + [s[f"tail{i}"] for i in range(1, max(widths))]
    method = histogram.heads if compact else choose_heads
    extra = (vocab,) if compact else ()
    return {w: method(tails, (w,), *extra)[0] for w in set(widths) if w > 0}


def miss_from_rho(rho, tail, w, h, vocab, compact):
    if not compact:
        return rho ** (w - h)
    m = histogram.capacity(vocab, 7 * (w - h) - 1)
    return np.where(
        tail > 0, np.polynomial.polynomial.polyval(rho, histogram.retained(m)), 0.0
    )


def bounded(s, widths, vocab, compact, *, diagnostic=False):
    """Integrate every sequence of packet hits. LSB encodes the latest branch.

    rho columns store (A_s - M_s)/(1-M_s) per possible incoming weight.
    Using the unit-weight values everywhere is an ablation, not exact replay.
    """
    ratio = uncapped(s)
    chosen = heads(s, widths, vocab, compact)
    states = [(0, np.ones_like(ratio), np.ones_like(ratio))]
    out = []
    for j, w in enumerate(widths):
        moved = []
        r = shift(ratio, j)
        g = shift(s["gumbel"], j)
        if w:
            h = shift(chosen[w], j)
        for mask, s0, weight in states:
            if w:
                f = np.zeros_like(s0)
                for a in range(w):
                    if not mask or diagnostic:
                        x = s[f"miss{a}"] if a else 1 - s["tv"]
                    else:
                        x = s[f"rho{mask}_{a}"]
                    tail = shift(s[f"tail{a}"], j) if a else 1.0
                    prob = miss_from_rho(shift(x, j), tail, w, a, vocab, compact)
                    f = np.where(h == a, prob, f)
                d, child = advance(s0, r)
                moved.append((2 * mask + 1, child, weight * (1 - f) * d))
            else:
                f = 1.0
            moved.append((2 * mask, s0, weight * f * g))
        states = moved
        out.append(sum(row[2] for row in states))
    surv = np.stack(out)
    if np.any(surv > optimal(ratio, len(widths)) + 2.0e-6):
        raise ValueError("Exceeded block prefix bound")
    return surv
