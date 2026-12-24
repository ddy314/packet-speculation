"""Counterfactual verifier-call accounting on a fixed emitted path.

The current round has already been paid for. A failed proposal starts a new
paid call at the next token. A success keeps the current round, possibly
spending one packet. After L successes the next token is a free bonus.
"""

from __future__ import annotations

import numpy as np

from src.renewal import renew


def value(diagonals, keep, lengths, block):
    """Return boundary cost and advantages of a matched label with or without spend.

    diagonals[b] is the conditional acceptance given b packets already spent.
    The last element is the fallback. The last state charges no packet.
    """
    d = np.stack(diagonals)
    r, b, n = d.shape
    call = np.zeros((b, n + 1))
    free = np.zeros((r, block + 1, b))
    stay = np.zeros((r, block, b, n))
    spend = np.zeros_like(stay)
    for t in range(n - 1, -1, -1):
        active = lengths > t
        stay[:, :, :, t] = (call[:, t + 1] - free[:, 1:]) * active
        spend[:-1, :, :, t] = stay[1:, :, :, t]
        spend[-1, :, :, t] = stay[-1, :, :, t]
        hit = d[:, None, :, t]
        used = hit - keep[:, t]
        free[:, :block] = (
            call[:, t + 1]
            - stay[:, :, :, t] * hit
            + (stay[:, :, :, t] - spend[:, :, :, t]) * used
        ) * active
        free[:, block] = call[:, t + 1] * active
        call[:, t] = (1.0 + free[0, 0]) * active
    return call[:, 0], stay, spend


def occupied(d, lengths, block):
    """Probability of visiting each verification slot given this emitted path."""
    _, starts = renew(d, lengths, block)
    state = np.zeros((block, *d.shape))
    state[0] = starts
    for j in range(1, block):
        state[j, :, 1:] = state[j - 1, :, :-1] * d[:, :-1]
    return state * (np.arange(d.shape[1])[None, :] < lengths[:, None])


def decompose(base, edit, lengths, block):
    """Path-specific performance difference. Positive entries save target calls."""
    v, stay, _ = value([base], np.zeros_like(base), lengths, block)
    occ = occupied(edit, lengths, block)
    effect = (occ * stay[0]).sum(0) * (edit - base)
    if not np.allclose(
        v - renew(edit, lengths, block)[0], effect.sum(1), atol=1e-9, rtol=1e-10
    ):
        raise ValueError("Value identity failed")
    return effect


def recovery(s, lengths, block, m):
    """Ordinary maximal acceptance, with m independent samples per recovery reply.

    Return integrated rejections, number needing a second packet, total extra
    round trips (unlimited retry), and count exceeding the kth retry.
    """
    d = s["full"]
    visited = occupied(d, lengths, block).sum(0)
    delta = s["tv"]
    with np.errstate(divide="ignore"):
        logmiss = m * np.log1p(-delta)
    miss = np.exp(logmiss)
    one_minus = -np.expm1(logmiss)
    retries = np.divide(
        delta * miss, one_minus, out=np.zeros_like(d), where=one_minus > 0
    )
    count = visited * delta
    out = {
        "rejections": count.sum(-1),
        "refills": (count * miss).sum(-1),
        "extra": (visited * retries).sum(-1),
    }
    for k in (2, 3, 4, 8, 16, 32, 64, 128, 256, 1024):
        out[f"extra_ge{k}"] = (count * (miss**k)).sum(-1)
    return out
