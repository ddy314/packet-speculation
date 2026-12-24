"""Conditional simulation of only the feedback a client can observe.

All policies use the same two expert vectors at a prefix. The last dimension
indexes experts or the vocabulary as indicated. Q is their convex mixture.
"""

from __future__ import annotations

import torch


def at(x, indices):
    return x.gather(-1, indices.unsqueeze(-1)).squeeze(-1)


def safe_ratio(x, y):
    return x / torch.where(y == 0, 1.0, y)


def importance(r, q, gamma):
    return safe_ratio(r, q + gamma * r)


def observation(p, q, y, h, m, coins, noise):
    """Simulate X, a packet-use indicator and analytic transition probabilities.

    All tensors are stacked by active trajectory (including policy replicas).
    p can be expanded with stride zero. The final label y came from p. The
    gate is independent of Y, so its success probability is unchanged here.
    """
    py, qy = at(p, y), at(q, y)
    # m=0 selects the unconditional Gumbel transition.
    positive = (q - p).clamp_min(0.0)
    delta = positive.sum(-1).clamp(0.0, 1.0)
    top, ids = p.topk(7, dim=-1)
    common = torch.minimum(top, q.gather(-1, ids)).cumsum(-1)
    removed = torch.where(h > 0, at(common, (h - 1).clamp(min=0)), 0.0)
    rho = (1.0 - safe_ratio(delta, (1.0 - removed).clamp_min(0.0))).clamp(0.0, 1.0)
    failure = torch.where(m > 0, rho**m, 1.0)
    full = (qy / py).clamp(max=1.0)
    denominator = torch.maximum(qy[..., None] * p, py[..., None] * q).sum(-1)
    shared = safe_ratio(qy, denominator)
    alpha = safe_ratio(py, qy).clamp(0.0, 1.0)
    keep = shared * (-torch.expm1(denominator / py * torch.log1p(-alpha)))
    hit = full - failure * (full - shared)
    # Conditional on a successful gate and Y=y, a mismatch has X proportional
    # to the draft excess. For the shared branch condition the exponential
    # race on Z=y. Its winning time has unit rate and the remaining clocks
    # restart independently using memorylessness.
    fail = coins[0] < failure
    match = coins[1] < full
    # For fallback mismatches, sample X conditional on Z=y *without* also
    # conditioning on X!=y. The race itself supplies the match bit.
    times = p * (-torch.log1p(-coins[3])[..., None]) + noise
    x_race = (q / times).argmax(-1)
    match = torch.where(fail, x_race == y, match)
    # A marginally equivalent independent draw is sufficient for whether the
    # race tie is also an ordinary acceptance. No other race information is
    # revealed to the learner.
    safe_match = match & (coins[2] < safe_ratio(keep, torch.where(fail, shared, full)))
    u = coins[4] * delta
    cdf = positive.cumsum(-1)
    # Guard against a last ulp discrepancy between different reductions.
    u = torch.minimum(u, torch.nextafter(cdf[..., -1], torch.zeros_like(u)))
    x_excess = (
        torch.searchsorted(cdf, u.contiguous().unsqueeze(-1), right=True)
        .squeeze(-1)
        .clamp(max=q.shape[-1] - 1)
    )
    x = torch.where(fail, x_race, torch.where(match, y, x_excess))
    return x, hit, keep, safe_match, delta


def update_signal(mode, p, q, r0, r1, x, y, gamma):
    """Difference in losses of the sharp and raw experts. Full is an oracle."""
    den = at(q, x)
    gap = importance(at(r1, x), den, gamma) - importance(at(r0, x), den, gamma)
    if mode == "centered":
        unbiased = safe_ratio(at(r1, x) - at(r0, x), den)
        return ((den > at(p, x)).to(den.dtype) - 0.5) * unbiased
    if mode == "sign":
        return (den > at(p, x)) * gap
    if mode == "reject":
        return (x != y) * gap
    if mode == "output":
        return safe_ratio(at(r0, y) - at(r1, y), at(q, y))
    if mode == "teacher":
        return ((q > p) * (r1 - r0)).sum(-1)
    if mode == "fixed":
        return torch.zeros_like(den)
    raise ValueError(mode)
