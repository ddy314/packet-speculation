"""Further controls on exactly the same emitted positions as the main pair."""

from __future__ import annotations

from functools import cache
from math import comb

import torch

from src.statistics import get, lattice_y, stats


@cache
def public_units(v, k, cap):
    """A public quantile selects the proposal from its transmitted distribution."""
    space = (1 << (8 * ((cap - 8) // 4))) // comb(v, k)
    if space < k:
        return 0
    lo, hi = 1, 2**31 - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if comb(mid + k - 1, k - 1) <= space:
            lo = mid
        else:
            hi = mid - 1
    return lo


def sparse_public(q, py, y, cap, k):
    n = public_units(q.shape[-1], k, cap)
    if n < 1:
        return torch.zeros_like(py)
    heads, idx = q.topk(k, dim=-1)
    vals = heads / heads.sum(-1, keepdim=True)
    match = idx == y[:, None]
    yi = match.long().argmax(-1)
    v = lattice_y(vals, yi, n)
    return torch.where(match.any(-1), v / py, 0.0).clamp(max=1.0)


def controls(p, q, y):
    py = get(p, y)
    out = {}
    # Give the sparse competitor both public proposal randomness and a separate
    # temperature. Store each feasible setting, including the support-size scan.
    for temp in (50, 70, 85, 100):
        if temp == 100:
            law = q
        else:
            w = q.pow(100 / temp)
            law = w / w.sum(-1, keepdim=True)
        for cap, ks in ((64, (4, 5, 6, 7)), (128, (8, 10, 11, 12, 13, 14, 15, 16))):
            for k in ks:
                if public_units(p.shape[-1], k, cap) > 0:
                    out[f"s{cap}_{k}_{temp}"] = sparse_public(law, py, y, cap, k)
        if temp == 100:
            continue
        e = stats(p, law, y, heads=range(1, 8), lattices=(), sparse=(), packed=False)
        for name in (
            "full",
            "gumbel",
            "iid",
            "time",
            "tv",
            *[f"miss{j}" for j in range(1, 8)],
        ):
            out[f"t{temp}_{name}"] = e[name]
    return out
