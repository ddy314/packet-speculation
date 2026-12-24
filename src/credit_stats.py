"""Additional per-label sufficient statistics for block verification.

For depths through four every possible state is obtained from at most three
previous optimal or fallback decisions. Evaluate all eight masks, including
the all-fallback mask whose state is always one.
"""

from __future__ import annotations

import numpy as np
import torch

from src.controls import public_units
from src.packing import lattice, sparse_options
from src.statistics import get, lattice_y, safe_div


def states(index, ratio, previous):
    a = np.ones((len(index), 8), dtype=np.float64)
    for j, ((row, t), r) in enumerate(zip(index, ratio, strict=True)):
        key = row["key"]
        if t:
            step, values = previous[key]
            if t != step:
                raise ValueError("Nonconsecutive prefixes")
            a[j] = values
        v = a[j, :4]
        nxt = np.ones(8, dtype=np.float64)
        nxt[::2] = v
        if r > 0:
            nxt[1::2] = np.minimum(1.0, v / r)
        previous[key] = (t + 1, nxt)
    return a


def packed_ratio(law, py, y, cap, k, *, public):
    if public:
        n = public_units(law.shape[-1], k, cap)
        vals, idx = law.topk(k, dim=-1)
        norm = vals.sum(-1, keepdim=True)
    else:
        n = sparse_options(law.shape[-1], cap)[k]
        vals, idx = law.topk(32, dim=-1)
        norm = vals.cumsum(-1)[:, k - 1, None]
        vals, idx = vals[:, :k], idx[:, :k]
    match = idx == y[:, None]
    yi = match.long().argmax(-1)
    v = lattice_y(vals / norm, yi, n)
    return torch.where(match.any(-1), v / py, 0.0)


def extra_sizes(law, py, y, temp):
    """Remaining top-k options up to 19 for a wider sparse-control audit."""
    data = {}
    for cap, original in ((64, {4, 5, 6, 7}), (128, {8, 10, 11, 12, 13, 14, 15, 16})):
        for k in range(1, min(20, law.shape[-1] + 1)):
            if k in original or not public_units(law.shape[-1], k, cap):
                continue
            data[f"more{cap}_{k}_{temp}"] = packed_ratio(
                law, py, y, cap, k, public=True
            )
    return data


def credit(p, q, y, index, history, temps=(100, 50, 70, 85), *, extend=False):
    out = {}
    py = get(p, y)
    out["target_mass"] = py
    for temp in temps:
        if temp == 100:
            law = q
        else:
            w = q.pow(100 / temp)
            law = w / w.sum(-1, keepdim=True)
        if extend:
            out.update(extra_sizes(law, py, y, temp))
        ratio = get(law, y) / py
        mask = torch.as_tensor(
            states(index, ratio.cpu().numpy(), history.setdefault(temp, {})),
            device=p.device,
        )
        top, ids = p.topk(32 if temp == 100 else 7, dim=-1)
        pv = top[:, :2]
        qv = law.gather(1, ids[:, :2])
        prefix = "" if temp == 100 else f"t{temp}_"
        out[prefix + "ratio"] = ratio
        for m in range(1, 8):
            s = mask[:, m, None]
            a = torch.minimum(s * p, law).sum(-1).clamp(0, 1)
            c = torch.minimum(s * pv, qv).cumsum(-1).clamp(0, 1)
            out[prefix + f"rho{m}_0"] = a
            for j in range(1, 3):
                h = c[:, j - 1]
                out[prefix + f"rho{m}_{j}"] = safe_div(
                    (a - h).clamp(min=0), 1 - h
                ).clamp(0, 1)
        for cap, ks in [(64, (4, 5, 6, 7)), (128, (8, 10, 11, 12, 13, 14, 15, 16))]:
            for k in ks:
                if public_units(p.shape[-1], k, cap) > 0:
                    out[f"pub{cap}_{k}_{temp}"] = packed_ratio(
                        law, py, y, cap, k, public=True
                    )
            k = 6 if cap == 64 else 11
            out[f"rk{cap}_{k}_{temp}"] = packed_ratio(law, py, y, cap, k, public=False)
            if temp == 100:
                out[f"lattice{cap}"] = lattice_y(law, y, lattice(q.shape[-1], cap)) / py
    return out
