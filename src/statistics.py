"""Per-emitted-token sufficient statistics. All distributional reductions use float64."""

from __future__ import annotations

import torch

from src.packing import lattice, sparse_options


def get(x, y):
    return x.gather(1, y[:, None]).squeeze(1)


def safe_div(a, b):
    return torch.where(b > 0, a / torch.where(b > 0, b, 1.0), 0.0)


def lattice_y(q, y, n):
    """Probability of the emitted token under the nearest 1/n lattice drafter.

    Allocate the remaining units to largest fractional parts, breaking ties by
    ascending token ID. Only the rank of the emitted token is needed.
    """
    scaled = q * n
    floor = scaled.floor()
    rest = n - floor.sum(-1)
    f = scaled - floor
    fy = get(f, y)
    keys = torch.arange(q.shape[1], device=q.device)[None]
    rank = ((f > fy[:, None]) | ((f == fy[:, None]) & (keys < y[:, None]))).sum(-1)
    return (get(floor, y) + (rank < rest)) / n


def stats(
    p,
    q,
    y,
    heads=(*range(1, 13), 16, 32),
    lattices=(1, 2, 4, 8, 16, 32),
    sparse=(1, 2, 4, 8, 16, 32),
    packed=True,
):
    """Each diagonal is already divided by p_y, conditional on the target path."""
    py, qy = get(p, y), get(q, y)
    if not torch.all(py > 0):
        raise ValueError("Zero likelihood target token")
    common = torch.minimum(p, q)
    a = common.sum(-1).clamp(0, 1)
    overlap = (qy / py).clamp(max=1.0)
    # d_i/p_i = q_i / sum_j max(p_i q_j, q_i p_j)
    den = torch.maximum(py[:, None] * q, qy[:, None] * p).sum(-1)
    g = safe_div(qy, den).clamp(0, 1)
    alpha = safe_div(py, qy).clamp(max=1.0)
    # Conditional on X=i the exponential winning time is Exp(1). Its conditional
    # coincidence hazard is den/p_i - 1, independent of the winning label's mass.
    hazard = den / py
    w_time = g * (-torch.expm1(hazard * torch.log1p(-alpha)))
    w_iid = g * alpha
    # Conditional Gumbel diagonal is zero if q_y is zero.
    w_time = torch.where(qy > 0, w_time, 0.0)
    out = {
        "p": py,
        "q": qy,
        "tv": 1.0 - a,
        "full": overlap,
        "gumbel": g,
        "independent": qy,
        "time": w_time,
        "iid": w_iid,
        "entropy": -torch.xlogy(p, p).sum(-1),
        "head_mass": p.amax(-1),
        "dot": (p * q).sum(-1),
    }
    out["range_q"] = (q > 0).sum(-1).double()
    out["range_p"] = (p > 0).sum(-1).double()
    if heads:
        pv, pi = p.topk(max(heads), -1)
        matched = torch.minimum(pv, q.gather(1, pi)).cumsum(-1)
        p_head = pv.cumsum(-1)
        out["rankp"] = (
            torch.where(
                pi == y[:, None],
                torch.arange(1, len(pv[0]) + 1, device=p.device)[None, :],
                len(pv[0]) + 1,
            )
            .amin(-1)
            .double()
        )
        for h in heads:
            m = matched[:, h - 1]
            out[f"tail{h}"] = (1.0 - p_head[:, h - 1]).clamp(0.0, 1.0)
            out[f"miss{h}"] = safe_div(
                (a - m).clamp(min=0.0), (1.0 - m).clamp(min=0.0)
            ).clamp(max=1.0)
            # A strong sparse target baseline: couple each head label exactly.
            # On leftover mass the client samples the target complement
            # independently, using one server-supplied conditional tail draw.
            inside = (pi[:, :h] == y[:, None]).any(-1)
            out[f"known{h}"] = torch.where(
                inside, overlap, safe_div(qy, 1.0 - m)
            ).clamp(0.0, 1.0)
    if sparse:
        qv, qi = q.topk(max(max(sparse), 32), -1)
        q_head = qv.cumsum(-1)
        for h in sparse:
            inside = (qi[:, :h] == y[:, None]).any(-1)
            out[f"top{h}"] = torch.where(
                inside, qy / (py * q_head[:, h - 1]), 0.0
            ).clamp(max=1.0)
    if packed:
        for cap in (64, 128):
            n = lattice(q.shape[-1], cap)
            out[f"qsv{cap}"] = (lattice_y(q, y, n) / py).clamp(max=1.0)
            for h, n in sparse_options(q.shape[-1], cap).items():
                # Ties in the weak composition quantizer use the selected rank.
                restricted = qv[:, :h] / q_head[:, h - 1, None]
                match = qi[:, :h] == y[:, None]
                ry = match.long().argmax(-1)
                val = lattice_y(restricted, ry, n)
                out[f"packed{cap}_{h}"] = torch.where(
                    match.any(-1), val / py, 0.0
                ).clamp(max=1.0)
    for n in lattices:
        out[f"grid{n}"] = (lattice_y(q, y, n) / py).clamp(max=1.0)
    return out
