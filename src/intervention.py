"""Distribution-preserving target controls and interventions on the draft only."""

from __future__ import annotations

import torch

from src.statistics import get, safe_div


def split_six(q, y):
    top, ids = q.topk(6, -1)
    inside = (ids == y[:, None]).any(-1)
    return ids, top.sum(-1).clamp(0.0, 1.0), inside


def attributes(p, q, y):
    py = get(p, y)
    qy = get(q, y)
    ids, h, inside = split_six(q, y)
    # Summing residuals directly avoids cancellation for almost deterministic inputs.
    c = torch.minimum(p, q)
    delta = (q - p).abs().sum(-1) * 0.5
    surplus = (p - q).clamp(min=0)
    loss = (surplus - p * delta[:, None]).abs().sum(-1) * 0.5
    head_p = p.gather(1, ids)
    head_q = q.gather(1, ids)
    head_c = c.gather(1, ids)
    a = c.sum(-1)
    t1 = (1.0 - h).clamp(0.0, 1.0)
    head_gain = (torch.minimum(head_p, head_q / h[:, None]) - head_c).sum(-1)
    tail_loss = (a - head_c.sum(-1)).clamp(min=0.0)
    # One-sided improvement slope when moving from q toward its top-six conditional.
    short = (head_p > head_q).double() * head_q
    lost = torch.where(p >= q, q, 0.0).sum(-1) - (
        torch.where(head_p >= head_q, head_q, 0.0)
    ).sum(-1)
    slope = t1 / h * short.sum(-1) - lost
    out = {
        "qh": h,
        "ph": head_p.sum(-1),
        "head": inside.double(),
        "eq": -torch.xlogy(q, q).sum(-1),
        "ep": -torch.xlogy(p, p).sum(-1),
        "gain": head_gain,
        "loss": tail_loss,
        "slope": slope,
        "null_bias": loss,
        "tv": delta,
        "support": (p > 0).sum(-1).double(),
    }

    def cap(w):
        return (w / py).clamp(0.0, 1.0)

    full = cap(qy)
    out["raw"] = full
    qt = torch.where(inside, qy / h, 0.0)
    out["hard"] = cap(qt)
    for b in (25, 50, 75):
        out[f"partial{b}"] = cap(qy + (qt - qy) * (b / 100))
    # Vary temperature without changing token support.
    for b in (50, 70, 85, 115, 130):
        temp = q.pow(100 / b)
        temp = temp / temp.sum(-1, keepdim=True)
        t = get(temp, y)
        out[f"temp{b}"] = cap(t)
        if b == 70:
            # A missing group below the rounding threshold uses the specified fallback.
            hot_h = temp.gather(1, ids).sum(-1).clamp(0.0, 1.0)
            new_mass = torch.where(inside, hot_h, (1.0 - hot_h).clamp(0.0, 1.0))
            old_mass = torch.where(inside, h, (1.0 - h).clamp(0.0, 1.0))
            out["mass"] = cap(
                torch.where(old_mass > 1.0e-14, qy * safe_div(new_mass, old_mass), t)
            )
            out["shape"] = cap(
                torch.where(new_mass > 1.0e-14, t * safe_div(old_mass, new_mass), qy)
            )
            out["sharptv"] = (p - temp).abs().sum(-1) * 0.5
            out["sharph"] = hot_h
    return out
