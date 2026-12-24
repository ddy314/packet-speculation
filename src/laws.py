"""Sampling laws used both in generation and in conditional replay."""

import torch


def law(logits, temperature=1.0, top_k=0, top_p=1.0):
    if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Invalid sampling law")
    x = logits.to(torch.float64) / temperature
    if top_k or top_p < 1:
        if top_k:
            vs, ids = x.topk(min(top_k, x.shape[-1]), dim=-1, sorted=True)
        else:
            vs, ids = x.sort(dim=-1, descending=True, stable=True)
        w = vs.softmax(-1)
        if top_p < 1:
            mass_before = w.cumsum(-1) - w
            w = torch.where(mass_before < top_p, w, 0.0)
            w = w / w.sum(-1, keepdim=True)
        return torch.zeros_like(x).scatter_(-1, ids, w)
    return x.softmax(-1)


def quantile(p, u):
    cumulative = p.cumsum(-1)
    # u in [0,1). Count CDF entries <= u, avoiding a rounded-down last boundary.
    cumulative[..., -1] = 1.0
    return torch.searchsorted(
        cumulative, u.contiguous().unsqueeze(-1), right=True
    ).squeeze(-1)
