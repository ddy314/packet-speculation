"""Exact renewal accounting on a target path, integrating all verification decisions."""

from __future__ import annotations

import numpy as np


def packets(s, h, m):
    if m < 0 or h < 0 or (h and not m):
        raise ValueError("Need at least one probe with a head")
    miss = s[f"miss{h}"] if h else 1 - s["tv"]
    return s["full"] - (s["full"] - s["gumbel"]) * miss**m


def padded(df):
    """Rows are completions. Columns are emitted positions. Missing suffixes are zero."""
    groups = df.groupby("key", sort=False)
    lengths = groups.size().to_numpy()
    keys = groups.size().index.to_numpy()
    n = int(lengths.max())
    if not np.array_equal(df.key, np.repeat(keys, lengths)):
        raise ValueError("Sort by (key,t) first")
    i = np.repeat(np.arange(len(keys)), lengths)
    t = df.t.to_numpy()
    if not np.array_equal(
        t, np.arange(len(df)) - np.repeat(lengths.cumsum() - lengths, lengths)
    ):
        raise ValueError("Bad positions")
    s = {}
    for k in df.columns.drop(["key", "t"]):
        x = np.zeros((len(keys), n), dtype=np.float64)
        x[i, t] = df[k].to_numpy()
        s[k] = x
    return keys, lengths, s


def renew(d, lengths, block, *, base=None, keep=None, bundles=None):
    """Expected number of target calls and per-position call probabilities.

    On a qualifying diagonal we spend one bundle with mass d - keep.
    For empty reserve we fall back to base. A mismatch consumes the corrected
    token, an all-match block consumes an additional bonus token.
    """
    if block < 1:
        raise ValueError("Block length must be positive")
    ordered = isinstance(d, (tuple, list))
    if ordered:
        if base is None or keep is None or not d:
            raise ValueError("Missing base or keep")
        bundles = len(d)
        seq = d
        d = seq[0]
    elif bundles is None or bundles >= block:
        bundles = 0
        base = d
    elif base is None or keep is None or bundles < 0:
        raise ValueError("A finite reserve requires both base and keep")
    b, n = d.shape

    # First construct cumulative probabilities of matching each possible prefix
    # for a round starting at each on-policy position, conditional on that path.
    def shifts(x):
        return np.pad(x, ((0, 0), (0, block)), mode="constant")

    base = shifts(base)
    if bundles:
        keep = shifts(keep)
        spend = (
            np.stack([shifts(e) - keep for e in reversed(seq)])
            if ordered
            else shifts(d) - keep
        )
    state = np.zeros((bundles + 1, b, n))
    state[-1] = 1.0
    moves = np.zeros((block + 1, b, n))
    before = 1.0
    for j in range(block):
        sl = np.s_[:, j : j + n]
        nxt = np.empty_like(state)
        nxt[0] = state[0] * base[sl]
        if bundles:
            nxt[1:] = state[1:] * keep[sl]
            nxt[:-1] += state[1:] * (spend[:, :, j : j + n] if ordered else spend[sl])
        state = nxt
        prob = state.sum(axis=0)
        moves[j] = before - prob
        before = prob
    moves[-1] = before
    start = np.zeros((b, n + block + 1))
    start[:, 0] = 1.0
    for t in range(n):
        start[:, t + 1 : t + block + 2] += start[:, t, None] * moves[:, :, t].T
    start = start[:, :n] * (np.arange(n)[None, :] < lengths[:, None])
    return start.sum(axis=1), start


def evaluate(df, block, policies):
    keys, lengths, s = padded(df)
    out = {}
    for name, policy in policies.items():
        d, opts = policy(s)
        out[name] = renew(d, lengths, block, **opts)[0]
    return keys, lengths, out


def envelope(tail, probes):
    """Distribution-free additive agreement bound for a head with tail mass tail."""
    return tail * (1.0 - 1.0 / probes) ** (probes - 1) / probes


def choose_heads(tails, widths):
    """Pick heads using only the server's P. Each larger packet retains the
    smaller packet's head size and probe count as lower bounds."""
    if not widths or min(widths) < 1 or list(widths) != sorted(widths, reverse=True):
        raise ValueError("Use nonincreasing positive packet widths")
    choices = []
    prev = 0
    for k in reversed(widths):
        scores = np.stack([envelope(tails[h], k - h) for h in range(k)])
        if choices:
            for h in range(k):
                scores[h] = np.where(
                    (choices[-1] <= h) & (h <= choices[-1] + k - prev),
                    scores[h],
                    np.inf,
                )
        choices.append(np.argmin(scores, axis=0))
        prev = k
    return list(reversed(choices))


def schedule(s, widths):
    tails = [np.ones_like(s["full"])] + [s[f"tail{h}"] for h in range(1, max(widths))]
    heads = choose_heads(tails, widths)
    return [
        np.choose(h, [packets(s, j, k - j) for j in range(k)])
        for k, h in zip(widths, heads, strict=True)
    ]


def adaptive(s, width):
    return schedule(s, [width])[0]


def blind(s, h, m):
    """Balanced independent target list, conditional on the emitted label."""
    f = s[f"miss{h}"] if h else 1.0 - s["tv"]
    gain = np.divide(
        np.abs(s["q"] - s["p"]), s["tv"], out=np.zeros_like(f), where=s["tv"] > 0
    )
    risk = (1.0 - f) * f ** (m - 1) * (1.0 - gain.clip(0.0, 1.0))
    return np.where(s["rankp"] <= h, s["full"], s["full"] * (1 - risk))
