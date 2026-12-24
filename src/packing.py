"""Costs use the same byte-aligned application record for every position."""

from functools import cache
from math import comb


def bits(vocab, h, units):
    # Enumerate the h-subset, weak composition of units, then the proposed rank.
    return (comb(vocab, h) * comb(units + h - 1, h - 1) * h - 1).bit_length()


@cache
def lattice(vocab, cap, block=4):
    b = 8 * ((cap - 8) // block)
    return max(
        n for n in range(1, 1025) if (comb(vocab + n - 1, n) * n - 1).bit_length() <= b
    )


@cache
def sparse_options(vocab, cap, block=4):
    b = 8 * ((cap - 8) // block)
    opts = {}
    for h in range(2, 32):
        ok = [
            n
            for n in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 65535, 2**32 - 1)
            if bits(vocab, h, n) <= b
        ]
        if ok:
            opts[h] = max(ok)
    return opts


def cost(block, widths):
    # [commit length, commit id], X and Q_X, then status bits and final id,
    # followed by one [head size, Z, head entries, tail probes] record per conflict.
    return 4 + 7 * block + (block + 3) // 4 + 3 + sum(4 + 7 * k for k in widths)


def subset_index(items):
    """Colexicographic rank of a sorted set."""
    return sum(comb(int(x), i) for i, x in enumerate(items, 1))


def subset_inverse(vocab, h, rank):
    if not 0 <= rank < comb(vocab, h):
        raise ValueError("Invalid subset rank")
    out = [0] * h
    for j in range(h, 0, -1):
        lo, hi = j - 1, vocab - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if comb(mid, j) <= rank:
                lo = mid
            else:
                hi = mid - 1
        out[j - 1] = lo
        rank -= comb(lo, j)
        vocab = lo
    return out


def encode_sparse(ids, nums, x, size):
    """Encode a subset, a weak composition and the proposed rank."""
    import itertools

    k = len(ids)
    n = sum(map(int, nums))
    support = subset_index(ids)
    bars = [int(s) + j for j, s in enumerate(itertools.accumulate(nums[:-1]))]
    r = (support * comb(n + k - 1, k - 1) + subset_index(bars)) * k + list(ids).index(x)
    return int(r).to_bytes(size, "little")


def decode_sparse(data, vocab, k, n):
    r, x = divmod(int.from_bytes(data, "little"), k)
    s, z = divmod(r, comb(n + k - 1, k - 1))
    ids = subset_inverse(vocab, k, s)
    bars = [-1, *subset_inverse(n + k - 1, k - 1, z), n + k - 1]
    nums = [bars[j + 1] - bars[j] - 1 for j in range(k)]
    if nums[x] == 0:
        raise ValueError("Proposal outside sparse law")
    return ids, nums, x
