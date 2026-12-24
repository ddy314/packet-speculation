"""Exactly mean-preserving integer masses for normalized binary64 weights.

The reference implementation and optional C++ implementation use the same
integer denominator and consume the same number of random bits.
"""

from __future__ import annotations

import numpy as np

from src.native import LIB
from src.race import TOTAL

LIMBS = 18


def uniform_int(rng, n):
    n = int(n)
    if n <= 0:
        raise ValueError("Invalid random range")
    k = (n - 1).bit_length()
    while True:
        word = int.from_bytes(rng.bytes((k + 7) // 8), "little") & ((1 << k) - 1)
        if word < n:
            return word


def units(p):
    """Exact nonnegative weights, expressed in units of 2^-1074."""
    ans = []
    for value in p:
        if not 0 <= value <= 2:
            raise ValueError("Expected finite weights in [0,2]")
        n, d = float(value).as_integer_ratio()
        ans.append(n << (1075 - d.bit_length()))
    return ans


def reference(p, total, rng, offset=None):
    weights = units(p)
    den = sum(weights)
    if not den:
        raise ValueError("Empty distribution")
    carry = uniform_int(rng, den) if offset is None else offset
    if not 0 <= carry < den:
        raise ValueError("Bad shift")
    out = np.empty(len(p), dtype=np.uint32)
    for i, m in enumerate(weights):
        out[i], carry = divmod(total * m + carry, den)
    return out


def grid(probabilities, rng, total=TOTAL, *, offset=None):
    """Use a common uniform shift for all boundaries of one distribution."""
    p = np.require(probabilities, dtype=np.float64, requirements=("C", "A"))
    if p.ndim != 1 or not 0 < len(p) <= 2**24 or not 0 < int(total) <= TOTAL:
        raise ValueError("Invalid shape or grid")
    if LIB is None:
        return reference(p, int(total), rng, offset)
    den = np.zeros(LIMBS, dtype=np.uint64)
    if LIB.grid_sum(p.ctypes.data, len(p), den.ctypes.data):
        raise ValueError("Expected finite weights in [0,2]")
    d = int.from_bytes(den.tobytes(), "little")
    if not d:
        raise ValueError("Empty distribution")
    u = uniform_int(rng, d) if offset is None else offset
    if not 0 <= u < d:
        raise ValueError("Bad shift")
    shift = np.frombuffer(u.to_bytes(8 * LIMBS, "little"), dtype=np.uint64)
    out = np.empty(len(p), dtype=np.uint32)
    status = LIB.grid_emit(
        p.ctypes.data,
        len(p),
        int(total),
        den.ctypes.data,
        shift.ctypes.data,
        max(0, d.bit_length() - 63),
        out.ctypes.data,
    )
    if status:
        raise ArithmeticError(f"Grid invariant failed ({status})")
    return out
