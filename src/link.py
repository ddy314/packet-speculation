"""Framing for one active generation over an ordered, reliable byte stream.

Prompt setup, pings and the optional run report are outside the decoding loop.
Within a loop the first byte of a request or response determines its size.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from src.race import rng_for

REFILL = b"\xfe"
DONE = b"\xff"
READY = b"\x00"


def read(f, size):
    buf = bytearray()
    while len(buf) < size:
        piece = f.read(size - len(buf))
        if not piece:
            raise EOFError(f"End of stream after {len(buf)} of {size} bytes")
        buf.extend(piece)
    return bytes(buf)


def write(f, data):
    view = memoryview(data)
    while view:
        n = f.write(view)
        if n is None or n < 1:
            raise OSError("Could not write")
        view = view[n:]
    f.flush()


def frame(obj):
    data = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    return len(data).to_bytes(4, "little") + data


def receive(f):
    size = int.from_bytes(read(f, 4), "little")
    if size > 2**24:
        raise ValueError("Oversized control frame")
    return json.loads(read(f, size))


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def seeds(seed, index):
    # Separate reproducible role tapes. The reference benchmark makes all
    # tapes reproducible. Algorithms access only the tape for their own role.
    src = rng_for(seed, 45, index).bytes(48)
    return tuple(int.from_bytes(src[j : j + 16], "little") for j in (0, 16, 32))


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def order(modes, n, seed):
    """Randomized cyclic orders. Each method occupies each slot once per cycle."""
    r = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        base = r.permutation(modes)
        out += [np.roll(base, shift).tolist() for shift in r.permutation(len(base))]
    return out[:n]
