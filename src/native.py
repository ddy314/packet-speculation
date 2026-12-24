"""Optional integer kernels. REFERENCE_SAMPLER=1 forces the Python path."""

import ctypes as ct
import os
import sys
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "tmp/native/grid.so"


def load():
    if (
        sys.byteorder != "little"
        or not PATH.exists()
        or os.getenv("REFERENCE_SAMPLER") == "1"
    ):
        return None
    lib = ct.CDLL(str(PATH))
    u32 = ct.c_uint32
    p = ct.c_void_p
    lib.grid_sum.argtypes = [p, u32, p]
    lib.grid_emit.argtypes = [p, u32, u32, p, p, u32, p]
    lib.grid_top.argtypes = [p, u32, u32, p]
    lib.grid_sum.restype = lib.grid_emit.restype = lib.grid_top.restype = ct.c_int
    lib.race_screen.argtypes = [p, p, u32, p]
    lib.clock_screen.argtypes = [p, p, u32, u32, u32, p]
    lib.grid_quantile.argtypes = [p, u32, ct.c_uint64]
    lib.race_screen.restype = lib.clock_screen.restype = lib.grid_quantile.restype = u32
    lib.log_floor56.argtypes = [ct.c_uint64]
    lib.log_floor56.restype = ct.c_uint64
    return lib


LIB = load()


def vector(a):
    return (
        LIB is not None
        and isinstance(a, np.ndarray)
        and a.dtype == np.uint32
        and a.ndim == 1
        and 0 < len(a) <= 2**24
        and a.flags.c_contiguous
        and a.flags.aligned
    )
