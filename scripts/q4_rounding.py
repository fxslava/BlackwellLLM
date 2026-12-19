"""Supplementary arithmetic model. Build in Golden/out with PowerShell.

nvcc -ccbin 'C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.43.34808/bin/Hostx64/x64' -O2 --use_fast_math -arch=sm_120 --shared ../scripts/q4_rounding.cu -o q4_rounding.dll

The DLL operates only on decoded FP32 arrays. CUDA 13.2.51, SM 120.
Do not use the ordered run to replace or relax the portable NumPy checks.
"""
import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np


@cache
def _library():
    dll = ct.CDLL(str(Path(__file__).resolve().parents[1] / "out" / "q4_rounding.dll"))
    dll.evaluate.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 4
    dll.evaluate.restype = ct.c_char_p
    return dll


def _evaluate(op, shape, geometry, *args):
    if any(a.size > 1 << 24 for a in args) or np.prod(shape, dtype=np.int64) > 1 << 24:
        raise ValueError("Tile numerical operands to at most 64 MiB apiece")
    out = np.empty(shape, np.float32)
    if not out.size:
        return out
    operands = [np.ascontiguousarray(a, dtype=np.float32) for a in args]
    addresses = [a.ctypes.data for a in operands] + [None] * (3 - len(args))
    error = _library().evaluate(op, *geometry, *addresses, out.ctypes.data)
    if error:
        raise RuntimeError(error.decode())
    return out


def dot(x, W, pair=False):
    """x @ W.T with 32 partial accumulators and a fixed binary addition tree."""
    x, w = np.asarray(x), np.asarray(W)
    if w.ndim != 2 or not x.ndim or x.shape[-1] != w.shape[1] or not w.shape[1]:
        raise ValueError("Expected [...,K] and [N,K]")
    n, k = w.shape
    return _evaluate(int(bool(pair)), (*x.shape[:-1], n), (x.size // k, n, k), x, w)


def _elementwise(op, *args):
    arrays = np.broadcast_arrays(*args)
    return _evaluate(op, arrays[0].shape, (arrays[0].size, 1, 1), *arrays)


def sig(x):
    return _elementwise(2, x)


def silu(x):
    return _elementwise(3, x)


def exp(x):
    return _elementwise(4, x)


def rsqrt(x):
    return _elementwise(5, x)


def div(x, y):
    return _elementwise(6, x, y)


def softplus(x):
    return _elementwise(7, x)


def fma(x, y, z):
    return _elementwise(8, x, y, z)


def sin(x):
    return _elementwise(9, x)


def cos(x):
    return _elementwise(10, x)


def pow(x, y):
    return _elementwise(11, x, y)


def freq(d, base=1e7, half_width=32):
    return _elementwise(12, d, base, half_width)


def sqrt(x):
    return _elementwise(13, x)
