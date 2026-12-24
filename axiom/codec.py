"""Axiom -- High-Speed Unified Lossless N-D Numerical Compressor.

Zero-copy ctypes wrapper around libaxiom.dylib (pure C11 + ARM NEON + 4-way
interleaved rANS + pthreads chunked parallelism + libzstd, compiled with
-ffp-contract=off for guaranteed bit-exact IEEE-754 determinism).

Supports:
    - Arbitrary N-D shapes (1-D through 8-D)
    - Multi-dtype: float64, float32, int64, uint64, int32, uint32, int16, uint16, int8, uint8
    - Bit-exact NaN (including custom quiet/signaling/negative payloads) & +/-Inf
    - Zero-copy decode directly into NumPy arrays
    - O(chunk) random-access row slicing via decode_rows()

Public API:
    encode(x, mode='balanced', threads=1) -> bytes
    encode_verbose(x, mode='balanced', threads=1) -> (bytes, dict)
    decode(blob, threads=1) -> np.ndarray
    decode_verbose(blob, threads=1) -> (np.ndarray, dict)
    decode_rows(blob, r0, r1) -> np.ndarray
    MODES = ('fast', 'balanced', 'max')
"""
from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"AXM1"
MODES = ("ultra", "fast", "balanced", "max")
_MODE_ID = {"fast": 0, "balanced": 1, "max": 2, "ultra": 3}
PIPE_NAMES = {
    0: "raw",
    1: "lattice_global",
    2: "lattice_col",
    3: "lattice_row",
    4: "float_pred",
    5: "dual_ulp",
    6: "float32",
    7: "chunked",
    8: "nd_universal",
}

_DTYPE_TO_ID = {
    np.dtype("<f8"): 0,
    np.dtype("<f4"): 1,
    np.dtype("<i8"): 2,
    np.dtype("<u8"): 3,
    np.dtype("<i4"): 4,
    np.dtype("<u4"): 5,
    np.dtype("<i2"): 6,
    np.dtype("<u2"): 7,
    np.dtype("<i1"): 8,
    np.dtype("<u1"): 9,
}
_ID_TO_DTYPE = {v: k for k, v in _DTYPE_TO_ID.items()}

def _find_native_lib() -> Path:
    here = Path(__file__).resolve().parent
    ext = "dylib" if sys.platform == "darwin" else "so"
    for cand in (here / f"libaxiom.{ext}", here.parent / f"libaxiom.{ext}"):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Native library libaxiom.{ext} not found next to {here}. Run `make` or `pip install .` first."
    )


_LIB_PATH = _find_native_lib()
_lib = ctypes.CDLL(str(_LIB_PATH))

_lib.axiom_encode_nd.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint8,
    ctypes.c_uint8,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_int),
]
_lib.axiom_encode_nd.restype = ctypes.c_int

_lib.axiom_peek_nd.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_int),
]
_lib.axiom_peek_nd.restype = ctypes.c_int

_lib.axiom_decode_nd_into.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
]
_lib.axiom_decode_nd_into.restype = ctypes.c_int

_lib.axiom_peek_header.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_int),
]
_lib.axiom_peek_header.restype = ctypes.c_int

_lib.axiom_decode_rows.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_double),
]
_lib.axiom_decode_rows.restype = ctypes.c_int

_lib.axiom_free.argtypes = [ctypes.c_void_p]
_lib.axiom_free.restype = None


class AxiomError(ValueError):
    """Input contract violation or corrupt Axiom archive."""


def _validate(x: np.ndarray) -> tuple[np.ndarray, int]:
    if not isinstance(x, np.ndarray):
        raise AxiomError("input must be a numpy.ndarray")
    if x.ndim < 1 or x.ndim > 8 or x.size == 0:
        raise AxiomError(f"input must be a nonempty 1-D..8-D array, got shape={x.shape}")
    dt_id = _DTYPE_TO_ID.get(x.dtype)
    if dt_id is None:
        raise AxiomError(f"unsupported dtype {x.dtype!r}; supported: little-endian f64/f32/i64/u64/i32/u32/i16/u16/i8/u8")
    if not x.flags.c_contiguous:
        raise AxiomError("input must be C-contiguous")
    return x, dt_id


def _blob_view(blob: bytes | bytearray | memoryview) -> tuple[np.ndarray, int]:
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise AxiomError("archive must be bytes-like")
    arr = np.frombuffer(blob, dtype=np.uint8)
    if arr.size < 24:
        raise AxiomError("truncated archive")
    return arr, int(arr.size)


def encode_verbose(
    x: np.ndarray, mode: str = "balanced", threads: int = 1
) -> tuple[bytes, dict]:
    if mode not in _MODE_ID:
        raise AxiomError(f"unknown mode {mode!r}; expected one of {MODES}")
    v, dt_id = _validate(x)
    dims_arr = (ctypes.c_uint32 * v.ndim)(*[int(d) for d in v.shape])
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    out_pipe = ctypes.c_int(-1)

    t0 = time.perf_counter()
    rc = _lib.axiom_encode_nd(
        v.ctypes.data,
        dt_id,
        v.ndim,
        dims_arr,
        _MODE_ID[mode],
        int(threads),
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
        ctypes.byref(out_pipe),
    )
    ms = (time.perf_counter() - t0) * 1e3
    if rc != 0 or not out_ptr:
        raise AxiomError(f"axiom_encode_nd failed (rc={rc})")
    try:
        blob = ctypes.string_at(out_ptr, out_len.value)
    finally:
        _lib.axiom_free(out_ptr)

    info = {
        "mode": mode,
        "threads": int(threads),
        "pipe": PIPE_NAMES.get(out_pipe.value, str(out_pipe.value)),
        "pipe_id": out_pipe.value,
        "dtype": str(v.dtype),
        "shape": list(v.shape),
        "bytes": len(blob),
        "raw_bytes": v.nbytes,
        "ratio": round(v.nbytes / len(blob), 3),
        "encode_ms": round(ms, 4),
    }
    return blob, info


def encode(x: np.ndarray, mode: str = "balanced", threads: int = 1) -> bytes:
    return encode_verbose(x, mode=mode, threads=threads)[0]


def decode_verbose(
    blob: bytes | bytearray | memoryview, threads: int = 1
) -> tuple[np.ndarray, dict]:
    bview, blen = _blob_view(blob)
    dt_id = ctypes.c_uint8(0)
    ndim = ctypes.c_uint8(0)
    dims = (ctypes.c_uint32 * 8)()
    pipe = ctypes.c_int(-1)

    t0 = time.perf_counter()
    if _lib.axiom_peek_nd(
        bview.ctypes.data,
        blen,
        ctypes.byref(dt_id),
        ctypes.byref(ndim),
        dims,
        ctypes.byref(pipe),
    ) != 0:
        raise AxiomError("corrupt or invalid Axiom header")

    dt = _ID_TO_DTYPE.get(int(dt_id.value))
    if dt is None:
        raise AxiomError("invalid dtype in Axiom header")
    shape = tuple(int(dims[i]) for i in range(int(ndim.value)))
    arr = np.empty(shape, dtype=dt)

    rc = _lib.axiom_decode_nd_into(
        bview.ctypes.data,
        blen,
        arr.ctypes.data,
        arr.nbytes,
        int(threads),
        ctypes.byref(pipe),
    )
    ms = (time.perf_counter() - t0) * 1e3
    if rc != 0:
        raise AxiomError("corrupt or invalid Axiom archive")

    info = {
        "pipe": PIPE_NAMES.get(pipe.value, str(pipe.value)),
        "pipe_id": pipe.value,
        "dtype": str(dt),
        "shape": list(shape),
        "bytes": blen,
        "decode_ms": round(ms, 4),
    }
    return arr, info


def decode(blob: bytes | bytearray | memoryview, threads: int = 1) -> np.ndarray:
    return decode_verbose(blob, threads=threads)[0]


def decode_rows(blob: bytes | bytearray | memoryview, r0: int, r1: int) -> np.ndarray:
    """Random-access row slice [r0:r1]. For row-chunked 2-D float64 archives,
    decodes ONLY the overlapping chunks in O(slice) time."""
    bview, blen = _blob_view(blob)
    rows = ctypes.c_uint32(0)
    cols = ctypes.c_uint32(0)
    pipe = ctypes.c_int(-1)
    if _lib.axiom_peek_header(bview.ctypes.data, blen, ctypes.byref(rows), ctypes.byref(cols), ctypes.byref(pipe)) != 0:
        # Fallback for PIPE_ND archives: full decode and slice outer axis
        arr = decode(blob)
        if not (0 <= r0 < r1 <= arr.shape[0]):
            raise AxiomError(f"invalid slice [{r0}:{r1}] for dim0={arr.shape[0]}")
        return np.ascontiguousarray(arr[r0:r1])
    r, c = int(rows.value), int(cols.value)
    if not (0 <= r0 < r1 <= r):
        raise AxiomError(f"invalid row slice [{r0}:{r1}] for rows={r}")
    out = np.empty((r1 - r0, c), dtype="<f8")
    rc = _lib.axiom_decode_rows(
        bview.ctypes.data,
        blen,
        r0,
        r1,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise AxiomError("corrupt or invalid Axiom archive during slice decode")
    return out
