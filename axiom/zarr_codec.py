"""Zarr / Numcodecs Codec Plugin for Axiom.

Drop-in compatible with `numcodecs` (Zarr v2) and Zarr v3 array-to-bytes codecs.
Automatically registers with `numcodecs.registry` when `numcodecs` is installed,
and also works standalone without requiring `numcodecs` to be present.

Usage with Zarr v2 / numcodecs:
    from axiom.zarr_codec import AxiomCodec
    import zarr
    z = zarr.zeros((2920, 25, 53), chunks=(365, 25, 53), dtype='int16',
                   compressor=AxiomCodec(mode='balanced', threads=1))
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    from . import codec as _axiom
except ImportError:
    import codec as _axiom

try:
    from numcodecs.abc import Codec as _BaseCodec
    from numcodecs.registry import register_codec as _register_codec
    _HAS_NUMCODECS = True
except ImportError:
    _HAS_NUMCODECS = False

    class _BaseCodec:  # type: ignore[no-redef]
        codec_id: str | None = None

        def get_config(self) -> dict[str, Any]:
            raise NotImplementedError

        @classmethod
        def from_config(cls, config: dict[str, Any]):
            cfg = dict(config)
            cfg.pop("id", None)
            return cls(**cfg)


class AxiomCodec(_BaseCodec):
    """Numcodecs / Zarr lossless N-D numerical compressor backed by Axiom.

    Parameters
    ----------
    mode : {'fast', 'balanced', 'max'}, default='balanced'
        Compression speed/ratio trade-off.
    threads : int, default=1
        Worker threads inside each chunk (use 1 if Zarr already parallelizes
        across chunks, or >1 for large single chunks).
    dtype : str or np.dtype, optional
        Fallback dtype when `encode()` receives an untyped bytes-like buffer
        rather than an `np.ndarray` (Zarr v2 passes typed ndarrays directly).
    shape : tuple of int, optional
        Optional N-D chunk shape when `encode()` receives a flat bytes buffer.
    """

    codec_id = "axiom"

    def __init__(
        self,
        mode: str = "balanced",
        threads: int = 1,
        dtype: str | np.dtype | None = None,
        shape: tuple[int, ...] | list[int] | None = None,
    ):
        if mode not in _axiom.MODES:
            raise _axiom.AxiomError(f"unknown mode {mode!r}; expected one of {_axiom.MODES}")
        if int(threads) < 1:
            raise _axiom.AxiomError("threads must be >= 1")
        self.mode = mode
        self.threads = int(threads)
        self.dtype = str(np.dtype(dtype)) if dtype is not None else None
        self.shape = tuple(int(d) for d in shape) if shape is not None else None

    def encode(self, buf: Any) -> bytes:
        if isinstance(buf, np.ndarray):
            arr = np.ascontiguousarray(buf)
        else:
            mv = memoryview(buf)
            dt = np.dtype(self.dtype) if self.dtype is not None else np.dtype("<u1")
            arr = np.frombuffer(mv, dtype=dt)
            if self.shape is not None:
                arr = arr.reshape(self.shape)
            arr = np.ascontiguousarray(arr)
        return _axiom.encode(arr, mode=self.mode, threads=self.threads)

    def decode(self, buf: bytes | bytearray | memoryview, out: Any = None) -> np.ndarray:
        arr = _axiom.decode(buf, threads=self.threads)
        if out is not None:
            if isinstance(out, np.ndarray):
                if out.shape == arr.shape and out.dtype == arr.dtype:
                    np.copyto(out, arr)
                    return out
                # Numcodecs often passes a flat uint8 output buffer
                out_bytes = memoryview(out).cast("B")
                src_bytes = memoryview(arr).cast("B")
                if len(out_bytes) != len(src_bytes):
                    raise _axiom.AxiomError(
                        f"out buffer size {len(out_bytes)} != decoded size {len(src_bytes)}"
                    )
                out_bytes[:] = src_bytes
                return out
            out_mv = memoryview(out).cast("B")
            src_mv = memoryview(arr).cast("B")
            if len(out_mv) != len(src_mv):
                raise _axiom.AxiomError(
                    f"out buffer size {len(out_mv)} != decoded size {len(src_mv)}"
                )
            out_mv[:] = src_mv
            return out
        return arr

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "id": self.codec_id,
            "mode": self.mode,
            "threads": self.threads,
        }
        if self.dtype is not None:
            cfg["dtype"] = self.dtype
        if self.shape is not None:
            cfg["shape"] = list(self.shape)
        return cfg

    def __repr__(self) -> str:
        return (
            f"AxiomCodec(mode={self.mode!r}, threads={self.threads}, "
            f"dtype={self.dtype!r}, shape={self.shape!r})"
        )


if _HAS_NUMCODECS:
    _register_codec(AxiomCodec)
