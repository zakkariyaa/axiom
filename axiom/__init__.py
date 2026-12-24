"""Axiom -- Unified Lossless N-D Numerical Compressor (wire format AX07 v1)."""
from __future__ import annotations

from .codec import (
    AX07Error,
    MAGIC,
    MODES,
    PIPE_NAMES,
    decode,
    decode_rows,
    decode_verbose,
    encode,
    encode_verbose,
)
from .zarr_codec import AX07Codec
from .arrow_codec import decode_table, encode_table

AxiomError = AX07Error
AxiomCodec = AX07Codec

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "MAGIC",
    "MODES",
    "PIPE_NAMES",
    "AX07Error",
    "AxiomError",
    "AX07Codec",
    "AxiomCodec",
    "encode",
    "encode_verbose",
    "decode",
    "decode_verbose",
    "decode_rows",
    "encode_table",
    "decode_table",
]
