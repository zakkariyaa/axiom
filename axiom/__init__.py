"""Axiom -- Unified Lossless N-D Numerical Compressor (v1)."""
from __future__ import annotations

from .codec import (
    AxiomError,
    MAGIC,
    MODES,
    PIPE_NAMES,
    decode,
    decode_rows,
    decode_verbose,
    encode,
    encode_verbose,
)
from .zarr_codec import AxiomCodec
from .arrow_codec import decode_table, encode_table

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "MAGIC",
    "MODES",
    "PIPE_NAMES",
    "AxiomError",
    "AxiomCodec",
    "encode",
    "encode_verbose",
    "decode",
    "decode_verbose",
    "decode_rows",
    "encode_table",
    "decode_table",
]
