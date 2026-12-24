"""Columnar Table / Arrow / Parquet Buffer Adapter for Axiom.

Groups homogeneous numeric columns of equal length into contiguous 2-D matrices
so Axiom's cross-column integer lifting (`PIPE_LATTICE_COL`) and cross-column
float64 linear regression (`FPRED_XCOL_REG`) exploit inter-column correlation
automatically—while preserving exact column names, dtypes, and optional null
validity bitmaps.

Works natively with:
  - dict[str, np.ndarray] (columnar tables / DataFrames)
  - NumPy structured arrays (record arrays)
  - pyarrow.Table / pyarrow.RecordBatch (when pyarrow is installed)
"""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

try:
    from . import codec as _axiom
except ImportError:
    import codec as _axiom

TABLE_MAGIC = b"AXMT"


def encode_table(
    columns: dict[str, np.ndarray] | np.ndarray,
    mode: str = "balanced",
    threads: int = 1,
    null_masks: dict[str, np.ndarray] | None = None,
) -> bytes:
    """Losslessly compress a multi-column numeric table into a single AXMT blob.

    Columns sharing the same numeric dtype and row count are stacked into a 2-D
    matrix so Axiom exploits both temporal (within-column) and cross-column
    structure simultaneously.
    """
    if isinstance(columns, np.ndarray) and columns.dtype.names:
        col_dict = {name: np.ascontiguousarray(columns[name]) for name in columns.dtype.names}
    elif hasattr(columns, "schema") and hasattr(columns, "column"):
        # Duck-typed pyarrow.Table / pyarrow.RecordBatch support
        col_dict = {}
        null_masks = dict(null_masks or {})
        for field in columns.schema:
            arr = columns.column(field.name)
            np_arr = np.ascontiguousarray(arr.to_numpy(zero_copy_only=False))
            col_dict[field.name] = np_arr
            if arr.null_count > 0:
                null_masks[field.name] = np.ascontiguousarray(
                    arr.is_null().to_numpy(zero_copy_only=False), dtype=np.uint8
                )
    elif isinstance(columns, dict):
        col_dict = {str(k): np.ascontiguousarray(v) for k, v in columns.items()}
    else:
        raise _axiom.AxiomError("columns must be a dict[str, ndarray], structured ndarray, or Arrow Table")

    if not col_dict:
        raise _axiom.AxiomError("table must have at least one column")

    col_names = list(col_dict.keys())
    null_masks = null_masks or {}

    # Group 1-D columns by (dtype_str, length) to enable cross-column prediction!
    groups: dict[tuple[str, int], list[str]] = {}
    singles: list[str] = []
    for name in col_names:
        arr = col_dict[name]
        if arr.ndim == 1:
            key = (str(arr.dtype), int(arr.shape[0]))
            groups.setdefault(key, []).append(name)
        else:
            singles.append(name)

    blocks_meta: list[dict[str, Any]] = []
    block_blobs: list[bytes] = []

    for (dt_str, nrows), names in groups.items():
        if len(names) == 1:
            mat = col_dict[names[0]]
        else:
            mat = np.ascontiguousarray(np.column_stack([col_dict[n] for n in names]))
        blob = _axiom.encode(mat, mode=mode, threads=threads)
        blocks_meta.append({"kind": "group", "names": names, "dtype": dt_str, "len": len(blob)})
        block_blobs.append(blob)

    for name in singles:
        arr = col_dict[name]
        blob = _axiom.encode(arr, mode=mode, threads=threads)
        blocks_meta.append({"kind": "single", "names": [name], "dtype": str(arr.dtype), "len": len(blob)})
        block_blobs.append(blob)

    masks_meta: list[dict[str, Any]] = []
    mask_blobs: list[bytes] = []
    for name, m in null_masks.items():
        if name not in col_dict:
            continue
        m_u8 = np.ascontiguousarray(m, dtype=np.uint8)
        mblob = _axiom.encode(m_u8, mode=mode, threads=1)
        masks_meta.append({"name": name, "len": len(mblob)})
        mask_blobs.append(mblob)

    meta = {
        "v": 1,
        "order": col_names,
        "blocks": blocks_meta,
        "masks": masks_meta,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header = TABLE_MAGIC + struct.pack("<I", len(meta_bytes))
    return b"".join([header, meta_bytes, *block_blobs, *mask_blobs])


def decode_table(
    blob: bytes | bytearray | memoryview, threads: int = 1
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Decode an AXMT blob back into (columns_dict, null_masks_dict)."""
    mv = memoryview(blob)
    if len(mv) < 8 or bytes(mv[:4]) != TABLE_MAGIC:
        raise _axiom.AxiomError("invalid AXMT table magic")
    (mlen,) = struct.unpack("<I", mv[4:8])
    pos = 8
    if pos + mlen > len(mv):
        raise _axiom.AxiomError("truncated AXMT metadata")
    meta = json.loads(bytes(mv[pos : pos + mlen]).decode("utf-8"))
    pos += mlen

    raw_cols: dict[str, np.ndarray] = {}
    for blk in meta["blocks"]:
        blen = int(blk["len"])
        if pos + blen > len(mv):
            raise _axiom.AxiomError("truncated AXMT data block")
        arr = _axiom.decode(mv[pos : pos + blen], threads=threads)
        pos += blen
        names = blk["names"]
        if blk["kind"] == "group" and len(names) > 1:
            for j, name in enumerate(names):
                raw_cols[name] = np.ascontiguousarray(arr[:, j])
        else:
            raw_cols[names[0]] = arr

    masks: dict[str, np.ndarray] = {}
    for mk in meta.get("masks", []):
        mlen_b = int(mk["len"])
        if pos + mlen_b > len(mv):
            raise _axiom.AxiomError("truncated AXMT null mask")
        masks[mk["name"]] = _axiom.decode(mv[pos : pos + mlen_b], threads=1)
        pos += mlen_b

    if pos != len(mv):
        raise _axiom.AxiomError("trailing bytes in AXMT archive")

    ordered_cols = {name: raw_cols[name] for name in meta["order"]}
    return ordered_cols, masks
