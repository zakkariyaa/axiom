"""Axiom Studio -- High-Speed Local Web UI Server for Axiom.

Zero external web dependencies (pure Python stdlib ThreadingHTTPServer +
in-process zero-copy ctypes link to libaxiom.dylib). Opens directly in the
default browser with <80 ms cold start and native multi-GB/s C11 execution.

Launch:
    python axiom/studio.py          # opens http://127.0.0.1:8707
    python axiom/studio.py --port 8888 --no-open
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
import platform
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

AXIOM_DIR = Path(__file__).resolve().parent
ROOT = AXIOM_DIR.parent
try:
    from . import codec as axiom
except ImportError:
    sys.path.insert(0, str(AXIOM_DIR))
    import codec as axiom

try:
    import pcodec
    _HAS_PCODEC = True
except ImportError:
    _HAS_PCODEC = False

try:
    import blosc
    _HAS_BLOSC = True
except ImportError:
    _HAS_BLOSC = False

_POOL = ThreadPoolExecutor(max_workers=8)

# In-memory session workspace (holds last loaded array & last .ax archive)
_STATE_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "name": None,
    "array": None,
    "blob": None,
    "last_info": None,
    "note": None,
    "csv_headers": None,
}


def _discover_sample_datasets() -> list[dict[str, Any]]:
    candidates = [
        ("pub_air_temperature", "3-D Climate Cube (int16)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_air_temperature.npy"),
        ("pub_motor_uci325", "Industrial Motor Telemetry (f64)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_motor_uci325.npy"),
        ("pub_era5_openmeteo", "ERA5 Weather + 26K NaNs (f64)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_era5_openmeteo.npy"),
        ("pub_ice_velocity", "Satellite Ice Map + 49% NaN (f32)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_ice_velocity.npy"),
        ("pub_roms_ocean", "3-D ROMS Ocean Grid (f32)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_roms_ocean.npy"),
        ("pub_seismic_iris", "1-D IRIS Seismic Waveform (i32)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_seismic_iris.npy"),
        ("pub_ecg_physionet", "1-D PhysioNet ECG (f64)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_ecg_physionet.npy"),
        ("pub_quakes_usgs", "USGS Earthquakes + NaNs (f64)", ROOT / "outputs/Axiom5/agent_F_benchmarks/datasets/cache/pub_quakes_usgs.npy"),
        ("pub_tide_coops", "NOAA Tide Stations (f64)", ROOT / "outputs/Axiom5/agent_F_benchmarks/r15/pub_tide_coops_fixed.npy"),
        ("hold_reactdiff_fine", "3-D Reaction-Diffusion HPC (f64)", ROOT / "outputs/Axiom5/agent_F_benchmarks/sealed/arrays/hold_reactdiff_fine.npy"),
    ]
    out = []
    for key, label, path in candidates:
        if path.exists():
            a = np.load(path, mmap_mode="r")
            out.append({
                "key": key,
                "label": label,
                "path": str(path),
                "shape": list(a.shape),
                "dtype": str(a.dtype),
                "raw_bytes": int(a.nbytes),
            })
    return out


_SAMPLES = {s["key"]: s for s in _discover_sample_datasets()}


def _array_summary(name: str, arr: np.ndarray) -> dict[str, Any]:
    is_f = np.issubdtype(arr.dtype, np.floating)
    n_nan = int(np.isnan(arr).sum()) if is_f else 0
    n_inf = int(np.isinf(arr).sum()) if is_f else 0
    fin = arr[np.isfinite(arr)] if (is_f and (n_nan + n_inf > 0)) else arr.ravel()
    vmin = float(fin.min()) if fin.size > 0 else 0.0
    vmax = float(fin.max()) if fin.size > 0 else 0.0
    return {
        "name": name,
        "shape": list(arr.shape),
        "ndim": int(arr.ndim),
        "dtype": str(arr.dtype),
        "size": int(arr.size),
        "raw_bytes": int(arr.nbytes),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "min": vmin,
        "max": vmax,
    }


def _make_preview(arr: np.ndarray, slice_idx: int = 0) -> dict[str, Any]:
    """Generate a compact downsampled preview (<=160x160 heatmap or 400-pt 1D waveform)."""
    if arr.ndim == 1 or (arr.ndim == 2 and min(arr.shape) == 1):
        flat = arr.ravel().astype(np.float64, copy=False)
        n = flat.size
        pts = min(n, 400)
        idx = np.linspace(0, n - 1, pts, dtype=np.int64)
        vals = flat[idx]
        fin = vals[np.isfinite(vals)]
        lo = float(fin.min()) if fin.size else 0.0
        hi = float(fin.max()) if fin.size else 1.0
        norm = [None if not np.isfinite(v) else float((v - lo) / (hi - lo + 1e-30)) for v in vals]
        return {"kind": "line", "points": norm, "min": lo, "max": hi, "n_slices": 1}

    if arr.ndim == 2:
        mat = arr
        n_slices = 1
    else:
        n_slices = int(arr.shape[0])
        s = max(0, min(slice_idx, n_slices - 1))
        sub = arr[s]
        mat = sub.reshape(sub.shape[0], -1) if sub.ndim > 2 else sub

    H, W = mat.shape
    th = min(H, 120)
    tw = min(W, 160)
    ri = np.linspace(0, H - 1, th, dtype=np.int64)
    ci = np.linspace(0, W - 1, tw, dtype=np.int64)
    sub2 = mat[np.ix_(ri, ci)].astype(np.float64, copy=False)
    fin = sub2[np.isfinite(sub2)]
    if fin.size > 0:
        lo = float(np.percentile(fin, 2))
        hi = float(np.percentile(fin, 98))
        if hi <= lo:
            lo, hi = float(fin.min()), float(fin.max())
    else:
        lo, hi = 0.0, 1.0
    span = (hi - lo) if (hi > lo) else 1.0
    # Quantize to 0..254 (255 = NaN/Inf!)
    q = np.empty(sub2.shape, dtype=np.uint8)
    nf = ~np.isfinite(sub2)
    scaled = np.clip((np.where(nf, lo, sub2) - lo) / span * 254.0, 0, 254).astype(np.uint8)
    q[:] = scaled
    q[nf] = 255
    return {
        "kind": "heatmap",
        "h": int(th),
        "w": int(tw),
        "min": lo,
        "max": hi,
        "n_slices": n_slices,
        "slice_idx": max(0, min(slice_idx, n_slices - 1)),
        "pixels": q.ravel().tolist(),
    }


_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--"}


def _try_float(tok: str) -> tuple[bool, float]:
    s = tok.strip()
    if s.lower() in _MISSING_TOKENS:
        return True, float("nan")
    try:
        return True, float(s)
    except ValueError:
        return False, 0.0


def _parse_csv(raw: bytes) -> tuple[np.ndarray, list[str] | None, str]:
    text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise axiom.AxiomError("CSV file is empty")

    # Detect delimiter cleanly
    sample_hdr = lines[0]
    if "\t" in sample_hdr:
        delim = "\t"
    elif "," in sample_hdr:
        delim = ","
    elif ";" in sample_hdr:
        delim = ";"
    else:
        delim = None

    if delim is not None:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
    else:
        rows = [ln.split() for ln in lines]

    if not rows:
        raise axiom.AxiomError("CSV contains no rows")

    # Detect optional header row: header if >=1 non-missing cell fails float parsing
    row0 = rows[0]
    has_header = False
    if len(rows) >= 2:
        non_num_r0 = sum(1 for tok in row0 if tok.strip().lower() not in _MISSING_TOKENS and not _try_float(tok)[0])
        if non_num_r0 > 0:
            has_header = True

    headers = [c.strip() for c in row0] if has_header else None
    data_rows = rows[1:] if has_header else rows
    if not data_rows:
        raise axiom.AxiomError("CSV has header only and no data rows")

    ncols = max(len(r) for r in data_rows)
    if headers is not None and len(headers) < ncols:
        headers += [f"col_{i}" for i in range(len(headers), ncols)]

    # Probe first 256 rows to identify numeric columns (skipping pure text/timestamp cols)
    probe = data_rows[:256]
    keep_cols: list[int] = []
    for c in range(ncols):
        n_valid = 0
        n_bad = 0
        for r in probe:
            tok = r[c] if c < len(r) else ""
            s = tok.strip()
            if s.lower() in _MISSING_TOKENS:
                continue
            ok, _ = _try_float(s)
            if ok:
                n_valid += 1
            else:
                n_bad += 1
        if n_valid > 0 and n_bad * 10 <= n_valid:
            keep_cols.append(c)

    if not keep_cols:
        raise axiom.AxiomError("No numeric columns found in CSV file")

    nrows = len(data_rows)
    out = np.full((nrows, len(keep_cols)), np.nan, dtype="<f8")
    for i, r in enumerate(data_rows):
        rlen = len(r)
        for j, c in enumerate(keep_cols):
            if c < rlen:
                ok, val = _try_float(r[c])
                if ok:
                    out[i, j] = val

    kept_names = [headers[c] for c in keep_cols] if headers else [f"col_{c}" for c in keep_cols]
    skipped = ncols - len(keep_cols)
    note = (
        f"Extracted {len(keep_cols)} numeric column(s) ({', '.join(kept_names[:6])}"
        f"{'…' if len(kept_names) > 6 else ''})"
        + (f", skipped {skipped} text column(s)" if skipped > 0 else "")
    )
    return np.ascontiguousarray(out), kept_names, note


def _parse_upload(filename: str, raw: bytes) -> tuple[str, np.ndarray, bytes | None, list[str] | None, str | None]:
    low = filename.lower()
    if low.endswith(".ax") or raw[:4] == b"AXM1":
        arr, _ = axiom.decode_verbose(raw, threads=min(8, os.cpu_count() or 4))
        return filename, arr, raw, None, None
    if low.endswith(".npy") or raw[:6] == b"\x93NUMPY":
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        arr = np.ascontiguousarray(arr)
        if arr.dtype.byteorder == ">":
            arr = arr.astype(arr.dtype.newbyteorder("<"))
        return filename, arr, None, None, None
    if low.endswith(".csv") or low.endswith(".tsv") or low.endswith(".txt"):
        arr, hdrs, note = _parse_csv(raw)
        return filename, arr, None, hdrs, note
    raise axiom.AxiomError("Unsupported file type. Upload .npy, .csv, or .ax.")


def _run_arena_race(arr: np.ndarray, threads: int) -> list[dict[str, Any]]:
    raw_b = arr.tobytes()
    mb = arr.nbytes / 1e6
    rows = []

    def bench(name: str, family: str, enc_fn, dec_fn):
        reps = 3 if arr.nbytes <= 20_000_000 else 1
        be = bd = 1e9
        blen = 0
        for _ in range(reps):
            t0 = time.perf_counter()
            b = enc_fn()
            be = min(be, time.perf_counter() - t0)
            t0 = time.perf_counter()
            y = dec_fn(b)
            bd = min(bd, time.perf_counter() - t0)
            blen = len(b)
            if isinstance(y, np.ndarray):
                assert y.tobytes() == raw_b
            else:
                assert y == raw_b
        rows.append({
            "codec": name,
            "family": family,
            "comp_bytes": blen,
            "raw_bytes": arr.nbytes,
            "ratio": round(arr.nbytes / blen, 3),
            "saved_pct": round((1.0 - blen / arr.nbytes) * 100.0, 2),
            "enc_mbs": round(mb / be, 1),
            "dec_mbs": round(mb / bd, 1),
            "enc_ms": round(be * 1e3, 2),
            "dec_ms": round(bd * 1e3, 2),
        })

    for mode, label in [("balanced", "Axiom-Balanced"), ("fast", "Axiom-Fast"), ("ultra", "Axiom-Ultra")]:
        bench(
            label, "axiom",
            lambda m=mode: axiom.encode(arr, mode=m, threads=threads),
            lambda b: axiom.decode(b, threads=threads),
        )

    if _HAS_PCODEC and arr.dtype in (np.float64, np.float32, np.int64, np.uint64, np.int32, np.uint32, np.int16, np.uint16):
        flat = np.ascontiguousarray(arr.ravel())
        cfg = pcodec.ChunkConfig()
        if threads <= 1 or flat.size < 32768:
            bench(
                "Pcodec", "competitor",
                lambda: pcodec.standalone.simple_compress(flat, cfg),
                lambda b: pcodec.standalone.simple_decompress(b),
            )
        else:
            chunks = [np.ascontiguousarray(c) for c in np.array_split(flat, threads)]

            def _pc_enc():
                cblobs = list(_POOL.map(lambda c: pcodec.standalone.simple_compress(c, cfg), chunks))
                # pack as simple list container for timing/size parity
                return cblobs

            def _pc_dec(cblobs):
                ys = list(_POOL.map(pcodec.standalone.simple_decompress, cblobs))
                return np.concatenate(ys)

            reps = 3 if arr.nbytes <= 20_000_000 else 1
            be = bd = 1e9
            blen = 0
            for _ in range(reps):
                t0 = time.perf_counter()
                cb = _pc_enc()
                be = min(be, time.perf_counter() - t0)
                t0 = time.perf_counter()
                ys = list(_POOL.map(pcodec.standalone.simple_decompress, cb))
                bd = min(bd, time.perf_counter() - t0)
                assert sum(y.size for y in ys) == flat.size
                blen = sum(len(x) for x in cb) + 4 * len(cb)
            rows.append({
                "codec": "Pcodec",
                "family": "competitor",
                "comp_bytes": blen,
                "raw_bytes": arr.nbytes,
                "ratio": round(arr.nbytes / blen, 3),
                "saved_pct": round((1.0 - blen / arr.nbytes) * 100.0, 2),
                "enc_mbs": round(mb / be, 1),
                "dec_mbs": round(mb / bd, 1),
                "enc_ms": round(be * 1e3, 2),
                "dec_ms": round(bd * 1e3, 2),
            })

    if _HAS_BLOSC:
        blosc.set_nthreads(threads)
        esz = arr.dtype.itemsize
        bench(
            "Blosc-Zstd-5", "competitor",
            lambda: blosc.compress(raw_b, typesize=esz, clevel=5, shuffle=blosc.SHUFFLE, cname="zstd"),
            lambda b: blosc.decompress(b),
        )
        bench(
            "Blosc-LZ4-1", "competitor",
            lambda: blosc.compress(raw_b, typesize=esz, clevel=1, shuffle=blosc.BITSHUFFLE, cname="lz4"),
            lambda b: blosc.decompress(b),
        )

    return rows


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass  # keep terminal clean

    def _send_json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, data: bytes, ctype: str, filename: str | None = None) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        clen = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(clen) if clen > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html = (AXIOM_DIR / "studio.html").read_bytes()
            self._send_bytes(html, "text/html; charset=utf-8")
            return

        if path == "/api/meta":
            self._send_json({
                "version": "1.0.0",
                "arch": platform.machine(),
                "os": platform.system(),
                "cpus": os.cpu_count() or 4,
                "simd": "ARM64 NEON" if platform.machine().lower() in ("arm64", "aarch64") else "x86-64 AVX2",
                "has_pcodec": _HAS_PCODEC,
                "has_blosc": _HAS_BLOSC,
                "samples": list(_SAMPLES.values()),
            })
            return

        if path == "/api/preview":
            sidx = int(qs.get("slice", ["0"])[0])
            with _STATE_LOCK:
                arr = _STATE["array"]
            if arr is None:
                self._send_json({"error": "No array loaded"}, 400)
                return
            self._send_json(_make_preview(arr, sidx))
            return

        if path in ("/api/download/ax", "/api/download/axiom"):
            with _STATE_LOCK:
                blob = _STATE["blob"]
                name = _STATE["name"] or "array"
            if not blob:
                self._send_json({"error": "No compressed archive available"}, 400)
                return
            stem = Path(name).stem
            self._send_bytes(blob, "application/octet-stream", f"{stem}.ax")
            return

        if path == "/api/download/npy":
            with _STATE_LOCK:
                arr = _STATE["array"]
                name = _STATE["name"] or "array"
            if arr is None:
                self._send_json({"error": "No array loaded"}, 400)
                return
            buf = io.BytesIO()
            np.save(buf, arr)
            stem = Path(name).stem
            self._send_bytes(buf.getvalue(), "application/octet-stream", f"{stem}_restored.npy")
            return

        if path == "/api/download/csv":
            with _STATE_LOCK:
                arr = _STATE["array"]
                name = _STATE["name"] or "array"
                hdrs = _STATE.get("csv_headers")
            if arr is None:
                self._send_json({"error": "No array loaded"}, 400)
                return
            if arr.ndim > 2:
                self._send_json({"error": "CSV export is for 1-D/2-D arrays; use .npy for 3-D+ arrays"}, 400)
                return
            buf = io.StringIO()
            hdr_str = ",".join(hdrs) if (hdrs and arr.ndim == 2 and len(hdrs) == arr.shape[1]) else ""
            fmt = "%d" if np.issubdtype(arr.dtype, np.integer) else "%.17g"
            np.savetxt(buf, arr, delimiter=",", fmt=fmt, header=hdr_str, comments="")
            stem = Path(name).stem
            self._send_bytes(buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8", f"{stem}_restored.csv")
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/load_sample":
                req = self._read_json()
                key = req.get("key", "")
                if key not in _SAMPLES:
                    self._send_json({"error": f"Unknown sample {key!r}"}, 400)
                    return
                arr = np.ascontiguousarray(np.load(_SAMPLES[key]["path"]))
                with _STATE_LOCK:
                    _STATE["name"] = key + ".npy"
                    _STATE["array"] = arr
                    _STATE["blob"] = None
                    _STATE["csv_headers"] = None
                    _STATE["note"] = None
                self._send_json({
                    "summary": _array_summary(key + ".npy", arr),
                    "preview": _make_preview(arr, 0),
                })
                return

            if path == "/api/upload":
                clen = int(self.headers.get("Content-Length", "0"))
                if clen <= 0 or clen > 256 * 1024 * 1024:
                    self._send_json({"error": "File empty or exceeds 256 MB limit"}, 400)
                    return
                fname = urllib.parse.unquote(self.headers.get("X-Filename", "upload.npy"))
                raw = self.rfile.read(clen)
                t0 = time.perf_counter()
                name, arr, pre_blob, csv_hdrs, note = _parse_upload(fname, raw)
                dec_ms = (time.perf_counter() - t0) * 1e3
                with _STATE_LOCK:
                    _STATE["name"] = name
                    _STATE["array"] = arr
                    _STATE["blob"] = pre_blob
                    _STATE["csv_headers"] = csv_hdrs
                    _STATE["note"] = note
                resp: dict[str, Any] = {
                    "summary": _array_summary(name, arr),
                    "preview": _make_preview(arr, 0),
                    "was_ax": pre_blob is not None,
                    "note": note,
                }
                if pre_blob is not None:
                    mb = arr.nbytes / 1e6
                    resp["decompressed"] = {
                        "comp_bytes": len(pre_blob),
                        "raw_bytes": arr.nbytes,
                        "ratio": round(arr.nbytes / len(pre_blob), 3),
                        "saved_pct": round((1.0 - len(pre_blob) / arr.nbytes) * 100.0, 2),
                        "dec_ms": round(dec_ms, 3),
                        "dec_mbs": round(mb / max(dec_ms / 1e3, 1e-6), 1),
                    }
                self._send_json(resp)
                return

            if path == "/api/compress":
                req = self._read_json()
                mode = req.get("mode", "balanced")
                threads = max(1, min(int(req.get("threads", 8)), 16))
                verify = bool(req.get("verify", True))
                with _STATE_LOCK:
                    arr = _STATE["array"]
                    name = _STATE["name"]
                if arr is None:
                    self._send_json({"error": "Load a dataset or drop a file first"}, 400)
                    return

                blob, info = axiom.encode_verbose(arr, mode=mode, threads=threads)
                dec_ms = 0.0
                verified = False
                if verify:
                    dec, dinfo = axiom.decode_verbose(blob, threads=threads)
                    verified = (
                        dec.shape == arr.shape
                        and dec.dtype == arr.dtype
                        and dec.tobytes() == arr.tobytes()
                    )
                    dec_ms = float(dinfo["decode_ms"])
                else:
                    t0 = time.perf_counter()
                    _ = axiom.decode(blob, threads=threads)
                    dec_ms = (time.perf_counter() - t0) * 1e3

                mb = arr.nbytes / 1e6
                enc_mbs = round(mb / max(info["encode_ms"] / 1e3, 1e-6), 1)
                dec_mbs = round(mb / max(dec_ms / 1e3, 1e-6), 1)
                res = {
                    **info,
                    "name": name,
                    "saved_pct": round((1.0 - len(blob) / arr.nbytes) * 100.0, 2),
                    "enc_mbs": enc_mbs,
                    "dec_ms": round(dec_ms, 3),
                    "dec_mbs": dec_mbs,
                    "verified": verified,
                }
                with _STATE_LOCK:
                    _STATE["blob"] = blob
                    _STATE["last_info"] = res
                self._send_json(res)
                return

            if path == "/api/race":
                req = self._read_json()
                threads = max(1, min(int(req.get("threads", 8)), 16))
                with _STATE_LOCK:
                    arr = _STATE["array"]
                    name = _STATE["name"]
                if arr is None:
                    self._send_json({"error": "Load a dataset first"}, 400)
                    return
                rows = _run_arena_race(arr, threads)
                self._send_json({"name": name, "threads": threads, "raw_bytes": arr.nbytes, "rows": rows})
                return

            if path == "/api/slice":
                req = self._read_json()
                r0 = int(req.get("r0", 0))
                r1 = int(req.get("r1", 10))
                with _STATE_LOCK:
                    blob = _STATE["blob"]
                    arr = _STATE["array"]
                if not blob or arr is None:
                    self._send_json({"error": "Compress the array first to test random-access slicing"}, 400)
                    return
                t0 = time.perf_counter()
                sl = axiom.decode_rows(blob, r0, r1)
                ms = (time.perf_counter() - t0) * 1e3
                exact = (sl.tobytes() == np.ascontiguousarray(arr[r0:r1]).tobytes())
                self._send_json({
                    "r0": r0,
                    "r1": r1,
                    "shape": list(sl.shape),
                    "slice_ms": round(ms, 3),
                    "exact": exact,
                })
                return

            self._send_json({"error": "Unknown endpoint"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)


def run_server(host: str = "127.0.0.1", port: int = 8707, open_browser: bool = True) -> None:
    # Warm up native thread pool once on boot
    w = np.arange(32768, dtype=np.float64).reshape(128, 256)
    _ = axiom.decode(axiom.encode(w, mode="ultra", threads=min(8, os.cpu_count() or 4)), threads=min(8, os.cpu_count() or 4))

    srv = ThreadingHTTPServer((host, port), StudioHandler)
    url = f"http://{host}:{port}"
    print(f"Axiom Studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Axiom Studio.")
    finally:
        srv.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="Axiom Studio -- High-Speed Local Web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8707)
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args()
    run_server(args.host, args.port, open_browser=not args.no_open)


if __name__ == "__main__":
    main()
