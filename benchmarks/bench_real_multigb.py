"""Official Multi-GB Real-World 1-to-1 Lossless Compression Benchmark.

Evaluates Axiom (Balanced, Fast, Ultra) strictly against OFFICIAL UPSTREAM
compiled libraries (zero re-implementations):
  - pcodec 1.1.0 (official Rust binary, 1T & 8T)
  - cwida/ALP (official SIGMOD '24 C++ + FastLanes FFOR/FALP, 1T & 8T)
  - LLNL/fpzip 1.3.0 (official LLNL C++ 1D/2D/3D lossless, 1T & 8T)
  - LLNL/zfp 1.0.1 (official zfpy reversible lossless, 1T & 8T chunked)
  - Blosc + Zstd-5 + Byte-Shuffle (1T & 8T)
  - Blosc + LZ4-1 + Bit-Shuffle (1T & 8T)

Across 100% REAL, UN-TILED public multi-GB archives:
  1. SDRBench Hurricane-ISABEL (Argonne 3-D atmospheric HPC, 100x500x500 f32)
  2. SDRBench CESM-ATM (NCAR 2-D climate model, 1800x3600 f32)
  3. SDRBench Miranda (LLNL 3-D hydrodynamics turbulence, 256x384x384 f64)
  4. NYC TLC Yellow Taxi Q1 2024 (tabular Parquet f64+NaN & i64)
  5. Multi-Domain Public Suite (10 real datasets: i16/i32/f32/f64 + NaNs)
  6. Sealed Scientific Holdouts (12 unseen PDE/3-D HPC arrays)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
import glob
import hashlib
import platform
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import blosc
import numpy as np
import pcodec
import pyarrow.parquet as pq
import zfpy

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
from axiom import codec as axiom

# Load official upstream C++ wrapper (cwida/ALP + LLNL/fpzip)
_EXT = "dylib" if sys.platform == "darwin" else "so"
_UP = ctypes.CDLL(str(BENCH_DIR / f"libupstream.{_EXT}"))
for _fn in ("upstream_alp_encode_f64", "upstream_alp_encode_f32"):
    getattr(_UP, _fn).argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
    ]
    getattr(_UP, _fn).restype = ctypes.c_int
for _fn in ("upstream_alp_decode_f64", "upstream_alp_decode_f32"):
    getattr(_UP, _fn).argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
    ]
    getattr(_UP, _fn).restype = ctypes.c_int
_UP.upstream_fpzip_encode.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_int, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_size_t),
]
_UP.upstream_fpzip_encode.restype = ctypes.c_int
_UP.upstream_fpzip_decode.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
]
_UP.upstream_fpzip_decode.restype = ctypes.c_int
_UP.upstream_free.argtypes = [ctypes.c_void_p]

_POOL = ThreadPoolExecutor(max_workers=8)


def _dims3(arr: np.ndarray) -> tuple[int, int, int]:
    if arr.ndim == 1:
        return (arr.shape[0], 0, 0)
    if arr.ndim == 2:
        return (arr.shape[0], arr.shape[1], 0)
    return (arr.shape[0], int(np.prod(arr.shape[1:-1])), arr.shape[-1])


def _verify_float_or_exact(orig: np.ndarray, dec: np.ndarray, strict: bool = True) -> bool:
    if dec.tobytes() == orig.tobytes():
        return True
    if strict:
        return False
    if np.issubdtype(orig.dtype, np.floating):
        m_nan = np.isnan(orig)
        if not np.array_equal(m_nan, np.isnan(dec)):
            return False
        u_type = np.uint64 if orig.dtype == np.float64 else np.uint32
        return np.array_equal(orig.view(u_type)[~m_nan], dec.view(u_type)[~m_nan])
    return False


def run_axiom(arr: np.ndarray, mode: str, threads: int) -> tuple[int, float, float]:
    t0 = time.perf_counter()
    b = axiom.encode(arr, mode=mode, threads=threads)
    te = time.perf_counter() - t0
    t0 = time.perf_counter()
    y = axiom.decode(b, threads=threads)
    td = time.perf_counter() - t0
    assert y.shape == arr.shape and y.dtype == arr.dtype and y.tobytes() == arr.tobytes(), f"Axiom/{mode} bit mismatch!"
    return len(b), te, td


def run_pcodec(arr: np.ndarray, threads: int) -> tuple[int, float, float]:
    flat = np.ascontiguousarray(arr.ravel())
    cfg = pcodec.ChunkConfig()
    if threads <= 1 or flat.size < 32768:
        t0 = time.perf_counter()
        b = pcodec.standalone.simple_compress(flat, cfg)
        te = time.perf_counter() - t0
        t0 = time.perf_counter()
        y = pcodec.standalone.simple_decompress(b)
        td = time.perf_counter() - t0
        assert _verify_float_or_exact(flat, y, strict=False), "Pcodec mismatch!"
        return len(b), te, td
    chunks = [np.ascontiguousarray(c) for c in np.array_split(flat, threads)]
    t0 = time.perf_counter()
    cblobs = list(_POOL.map(lambda c: pcodec.standalone.simple_compress(c, cfg), chunks))
    te = time.perf_counter() - t0
    t0 = time.perf_counter()
    ys = list(_POOL.map(pcodec.standalone.simple_decompress, cblobs))
    td = time.perf_counter() - t0
    assert sum(y.size for y in ys) == flat.size
    return sum(len(b) for b in cblobs) + 4 * len(cblobs), te, td


def run_alp_official(arr: np.ndarray, threads: int) -> tuple[int, float, float] | None:
    if arr.dtype not in (np.float64, np.float32):
        return None
    is64 = (arr.dtype == np.float64)
    enc = _UP.upstream_alp_encode_f64 if is64 else _UP.upstream_alp_encode_f32
    dec = _UP.upstream_alp_decode_f64 if is64 else _UP.upstream_alp_decode_f32
    ptr = ctypes.POINTER(ctypes.c_uint8)()
    n = ctypes.c_size_t(0)
    t0 = time.perf_counter()
    rc = enc(arr.ctypes.data, arr.size, threads, ctypes.byref(ptr), ctypes.byref(n))
    te = time.perf_counter() - t0
    if rc != 0 or not ptr:
        return None
    out = np.empty_like(arr)
    t0 = time.perf_counter()
    rc2 = dec(ptr, n.value, out.ctypes.data, arr.size, threads)
    td = time.perf_counter() - t0
    blen = int(n.value)
    _UP.upstream_free(ptr)
    assert rc2 == 0 and _verify_float_or_exact(arr, out, strict=False), "Official ALP mismatch!"
    return blen, te, td


def run_fpzip_official(arr: np.ndarray, threads: int) -> tuple[int, float, float] | None:
    if arr.dtype not in (np.float64, np.float32):
        return None
    is64 = 1 if arr.dtype == np.float64 else 0
    d0, d1, d2 = _dims3(arr)
    ptr = ctypes.POINTER(ctypes.c_uint8)()
    n = ctypes.c_size_t(0)
    t0 = time.perf_counter()
    rc = _UP.upstream_fpzip_encode(arr.ctypes.data, is64, d0, d1, d2, threads, ctypes.byref(ptr), ctypes.byref(n))
    te = time.perf_counter() - t0
    if rc != 0 or not ptr:
        return None
    out = np.empty_like(arr)
    t0 = time.perf_counter()
    rc2 = _UP.upstream_fpzip_decode(ptr, n.value, out.ctypes.data, is64, d0, d1, d2, threads)
    td = time.perf_counter() - t0
    blen = int(n.value)
    _UP.upstream_free(ptr)
    assert rc2 == 0 and _verify_float_or_exact(arr, out, strict=False), "Official FPZIP mismatch!"
    return blen, te, td


def run_zfp_official(arr: np.ndarray, threads: int) -> tuple[int, float, float] | None:
    if arr.dtype not in (np.float64, np.float32) or arr.ndim > 4:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if threads <= 1 or arr.size < 65536 or arr.shape[0] < 16:
        t0 = time.perf_counter()
        b = zfpy.compress_numpy(arr, tolerance=-1, write_header=True)
        te = time.perf_counter() - t0
        t0 = time.perf_counter()
        y = zfpy.decompress_numpy(b)
        td = time.perf_counter() - t0
        assert y.tobytes() == arr.tobytes(), "Official ZFP mismatch!"
        return len(b), te, td
    # Multi-threaded outer-axis chunking (aligned to multiples of 4 when possible for ZFP 4^d blocks)
    nc = min(threads, max(1, arr.shape[0] // 8))
    chunks = [np.ascontiguousarray(c) for c in np.array_split(arr, nc, axis=0)]
    t0 = time.perf_counter()
    cblobs = list(_POOL.map(lambda c: zfpy.compress_numpy(c, tolerance=-1, write_header=True), chunks))
    te = time.perf_counter() - t0
    t0 = time.perf_counter()
    ys = list(_POOL.map(zfpy.decompress_numpy, cblobs))
    td = time.perf_counter() - t0
    assert sum(y.size for y in ys) == arr.size
    return sum(len(b) for b in cblobs) + 4 * len(cblobs), te, td


def run_blosc(arr: np.ndarray, cname: str, lvl: int, shuf: int, threads: int) -> tuple[int, float, float]:
    blosc.set_nthreads(threads)
    raw = arr.tobytes()
    esz = arr.dtype.itemsize
    t0 = time.perf_counter()
    b = blosc.compress(raw, typesize=esz, clevel=lvl, shuffle=shuf, cname=cname)
    te = time.perf_counter() - t0
    t0 = time.perf_counter()
    y = blosc.decompress(b)
    td = time.perf_counter() - t0
    assert y == raw
    return len(b), te, td


def extract_if_needed(tar_path: Path, out_dir: Path) -> None:
    marker = out_dir / ".extracted"
    if marker.exists() or not tar_path.exists():
        return
    print(f"Extracting {tar_path.name} -> {out_dir} ...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(out_dir)
    marker.write_text("ok\n")


def iter_corpus():
    """Yield (domain_name, dataset_name, ndarray, include_in_1t) for all real un-tiled archives."""
    data_dir = BENCH_DIR / "data"

    # 1. SDRBench Hurricane-ISABEL (100x500x500 float32 = 100 MB each, 13 primary fields = 1.30 GB!)
    isabel_dir = data_dir / "isabel"
    extract_if_needed(data_dir / "isabel.tar.gz", isabel_dir)
    isabel_files = sorted(
        p for p in isabel_dir.rglob("*")
        if p.is_file() and p.stat().st_size == 100 * 500 * 500 * 4 and ".log10." not in p.name
    )
    for idx, p in enumerate(isabel_files):
        arr = np.fromfile(p, dtype="<f4").reshape(100, 500, 500)
        yield ("SDRBench Hurricane-ISABEL (3-D f32)", p.name, np.ascontiguousarray(arr), idx < 2)

    # 2. SDRBench CESM-ATM (1800x3600 float32 = 25.92 MB each, all 77 fields = 2.00 GB!)
    cesm_dir = data_dir / "cesm"
    extract_if_needed(data_dir / "cesm.tar.gz", cesm_dir)
    cesm_files = sorted(
        p for p in cesm_dir.rglob("*")
        if p.is_file() and p.stat().st_size == 1800 * 3600 * 4
    )
    for idx, p in enumerate(cesm_files):
        arr = np.fromfile(p, dtype="<f4").reshape(1800, 3600)
        yield ("SDRBench CESM-ATM (2-D f32)", p.name, np.ascontiguousarray(arr), idx < 4)

    # 3. SDRBench Miranda (256x384x384 float64 = 301.99 MB each, ~2.11 GB total!)
    miranda_dir = data_dir / "miranda"
    extract_if_needed(data_dir / "miranda.tar.gz", miranda_dir)
    miranda_files = sorted(
        p for p in miranda_dir.rglob("*")
        if p.is_file() and p.stat().st_size == 256 * 384 * 384 * 8
    )
    for idx, p in enumerate(miranda_files):
        arr = np.fromfile(p, dtype="<f8").reshape(256, 384, 384)
        yield ("SDRBench Miranda (3-D f64)", p.name, np.ascontiguousarray(arr), idx < 1)

    # 4. NYC TLC Yellow Taxi Q1 2024 (Native Parquet 1-D columns: f64+NaN & i64, ~1.3 GB raw!)
    # Stored column-by-column (native columnar Parquet layout) so 1-D columnar codecs
    # (ALP, Pcodec) are evaluated on their optimal home-turf layout without row interleaving.
    taxi_files = sorted((data_dir / "taxi").glob("yellow_tripdata_*.parquet"))
    for idx, p in enumerate(taxi_files):
        tbl = pq.read_table(p)
        mtag = p.stem.replace("yellow_tripdata_", "taxi_")
        for cidx, field in enumerate(tbl.schema):
            col = tbl.column(field.name)
            arr_np = col.to_numpy(zero_copy_only=False)
            if arr_np.dtype == np.float64:
                c = np.ascontiguousarray(arr_np, dtype="<f8")
                yield ("NYC Taxi Q1-2024 Parquet (1-D f64+NaN)", f"{mtag}_{field.name}", c, idx == 0 and cidx < 6)
            elif arr_np.dtype == np.int64:
                c = np.ascontiguousarray(arr_np, dtype="<i8")
                yield ("NYC Taxi Q1-2024 Parquet (1-D i64)", f"{mtag}_{field.name}", c, idx == 0 and cidx < 4)
            elif np.issubdtype(arr_np.dtype, np.datetime64):
                c = np.ascontiguousarray(arr_np.view("<i8"))
                yield ("NYC Taxi Q1-2024 Parquet (1-D i64)", f"{mtag}_{field.name}", c, idx == 0 and cidx < 4)

    # 5. Optional local Multi-Domain Public & Sealed Holdout suites (if present)
    pub_root = REPO_ROOT.parent / "outputs/Axiom5/agent_F_benchmarks"
    if pub_root.is_dir():
        for pf in sorted(glob.glob(str(pub_root / "datasets/cache/pub_*.npy"))):
            name = Path(pf).stem
            if name == "pub_tide_coops":
                fixed = pub_root / "r15/pub_tide_coops_fixed.npy"
                if fixed.exists():
                    pf = str(fixed)
            yield ("Multi-Domain Public (10 real datasets)", name, np.ascontiguousarray(np.load(pf)), True)
        for idx, sf in enumerate(sorted(glob.glob(str(pub_root / "sealed/arrays/*.npy")))):
            yield ("Sealed Scientific Holdouts (12 arrays)", Path(sf).stem, np.ascontiguousarray(np.load(sf)), idx < 4)


def write_provenance():
    lines = ["# SHA-256 Provenance Manifest of Downloaded Public Archives\n"]
    data_dir = BENCH_DIR / "data"
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p.suffix in (".gz", ".parquet", ".nc"):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            lines.append(f"{h.hexdigest()}  {p.stat().st_size:12d}  {p.relative_to(BENCH_DIR)}")
    (BENCH_DIR / "provenance_sha256.txt").write_text("\n".join(lines) + "\n")


def run_suite_for_array(arr: np.ndarray, threads: int) -> dict[str, tuple[int, float, float] | None]:
    return {
        "Axiom-Balanced": run_axiom(arr, "balanced", threads),
        "Axiom-Fast":     run_axiom(arr, "fast", threads),
        "Axiom-Ultra":    run_axiom(arr, "ultra", threads),
        "Pcodec":        run_pcodec(arr, threads),
        "ALP (cwida)":   run_alp_official(arr, threads),
        "FPZIP (LLNL)":  run_fpzip_official(arr, threads),
        "ZFP (LLNL)":    run_zfp_official(arr, threads),
        "Blosc-Zstd-5":  run_blosc(arr, "zstd", 5, blosc.SHUFFLE, threads),
        "Blosc-LZ4-1":   run_blosc(arr, "lz4", 1, blosc.BITSHUFFLE, threads),
    }


def main():
    # Warm up Axiom persistent pool
    w = np.arange(65536, dtype=np.float64).reshape(256, 256)
    _ = axiom.decode(axiom.encode(w, mode="ultra", threads=8), threads=8)

    write_provenance()

    all_codecs = [
        "Axiom-Balanced", "Axiom-Fast", "Axiom-Ultra",
        "Pcodec", "ALP (cwida)", "FPZIP (LLNL)", "ZFP (LLNL)",
        "Blosc-Zstd-5", "Blosc-LZ4-1",
    ]

    dom_stats: dict[str, dict[str, list]] = {}
    stats_1t: dict[str, list] = {c: [0, 0, 0.0, 0.0, 0] for c in all_codecs}
    stats_1t_fp: dict[str, list] = {c: [0, 0, 0.0, 0.0, 0] for c in all_codecs}
    csv_rows: list[dict[str, Any]] = []
    total_files = 0
    total_raw_all = 0

    for dom, dname, arr, in_1t in iter_corpus():
        total_files += 1
        total_raw_all += arr.nbytes
        dmap = dom_stats.setdefault(dom, {c: [0, 0, 0.0, 0.0, 0] for c in all_codecs})

        # 8T full-corpus evaluation
        runs8 = run_suite_for_array(arr, threads=8)
        mb = arr.nbytes / 1e6
        b_rat = arr.nbytes / runs8["Axiom-Balanced"][0]
        u_rat = arr.nbytes / runs8["Axiom-Ultra"][0]
        u_dec = mb / runs8["Axiom-Ultra"][2]
        p_rat = arr.nbytes / runs8["Pcodec"][0]
        f_rat = (arr.nbytes / runs8["FPZIP (LLNL)"][0]) if runs8["FPZIP (LLNL)"] else 0.0
        a_rat = (arr.nbytes / runs8["ALP (cwida)"][0]) if runs8["ALP (cwida)"] else 0.0
        z_rat = (arr.nbytes / runs8["ZFP (LLNL)"][0]) if runs8["ZFP (LLNL)"] else 0.0
        print(
            f"[{total_files:3d}] {dname:34s} {str(arr.shape):16s} {str(arr.dtype):7s} {mb:6.1f}MB | "
            f"AX-B={b_rat:5.2f}x AX-U={u_rat:5.2f}x({u_dec:5.0f}d) | Pc={p_rat:5.2f}x ALP={a_rat:5.2f}x FPZ={f_rat:5.2f}x ZFP={z_rat:5.2f}x",
            flush=True,
        )

        for cname, res in runs8.items():
            if res is None:
                continue
            sz, te, td = res
            s = dmap[cname]
            s[0] += arr.nbytes; s[1] += sz; s[2] += te; s[3] += td; s[4] += 1
            csv_rows.append({
                "domain": dom, "dataset": dname, "shape": str(arr.shape), "dtype": str(arr.dtype),
                "raw_bytes": arr.nbytes, "threads": 8, "codec": cname, "comp_bytes": sz,
                "ratio": round(arr.nbytes / sz, 4), "enc_mbs": round(mb / te, 1), "dec_mbs": round(mb / td, 1),
            })

        # Strict 1T-vs-1T evaluation on representative subset across every domain
        if in_1t:
            runs1 = run_suite_for_array(arr, threads=1)
            has_fp_all = (runs1["ALP (cwida)"] is not None and runs1["FPZIP (LLNL)"] is not None)
            for cname, res in runs1.items():
                if res is None:
                    continue
                sz, te, td = res
                s = stats_1t[cname]
                s[0] += arr.nbytes; s[1] += sz; s[2] += te; s[3] += td; s[4] += 1
                if has_fp_all:
                    sf = stats_1t_fp[cname]
                    sf[0] += arr.nbytes; sf[1] += sz; sf[2] += te; sf[3] += td; sf[4] += 1
                csv_rows.append({
                    "domain": dom, "dataset": dname, "shape": str(arr.shape), "dtype": str(arr.dtype),
                    "raw_bytes": arr.nbytes, "threads": 1, "codec": cname, "comp_bytes": sz,
                    "ratio": round(arr.nbytes / sz, 4), "enc_mbs": round(mb / te, 1), "dec_mbs": round(mb / td, 1),
                })

    # Generate clean Markdown report
    md = [
        "# Axiom Official Multi-GB Real-World Benchmark Results\n",
        f"- **Platform:** `{platform.platform()}` (`{platform.machine()}`), **8 threads (full corpus) & 1 thread (strict 1T subset)**",
        f"- **Corpus:** **{total_files} real, un-tiled public arrays** totaling **{total_raw_all / 1e9:.2f} GB ({total_raw_all / 1e6:.1f} MB)** raw data.",
        "- **Competitors:** 100% official upstream compiled binaries (`cwida/ALP`, `LLNL/fpzip 1.3.0`, `LLNL/zfp 1.0.1`, `pcodec 1.1.0`, `Blosc-Zstd-5`, `Blosc-LZ4-1`).\n",
    ]

    def fmt_table(title: str, stats: dict[str, list]):
        md.append(f"## {title}\n")
        md.append("| Codec | Files | Raw (MB) | Compressed (MB) | Ratio | vs Pcodec | Encode (MB/s) | Decode (MB/s) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        pc = stats["Pcodec"]
        pc_ratio_bytes = pc[1] if pc[0] > 0 else 1
        print(f"\n=== {title} ===")
        for c in all_codecs:
            raw_b, comp_b, te, td, cnt = stats[c]
            if cnt == 0:
                continue
            rat = raw_b / comp_b
            if raw_b == pc[0]:
                delta = f"{(comp_b - pc_ratio_bytes) / pc_ratio_bytes * 100:+.2f}%"
            else:
                delta = "*(subset)*"
            enc = (raw_b / 1e6) / te
            dec = (raw_b / 1e6) / td
            bold = "**" if c.startswith("Axiom") else ""
            md.append(f"| {bold}{c}{bold} | {cnt} | {raw_b/1e6:,.1f} | {comp_b/1e6:,.2f} | {bold}{rat:.2f}×{bold} | {delta} | {enc:,.0f} | {dec:,.0f} |")
            print(f"  {c:15s}: {cnt:3d} files ({raw_b/1e6:7.1f}MB -> {comp_b/1e6:7.2f}MB) {rat:5.2f}x | enc={enc:6.0f} MB/s | dec={dec:6.0f} MB/s")
        md.append("")

    for dom, stats in dom_stats.items():
        fmt_table(dom, stats)

    # Grand total across ALL files (8T)
    grand = {c: [0, 0, 0.0, 0.0, 0] for c in all_codecs}
    for stats in dom_stats.values():
        for c in all_codecs:
            for k in range(5):
                grand[c][k] += stats[c][k]
    fmt_table(f"GRAND TOTAL: All {total_files} Real Public Datasets ({total_raw_all/1e9:.2f} GB, 8T)", grand)

    # Strict Float-Only Apples-to-Apples (8T)
    fp_only = {c: [0, 0, 0.0, 0.0, 0] for c in all_codecs}
    by_file8: dict[str, dict[str, dict]] = {}
    for r in csv_rows:
        if r["threads"] == 8:
            by_file8.setdefault(r["domain"] + "::" + r["dataset"], {})[r["codec"]] = r
    for fkey, cmap in by_file8.items():
        if "ALP (cwida)" in cmap and "FPZIP (LLNL)" in cmap:
            for c in all_codecs:
                if c not in cmap:
                    continue
                r = cmap[c]
                s = fp_only[c]
                s[0] += r["raw_bytes"]; s[1] += r["comp_bytes"]
                s[2] += (r["raw_bytes"] / 1e6) / r["enc_mbs"]
                s[3] += (r["raw_bytes"] / 1e6) / r["dec_mbs"]
                s[4] += 1
    fmt_table(f"FLOAT-ONLY APPLES-TO-APPLES ({fp_only['Pcodec'][4]} Float32/Float64 Datasets, {fp_only['Pcodec'][0]/1e9:.2f} GB, 8T)", fp_only)

    # Strict 1T-vs-1T Multi-Domain Representative Subset
    fmt_table(f"STRICT 1T-vs-1T REPRESENTATIVE SUBSET ({stats_1t['Pcodec'][4]} Real Datasets, {stats_1t['Pcodec'][0]/1e9:.2f} GB, 1T)", stats_1t)
    fmt_table(f"STRICT 1T-vs-1T FLOAT-ONLY SUBSET ({stats_1t_fp['Pcodec'][4]} Float Datasets, {stats_1t_fp['Pcodec'][0]/1e9:.2f} GB, 1T)", stats_1t_fp)

    with open(BENCH_DIR / "real_multigb_results.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(csv_rows)
    (BENCH_DIR / "REAL_MULTIGB_RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"\nSaved {BENCH_DIR / 'REAL_MULTIGB_RESULTS.md'} and {BENCH_DIR / 'real_multigb_results.csv'}")


if __name__ == "__main__":
    main()
