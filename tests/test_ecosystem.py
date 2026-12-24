"""End-to-end verification of Axiom ecosystem plugins:
  1. Zarr / Numcodecs AxiomCodec (ndarray, raw bytes, pre-allocated out=, config round-trip)
  2. Arrow / Columnar Table encode_table / decode_table (mixed dtypes + null masks + cross-col)
  3. HDF5 H5Z filter C callback (compiled standalone against libaxiom.dylib!)
  4. CLI compress / decompress / info round-trip
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
PKG_DIR = REPO_ROOT / "axiom"
sys.path.insert(0, str(REPO_ROOT))

import axiom as axiom
from axiom.zarr_codec import AxiomCodec
from axiom.arrow_codec import encode_table, decode_table
from axiom import cli


def test_zarr_codec():
    # 1. 3-D int16 chunk (like NetCDF/Zarr climate cube)
    cube = (np.sin(np.arange(32 * 16 * 24).reshape(32, 16, 24) * 0.02) * 1000).astype(np.int16) * 10
    codec = AxiomCodec(mode="balanced", threads=2)
    blob = codec.encode(cube)
    out = np.empty_like(cube)
    res = codec.decode(blob, out=out)
    assert res is out and out.tobytes() == cube.tobytes()

    # 2. Config JSON round-trip
    cfg = codec.get_config()
    codec2 = AxiomCodec.from_config(cfg)
    assert codec2.get_config() == cfg
    assert codec2.decode(blob).tobytes() == cube.tobytes()

    # 3. Untyped byte buffer + flat uint8 out buffer (Zarr v2 pattern)
    f32 = np.cos(np.linspace(0, 12, 64 * 32, dtype=np.float32)).reshape(64, 32)
    f32[0, 0] = np.nan
    c_raw = AxiomCodec(mode="fast", dtype="<f4", shape=(64, 32))
    b_raw = c_raw.encode(f32.tobytes())
    flat_out = bytearray(f32.nbytes)
    c_raw.decode(b_raw, out=flat_out)
    assert bytes(flat_out) == f32.tobytes()
    print(f"[PASS] Zarr/Numcodecs AxiomCodec: 3D int16 {cube.nbytes}B -> {len(blob)}B, raw f32+NaN {f32.nbytes}B -> {len(b_raw)}B")


def test_arrow_table():
    rng = np.random.default_rng(123)
    N = 4096
    t = np.arange(N, dtype=np.float64) * 0.01
    temp = np.rint((20.0 + 5.0 * np.sin(t)) * 100.0) / 100.0
    temp_f = np.rint((temp * 1.8 + 32.0) * 100.0) / 100.0  # linearly correlated!
    pressure = np.cumsum(rng.integers(-5, 6, size=N, dtype=np.int32)).astype(np.int32)
    flags = rng.integers(0, 4, size=N, dtype=np.uint8)
    null_m = (rng.random(N) < 0.05).astype(np.uint8)

    tbl = {"time": t, "temp_c": temp, "temp_f": temp_f, "pressure": pressure, "flags": flags}
    blob = encode_table(tbl, mode="balanced", threads=2, null_masks={"temp_c": null_m})
    dec_tbl, dec_masks = decode_table(blob, threads=2)

    assert list(dec_tbl.keys()) == list(tbl.keys())
    for k, v in tbl.items():
        assert dec_tbl[k].shape == v.shape and dec_tbl[k].dtype == v.dtype
        assert dec_tbl[k].tobytes() == v.tobytes(), f"Table col {k} mismatch!"
    assert dec_masks["temp_c"].tobytes() == null_m.tobytes()

    raw_bytes = sum(v.nbytes for v in tbl.values()) + null_m.nbytes
    print(f"[PASS] Arrow/Columnar Table: {raw_bytes:,}B -> {len(blob):,}B ({raw_bytes / len(blob):.2f}x, exact col order & null masks)")


def test_hdf5_filter_c():
    with tempfile.TemporaryDirectory() as td:
        is_mac = sys.platform == "darwin"
        ext = "dylib" if is_mac else "so"
        cc = os.environ.get("CC", "clang" if is_mac else "gcc")
        so_path = Path(td) / f"libH5Zaxiom_test.{ext}"
        cmd = [
            cc, "-O3", "-std=c11", "-DAXIOM_HDF5_STANDALONE", "-shared", "-fPIC",
            f"-I{SRC_DIR}",
            str(SRC_DIR / "hdf5_filter.c"),
            f"-L{PKG_DIR}", f"-Wl,-rpath,{PKG_DIR}", "-laxiom",
            "-o", str(so_path),
        ]
        subprocess.check_call(cmd)
        h5lib = ctypes.CDLL(str(so_path))
        h5lib.axiom_h5z_filter.argtypes = [
            ctypes.c_uint,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        h5lib.axiom_h5z_filter.restype = ctypes.c_size_t

        libc = ctypes.CDLL(None)
        libc.malloc.argtypes = [ctypes.c_size_t]
        libc.malloc.restype = ctypes.c_void_p
        libc.free.argtypes = [ctypes.c_void_p]

        # Test 3-D float32 with NaN chunk through H5Z forward + reverse callback!
        arr = np.sin(np.arange(4 * 16 * 32, dtype=np.float32).reshape(4, 16, 32) * 0.05)
        arr[0, 3, 5] = np.nan
        arr[1, 2, 7] = np.inf
        raw = arr.tobytes()

        buf_ptr = ctypes.c_void_p(libc.malloc(len(raw)))
        ctypes.memmove(buf_ptr, raw, len(raw))
        buf_size = ctypes.c_size_t(len(raw))

        # cd_values = [mode=1, threads=1, dtype=F32(1), ndim=3, 4, 16, 32]
        cd = (ctypes.c_uint * 7)(1, 1, 1, 3, 4, 16, 32)
        comp_len = h5lib.axiom_h5z_filter(0, 7, cd, len(raw), ctypes.byref(buf_size), ctypes.byref(buf_ptr))
        assert comp_len > 0 and comp_len < len(raw), f"H5Z compress failed: {comp_len}"

        # Reverse (H5Z_FLAG_REVERSE = 0x0100)
        dec_len = h5lib.axiom_h5z_filter(0x0100, 7, cd, comp_len, ctypes.byref(buf_size), ctypes.byref(buf_ptr))
        assert dec_len == len(raw), f"H5Z decompress length {dec_len} != {len(raw)}"
        got = ctypes.string_at(buf_ptr, dec_len)
        libc.free(buf_ptr)
        assert got == raw, "H5Z filter round-trip bit mismatch!"
        print(f"[PASS] HDF5 H5Z Filter Plugin C ABI: {len(raw)}B -> {comp_len}B -> {dec_len}B (bit-exact f32+NaN/Inf)")


def test_cli():
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "sample.npy"
        p_ax = Path(td) / "sample.ax"
        p_out = Path(td) / "out.npy"
        x = (np.sin(np.arange(64 * 32).reshape(64, 32) * 0.05) * 1000).astype(np.int16)
        np.save(p_in, x)

        assert cli.main(["compress", str(p_in), str(p_ax), "-m", "balanced", "-t", "2", "--verify"]) == 0
        assert cli.main(["info", str(p_ax)]) == 0
        assert cli.main(["decompress", str(p_ax), str(p_out), "-t", "2"]) == 0
        y = np.load(p_out)
        assert y.shape == x.shape and y.dtype == x.dtype and y.tobytes() == x.tobytes()
        print("[PASS] Axiom CLI compress / info / decompress round-trip verified!")


if __name__ == "__main__":
    test_zarr_codec()
    test_arrow_table()
    test_hdf5_filter_c()
    test_cli()
    print("\nALL STEP 4 ECOSYSTEM PLUGIN TESTS PASSED!")
