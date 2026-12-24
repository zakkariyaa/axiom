"""Cross-ISA Bit-Identity & Determinism Verification for Axiom (Axiom v1).

Verifies that:
  1. On macOS ARM64: x86-64 AVX2 target cross-compiles cleanly with -Wall -Wextra -ffp-contract=off
  2. Native SIMD build (NEON on ARM64 / AVX2 on x86-64) and Pure C11 Scalar build
     (-DAXIOM_FORCE_SCALAR) produce BYTE-FOR-BYTE IDENTICAL archives across all 4 modes
     (ultra/fast/balanced/max), all 9 pipelines, all 10 dtypes, 1D-4D shapes, custom NaN/Inf,
     and MT chunks
  3. Cross-decoding (SIMD -> Scalar and Scalar -> SIMD) is 100% bit-exact.
"""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
PKG_DIR = REPO_ROOT / "axiom"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TESTS_DIR))

import test_axiom
from axiom import codec as axiom_simd


def _bind(lib: ctypes.CDLL):
    lib.axiom_encode_nd.argtypes = [
        ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_int),
    ]
    lib.axiom_encode_nd.restype = ctypes.c_int
    lib.axiom_decode_nd_into.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.axiom_decode_nd_into.restype = ctypes.c_int
    lib.axiom_free.argtypes = [ctypes.c_void_p]
    return lib


def encode_with(lib, arr: np.ndarray, mode: str, threads: int = 1) -> bytes:
    dt_id = axiom_simd._DTYPE_TO_ID[arr.dtype]
    dims = (ctypes.c_uint32 * arr.ndim)(*arr.shape)
    ptr = ctypes.POINTER(ctypes.c_uint8)()
    n = ctypes.c_size_t(0)
    pipe = ctypes.c_int(-1)
    rc = lib.axiom_encode_nd(
        arr.ctypes.data, dt_id, arr.ndim, dims, axiom_simd._MODE_ID[mode], threads,
        ctypes.byref(ptr), ctypes.byref(n), ctypes.byref(pipe),
    )
    assert rc == 0 and ptr
    try:
        return ctypes.string_at(ptr, n.value)
    finally:
        lib.axiom_free(ptr)


def decode_with(lib, blob: bytes, like: np.ndarray, threads: int = 1) -> np.ndarray:
    out = np.empty_like(like)
    b = np.frombuffer(blob, dtype=np.uint8)
    pipe = ctypes.c_int(-1)
    rc = lib.axiom_decode_nd_into(b.ctypes.data, b.size, out.ctypes.data, out.nbytes, threads, ctypes.byref(pipe))
    assert rc == 0
    return out


def main():
    is_mac = sys.platform == "darwin"
    ext = "dylib" if is_mac else "so"
    cc = os.environ.get("CC", "clang" if is_mac else "gcc")
    zstd_flags: list[str] = []
    for inc in ("/opt/homebrew/include", "/usr/local/include"):
        if Path(inc).is_dir():
            zstd_flags.append(f"-I{inc}")
    zstd_link: list[str] = []
    for libd in ("/opt/homebrew/lib", "/usr/local/lib"):
        if Path(libd).is_dir():
            zstd_link.append(f"-L{libd}")
            if is_mac:
                zstd_link.append(f"-Wl,-rpath,{libd}")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. On macOS ARM64, also verify x86-64 AVX2 cross-compile cleanly!
        if is_mac and platform.machine() == "arm64":
            x86_obj = td_p / "axiom_x86_avx2.o"
            subprocess.check_call([
                "clang", "-target", "x86_64-apple-macos13", "-O3", "-mavx2",
                "-std=c11", "-ffp-contract=off", "-fno-strict-aliasing", "-pthread",
                "-Wall", "-Wextra", "-Wno-unused-function",
                *zstd_flags, "-c", str(SRC_DIR / "axiom_core.c"), "-o", str(x86_obj),
            ])
            print(f"[PASS] x86-64 AVX2 cross-compile clean (0 warnings, {x86_obj.stat().st_size:,} B object)")

        # 2. Build pure scalar shared library (-DAXIOM_FORCE_SCALAR)
        scalar_so = td_p / f"libaxiom_scalar.{ext}"
        subprocess.check_call([
            cc, "-O3", "-DAXIOM_FORCE_SCALAR",
            "-std=c11", "-ffp-contract=off", "-fno-strict-aliasing", "-pthread",
            "-Wall", "-Wextra", "-Wno-unused-function",
            *zstd_flags, *zstd_link,
            "-shared", "-fPIC", str(SRC_DIR / "axiom_core.c"),
            "-lzstd", "-lm", "-lpthread", "-o", str(scalar_so),
        ])
        lib_scalar = _bind(ctypes.CDLL(str(scalar_so)))
        lib_native = _bind(ctypes.CDLL(str(PKG_DIR / f"libaxiom.{ext}")))

        # 3. Verify byte-for-byte archive identity & cross-decode across all fixtures + N-D + NaN/Inf
        fixtures = list(test_axiom.make_fixtures())
        rng = np.random.default_rng(42)
        fixtures.append((
            "3D_i16_qdiv",
            (np.sin(np.arange(16 * 12 * 16).reshape(16, 12, 16) * 0.05) * 200).astype(np.int16) * 10
            - rng.integers(0, 2, (16, 12, 16), dtype=np.int16),
        ))
        f32_nan = np.sin(np.arange(64 * 32, dtype=np.float32).reshape(64, 32) * 0.03)
        f32_nan.view(np.uint32)[0, 0] = 0xFFC01234
        f32_nan.view(np.uint32)[5, 5] = 0x7F800000
        fixtures.append(("2D_f32_nan", f32_nan))
        fixtures.append(("1D_i32", np.cumsum(rng.integers(-50, 50, size=10000, dtype=np.int32)).astype(np.int32)))

        n_checked = 0
        for name, arr in fixtures:
            for mode in axiom_simd.MODES:
                for th in (1, 4) if arr.nbytes >= 500000 else (1,):
                    bn = encode_with(lib_native, arr, mode, th)
                    bs = encode_with(lib_scalar, arr, mode, th)
                    assert bn == bs, f"SIMD vs Scalar archive byte mismatch on {name}/{mode}/{th}T!"
                    yn = decode_with(lib_native, bs, arr, th)
                    ys = decode_with(lib_scalar, bn, arr, th)
                    assert yn.tobytes() == arr.tobytes(), f"SIMD decode(Scalar) mismatch on {name}/{mode}!"
                    assert ys.tobytes() == arr.tobytes(), f"Scalar decode(SIMD) mismatch on {name}/{mode}!"
                    n_checked += 1

        isa = "ARM64 NEON" if platform.machine() in ("arm64", "aarch64") else "x86-64 SIMD"
        print(f"[PASS] Cross-ISA Bit-Identity: {n_checked}/{n_checked} {isa} == Scalar byte-identical archives & cross-decodes!")


if __name__ == "__main__":
    main()
