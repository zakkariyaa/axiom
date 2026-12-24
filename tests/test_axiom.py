"""Comprehensive correctness, edge-case, and corruption test suite for Axiom."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from axiom import codec as axiom


def assert_word_exact(x: np.ndarray, y: np.ndarray, label: str):
    assert y.shape == x.shape, f"{label}: shape {y.shape} != {x.shape}"
    assert y.dtype == x.dtype, f"{label}: dtype {y.dtype} != {x.dtype}"
    assert y.flags.c_contiguous, f"{label}: not C-contiguous"
    assert y.tobytes() == x.tobytes(), f"{label}: raw bit mismatch!"


def make_fixtures():
    rng = np.random.default_rng(20261223)
    cases = []

    # 1. Tiny / degenerate shapes
    cases.append(("1x1", np.array([[3.141592653589793]])))
    cases.append(("1x1_negzero", np.array([[-0.0]])))
    cases.append(("1x17", np.linspace(-5.0, 5.0, 17).reshape(1, 17)))
    cases.append(("17x1", np.linspace(-5.0, 5.0, 17).reshape(17, 1)))
    cases.append(("all_zero", np.zeros((32, 32))))

    # 2. Signed zeros, subnormals, extremes
    nz = np.zeros((16, 16))
    nz[::2, ::2] = -0.0
    nz[1::3, 2::3] = 1.25
    cases.append(("signed_zeros", nz))

    sn = np.zeros((12, 10))
    sn[0, :6] = [5e-324, -5e-324, 1e-320, -1e-320, 2.225073858507201e-308, -0.0]
    sn[1, :6] = [1e308, -1e308, 1.7976931348623157e308, -1.7976931348623157e308, 0.0, 1.0]
    sn[2:] = np.rint(rng.standard_normal((10, 10)) * 1000) / 1000.0
    cases.append(("subnormals_extremes", sn))

    # 3. Exact decimal grid (T1)
    t, w = 64, 48
    i = np.arange(t)[:, None]
    j = np.arange(w)[None, :]
    dec = np.rint(1e4 * np.sin(0.1 * i + 0.15 * j)) / 1e4
    cases.append(("decimal_smooth", dec))

    # 4. Dyadic / float32-upcast (T2)
    f32 = (np.sin(0.08 * i) * np.cos(0.12 * j)).astype(np.float32).astype(np.float64)
    cases.append(("dyadic_f32", f32))

    # 5. Affine offset decimal grid (T3)
    off = 273.1500001234567
    aff = off + np.rint(1000.0 * np.sin(0.07 * i + 0.1 * j)) / 1000.0
    cases.append(("affine_offset", aff))

    # 6. Arbitrary ADC step (non-power-of-10, non-power-of-2: 1/200 = 0.005 + offset)
    adc = 12.3456789 + rng.integers(-500, 500, (64, 24)).cumsum(axis=0) * (1.0 / 200.0)
    cases.append(("arbitrary_step_adc", adc))

    # 7. Per-column heterogeneous table + correlated channels
    T = 512
    c0 = np.arange(T, dtype=np.float64)
    c1 = np.rint(25.0 + 5.0 * np.sin(np.linspace(0, 12, T)) * 100) / 100.0
    c2 = (1.5 * c1 + np.rint(rng.normal(0, 0.05, T) * 100) / 100.0)
    c3 = (np.cos(np.linspace(0, 20, T))).astype(np.float32).astype(np.float64)
    c4 = rng.standard_normal(T)
    table = np.ascontiguousarray(np.column_stack([c0, c1, c2, c3, c4]))
    cases.append(("heterogeneous_table", table))

    # 8. Row-varying precision (T4)
    rv = np.empty((40, 32), dtype=np.float64)
    for r in range(40):
        d = 2 if (r % 2 == 0) else 6
        rv[r] = np.rint((np.sin(0.1 * r + 0.2 * np.arange(32))) * (10 ** d)) / (10 ** d)
    cases.append(("row_varying_prec", rv))

    # 9. Decimal + small ULP jitter (T5)
    base = np.rint(1000.0 * np.sin(0.05 * i + 0.08 * j)) / 1000.0
    u = base.view(np.uint64).copy()
    jitter = rng.integers(-3, 4, size=u.shape, dtype=np.int64)
    # Apply signed ULP jitter via ordered map
    sign = np.uint64(1 << 63)
    o = np.where(u & sign, ~u, u ^ sign)
    o = (o.astype(np.uint64) + jitter.view(np.uint64)).astype(np.uint64)
    u2 = np.where(o & sign, o ^ sign, ~o)
    cases.append(("decimal_ulp_jitter", np.ascontiguousarray(u2.view(np.float64))))

    # 10. Smooth native binary64 PDE (explicit 1D heat equation -> exact 4-tap recurrence!)
    heat = np.zeros((80, 64), dtype=np.float64)
    heat[0] = np.exp(-((np.arange(64) - 32.0) ** 2) / 30.0)
    alpha = 0.2
    for step in range(1, 80):
        p = heat[step - 1]
        heat[step] = (1.0 - 2.0 * alpha) * p + alpha * np.roll(p, 1) + alpha * np.roll(p, -1)
    cases.append(("exact_heat_pde", heat))

    # 11. Symmetric native field (reflection symmetry)
    half = np.sin(0.05 * np.arange(60)[:, None] + 0.1 * np.arange(32)[None, :])
    sym = np.ascontiguousarray(np.concatenate([half, half[:, ::-1]], axis=1))
    cases.append(("symmetric_field", sym))

    # 12. Burgers-like shock (tests 2D MED!)
    shock = np.tanh(8.0 * (np.linspace(-1, 1, 64)[None, :] - 0.015 * np.arange(64)[:, None]))
    shock_q = np.rint(shock * 1e5) / 1e5
    cases.append(("shock_med", shock_q))

    # 13. Incompressible white noise (must not blow up!)
    cases.append(("white_noise", rng.standard_normal((64, 64))))

    # 14. Near-2^52 boundary integers
    lim = float((1 << 52) - 5)
    big = np.array([[lim, -lim, lim - 1, -lim + 1],
                    [0.0, -0.0, 1.0, -1.0]], dtype=np.float64)
    cases.append(("near_2p52", big))

    # 15. Large row-split and col-split multithreaded chunking fixtures
    big_row = np.rint(1000.0 * np.sin(0.01 * np.arange(2048)[:, None] + 0.05 * np.arange(64)[None, :])) / 1000.0
    cases.append(("big_row_2048x64", big_row))
    big_col = np.rint(100.0 * np.cos(0.002 * np.arange(65536)[None, :] + 0.5 * np.arange(2)[:, None])) / 100.0
    cases.append(("big_col_2x65536", big_col))

    return cases


def run_tests():
    cases = make_fixtures()
    for name, x in cases:
        x_orig = x.copy()
        for mode in axiom.MODES:
            blob, info = axiom.encode_verbose(x, mode=mode)
            assert x.tobytes() == x_orig.tobytes(), f"{name}: input mutated!"
            # Determinism check
            blob2 = axiom.encode(x, mode=mode)
            assert blob == blob2, f"{name}/{mode}: non-deterministic!"
            y, dinfo = axiom.decode_verbose(blob)
            assert_word_exact(x, y, f"{name}/{mode}")
            if mode == "balanced":
                print(
                    f"[PASS] {name:20s} {str(x.shape):10s} raw={x.nbytes:7d}B "
                    f"axiom={len(blob):7d}B ({info['ratio']:6.2f}x) "
                    f"pipe={info['pipe']:14s} enc={info['encode_ms']:.3f}ms dec={dinfo['decode_ms']:.3f}ms"
                )

    # Multithreaded determinism + random-access decode_rows verification
    for name, x in cases[-2:]:
        for mode in ("fast", "balanced"):
            b4 = axiom.encode(x, mode=mode, threads=4)
            b8 = axiom.encode(x, mode=mode, threads=8)
            assert b4 == b8, f"{name}/{mode}: MT output depends on thread count!"
            y1 = axiom.decode(b8, threads=1)
            y4 = axiom.decode(b8, threads=4)
            assert_word_exact(x, y1, f"{name}/{mode}/mt-dec1")
            assert_word_exact(x, y4, f"{name}/{mode}/mt-dec4")
            if x.shape[0] > 500:
                for r0, r1 in [(0, 1), (0, 257), (500, 1100), (1900, 2048), (0, 2048)]:
                    sl = axiom.decode_rows(b8, r0, r1)
                    assert_word_exact(x[r0:r1], sl, f"{name}/{mode}/slice[{r0}:{r1}]")
        # Also test decode_rows on non-chunked (single-chunk) stream
        b1 = axiom.encode(x, mode="fast", threads=1)
        r_hi = min(x.shape[0], 10)
        sl1 = axiom.decode_rows(b1, 0, r_hi)
        assert_word_exact(x[:r_hi], sl1, f"{name}/single-slice")
    print("[PASS] Multithreaded determinism (4T==8T) & random-access decode_rows verified!")

    # Corruption / truncation / invalid input tests
    sample_x = cases[7][1]
    blob = axiom.encode(sample_x, mode="balanced")
    for cut in (0, 1, 4, 15, 23, 24, len(blob) // 2, len(blob) - 1):
        try:
            axiom.decode(blob[:cut])
            raise AssertionError(f"Truncation at {cut} was not rejected!")
        except axiom.AxiomError:
            pass
    for mut_name, mut in [
        ("trailing_byte", blob + b"\x00"),
        ("bad_magic", b"XXXX" + blob[4:]),
        ("bad_version", blob[:4] + b"\x99" + blob[5:]),
        ("bad_pipe", blob[:5] + b"\x77" + blob[6:]),
        ("checksum_flip", blob[:-1] + bytes([blob[-1] ^ 1])),
        ("payload_flip", blob[:25] + bytes([blob[25] ^ 0x80]) + blob[26:]),
    ]:
        try:
            axiom.decode(mut)
            raise AssertionError(f"Mutation {mut_name} was not rejected!")
        except axiom.AxiomError:
            pass

    for bad_name, bad in [
        ("0D", np.array(1.0)),
        ("9D", np.zeros((1,) * 9)),
        ("empty", np.zeros((0, 4))),
        ("complex128", np.zeros((4, 4), dtype=np.complex128)),
        ("big_endian", np.zeros((4, 4), dtype=">f8")),
        ("fortran", np.asfortranarray(np.zeros((4, 4)))),
    ]:
        try:
            axiom.encode(bad)
            raise AssertionError(f"Invalid input {bad_name} was not rejected!")
        except axiom.AxiomError:
            pass

    # N-D, multi-dtype, and bit-exact NaN/Inf payload tests
    rng = np.random.default_rng(777)
    nd_cases = [
        ("1D_f64", np.rint(np.sin(np.linspace(0, 20, 4096)) * 1000) / 1000.0),
        ("3D_f64", np.rint(np.sin(np.arange(12 * 16 * 20).reshape(12, 16, 20) * 0.03) * 100) / 100.0),
        ("4D_i16", (np.arange(2 * 4 * 8 * 16, dtype=np.int16).reshape(2, 4, 8, 16) * 3 - 500)),
        ("3D_i16_big", (np.sin(np.arange(64 * 16 * 32).reshape(64, 16, 32) * 0.01) * 2000).astype(np.int16)),
        ("1D_i32_big", np.cumsum(rng.integers(-50, 50, size=200000, dtype=np.int32)).astype(np.int32)),
        ("2D_u32", rng.integers(0, 10000, size=(64, 32), dtype=np.uint32)),
        ("2D_i64", np.cumsum(rng.integers(-1000, 1000, size=(64, 16), dtype=np.int64), axis=0)),
        ("2D_u64_wrap", np.array([[0, 1, (1 << 64) - 1, (1 << 63)], [(1 << 63) - 1, 42, 0, (1 << 64) - 2]], dtype=np.uint64)),
        ("2D_u16", np.arange(1024, dtype=np.uint16).reshape(32, 32)),
        ("2D_i8", rng.integers(-128, 127, size=(32, 32), dtype=np.int8)),
        ("2D_u8", rng.integers(0, 255, size=(32, 32), dtype=np.uint8)),
        ("3D_f32", np.sin(np.linspace(0, 10, 2 * 32 * 48, dtype=np.float32)).reshape(2, 32, 48)),
        ("2D_f32_dec", (np.rint(np.sin(np.linspace(0, 10, 64 * 32)) * 100) / 100.0).astype(np.float32).reshape(64, 32)),
    ]

    # Bit-exact NaN / Inf / custom payload cases (f64 and f32)
    f64_all_nan = np.full((64, 8), np.nan, dtype="<f8")
    nd_cases.append(("f64_all_nan", f64_all_nan))

    f64_custom_nf = np.rint(np.sin(np.arange(64 * 8).reshape(64, 8) * 0.1) * 100) / 100.0
    u64 = f64_custom_nf.view(np.uint64)
    u64[0, 0] = 0x7FF8000000000001  # custom quiet NaN payload 1
    u64[1, 3] = 0xFFF8000012345678  # negative custom quiet NaN
    u64[2, 5] = 0x7FF0000000000001  # signaling NaN payload
    u64[3, 7] = 0x7FF0000000000000  # +Inf
    u64[4, 2] = 0xFFF0000000000000  # -Inf
    u64[:, 6] = 0x7FF8000000000000  # entire NaN column
    nd_cases.append(("f64_custom_nan_inf", f64_custom_nf))

    f64_all_mixed_nf = np.empty((16, 4), dtype="<f8")
    f64_all_mixed_nf.view(np.uint64)[:] = np.array(
        [0x7FF8000000000000, 0xFFF80000DEADBEEF, 0x7FF0000000000000, 0xFFF0000000000000],
        dtype=np.uint64,
    )
    nd_cases.append(("f64_all_mixed_nf", f64_all_mixed_nf))

    f32_nan_inf = np.sin(np.arange(128 * 64, dtype=np.float32).reshape(128, 64) * 0.02)
    u32 = f32_nan_inf.view(np.uint32)
    u32[::3, ::2] = 0x7FC00000      # canonical f32 NaN
    u32[0, 1] = 0xFFC01234          # negative custom f32 NaN
    u32[1, 1] = 0x7F800000          # +Inf f32
    u32[2, 1] = 0xFF800000          # -Inf f32
    nd_cases.append(("f32_custom_nan_inf", f32_nan_inf))

    f32_all_nan = np.full((32, 32), np.float32(np.nan), dtype="<f4")
    nd_cases.append(("f32_all_nan", f32_all_nan))

    for name, arr in nd_cases:
        for mode in axiom.MODES:
            b1, info = axiom.encode_verbose(arr, mode=mode, threads=1)
            y1 = axiom.decode(b1, threads=1)
            assert_word_exact(arr, y1, f"{name}/{mode}/1T")
            if mode == "fast" and arr.nbytes >= 500000:
                b4 = axiom.encode(arr, mode=mode, threads=4)
                b8 = axiom.encode(arr, mode=mode, threads=8)
                assert b4 == b8, f"{name}/{mode}: N-D MT non-deterministic!"
                y8 = axiom.decode(b8, threads=4)
                assert_word_exact(arr, y8, f"{name}/{mode}/8T")
            if mode == "balanced":
                print(
                    f"[PASS] {name:20s} {str(arr.shape):14s} {str(arr.dtype):7s} "
                    f"raw={arr.nbytes:7d}B axiom={len(b1):7d}B ({info['ratio']:6.2f}x) "
                    f"enc={info['encode_ms']:.3f}ms"
                )

    print("\nALL Axiom CORRECTNESS, N-D, MULTI-DTYPE, NaN/Inf, DETERMINISM, AND CORRUPTION TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
