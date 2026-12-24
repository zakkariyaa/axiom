# Axiom

A unified pure-C11 lossless compressor for 1-D through 8-D numerical arrays (`float64`, `float32`, and signed/unsigned 8- to 64-bit integers) with bit-exact preservation of `-0.0`, subnormals, `±Inf`, and arbitrary IEEE-754 `NaN` payloads.

- **Wire format:** Frozen Axiom v1 specification ([FORMAT.md](FORMAT.md)), `.ax` file extension
- **SIMD backends:** ARM64 NEON, x86-64 AVX2, and bit-identical portable C11 scalar fallback
- **Ecosystem:** C11 API, Python/NumPy, Zarr/Numcodecs, HDF5 filter, Apache Arrow tables, CLI, and local Studio GUI
- **Preprint:** [Zenodo (DOI: 10.5281/zenodo.25608515)](https://zenodo.org/records/25608515) · [paper/PAPER.md](paper/PAPER.md) · [paper/axiom_paper.tex](paper/axiom_paper.tex)

<p align="center">
  <img src="paper/figures/fig1_pareto.png" alt="Axiom Pareto Frontier across 6.37 GB of real float32/float64 arrays" width="680">
</p>

## Benchmarks (6.60 GB, 164 Real Public Arrays, 8 Threads)

Evaluated on an Apple M1 Pro (`arm64`, 8 threads) strictly against official upstream compiled binaries (`pcodec 1.1.0`, `cwida/ALP`, `LLNL/fpzip 1.3.0`, `LLNL/zfp 1.0.1`, `Blosc-Zstd-5`, `Blosc-LZ4-1`) across un-tiled public archives (SDRBench Hurricane-ISABEL 3-D `f32`, CESM-ATM 2-D `f32`, Miranda 3-D `f64`, NYC TLC Yellow Taxi Q1 2024 native 1-D Parquet columns, 10 multi-domain recordings, and 12 sealed scientific holdouts).

| Codec | Files | Raw (MB) | Compressed (MB) | Ratio | Encode (MB/s) | Decode (MB/s) |
|---|---:|---:|---:|---:|---:|---:|
| **Axiom-Balanced** | 164 | 6,604.7 | **2,856.29** | **2.31×** | 246 | 3,123 |
| **Axiom-Fast** | 164 | 6,604.7 | **2,966.30** | **2.23×** | 806 | 2,967 |
| **Axiom-Ultra** | 164 | 6,604.7 | 3,612.91 | 1.83× | 1,300 | 4,579 |
| Pcodec 1.1.0 | 164 | 6,604.7 | 3,013.50 | 2.19× | 1,524 | 3,992 |
| FPZIP (LLNL 1.3.0) | 153 *(float)* | 6,366.5 | 3,321.76 | 1.92× | 680 | 522 |
| ZFP (LLNL 1.0.1) | 136 *(finite)* | 6,054.8 | 3,674.85 | 1.65× | 1,905 | 1,531 |
| ALP (cwida) | 153 *(float)* | 6,366.5 | 4,262.54 | 1.49× | 4,032 | 23,358 |
| Blosc-Zstd-5 | 164 | 6,604.7 | 3,712.99 | 1.78× | 1,038 | 6,684 |
| Blosc-LZ4-1 | 164 | 6,604.7 | 4,122.92 | 1.60× | 8,261 | 7,049 |

Full domain breakdowns, strict 1T-vs-1T results, and reproduction instructions are in [benchmarks/](benchmarks/).

## Quick Start

### Prerequisites
- C11 compiler (`clang` or `gcc`) and `libzstd` (`brew install zstd` on macOS, `sudo apt install libzstd-dev` on Ubuntu/Debian)
- Python 3.10+ with `numpy`

### Build & Install

```bash
make                # builds axiom/libaxiom.{dylib,so}
make test           # runs unit, ecosystem, and cross-ISA bit-identity tests
pip install .       # installs `axiom` Python package + CLI
```

### Python API

```python
import numpy as np
import axiom

# Works on 1-D..8-D arrays, all 10 numeric dtypes, with bit-exact NaN/Inf/-0.0
cube = np.random.randn(64, 128, 128).astype(np.float32)

blob = axiom.encode(cube, mode="balanced", threads=8)   # modes: ultra, fast, balanced, max
out  = axiom.decode(blob, threads=8)
assert out.tobytes() == cube.tobytes()

# O(slice) random-access row decoding on chunked 2-D float64 archives
rows = axiom.decode_rows(blob_2d, 10000, 10500)
```

### CLI & Local Studio GUI

```bash
axiom compress   input.npy output.ax -m balanced -t 8 --verify
axiom decompress output.ax restored.npy -t 8
axiom info       output.ax

# Launch the zero-dependency local web interface (drag-and-drop .npy / .csv / .ax)
axiom-studio
```

### Zarr / Numcodecs & Apache Arrow

```python
from axiom import AxiomCodec, encode_table, decode_table

codec = AxiomCodec(mode="balanced", threads=1)   # drop-in Zarr v2/v3 compressor
table_blob = encode_table({"fare": fare_arr, "tip": tip_arr}, mode="balanced")
```

## Verification & Safety

- **Cross-ISA determinism:** Compiled with `-ffp-contract=off`; ARM64 NEON and scalar builds emit byte-for-byte identical archives across 104/104 test cases, and x86-64 AVX2 compiles cleanly under `-Wall -Wextra`.
- **Memory safety:** Verified over 168,304 adversarial fuzzing iterations (`tests/fuzz_decode.c`) under AddressSanitizer + UndefinedBehaviorSanitizer with zero errors.
- **Integrity:** End-to-end 64-bit `XXH64` verification on every decoded archive.

## Repository Layout

```
src/          Pure-C11 core library (axiom_*.h, axiom_core.c, hdf5_filter.c)
axiom/        Python package, CLI, Zarr/Arrow adapters, and Studio GUI
tests/        Unit tests, ecosystem tests, cross-ISA determinism, ASAN/UBSAN fuzzer
benchmarks/   Official upstream benchmark harness, provenance SHA-256, and CSV results
paper/        Manuscript (Markdown + LaTeX + BibTeX) and figure generation script
FORMAT.md     Frozen Axiom v1 binary container specification
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
