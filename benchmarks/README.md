# Reproducible Multi-GB Benchmarks

This directory reproduces the paper's evaluation strictly against **official upstream compiled libraries**:

- `pcodec 1.1.0` (official Rust crate via Python bindings)
- `cwida/ALP` (official SIGMOD '24 C++ + FastLanes FFOR/FALP)
- `LLNL/fpzip 1.3.0` (official LLNL C++ 1-D/2-D/3-D lossless)
- `LLNL/zfp 1.0.1` (official `zfpy` reversible lossless)
- `Blosc 1.11.4` (`Zstd-5 + Byte-Shuffle` and `LZ4-1 + Bit-Shuffle`)

## Quick Reproduction

```bash
pip install numpy pcodec blosc zfpy pyarrow matplotlib
chmod +x benchmarks/reproduce.sh
./benchmarks/reproduce.sh
```

Raw multi-GB archives are never committed to Git; `reproduce.sh` fetches them directly from SDRBench (Globus) and NYC TLC and verifies them against [provenance_sha256.txt](provenance_sha256.txt).

Recorded measurements from our reference Apple M1 Pro run are checked in at [REAL_MULTIGB_RESULTS.md](REAL_MULTIGB_RESULTS.md) and [real_multigb_results.csv](real_multigb_results.csv).
