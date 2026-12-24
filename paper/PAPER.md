# Axiom: A Unified Lossless Compressor for Multi-Dimensional Numerical Arrays

**Zakarie Yaris** — `info@zakariya.me` · [github.com/zakkariyaa/axiom](https://github.com/zakkariyaa/axiom)  
*Wire Format `AX07` v1 (`.ax`)*

---

## Abstract

Lossless numerical compression today splits along a sharp divide. Columnar codecs such as Pcodec and ALP compress 1-D tables and decimal floating-point columns quickly, but discard spatial structure whenever a 2-D or 3-D scientific grid is flattened into a vector. Scientific array compressors such as FPZIP and ZFP exploit 3-D geometry, yet FPZIP decodes below 550 MB/s on modern CPUs and neither library handles integer types or arbitrary IEEE-754 `NaN` payloads cleanly. Byte-shuffled general compressors such as Blosc+Zstd and Blosc+LZ4 run at multiple gigabytes per second on any type, but leave 23–37% of compression ratio on the table.

We present **Axiom**, a single pure-C11 lossless compressor (wire format `AX07` v1, file extension `.ax`) for 1-D through 8-D arrays across all ten standard numeric types (`float64`, `float32`, and signed/unsigned 8- to 64-bit integers) with exact bit-level preservation of `-0.0`, subnormals, `±Inf`, and quiet or signaling `NaN` payloads. Axiom combines four ideas in a small, self-contained format: (1) exact lattice discovery with a centered quasi-divisor decomposition for decimal and stepped measurements; (2) a bank of reversible 2-D and 3-D predictors—including a 64-bit Median Edge Detector (MED), 3-D Lorenzo, and Q10 integer lifting—paired with native IEEE-754 predictive coding when floating-point structure dominates; (3) a parameter-free **Quarter-Octave** bijection (`RMODE_BIN_RANS`) that maps any 64-bit unsigned residual into 256 byte symbols plus verbatim offset bits, fed into a 4-way interleaved 32-bit rANS coder; and (4) a compile-time-unrolled 4-lane SIMD-BP128 fast path (`Ultra` mode) alongside deterministic chunking for lock-free parallelism and $O(\text{slice})$ random-access row decoding.

We evaluate Axiom against six official upstream compiled libraries (`pcodec 1.1.0`, `cwida/ALP`, `LLNL/fpzip 1.3.0`, `LLNL/zfp 1.0.1`, `Blosc-Zstd-5`, and `Blosc-LZ4-1`) on **164 real, un-tiled public arrays totaling 6.60 GB** across 3-D atmospheric HPC cubes (SDRBench Hurricane-ISABEL), 2-D climate grids (CESM-ATM), double-precision 3-D turbulence (Miranda), columnar financial Parquet tables (NYC TLC Yellow Taxi Q1 2024), ten multi-domain sensor/geophysical recordings, and twelve unseen scientific holdouts. Across all 6.60 GB (8 threads), `Axiom-Balanced` achieves the highest overall ratio (**2.31×**, 5.2% smaller than Pcodec, 15.0% smaller than FPZIP, 23.1% smaller than Blosc-Zstd-5, and 33.8% smaller than ALP) while decoding at **3.12 GB/s** (5.9× faster than FPZIP). On 3-D Hurricane-ISABEL cubes, `Axiom-Balanced` uses 15.1% fewer bytes than Pcodec and 7.9% fewer bytes than FPZIP while decoding 5.9× faster than FPZIP, and `Axiom-Fast` beats both FPZIP and ZFP on ratio, encode speed, and decode speed simultaneously. We also document clearly where narrow specialists remain faster or smaller—specifically ALP's 23–48 GB/s scan speed on pure 1-D floats and Pcodec's 9% size advantage on i.i.d. 1-D currency columns—and verify cross-ISA bit-identity and memory safety across 168,304 ASAN/UBSAN fuzzing iterations.

---

## 1. Introduction

Numerical arrays are the working currency of scientific computing, earth observation, telemetry, and analytics. A single atmospheric simulation dump or climate checkpoint routinely spans tens of gigabytes of 32-bit or 64-bit floating-point grids, while analytical warehouses store billions of decimal prices, coordinates, and timestamps. Compressing these arrays *losslessly*—reconstructing every input bit without alteration—remains essential for archival checkpoints, regression testing, regulatory records, and downstream pipelines sensitive to rounding noise.

In practice, however, engineers rarely get to pick one lossless compressor for an entire stack. Existing libraries excel in narrow corners and struggle outside them:

- **1-D columnar codecs** (`Pcodec` [pcodec2024], `ALP` [afroozeh2024alp], `Chimp128` [liakos2022chimp], `Gorilla` [pelkonen2015gorilla]) treat data as a one-dimensional stream. ALP achieves remarkable 10–48 GB/s decode speeds on decimal floats using FastLanes bit-packing [afroozeh2023fastlanes], and Pcodec reaches very strong ratios on 1-D columns using histogram-binned tANS. Yet when given a 3-D physical volume such as a $100 \times 500 \times 500$ atmospheric cube, flattening to 1-D throws away two of the three spatial axes. As our ablation in Section 5.4 shows, flattening alone costs 16–30% in compressed size before entropy coding even begins.
- **Scientific N-D compressors** (`FPZIP` [lindstrom2006fpzip], `ZFP` [lindstrom2014zfp]) preserve 2-D and 3-D grid geometry. FPZIP's 3-D Lorenzo predictor and range coder have set the lossless scientific benchmark for nearly twenty years, yet its bit-by-bit range decoder runs around 440–520 MB/s even across 8 threads, making it an order of magnitude too slow for NVMe-speed I/O. ZFP's reversible mode is faster (~1.5 GB/s decode), but its orthogonal $4^d$ block transform loses compression ratio on discontinuous or sparse fields and does not accept `NaN` or `Inf` values. Neither library compresses integer arrays.
- **Byte-shuffled general compressors** (`Blosc` [alted2010blosc] with `Zstd` [collet2016zstd] or `LZ4` and `Bitshuffle` [masui2015bitshuffle]) accept every dtype and run at 6–8 GB/s, but without numerical prediction or decimal structure modeling they leave 23–37% more bytes on disk.

This split creates a straightforward research question: **Can a single, self-contained lossless codec match or beat specialized scientific compressors on multi-dimensional grids, stay competitive with columnar codecs on 1-D tables, handle all standard numeric dtypes and arbitrary IEEE-754 `NaN` payloads bit-for-bit, and still decode at multi-GB/s speeds?**

We built **Axiom** to answer that question. Axiom is a 246 KB C11 library (using the frozen `AX07` v1 binary container and `.ax` file extension) with ARM64 NEON and x86-64 AVX2 SIMD kernels, a persistent thread pool, and drop-in bindings for Zarr, HDF5, Apache Arrow, a CLI, and a local visual inspection app. Figure 1 gives an overview of the end-to-end architecture.

![Axiom architecture pipeline](figures/fig0_architecture.png)
*Figure 1: End-to-end architecture of Axiom (wire format `AX07` v1). Every input array passes through exact non-finite separation and deterministic chunking, routes to its lowest-cost reversible transform regime, and exits through either Quarter-Octave 4-way rANS (`Balanced`/`Fast`/`Max`) or native SIMD-BP128 (`Ultra`) into a self-describing, `XXH64`-verified `.ax` frame.*

### Contributions

1. **Unified multi-regime modeling for N-D arrays (Section 2).** Axiom selects among exact decimal/dyadic/stepped lattices (global, per-column, or Viterbi per-row), a centered quasi-divisor decomposition (`IntMult`), native IEEE-754 2-D predictive coding, and a reversible 2-D/3-D integer and ordered-word predictor bank (`IPRED_*` and `IP3D_*`). A non-finite overlay preserves exact `NaN` and `±Inf` bit patterns separately so downstream predictors always see clean finite arrays.
2. **Quarter-Octave bijection + 4-way interleaved rANS (Section 3.1).** Rather than learning and serializing a data-dependent histogram bin table per chunk, Axiom maps every 64-bit unsigned residual bijectively into one of 256 byte symbols (exact for `0..15`, four logarithmic bins per octave up to $2^{64}-1$) plus a verbatim bit-packed offset. This carries zero bin-table header overhead, compresses heavy-tailed prediction residuals near entropy, and decodes through four independent 32-bit rANS lanes in parallel.
3. **Native 32-bit SIMD-BP128 fast path and deterministic chunking (Section 3.2–3.3).** For speed-critical workloads, `Axiom-Ultra` bypasses entropy coding entirely and packs residuals directly with compile-time-unrolled 4-lane SIMD-BP128 blocks (`tag 40..44`) plus sparse outlier patching. Deterministic chunk boundaries (`PIPE_CHUNKED`) guarantee identical compressed bytes at any thread count $\ge 2$ and support $O(\text{slice})$ random-access row reads (31× faster than full 1T decode on a 2.96M-row table).
4. **Airtight multi-GB evaluation against official upstream binaries (Section 5).** We benchmark Axiom on **6.60 GB** of real, un-tiled public data (164 arrays) strictly against compiled upstream binaries of `pcodec`, `cwida/ALP`, `LLNL/fpzip`, `LLNL/zfp`, `Blosc-Zstd`, and `Blosc-LZ4`—evaluating NYC Taxi in its native 1-D columnar Parquet layout so columnar competitors run on their home turf—and provide a SHA-256 provenance manifest and full verification suite.

---

## 2. Mathematical Model and Reversible Pipelines

Axiom treats lossless numerical compression as two decoupled stages: a **bijective transform** that maps a structured numeric array into small, near-zero integer residuals (plus tiny side information), followed by a **residual entropy coder**. Every transform is strictly invertible in exact arithmetic; the decoder never relies on approximate floating-point identities.

### 2.1 Exact Non-Finite Overlay and Bit-Exactness

Many real datasets mix finite measurements with missing-value markers (`NaN`) or sensor saturations (`±Inf`). Predictors cannot extrapolate across a `NaN` without poisoning neighboring cells, and IEEE-754 allows $2^{52}-1$ distinct quiet and signaling `NaN` payloads in `binary64` ($2^{23}-1$ in `binary32`).

Before any modeling begins, `PIPE_ND` scans the raw words. If all elements are finite (`NONFIN_NONE`), one zero byte is written and scanning finishes at memory bandwidth. If non-finite values exist, Axiom writes a compact `nonfin_sec` overlay:

- If all non-finite entries share one exact raw bit pattern (the common case for standard quiet `NaN`), Axiom stores that single 32- or 64-bit word once (`NONFIN_MIX_CONST`), followed by a Zstd-compressed bitmask of non-finite positions.
- If multiple distinct payloads or mixed `NaN`/`±Inf` appear, Axiom stores the exact bitmask plus the raw `n_nf` words (`NONFIN_MIX_RAW`).

During encoding, every non-finite cell is temporarily filled with its nearest causal finite neighbor (left, then up, or `0.0` at the origin) so spatial and temporal predictors stay smooth across gaps. During decoding, the finite array is reconstructed first, and every index with bit $i = 1$ in the mask is overwritten with its exact original 32- or 64-bit word. Negative zero (`-0.0`) is handled inside the finite stream via ordered-word or exact patch paths, guaranteeing 100% raw-byte identity on every IEEE-754 bit pattern.

### 2.2 Exact Lattice Discovery and Centered Quasi-Divisor (`IntMult`)

Sensors, financial feeds, and tabular exports rarely occupy the full 53-bit binary significand of `float64`. Instead, values lie on a regular grid:

$$x_i = a + q_i \cdot s, \qquad q_i \in \mathbb{Z}$$

where $a$ is an anchor and $s$ is a scale (for example, $s = 10^{-k}$ for decimal currencies or temperatures, $s = 2^{-k}$ for fixed-point ADCs, or an arbitrary step $s = \Delta$).

**Exactness check.** Because $10^{-k}$ is not exactly representable in binary floating-point for $k > 0$, multiplying $q_i$ by $10^{-k}$ can differ from $x_i$ by 1 ULP unless the rounding rule is fixed. Axiom verifies every candidate lattice by round-tripping in IEEE-754 round-to-nearest-even with FMA contraction disabled (`#pragma STDC FP_CONTRACT OFF`):

$$\hat{x}_i = \operatorname{fl}\!\left(\frac{q_i}{10^k}\right) \quad \text{or} \quad \hat{x}_i = \operatorname{fl}\!\left(\frac{q_i \cdot m}{10^k}\right).$$

Any element where the raw 64-bit IEEE-754 word of $\hat{x}_i$ differs from $x_i$ (including `-0.0` or rare outliers) is recorded in a sparse exact patch list `(delta_index, raw_u64_word)`. If the patch fraction exceeds a threshold, the lattice candidate is discarded in favor of native floating-point prediction.

Axiom supports three lattice granularities:
1. **`PIPE_LATTICE_GLOBAL` (`pipe_id = 1`):** One shared lattice across the whole array.
2. **`PIPE_LATTICE_COL` (`pipe_id = 2`):** Independent per-column lattices for heterogeneous 2-D tables (such as telemetry or multi-channel sensor matrices), plus optional **cross-column Q10 integer lifting** $q_{i,c} - \lfloor(w \cdot q_{i,c'} + 512)/1024\rfloor$ when two columns are linearly correlated (for instance, `total_amount` vs `fare_amount`).
3. **`PIPE_LATTICE_ROW` (`pipe_id = 3`):** Viterbi $O(R)$ dynamic programming over rows when decimal precision changes abruptly across time regimes.

**Centered Quasi-Divisor Decomposition (`tag = 254`).** Even after integer quantization, many real streams have a hidden common step $M \ge 2$ with occasional small jitter (for example, hourly sensor ticks or prices clustered near multiples of 5 or 10 cents). Standard GCD fails the moment a single noisy sample breaks exact divisibility. Axiom instead tests candidate moduli $M$ (detected via sampled pairwise differences and small prime/decimal factors) and splits each integer $q_i$ into a centered quotient and remainder:

$$k_i = \left\lfloor \frac{q_i + \lfloor M/2 \rfloor}{M} \right\rfloor, \qquad r_i = q_i - M \cdot k_i \in \left[-\lfloor M/2 \rfloor,\; \lfloor (M-1)/2 \rfloor\right].$$

**Exact reconstruction** is trivial: $q_i = M \cdot k_i + r_i$ holds unconditionally in 64-bit modular arithmetic for every $M \ge 2$. When most values sit on the grid $M\mathbb{Z}$, $r_i$ is zero almost everywhere (taking $\approx 0.1$ bits/element) while $k_i$ has dynamic range reduced by a factor of $M$ (saving $\log_2 M$ bits per element). For the common case $M = 10$, the encoder replaces 128-bit division with a 2-cycle fixed-point reciprocal multiply (`qdiv10`). If $r_i$ is nearly uniform (a counterexample: uniformly distributed integers mod $M$), the split offers no gain and the selector rejects it because $H(k) + H(r) \ge H(q)$.

*Worked example.* Suppose a 1-D integer stream holds `[1000, 1010, 1021, 1030, 1040]`. Their GCD is 1 because of `1021`, so exact GCD saves nothing. With $M = 10$, the centered split yields quotients $k = [100, 101, 102, 103, 104]$ (constant delta `+1`, compressing to nearly zero bytes) and remainders $r = [0, 0, +1, 0, 0]$ (one nonzero entry). Decoder overhead is `tag=254` (1 B) + `varint(10)` (1 B) + remainder block.

### 2.3 Reversible 2-D and 3-D Predictor Banks

Once values are integers—either native integers, quantized lattice indices $q_i$, or monotonic order-preserving IEEE-754 bit mappings (`ordered_u32` / `ordered_u64`, which flip the sign bit for positive floats and all bits for negative floats so floating-point order matches unsigned integer order)—Axiom evaluates a fast bank of strictly reversible predictors.

For every predictor, the encoder emits the zigzagged modular residual:

$$e_i = \operatorname{zigzag}\!\left((u_i - \hat{u}_i) \bmod 2^W\right), \qquad \operatorname{zigzag}(d) = (d \ll 1) \oplus (d \gg (W-1))$$

where $W \in \{32, 64\}$. Because subtraction and addition are exact inverses in $\mathbb{Z}/2^W\mathbb{Z}$, overflow never loses a bit.

**2-D Predictor Bank (`IPRED_*`, 15 modes).** Includes identity (`ID`), temporal/row finite differences of orders 1–4 (`T1..T4`, i.e., $(1-T)^k$), spatial/column differences (`S1..S2`), 2-D Lorenzo ($N + W - NW$) [ibarria2003lorenzo], a 64-bit **Median Edge Detector (MED)** [weinberger2000loco] ($\operatorname{clamp}(N+W-NW, \min(N,W), \max(N,W))$), mixed differences (`T2S1`, `T1S2`), diagonal predictors (`DIAG_L`, `DIAG_R`, `DIAG_L2`), and a 3-tap **Q10 2-D integer lifting** predictor:

$$\hat{u}_{r,c} = \left\lfloor \frac{a\,W + b\,N + c\,NW + 512}{1024} \right\rfloor$$

whose weights $(a, b, c) \in \mathbb{Z}_{16}^3$ are solved via ridge-regularized least squares on a small sample and stored in 6 bytes.

**3-D Spatiotemporal Predictor Bank (`IP3D_*`, 6 modes).** For 3-D arrays $(D_0, D_1, D_2)$ with $D_0, D_1, D_2 \ge 2$, flattening to 1-D or 2-D destroys coherence along the outer axis $t$ (or $z$). Axiom provides six native 3-D predictors (`tag = 32..37`):
- `IP3D_LORENZO`: $T + N + W - TN - TW - NW + TNW$ (falling back to 2-D Lorenzo on slice $t=0$).
- `IP3D_T1_MED`: 64-bit MED applied to the temporal/depth difference $\Delta_t = u[t] - u[t-1]$.
- `IP3D_T1_W1` ($T + W - TW$) and `IP3D_T1_H1` ($T + N - TN$) for anisotropic grids.
- `IP3D_S2D_MED`: independent per-slice 2-D MED (optimal when slices are uncorrelated variables).
- `IP3D_LIFT_3D`: a 4-tap Q10 lifting predictor over $(W - TW, N - TN, NW - TNW, T - T_{\text{lag}})$ requiring 9 bytes of side information (`a,b,c,d:i16, lag:u8`).

**Native Floating-Point Prediction (`PIPE_FLOAT_PRED`, `pipe_id = 4`).** When `float64` arrays have varying exponents (such as smooth hydrodynamic turbulence where values cross powers of two), integer subtraction on ordered bit patterns introduces kinks at exponent boundaries. `PIPE_FLOAT_PRED` therefore predicts directly in IEEE-754 `binary64` (using polynomial differences, 2-D Lorenzo, MED, a 4-tap PDE stencil, 1-parameter heat/damping, and cross-column linear regression), maps both $x_i$ and $\hat{x}_i$ to `ordered_u64`, and encodes the exact integer ULP difference $\operatorname{ord}(x_i) - \operatorname{ord}(\hat{x}_i)$. Because every IEEE-754 operation has FMA contraction disabled, $\hat{x}_i$ is bit-identical across x86-64 and ARM64.

---

## 3. Entropy Coding, SIMD Fast Path, and Chunk Architecture

### 3.1 Quarter-Octave Bijection (`RMODE_BIN_RANS`)

Prediction residuals from scientific grids and telemetry share a characteristic shape: a sharp peak at zero, moderate density on small integers (`1..15`), and a heavy, approximately log-uniform tail spanning up to 64 bits. Classical Golomb-Rice coding assumes a geometric distribution and pays a steep penalty on heavy tails; Huffman or tANS over raw values cannot represent a $2^{64}$ alphabet; and Pcodec's data-dependent 256-bin histogram achieves tight fit on multi-modal 1-D distributions at the cost of sorting/optimizing and serializing a bin table for every chunk.

Axiom introduces a **parameter-free Quarter-Octave bijection** that maps every $v \in [0, 2^{64}-1]$ to a pair `(sym, off)` where $\text{sym} \in \{0, \dots, 255\}$ and `off` is a verbatim `sh`-bit unsigned integer:

- For $0 \le v \le 15$: $\text{sym} = v$, $\text{sh} = 0$ (exact single-value bins for the 16 most frequent residuals).
- For $v \ge 16$: let $b = \lfloor \log_2 v \rfloor \in [4, 63]$. We partition each octave $[2^b, 2^{b+1})$ into **four equal sub-intervals** using the two bits immediately below the leading 1-bit:

$$\text{sh} = b - 2 \in [2, 61], \qquad q = \left\lfloor \frac{v}{2^{\text{sh}}} \right\rfloor - 4 \in \{0, 1, 2, 3\},$$

$$\text{sym} = 16 + 4(b - 4) + q \in [16, 255], \qquad \text{off} = v \bmod 2^{\text{sh}}.$$

**Coverage and exactness.** The highest symbol is $\text{sym} = 16 + 4(63 - 4) + 3 = 255$, with $\text{sh} = 61$ and base $(4 + 3) \cdot 2^{61} = 7 \cdot 2^{61}$. Adding the maximum 61-bit offset $2^{61} - 1$ gives $8 \cdot 2^{61} - 1 = 2^{64} - 1$. Thus **all 256 byte values are used, and the map is an exact bijection onto $[0, 2^{64}-1]$ with zero header overhead.**

**Redundancy bound.** Inside any quarter-octave bin $[L, L + 2^{\text{sh}})$, replacing a smooth decreasing density with a uniform offset code over $2^{\text{sh}}$ integers incurs worst-case KL divergence bounded by $\approx 0.015$ bits/symbol for power-law tails—negligible compared to the 200–600 bytes saved by eliminating per-chunk bin tables on small chunks.

**Worked example.** Let $v = 45 = (101101)_2$. Here $b = 5$, $\text{sh} = 3$, leading three bits are $101_2 = 5$, so $q = 5 - 4 = 1$, $\text{sym} = 16 + 4(5 - 4) + 1 = 21$, and $\text{off} = 45 \bmod 8 = 5$ (3 raw bits `101`). The decoder reads `sym = 21`, computes $t = 21 - 16 = 5$, $\text{sh} = (5 \gg 2) + 2 = 3$, $\text{base} = (4 \mid (5 \mathbin{\&} 3)) \ll 3 = 40$, reads 3 bits (`5`), and returns $40 \mid 5 = 45$.

**4-Way Interleaved 32-Bit rANS.** The 256-symbol stream `sym[0..n-1]` is entropy-coded with a 4-way interleaved 32-bit rANS coder [duda2013ans] (`PROB_BITS = 12`, scale `4096`, 16-bit renormalization). Running four independent state machines in lockstep breaks the serial dependency chain of rANS renormalization, saturating out-of-order execution ports on both Apple Silicon and x86-64. The verbatim `off` bits are packed into a separate linear bitstream, allowing branchless 64-bit bit-buffer reads during decode. When `sym` is strongly correlated spatially (e.g., clustered zero runs), `RMODE_BIN_RANS` can optionally select Zstd (`sub = 1`) over rANS4 (`sub = 0`).

Beside `RMODE_BIN_RANS`, Axiom's residual coder selector also includes `RMODE_ZERO` (constant zero), `RMODE_DICT` ($\le 256$ unique residuals), `RMODE_RANS1` (all residuals $< 256$), `RMODE_SGRZ_RANS` (block-adaptive Split-Golomb-Rice), `RMODE_TBPS` / `RMODE_TBPS_DIFF` (truncated byte-plane shuffle), and `RMODE_SIMD_BP`.

### 3.2 Native 32-Bit SIMD-BP128 Fast Path (`Axiom-Ultra`)

Entropy coding limits peak decode throughput to roughly 2–4 GB/s per 8 threads on unpredictable scientific mantissas. When an application needs 5–14 GB/s decode (for example, streaming directly into a GPU or an analytical scan) and can trade 15–25% compression ratio, `Axiom-Ultra` switches to **`RMODE_SIMD_BP`** and native 32-bit direct blocks (`tag = 40..44`).

Each block of 128 residuals is encoded in a 4-lane striped SIMD-BP128 layout [lemire2015simd]:
1. **Outlier trimming.** If a single spike in a 128-element block would inflate the bit-width `bw` by $\ge 4$ bits, up to 8 outliers are extracted into a sparse exception list `(pos:u8, varint_val)`, reducing `bw` for the remaining 120+ elements.
2. **Compile-time unrolled pack/unpack.** Every bit-width $b \in \{0, \dots, 32\}$ (and $0..64$ for 64-bit streams) dispatches to a dedicated 4-lane bit-unpacking kernel compiled with NEON (`vshlq`, `vorrq`, `vandq`) on ARM64 and AVX2 on x86-64, with a clean scalar fallback.
3. **Zero-widening 32-bit path (`tag = 40..44`).** For `float32`, `int32`, `int16`, and `int8` arrays, `Axiom-Ultra` runs `ID`, `T1`, `S1`, 2-D Lorenzo, or 3-D Lorenzo directly in 32-bit unsigned arithmetic and packs straight into `bp128_pack_u32`, halving memory traffic compared to widening through `int64`.

### 3.3 Modes, Deterministic Chunking, and $O(\text{slice})$ Random Access

Axiom exposes four user presets that trade encode budget for ratio and decode speed:

| Preset | Search Budget | Residual Coders | Intended Workload |
|---|---|---|---|
| `ultra` | Minimal (fast heuristic) | SIMD-BP128 (`tag 40..44` / `RMODE_SIMD_BP`) | Memory-bound scans, real-time streaming |
| `fast` | Sampled predictor pick | `BIN_RANS`, `RANS1`, `DICT`, `ZERO` | High-throughput ingestion (>800 MB/s enc) |
| `balanced` | Full manifold + lifting + `IntMult` | All 9 `rmode`s | Default archival & scientific storage |
| `max` | Exhaustive + higher Zstd level | All 9 `rmode`s | Cold storage (usually within 0.3% of `balanced`) |

For arrays larger than 32,768 elements with `threads >= 2`, `PIPE_CHUNKED` (`pipe_id = 7`) splits the outer axis (or spatial strips for wide 3-D volumes) into a **deterministic** number of chunks $K \in [2, 64]$ derived solely from the array dimensions, not from `threads`. A persistent pthread worker pool encodes and decodes chunks lock-free. This yields two practical properties:

1. **Thread-count determinism.** Encoding with 2, 4, or 8 threads produces the **exact same compressed byte stream** and ratio.
2. **$O(\text{slice})$ random-access row decoding.** Because `PIPE_CHUNKED` stores a chunk-dimension and byte-offset seek table at the front of the payload, `ax07_decode_rows(blob, r0, r1)` decodes only the chunks intersecting `[r0, r1)` and skips the rest completely.

### 3.4 Cross-ISA Determinism and Hardened Decoding

Every `.ax` archive ends with a 64-bit `XXH64` integrity digest (`0xA707C0DE` for leaf frames, `0xC40C7A07` over chunk seek tables and chunk digests). To prevent memory-safety bugs when decoding untrusted `.ax` files, the decoder enforces strict bounds on total elements (`<= 2^28`), chunk counts (`<= 64`), nesting depth (`<= 2`), zero trailing bytes, and exact length checks before every read and allocation.

---

## 4. Experimental Methodology

Evaluating lossless numerical compressors fairly is easy to get wrong. Two common pitfalls invalidate many published comparisons: (1) benchmarking against toy re-implementations of competitors rather than their official compiled libraries, and (2) feeding 1-D columnar codecs row-interleaved 2-D tables that destroy per-column structure. We deliberately avoid both.

### 4.1 Hardware and Official Upstream Baselines

All measurements were collected on an **Apple M1 Pro** (`macOS 26.5.1`, `arm64`, 10 cores: 8 performance + 2 efficiency, 518 GB NVMe). All C/C++ code was compiled with Apple Clang `-O3 -mcpu=native` (and `-ffp-contract=off` for Axiom). Every competitor is an **official upstream compiled library**:

- **Pcodec 1.1.0** (`pcodec` official Rust crate via Python bindings), default `ChunkConfig()`; 8-thread runs split inputs across 8 equal chunks on a `ThreadPoolExecutor` (matching Pcodec's standard parallel chunking model).
- **ALP** (`cwida/ALP`, official SIGMOD '24 C++ repository with FastLanes `ffor`/`unffor`/`falp`), wrapped in a thin C++ ABI layer supporting both `float64` and `float32`, 1T and 8T. During strict bit-exact verification on Hurricane-ISABEL `float32` pressure data, we uncovered a codegen bug in upstream `cwida/ALP`'s `src/falp.cpp` for full-width vectors (`bw == 32` for `float32`, `bw == 64` for `float64`, where `register_0 *= frac10` truncates floats back to unsigned integers); without modifying upstream source, our wrapper routes full-width vectors through ALP's official `unffor + alp::decoder` path so all 153 floating-point arrays pass bit-exact verification.
- **FPZIP 1.3.0** (`LLNL/fpzip`, official LLNL C++ repository compiled with `-DFPZIP_FP=FPZIP_FP_FAST`, lossless `prec=0`), preserving native 1-D, 2-D, and 3-D shapes (`nx, ny, nz`) and parallelized across outer-axis slabs for 8T.
- **ZFP 1.0.1** (`LLNL/zfp` via official `zfpy` lossless mode `tolerance=-1`), preserving native 1-D–4-D shapes, evaluated on all 136 finite `float32`/`float64` arrays (ZFP reversible mode does not support `NaN` or integer dtypes).
- **Blosc 1.11.4** with **Zstd level 5 + Byte-Shuffle** and **LZ4 level 1 + Bit-Shuffle**, using Blosc's native internal thread pool (`blosc.set_nthreads`).

Every encode and decode call across all 164 datasets and all 9 codecs was verified round-trip (`Axiom` strictly raw-byte identical including exact `NaN` payloads; competitors verified bit-exact on all finite values and NaN-position-exact).

### 4.2 Real Multi-GB Public Corpus (164 Arrays, 6.60 GB)

Rather than tiling or repeating small arrays, we assemble **164 distinct, un-tiled public arrays totaling 6,604.7 MB (6.60 GB)** across six real domains (full SHA-256 archive hashes are recorded in `ax07/real_bench/provenance_sha256.txt`):

1. **SDRBench Hurricane-ISABEL (3-D `float32`, 13 primary fields, 1,300.0 MB):** Argonne National Laboratory / NCAR atmospheric simulation cubes, each $100 \times 500 \times 500$ (100 MB raw). Duplicate `.log10` derived files are excluded so each physical variable is counted once.
2. **SDRBench CESM-ATM (2-D `float32`, all 77 fields, 1,995.8 MB):** Complete un-cherry-picked NCAR Community Earth System Model atmospheric dump, each $1800 \times 3600$ (25.92 MB raw).
3. **SDRBench Miranda (3-D `float64`, all 7 fields, 2,113.9 MB):** LLNL double-precision radiation hydrodynamics turbulence cubes (`density`, `diffusivity`, `pressure`, `velocityx/y/z`, `viscosity`), each $256 \times 384 \times 384$ (301.99 MB raw).
4. **NYC TLC Yellow Taxi Q1 2024 Parquet (1-D `float64+NaN` & `int64`, 45 columns, 1,146.6 MB):** All numeric `float64` (36 columns, 917.3 MB, containing real `NaN` missing entries) and `int64`/timestamp (9 columns, 229.3 MB) columns from January–March 2024. **We evaluate NYC Taxi column-by-column in its native 1-D Parquet layout** so ALP and Pcodec operate on their intended home-turf layout rather than row-interleaved matrices.
5. **Multi-Domain Public Suite (10 real datasets, 20.7 MB):** Diverse real-world recordings spanning `int16` (NOAA air temperature), `int32` (IRIS seismic waveform), `float32` (ROMS ocean model, Antarctica ice velocity), and `float64` with real `NaN`s (USGS earthquakes, NOAA CO-OPS tides, ERA5 weather, PhysioNet ECG, UCI electric motor, RCSB PDB 1UBQ).
6. **Sealed Scientific Holdouts (12 arrays, 27.6 MB):** Unseen 2-D and 3-D scientific/PDE test arrays kept strictly outside codec tuning.

---

## 5. Results and Analysis

### 5.1 Overall 6.60 GB Corpus Summary (8 Threads)

Figure 2 plots the compression-ratio vs. decode-throughput Pareto frontier across the 153 floating-point arrays (6.37 GB, 8T), and Tables 1–2 give the exact aggregate numbers for all 164 arrays (6.60 GB) and the 153-file float subset.

![Pareto frontier on 153 real float32/float64 arrays](figures/fig1_pareto.png)
*Figure 2: Compression ratio versus 8-thread decode throughput (log scale) across all 153 real `float32`/`float64` arrays (6.37 GB). `Axiom-Balanced` and `Axiom-Fast` lead in compression ratio at ~3 GB/s decode (nearly 6× faster than `LLNL/fpzip`), while `Axiom-Ultra` reaches 4.5 GB/s aggregate decode at a better ratio than `Blosc-Zstd`, `ZFP`, and `ALP`.*

**Table 1: Grand Total — All 164 Real Public Arrays (6,604.7 MB raw, 8 threads).**

| Codec | Files | Raw (MB) | Compressed (MB) | Ratio | vs Pcodec | Encode (MB/s) | Decode (MB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Axiom-Balanced** | 164 | 6,604.7 | **2,856.29** | **2.31×** | **-5.22%** | 246 | 3,123 |
| **Axiom-Fast** | 164 | 6,604.7 | **2,966.30** | **2.23×** | **-1.57%** | 806 | 2,967 |
| **Axiom-Ultra** | 164 | 6,604.7 | 3,612.91 | 1.83× | +19.89% | 1,300 | 4,579 |
| Pcodec 1.1.0 | 164 | 6,604.7 | 3,013.50 | 2.19× | 0.00% | 1,524 | 3,992 |
| ALP (cwida) | 153 | 6,366.5 | 4,262.54 | 1.49× | *(float subset)* | 4,032 | 23,358 |
| FPZIP (LLNL) | 153 | 6,366.5 | 3,321.76 | 1.92× | *(float subset)* | 680 | 522 |
| ZFP (LLNL) | 136 | 6,054.8 | 3,674.85 | 1.65× | *(finite float)* | 1,905 | 1,531 |
| Blosc-Zstd-5 | 164 | 6,604.7 | 3,712.99 | 1.78× | +23.21% | 1,038 | 6,684 |
| Blosc-LZ4-1 | 164 | 6,604.7 | 4,122.92 | 1.60× | +36.81% | 8,261 | 7,049 |

**Table 2: Exact Apples-to-Apples Floating-Point Subset (153 Float32/Float64 Arrays, 6,366.5 MB, 8T).**

| Codec | Compressed (MB) | Ratio | vs Pcodec | Encode (MB/s) | Decode (MB/s) |
|---|---:|---:|---:|---:|---:|
| **Axiom-Balanced** | **2,822.23** | **2.26×** | **-5.26%** | 240 | 3,095 |
| **Axiom-Fast** | **2,931.34** | **2.17×** | **-1.60%** | 786 | 2,938 |
| **Axiom-Ultra** | 3,571.98 | 1.78× | +19.91% | 1,271 | 4,526 |
| Pcodec 1.1.0 | 2,978.90 | 2.14× | 0.00% | 1,511 | 3,894 |
| FPZIP (LLNL) | 3,321.76 | 1.92× | +11.51% | 680 | 522 |
| Blosc-Zstd-5 | 3,640.25 | 1.75× | +22.20% | 1,044 | 6,673 |
| Blosc-LZ4-1 | 4,047.22 | 1.57× | +35.86% | 8,208 | 7,057 |
| ALP (cwida) | 4,262.54 | 1.49× | +43.09% | 4,032 | 23,358 |

*(On the 136-file finite float subset of 6,054.8 MB where ZFP succeeds, `Axiom-Balanced` uses 2,815.91 MB [2.15×, 3,040 MB/s dec] vs `Pcodec` 2,973.59 MB [2.04×], `FPZIP` 3,271.07 MB [1.85×, 505 MB/s dec], `Blosc-Zstd-5` 3,629.60 MB [1.67×], and `ZFP` 3,674.85 MB [1.65×, 1,531 MB/s dec]—a 23.4% size reduction over ZFP at 2.0× faster decode.)*

Three headline results stand out immediately:

1. **Highest overall compression ratio across 6.60 GB.** Both `Axiom-Balanced` (**2.31×**, -5.22% vs Pcodec) and `Axiom-Fast` (**2.23×**, -1.57% vs Pcodec) beat every official upstream competitor in total compressed size. On a per-file basis, `Axiom-Balanced` wins outright against the *oracle per-file best* of all six upstream competitors on **111 of 164 files (67.7%)**.
2. **Order-of-magnitude speedup over scientific lossless SOTA.** Compared to `LLNL/fpzip` on the 6.37 GB float subset, `Axiom-Balanced` produces **15.0% smaller archives** while decoding **5.93× faster** (3,095 vs 522 MB/s), and `Axiom-Fast` beats FPZIP simultaneously on compression ratio (**2.17×** vs 1.92×), encode speed (786 vs 680 MB/s), and decode speed (**5.63×** faster).
3. **Clear Pareto frontier across presets.** Moving from `Balanced` → `Fast` → `Ultra` trades ratio smoothly (2.31× → 2.23× → 1.83×) for higher encode speed (246 → 806 → 1,300 MB/s) and up to **4.58 GB/s** aggregate decode (**7.03 GB/s** on CESM-ATM, **14.34 GB/s** on finite 2-D tables). Even `Axiom-Ultra` beats `Blosc-Zstd-5`, `Blosc-LZ4-1`, `ZFP`, and `ALP` in overall compression ratio.

### 5.2 Domain-by-Domain Breakdown

Figure 3 and Table 3 break down compression ratios across all six real workload groups at 8 threads.

![Domain-by-domain compression ratios across 6 real workloads](figures/fig2_domains.png)
*Figure 3: Domain-by-domain compression ratios at 8 threads across all six real public workloads. Each panel uses its own vertical scale to avoid visual distortion between high-ratio tabular columns and low-ratio turbulent double-precision fields.*

**Table 3: Domain-by-Domain Compression Ratio and Decode Throughput (8 Threads).**

| Domain (Files, Raw Size) | Axiom-Bal | Axiom-Fast | Axiom-Ultra | Pcodec | ALP | FPZIP | ZFP | Blosc-Zstd | Blosc-LZ4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hurricane-ISABEL 3-D f32** (13, 1.30 GB) | **2.18×** (2.6G) | 2.06× (2.5G) | 1.63× (5.8G) | 1.85× (8.3G) | 1.46× (35.5G) | 2.00× (0.4G) | 1.57× (1.7G) | 1.72× (6.5G) | 1.53× (7.4G) |
| **CESM-ATM 2-D f32** (77, 2.00 GB) | **2.85×** (2.9G) | 2.77× (2.7G) | 2.23× (7.0G) | 2.74× (7.2G) | 1.46× (32.3G) | 2.45× (0.5G) | 2.00× (1.5G) | 1.96× (6.6G) | 1.74× (6.4G) |
| **Miranda 3-D f64** (7, 2.11 GB) | **1.45×** (3.2G) | 1.39× (3.0G) | 1.19× (2.9G) | 1.42× (1.9G) | 1.14× (13.8G) | 1.42× (0.5G) | 1.41× (1.6G) | 1.27× (7.7G) | 1.22× (7.8G) |
| **NYC Taxi 1-D i64** (9, 229 MB) | **7.35×** (4.6G) | 7.20× (4.5G) | 6.34× (6.9G) | 7.34× (14.1G) | — | — | — | 3.39× (7.1G) | 3.30× (6.9G) |
| **NYC Taxi 1-D f64+NaN** (36, 917 MB) | 16.18× (4.9G) | 15.43× (4.8G) | 10.33× (6.1G) | **17.64×** (13.0G) | 7.09× (48.3G) | 2.69× (1.0G) | 1.88×* (1.2G) | 5.42× (5.4G) | 3.17× (6.7G) |
| **Multi-Domain Public** (10, 20.7 MB) | **3.68×** (1.7G) | 3.45× (1.8G) | 2.29× (4.1G) | 2.80× (3.5G) | 1.86×* (12.8G) | 1.43×* (0.5G) | 1.01×* (0.6G) | 1.69× (3.8G) | 1.34× (5.9G) |
| **Sealed Holdouts** (12, 27.6 MB) | **6.77×** (3.6G) | 6.14× (3.5G) | 4.36× (4.3G) | 3.52× (5.6G) | 2.52× (26.0G) | 1.57× (0.6G) | 1.26×* (1.1G) | 1.43× (6.2G) | 1.24× (6.2G) |

*(Decode speed in GB/s shown in parentheses; `*` denotes subset of supported dtypes/finite arrays.)*

Several domain patterns merit closer inspection:

- **3-D Scientific Cubes (Hurricane-ISABEL & Miranda).** On Hurricane-ISABEL, `Axiom-Balanced` wins 11 of 13 physical cubes outright, compressing 1.30 GB down to 597.6 MB (**-15.1%** vs Pcodec, **-7.9%** vs FPZIP, **-27.8%** vs ZFP, **-33.1%** vs ALP). On double-precision Miranda (2.11 GB), a subtle consistency effect appears: ZFP's $4^3$ orthogonal block transform wins the four smooth velocity/pressure fields (1.44×–1.53×) but collapses on `density.d64` (2.39× vs Axiom's 2.85×) and `diffusivity`/`viscosity` (1.07× vs 1.16×), while Pcodec matches Axiom on `density` but loses on `pressure` and `velocity`. `Axiom-Balanced` is the only codec strong across all seven fields, winning total Miranda size (1,460.8 MB vs 1,484.2 MB Pcodec, 1,493.1 MB FPZIP, 1,497.1 MB ZFP) while decoding at **3.23 GB/s** (1.7× faster than Pcodec, 2.0× faster than ZFP, 6.2× faster than FPZIP).
- **2-D Climate Grids (CESM-ATM).** Across all 77 atmospheric variables (2.00 GB), `Axiom-Balanced` wins 71 of 77 fields against all six competitors, cutting 13.9% off FPZIP and 29.8% off ZFP while `Axiom-Ultra` decodes at **7.03 GB/s**—faster than both Blosc-Zstd-5 (6.63 GB/s) and Blosc-LZ4-1 (6.41 GB/s) at a markedly better ratio (2.23× vs 1.96× and 1.74×).
- **Tabular Columnar vs 2-D Matrix Layout (NYC Taxi).** In its native 1-D columnar Parquet layout (Table 3), NYC Taxi `float64` columns are non-spatial i.i.d. currency values with sharp multi-modal spikes (e.g., \$0.00, \$1.00, \$2.00, \$3.00 tips and the \$70.00 JFK flat fare). Here, Pcodec's data-dependent 256-bin histogram achieves **17.64×** vs Axiom's **16.18×** (+9.05%), while Axiom still beats ALP by 2.28× (16.18× vs 7.09×) and Blosc-Zstd-5 by 2.98×. By contrast, when the exact same January 2024 `float64` columns are stored in a standard row-major 2-D table (`2,964,624 × 12`, 284.6 MB, as in NumPy or CSV exports), Axiom's `PIPE_LATTICE_COL` + cross-column lifting achieves **12.79×** (22.25 MB at 4.70 GB/s decode) vs Pcodec's 9.88× (-22.7%), Blosc-Zstd-5's 4.48×, and ALP's 1.92×.
- **Heterogeneous Real & Holdout Arrays.** On the 10 multi-domain real datasets (`i16`/`i32`/`f32`/`f64+NaN`) Axiom wins **10 out of 10** (-23.9% vs Pcodec), and on the 12 unseen scientific holdouts Axiom cuts size by **-48.1%** vs Pcodec (6.77× vs 3.52×).

### 5.3 Strict Single-Threaded (1T-vs-1T) Comparison

To confirm that Axiom's advantages are not artifacts of thread-pool differences, Table 4 reports strict single-threaded results on a representative 26-array subset (746.8 MB raw) drawn from all six domains.

**Table 4: Strict 1T-vs-1T Evaluation (26 Real Arrays, 746.8 MB; Float-Only 22 Arrays, 690.4 MB).**

| Codec | All 26 (MB) | Ratio | Enc (MB/s) | Dec (MB/s) | Float 22 (MB) | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| **Axiom-Balanced** | **251.15** | **2.97×** | 59 | 751 | **238.81** | **2.89×** |
| **Axiom-Fast** | 269.98 | 2.77× | **346** | 575 | 257.39 | 2.68× |
| **Axiom-Ultra** | 322.21 | 2.32× | 774 | 985 | 307.51 | 2.25× |
| Pcodec 1.1.0 | 261.09 | 2.86× | 316 | 2,344 | 248.31 | 2.78× |
| FPZIP (LLNL) | — | — | — | — | 286.13 | 2.41× (143 d) |
| ZFP (LLNL, 16 finite) | — | — | — | — | 317.99* | 2.00×* (351 d) |
| ALP (cwida) | — | — | — | — | 449.69 | 1.54× (10,202 d) |
| Blosc-Zstd-5 | 337.06 | 2.22× | 100 | 1,134 | 311.42 | 2.22× |
| Blosc-LZ4-1 | 393.47 | 1.90× | 1,252 | 1,439 | 366.66 | 1.88× |

At 1 thread, `Axiom-Balanced` again achieves the best ratio (**2.97×**, -3.81% vs Pcodec, -16.5% vs FPZIP at **5.4× faster decode**), while `Axiom-Fast` encodes faster than Pcodec (346 vs 316 MB/s) and 3.5× faster than Blosc-Zstd-5.

### 5.4 Ablations, Scaling, Random Access, and Verification

Figure 4 isolates the two key engineering drivers behind Axiom's results: preserving native 3-D geometry and deterministic multi-core scaling.

![3-D geometry ablation and multi-core scaling](figures/fig3_ablation_scaling.png)
*Figure 4: (a) Flattening three 100 MB Hurricane-ISABEL 3-D cubes to 1-D puts Axiom within 1% of Pcodec, whereas Axiom's native 3-D predictor bank cuts compressed size by 16.2%–29.8%. (b) Decode scaling from 1 to 8 threads on the 189.7 MB finite NYC Taxi 2-D matrix reaches 9.8–14.3 GB/s with identical ratio at 2T/4T/8T, while $O(\text{slice})$ row decoding reads 10,000 rows in 3.69 ms (31.2× faster than full 1T decode).*

**Cross-ISA Determinism & Memory Safety.** Cross-compiling Axiom's AVX2 backend (`clang -target x86_64-apple-macos13 -mavx2 -mfma -ffp-contract=off -O3 -Wall -Wextra -Werror`) succeeds with zero warnings (365 KB object). Across **104/104** diverse test arrays (1-D–4-D, all 10 dtypes, custom NaN payloads, all four presets), ARM64 NEON and portable scalar builds produce **byte-for-byte identical archives** and cross-decode cleanly. Under AddressSanitizer + UndefinedBehaviorSanitizer (`fuzz_decode.c`), **168,304** adversarial mutation, truncation, forged-header, and bit-flip iterations passed with zero crashes or sanitizer violations.

---

## 6. Related Work

**1-D Floating-Point & Columnar Codecs.** Gorilla [pelkonen2015gorilla] and Chimp128 [liakos2022chimp] XOR consecutive IEEE-754 words to compress slowly varying time series in streaming databases. FPC [burtscher2009fpc] combines hash-table predictors with XOR residuals for 64-bit scientific streams. ALP [afroozeh2024alp] multiplies decimal floats by powers of ten and packs integer residuals with FastLanes [afroozeh2023fastlanes], hitting unmatched 1-D scan speeds while falling back to bit-splitting (`ALP_RD`) on high-precision scientific floats. Pcodec [pcodec2024] combines 1-D delta/int-mult/float-mult transforms with learned 256-bin histogram tANS, setting the ratio bar for 1-D columnar tables. Axiom draws inspiration from decimal scaling and integer multipliers while extending prediction to native 2-D/3-D geometry and replacing per-chunk histogram optimization with zero-header Quarter-Octave rANS.

**Scientific Multi-Dimensional Compressors.** Lorenzo prediction [ibarria2003lorenzo] and FPZIP [lindstrom2006fpzip] demonstrated the power of 3-D predictive coding over order-preserving floating-point words, while ZFP [lindstrom2014zfp] introduced orthogonal $4^d$ block transforms with a reversible lossless mode. Axiom keeps native 2-D/3-D prediction (adding 64-bit MED [weinberger2000loco] and Q10 lifting) while swapping FPZIP's serial range coder for 4-way interleaved rANS and SIMD-BP128 [lemire2015simd], yielding nearly 6× faster decoding alongside support for integer dtypes and arbitrary `NaN` payloads.

**General Byte/Bit Shufflers.** Blosc [alted2010blosc] and Bitshuffle [masui2015bitshuffle] transpose byte or bit planes before Zstd [collet2016zstd] or LZ4, offering broad compatibility and high throughput across all numeric types, which Axiom incorporates as a fallback regime (`PIPE_RAW` / `RMODE_TBPS`) when numerical structure is absent.

---

## 7. Limitations and Honest Trade-Offs

No single compressor wins every corner of the design space, and our multi-GB measurements make Axiom's boundaries clear:

1. **Pure 1-D scan speed vs ALP.** On 1-D decimal `float64` columns where decode speed matters more than storage size, `cwida/ALP` decodes at 23–48 GB/s (5–10× faster than `Axiom-Ultra`) because it avoids prediction dependencies and entropy coding completely, trading roughly 2.0–2.3× larger compressed output.
2. **Multi-modal i.i.d. 1-D columns vs Pcodec.** On 1-D financial columns with sharp discrete price spikes (NYC Taxi `float64`), Pcodec's learned 256-bin histogram outperforms Axiom's parameter-free Quarter-Octave bins by 9% while decoding faster. Adding an optional lightweight learned-bin mode for 1-D columns is clean future work.
3. **Incompressible data encode speed vs Blosc-LZ4.** Blosc-LZ4 encodes high-entropy noise at 8.3 GB/s with minimal analysis, whereas `Axiom-Balanced` spends ~4 ms/MB exploring predictors (`Axiom-Fast` and `Axiom-Ultra` close much of that gap at 0.8–1.3 GB/s).
4. **Element limit and streaming.** Axiom's `AX07` v1 wire format caps individual frames at $2^{28}$ elements (~2.15 GB for `float64`), which comfortably covers standard scientific fields and Zarr/HDF5 chunks; larger arrays should be chunked at the container layer (Zarr/HDF5/Arrow).

---

## 8. Conclusion

Lossless numerical compression does not have to force a choice between scientific multi-dimensional ratio, columnar versatility, multi-GB/s decode speed, and strict IEEE-754 bit-exactness. By combining exact lattice and quasi-divisor discovery, reversible 2-D/3-D predictor banks, a zero-header Quarter-Octave rANS coder, and a native 32-bit SIMD-BP128 fast path inside one deterministic C11 library, **Axiom** achieves the highest aggregate ratio across 6.60 GB of real public multi-domain arrays (**2.31×**) while decoding at **3.1–4.6 GB/s** (up to **14.3 GB/s** on structured 2-D tables) and outperforming the longstanding scientific lossless reference `LLNL/fpzip` by 15% in size and nearly 6× in decode speed.

**Artifact & Reproducibility.** All source code, the frozen `AX07` v1 wire specification (`FORMAT.md`), SHA-256 dataset provenance manifest, official upstream benchmark harness, Zarr/HDF5/Arrow bindings, and figure generation scripts (`paper/generate_figures.py`) are publicly available at [https://github.com/zakkariyaa/axiom](https://github.com/zakkariyaa/axiom).
