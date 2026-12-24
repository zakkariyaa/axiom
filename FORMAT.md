# Axiom Binary Archive Format Specification (Version 1.0 — Frozen)

This document defines the exact wire format of **Axiom v1** archives. Any compliant decoder implementing this specification is guaranteed **bit-for-bit exact reconstruction** of IEEE-754 `binary64`/`binary32` values (including `-0.0`, subnormals, `±Inf`, and arbitrary quiet/signaling `NaN` payloads) and signed/unsigned 8..64-bit integers across 1-D through 8-D C-contiguous arrays.

All multi-byte integers are **little-endian**. Unsigned LEB128 varints (`varint`) encode up to 64-bit values using 7 bits per byte (MSB=1 continues; max 10 bytes, 10th byte MUST be `<= 1`).

---

## 1. Determinism & Floating-Point Requirements

1. **No Fused Multiply-Add (FMA) Contraction:** Compliant implementations MUST disable FP contraction (`#pragma STDC FP_CONTRACT OFF` and `-ffp-contract=off` / equivalent) so every IEEE-754 binary64 operation (`+`, `-`, `*`, `/`) rounds identically on x86-64, ARM64, and RISC-V.
2. **Exact Integer Arithmetic:** All integer predictors (`IPRED_*` and `IP3D_*`) operate mod $2^{64}$ or in exact 128-bit signed arithmetic (`__int128`) with zero floating-point rounding.
3. **Security Limits:** Decoders MUST enforce:
   - Total elements `total_elems` in `[1, 2^28]` (`AXIOM_MAX_ELEMS = 268,435,456`).
   - Exact length checks before every read and allocation; zero trailing bytes permitted.
   - Maximum chunk count `nchunks <= 64`, recursion depth `<= 2`.
   - End-to-end XXH64 checksum verification before returning decoded data.

---

## 2. Outer Container Frame (24 Bytes Overhead)

```
Offset  Size  Field
------  ----  -----------------------------------------------------------
0       4     magic       = "AXM1" (0x41, 0x58, 0x4D, 0x31)
4       1     version     = 1
5       1     pipe_id     = 0..8 (pipeline identifier)
6       4     dim0        = rows (pipe 0..7) OR total_elems (pipe 8)
10      4     dim1        = cols (pipe 0..7) OR 1 (pipe 8)
14      2     meta        = 0x0000 (pipe 0..7) OR [dtype:u8, ndim:u8] (pipe 8)
16      P     payload     = pipeline-specific payload (P >= 0)
16+P    8     xxh64       = 64-bit XXH64 digest
```

### Integrity Digest (`xxh64`)
- For `pipe_id` in `0..6` and `8`: `XXH64(decoded_raw_bytes, total_elems * elem_size, seed = 0xA707C0DEULL)`.
- For `pipe_id == 7` (`PIPE_CHUNKED`): `XXH64(chunk_seek_table || chunk[0].xxh64 || ... || chunk[K-1].xxh64, seed = 0xC40C7A07ULL)`. Each embedded chunk independently verifies its own raw data via `0xA707C0DEULL`.

---

## 3. Pipeline IDs (`pipe_id`)

| ID | Name | Scope | Summary |
|---:|---|---|---|
| `0` | `PIPE_RAW` | 2-D finite `<f8` | Uncompressed (`sub=3`) / Zstd (`sub=0`) / 8-byte-plane-shuffled Zstd (`sub=1,2`) fallback |
| `1` | `PIPE_LATTICE_GLOBAL` | 2-D finite `<f8` | Global exact lattice (`DEC`/`DYADIC`/`DEC_MUL`/`STEP`) + anchor + 2-D integer predictor + sparse patches |
| `2` | `PIPE_LATTICE_COL` | 2-D finite `<f8` | Per-column heterogeneous lattice + cross-column Q10 integer lifting |
| `3` | `PIPE_LATTICE_ROW` | 2-D finite `<f8` | Per-row scale segmentation (Viterbi $O(R)$ DP) + scale-grouped residual bins |
| `4` | `PIPE_FLOAT_PRED` | 2-D finite `<f8` | Native binary64 predictive manifold (`k=1..8`, scaled-diff, Lorenzo, MED, 4-tap PDE, 1-param heat, shift-gain with exact elision, ordered-word `k=1..3` with zigzag, reflection, cross-column linear regression) |
| `5` | `PIPE_DUAL_ULP` | 2-D finite `<f8` | Dual-channel decimal/dyadic base + 2-D ordered-ULP delta |
| `6` | `PIPE_FLOAT32` | 2-D finite `<f8` | Exact float32-in-float64 narrowing + 32-bit ordered 2-D predictor bank |
| `7` | `PIPE_CHUNKED` | 2-D finite `<f8` | Deterministic row-split (`axis=0`) or col-split (`axis=1`) chunk container with $O(1)$ seek table for parallel encode/decode and $O(\text{slice})$ random-access row decoding |
| `8` | `PIPE_ND` | 1-D..8-D, all 10 dtypes, NaN/Inf | Universal N-D, multi-dtype, and bit-exact `NaN`/`±Inf` container |

---

## 4. Residual Entropy Coders (`rmode` in `0..7`)

Every integer/ULP residual stream of `n` zigzagged `uint64` values begins with a 1-byte `rmode`:

| `rmode` | Name | Wire Layout (after `rmode` byte) |
|---:|---|---|
| `0` | `RMODE_ZERO` | *(empty — all `n` values are `0`)* |
| `1` | `RMODE_SGRZ` | `zlen:u32 \| rem_len:u32 \| Zstd(meta) \| bitpacked_rem` (block-adaptive Split-Golomb-Rice, block=256) |
| `2` | `RMODE_TBPS` | `wb:u8 (1..8) \| Zstd(byte_planes[0..wb-1])` (Truncated Byte-Plane Shuffle) |
| `3` | `RMODE_TBPS_DIFF` | `wb:u8 (1..8) \| Zstd(diff_mod256(byte_planes[0..wb-1]))` |
| `4` | `RMODE_DICT` | `nuniq_m1:u8 \| varint_delta_dict[nuniq] \| Zstd(indices[n])` (exact `<=256` unique values) |
| `5` | `RMODE_SGRZ_RANS` | `meta_len:u32 \| rlen:u32 \| rem_len:u32 \| rANS4(meta) \| bitpacked_rem` |
| `6` | `RMODE_RANS1` | `rANS4(low_byte[n])` (direct 1-byte 4-way interleaved 32-bit rANS) |
| `7` | `RMODE_BIN_RANS` | `sub:u8 (0=rANS4, 1=Zstd) \| slen:u32 \| rem_len:u32 \| syms_comp \| bitpacked_off` |
| `8` | `RMODE_SIMD_BP` | Per-128-elem block: `hdr:u8 (bw \| exc<<7) \| bp128_4lane_packed[16*bw] \| [n_exc:u8 \| pos \| varints]` |

### `RMODE_BIN_RANS` Quarter-Octave Bijection
Exact bijection over all 64-bit unsigned integers `[0, 2^64 - 1]` using 256 symbols (`uint8`) with zero bin-table header overhead:
- `sym in 0..15`: exact value `v = sym`, `0` offset bits.
- `sym in 16..255`: let `t = sym - 16`, `sh = (t >> 2) + 2` (`2..61`), `base = (4 | (t & 3)) << sh`, and `v = base | read_bits(sh)`.

### 4-Way Interleaved 32-Bit rANS (`rANS4`)
- Probability scale: `PROB_BITS = 12` (`PROB_SCALE = 4096`), `RANS_L = 1 << 16`, 16-bit renormalization.
- Wire layout: `flags:u8` (`0`=raw passthrough, `1`=RLE single byte, `2`=4-way rANS). For `flags=2`: `nsym_m1:u8`, `nsym` pairs of `(sym:u8, freq_m1:u16)` summing to `4096`, four initial states `state[0..3]:u32`, and the 16-bit-word renormalization byte stream (read forward during decode, written in reverse during encode).

---

## 5. Reversible Predictor Banks

### 2-D Integer Predictors (`IPRED_*`, `pid = 0..14`)
All compute `out = zigzag_u64((uint64_t)q - (uint64_t)pred)` with exact inverse:
- `0`: `ID`, `1..4`: `T1..T4` ($(1-T)^k$), `5..6`: `S1..S2` ($(1-S)^k$), `7`: `LORENZO` ($(1-T)(1-S)$), `8`: 64-bit `MED(N, W, N+W-NW)`, `9`: `T2S1`, `10`: `T1S2`, `11`: `DIAG_L`, `12`: `DIAG_R`, `13`: `DIAG_L2`, `14`: `LIFT_2D` ($\lfloor(aW + bN + cNW + 512)/1024\rfloor$, 6 bytes Q10 `a,b,c:i16`).
- High bit `0x80` on `pid` indicates column-major residual transposition.

### 3-D Spatiotemporal Predictors (`IP3D_*`, `tag = 32 + pid3d`, `pid3d = 0..5`)
For 3-D cube `(D0, D1, D2)` (`D0, D1, D2 >= 2`):
- `0`: `IP3D_LORENZO` (`T + N + W - TN - TW - NW + TNW`; 2-D Lorenzo on `t=0`)
- `1`: `IP3D_T1_MED` (64-bit `MED` on temporal delta `dt = q[t] - q[t-1]`)
- `2`: `IP3D_T1_W1` (`T + W - TW`), `3`: `IP3D_T1_H1` (`T + N - TN`)
- `4`: `IP3D_S2D_MED` (independent per-slice 2-D `MED`)
- `5`: `IP3D_LIFT_3D` (`T + floor((a*(W-TW) + b*(N-TN) + c*(NW-TNW) + d*(T-Tlag) + 512)/1024)`, 9 bytes: `a,b,c,d:i16, lag:u8`)

### Native 32-Bit Direct SIMD-BP128 Blocks (`tag = 40..44` inside `PIPE_ND`)
For `I8/U8/I16/U16/I32/U32/F32`: `tag = 40 + p` (`p=0:ID, 1:T1, 2:S1, 3:2D-Lorenzo, 4:3D-Lorenzo`, mod-$2^{32}$ exact, `ordered_u32` for `F32`) followed directly by 4-lane striped SIMD-BP128 (`bp128_pack_u32`) blocks.

### Centered Quasi-Divisor (`tag = 254`)
Splits integer array `q[i] = M * k[i] + r[i]` (`M >= 2`, `k = floor((q + floor(M/2)) / M)`, `r = q - M*k` in `[-M/2, (M-1)/2]`):
- Layout: `tag=254 | varint M | rem_section | nested_block(k)`
- `rem_section`: `rm=0` (constant `varint`), `rm=1` (1-bit packed + Zstd when `zigzag(r) <= 1`), `rm=2` (`varint len` + `u64_stream`).

---

## 6. Universal N-D & Multi-Dtype Container (`PIPE_ND = 8`)

Header `meta[0] = dtype` (`0=f64, 1=f32, 2=i64, 3=u64, 4=i32, 5=u32, 6=i16, 7=u16, 8=i8, 9=u8`), `meta[1] = ndim` (`1..8`).
Payload:
1. `dims[0..ndim-1]:u32` (product MUST equal header `total_elems`).
2. `nd_mode:u8`:
   - `0` (`ND_MODE_F64_CORE`): `view_axis:u8 | nonfin_sec(8B) | [varint elen | embedded Axiom blob]`
   - `1` (`ND_MODE_INT_NATIVE`): `view_mode:u8 (0/1=single, 2=chunked) | block(s)`
   - `2` (`ND_MODE_F32_NATIVE`): `nonfin_sec(4B) | [f32_sub:u8 (0=ordered_u32 int blocks, 1=exact f64 Axiom)]`

### Non-Finite Overlay (`nonfin_sec`, `esz = 4` or `8`)
- `0` (`NONFIN_NONE`): all finite.
- `1` (`NONFIN_ALL_CONST`): single raw `u32`/`u64` repeated `n` times (no finite payload).
- `2` (`NONFIN_ALL_RAW`): raw/byte-shuffled Zstd of all `n` words (no finite payload).
- `3` (`NONFIN_MIX_CONST`): single raw `u32`/`u64` + `varint mclen` + Zstd bitmask (`ceil(n/8)` bytes).
- `4` (`NONFIN_MIX_RAW`): `varint n_nf` + `varint mclen` + Zstd bitmask + raw/byte-shuffled Zstd of `n_nf` exact words.
- Decoder decodes the finite payload, then overwrites every index where bit `i` of `mask` is `1` with the exact stored non-finite word.

---

## 7. Random-Access Chunked Container (`PIPE_CHUNKED = 7`)

Payload: `axis:u8 (0=row, 1=col) | nchunks:u16 (2..64) | chunk_dims[nchunks]:u32 | chunk_lens[nchunks]:u32 | chunk_blobs[0..nchunks-1]`.
Each `chunk_blob` is a complete, independently decodable Axiom archive, enabling lock-free parallel encode/decode and $O(\text{slice})$ random-access row decoding (`axiom_decode_rows`).
