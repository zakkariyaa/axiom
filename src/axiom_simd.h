/*
 * axiom_simd.h -- ARM64 NEON SIMD accelerated kernels for Axiom
 * (with portable C11 scalar fallbacks for non-ARM64 targets).
 *
 * Vectorizes:
 *   - simd_zigzag_u64 / simd_unzigzag_u64
 *   - simd_ordered_u64 / simd_unordered_u64
 *   - simd_tbps_pack / simd_tbps_unpack (1, 2, 4, 8 byte planes via NEON vuzp/vzip!)
 *   - simd_row_sub_u64 / simd_row_add_u64 (temporal diff/cumsum inner loop)
 *   - simd_integerize_dec_or_dyadic (zero-anchor fast path via NEON vrndnq_f64 + vcvtq_s64_f64!)
 *   - simd_reconstruct_dec_or_dyadic (zero-anchor fast path via NEON vcvtq_f64_s64!)
 */
#ifndef AXIOM_SIMD_H
#define AXIOM_SIMD_H

#include "axiom_common.h"

#if !defined(AXIOM_FORCE_SCALAR) && (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>
#define AXIOM_HAS_NEON 1
#else
#define AXIOM_HAS_NEON 0
#endif

#if !defined(AXIOM_FORCE_SCALAR) && !AXIOM_HAS_NEON && defined(__AVX2__)
#include <immintrin.h>
#define AXIOM_HAS_AVX2 1
#else
#define AXIOM_HAS_AVX2 0
#endif

#if AXIOM_HAS_AVX2
/* Exact IEEE-754 int64 <-> double conversions for |q| < 2^52 using AVX2 magic 2^52+2^51 trick!
 * Bit-identical to scalar (double)q and (int64_t)rint(x) for every |q| < 2^51! */
static inline __m256d axiom_avx2_i64_to_f64_51(__m256i q) {
    /* For |q| < 2^51: add 2^52 + 2^51 (0x4338000000000000) to biased integer bits, then subtract! */
    const __m256i magic_i = _mm256_set1_epi64x(0x4338000000000000LL);
    const __m256d magic_d = _mm256_castsi256_pd(magic_i);
    return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(q, magic_i)), magic_d);
}
static inline __m256i axiom_avx2_f64_to_i64_51(__m256d x) {
    const __m256d magic_d = _mm256_set1_pd(6755399441055744.0); /* 2^52 + 2^51 */
    const __m256i magic_i = _mm256_set1_epi64x(0x4338000000000000LL);
    __m256d r = _mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(r, magic_d)), magic_i);
}
#endif

static inline void simd_zigzag_u64(const uint64_t *src, uint64_t *dst, size_t n) {
    size_t i = 0;
#if AXIOM_HAS_NEON
    for (; i + 4 <= n; i += 4) {
        uint64x2_t a = vld1q_u64(src + i);
        uint64x2_t b = vld1q_u64(src + i + 2);
        uint64x2_t ma = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(a), 63));
        uint64x2_t mb = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(b), 63));
        vst1q_u64(dst + i,     veorq_u64(vshlq_n_u64(a, 1), ma));
        vst1q_u64(dst + i + 2, veorq_u64(vshlq_n_u64(b, 1), mb));
    }
#elif AXIOM_HAS_AVX2
    const __m256i zero = _mm256_setzero_si256();
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i sign = _mm256_sub_epi64(zero, _mm256_srli_epi64(v, 63));
        __m256i z = _mm256_xor_si256(_mm256_slli_epi64(v, 1), sign);
        _mm256_storeu_si256((__m256i *)(dst + i), z);
    }
#endif
    for (; i < n; i++) dst[i] = zigzag_u64(src[i]);
}

static inline void simd_unzigzag_u64(const uint64_t *src, uint64_t *dst, size_t n) {
    size_t i = 0;
#if AXIOM_HAS_NEON
    uint64x2_t ones = vdupq_n_u64(1ULL);
    for (; i + 4 <= n; i += 4) {
        uint64x2_t a = vld1q_u64(src + i);
        uint64x2_t b = vld1q_u64(src + i + 2);
        uint64x2_t ma = vreinterpretq_u64_s64(vnegq_s64(vreinterpretq_s64_u64(vandq_u64(a, ones))));
        uint64x2_t mb = vreinterpretq_u64_s64(vnegq_s64(vreinterpretq_s64_u64(vandq_u64(b, ones))));
        vst1q_u64(dst + i,     veorq_u64(vshrq_n_u64(a, 1), ma));
        vst1q_u64(dst + i + 2, veorq_u64(vshrq_n_u64(b, 1), mb));
    }
#elif AXIOM_HAS_AVX2
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi64x(1);
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i m = _mm256_sub_epi64(zero, _mm256_and_si256(v, ones));
        __m256i u = _mm256_xor_si256(_mm256_srli_epi64(v, 1), m);
        _mm256_storeu_si256((__m256i *)(dst + i), u);
    }
#endif
    for (; i < n; i++) dst[i] = unzigzag_u64(src[i]);
}

static inline void simd_row_sub_u64(uint64_t *cur, const uint64_t *prv, size_t w) {
    size_t j = 0;
#if AXIOM_HAS_NEON
    for (; j + 4 <= w; j += 4) {
        vst1q_u64(cur + j,     vsubq_u64(vld1q_u64(cur + j),     vld1q_u64(prv + j)));
        vst1q_u64(cur + j + 2, vsubq_u64(vld1q_u64(cur + j + 2), vld1q_u64(prv + j + 2)));
    }
#elif AXIOM_HAS_AVX2
    for (; j + 4 <= w; j += 4) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(cur + j));
        __m256i b = _mm256_loadu_si256((const __m256i *)(prv + j));
        _mm256_storeu_si256((__m256i *)(cur + j), _mm256_sub_epi64(a, b));
    }
#endif
    for (; j < w; j++) cur[j] -= prv[j];
}

static inline void simd_row_add_u64(uint64_t *cur, const uint64_t *prv, size_t w) {
    size_t j = 0;
#if AXIOM_HAS_NEON
    for (; j + 4 <= w; j += 4) {
        vst1q_u64(cur + j,     vaddq_u64(vld1q_u64(cur + j),     vld1q_u64(prv + j)));
        vst1q_u64(cur + j + 2, vaddq_u64(vld1q_u64(cur + j + 2), vld1q_u64(prv + j + 2)));
    }
#elif AXIOM_HAS_AVX2
    for (; j + 4 <= w; j += 4) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(cur + j));
        __m256i b = _mm256_loadu_si256((const __m256i *)(prv + j));
        _mm256_storeu_si256((__m256i *)(cur + j), _mm256_add_epi64(a, b));
    }
#endif
    for (; j < w; j++) cur[j] += prv[j];
}

/* NEON-accelerated byte-plane scatter for TBPS pack (wb = 1, 2, 4, 8) */
static inline void simd_tbps_pack(const uint64_t *r, uint8_t *planes, size_t n, int wb) {
    const uint8_t *rb = (const uint8_t *)r;
    (void)rb;
    if (wb == 1) {
        size_t i = 0;
#if AXIOM_HAS_NEON
        for (; i + 16 <= n; i += 16) {
            /* Load 16 uint64s (128 bytes) -> narrow down to low byte of each! */
            uint8x16_t v0 = vld1q_u8(rb + (i + 0) * 8);
            uint8x16_t v1 = vld1q_u8(rb + (i + 2) * 8);
            uint8x16_t v2 = vld1q_u8(rb + (i + 4) * 8);
            uint8x16_t v3 = vld1q_u8(rb + (i + 6) * 8);
            uint8x16_t v4 = vld1q_u8(rb + (i + 8) * 8);
            uint8x16_t v5 = vld1q_u8(rb + (i + 10) * 8);
            uint8x16_t v6 = vld1q_u8(rb + (i + 12) * 8);
            uint8x16_t v7 = vld1q_u8(rb + (i + 14) * 8);
            /* Pick byte 0 and byte 8 from each 16-byte chunk using vuzp */
            uint32x4_t w0 = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1)).val[0];
            uint32x4_t w1 = vuzpq_u32(vreinterpretq_u32_u8(v2), vreinterpretq_u32_u8(v3)).val[0];
            uint32x4_t w2 = vuzpq_u32(vreinterpretq_u32_u8(v4), vreinterpretq_u32_u8(v5)).val[0];
            uint32x4_t w3 = vuzpq_u32(vreinterpretq_u32_u8(v6), vreinterpretq_u32_u8(v7)).val[0];
            uint16x8_t h0 = vuzpq_u16(vreinterpretq_u16_u32(w0), vreinterpretq_u16_u32(w1)).val[0];
            uint16x8_t h1 = vuzpq_u16(vreinterpretq_u16_u32(w2), vreinterpretq_u16_u32(w3)).val[0];
            uint8x16_t b0 = vuzpq_u8(vreinterpretq_u8_u16(h0), vreinterpretq_u8_u16(h1)).val[0];
            vst1q_u8(planes + i, b0);
        }
#endif
        for (; i < n; i++) planes[i] = (uint8_t)r[i];
        return;
    }
    if (wb == 2) {
        uint8_t *p0 = planes;
        uint8_t *p1 = planes + n;
        size_t i = 0;
#if AXIOM_HAS_NEON
        for (; i + 16 <= n; i += 16) {
            uint8x16_t v0 = vld1q_u8(rb + (i + 0) * 8);
            uint8x16_t v1 = vld1q_u8(rb + (i + 2) * 8);
            uint8x16_t v2 = vld1q_u8(rb + (i + 4) * 8);
            uint8x16_t v3 = vld1q_u8(rb + (i + 6) * 8);
            uint8x16_t v4 = vld1q_u8(rb + (i + 8) * 8);
            uint8x16_t v5 = vld1q_u8(rb + (i + 10) * 8);
            uint8x16_t v6 = vld1q_u8(rb + (i + 12) * 8);
            uint8x16_t v7 = vld1q_u8(rb + (i + 14) * 8);
            uint32x4_t w0 = vuzpq_u32(vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1)).val[0];
            uint32x4_t w1 = vuzpq_u32(vreinterpretq_u32_u8(v2), vreinterpretq_u32_u8(v3)).val[0];
            uint32x4_t w2 = vuzpq_u32(vreinterpretq_u32_u8(v4), vreinterpretq_u32_u8(v5)).val[0];
            uint32x4_t w3 = vuzpq_u32(vreinterpretq_u32_u8(v6), vreinterpretq_u32_u8(v7)).val[0];
            uint16x8_t h0 = vuzpq_u16(vreinterpretq_u16_u32(w0), vreinterpretq_u16_u32(w1)).val[0];
            uint16x8_t h1 = vuzpq_u16(vreinterpretq_u16_u32(w2), vreinterpretq_u16_u32(w3)).val[0];
            uint8x16x2_t b01 = vuzpq_u8(vreinterpretq_u8_u16(h0), vreinterpretq_u8_u16(h1));
            vst1q_u8(p0 + i, b01.val[0]);
            vst1q_u8(p1 + i, b01.val[1]);
        }
#endif
        for (; i < n; i++) {
            uint64_t v = r[i];
            p0[i] = (uint8_t)v;
            p1[i] = (uint8_t)(v >> 8);
        }
        return;
    }
    if (wb == 8) {
        /* 8-byte full transpose using 16-element NEON blocks (8 planes at once!) */
        size_t i = 0;
#if AXIOM_HAS_NEON
        for (; i + 16 <= n; i += 16) {
            uint8x16x4_t a = vld4q_u8(rb + i * 8);
            uint8x16x4_t b = vld4q_u8(rb + i * 8 + 64);
            /* a.val[0] has bytes 0,4,0,4... of elems 0..7; vuzp separates plane 0 & plane 4! */
            for (int k = 0; k < 4; k++) {
                uint8x16x2_t u = vuzpq_u8(a.val[k], b.val[k]);
                vst1q_u8(planes + (size_t)k * n + i,       u.val[0]);
                vst1q_u8(planes + (size_t)(k + 4) * n + i, u.val[1]);
            }
        }
#endif
        for (; i < n; i++) {
            uint64_t v = r[i];
            for (int j = 0; j < 8; j++) planes[(size_t)j * n + i] = (uint8_t)(v >> (j * 8));
        }
        return;
    }
    /* General wb in {3, 4, 5, 6, 7} */
    for (int j = 0; j < wb; j++) {
        uint8_t *pj = planes + (size_t)j * n;
        int sh = j * 8;
        for (size_t i = 0; i < n; i++) pj[i] = (uint8_t)(r[i] >> sh);
    }
}

/* NEON-accelerated byte-plane gather for TBPS unpack */
static inline void simd_tbps_unpack(const uint8_t *planes, uint64_t *r, size_t n, int wb) {
    if (wb == 1) {
        size_t i = 0;
#if AXIOM_HAS_NEON
        uint8x16_t zero = vdupq_n_u8(0);
        for (; i + 16 <= n; i += 16) {
            uint8x16_t b = vld1q_u8(planes + i);
            uint16x8_t h0 = vreinterpretq_u16_u8(vzip1q_u8(b, zero));
            uint16x8_t h1 = vreinterpretq_u16_u8(vzip2q_u8(b, zero));
            uint32x4_t w0 = vreinterpretq_u32_u16(vzip1q_u16(h0, vdupq_n_u16(0)));
            uint32x4_t w1 = vreinterpretq_u32_u16(vzip2q_u16(h0, vdupq_n_u16(0)));
            uint32x4_t w2 = vreinterpretq_u32_u16(vzip1q_u16(h1, vdupq_n_u16(0)));
            uint32x4_t w3 = vreinterpretq_u32_u16(vzip2q_u16(h1, vdupq_n_u16(0)));
            uint32x4_t z32 = vdupq_n_u32(0);
            vst1q_u64(r + i + 0,  vreinterpretq_u64_u32(vzip1q_u32(w0, z32)));
            vst1q_u64(r + i + 2,  vreinterpretq_u64_u32(vzip2q_u32(w0, z32)));
            vst1q_u64(r + i + 4,  vreinterpretq_u64_u32(vzip1q_u32(w1, z32)));
            vst1q_u64(r + i + 6,  vreinterpretq_u64_u32(vzip2q_u32(w1, z32)));
            vst1q_u64(r + i + 8,  vreinterpretq_u64_u32(vzip1q_u32(w2, z32)));
            vst1q_u64(r + i + 10, vreinterpretq_u64_u32(vzip2q_u32(w2, z32)));
            vst1q_u64(r + i + 12, vreinterpretq_u64_u32(vzip1q_u32(w3, z32)));
            vst1q_u64(r + i + 14, vreinterpretq_u64_u32(vzip2q_u32(w3, z32)));
        }
#endif
        for (; i < n; i++) r[i] = (uint64_t)planes[i];
        return;
    }
    if (wb == 2) {
        const uint8_t *p0 = planes;
        const uint8_t *p1 = planes + n;
        size_t i = 0;
#if AXIOM_HAS_NEON
        uint16x8_t z16 = vdupq_n_u16(0);
        uint32x4_t z32 = vdupq_n_u32(0);
        for (; i + 16 <= n; i += 16) {
            uint8x16_t b0 = vld1q_u8(p0 + i);
            uint8x16_t b1 = vld1q_u8(p1 + i);
            uint16x8_t h0 = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
            uint16x8_t h1 = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
            uint32x4_t w0 = vreinterpretq_u32_u16(vzip1q_u16(h0, z16));
            uint32x4_t w1 = vreinterpretq_u32_u16(vzip2q_u16(h0, z16));
            uint32x4_t w2 = vreinterpretq_u32_u16(vzip1q_u16(h1, z16));
            uint32x4_t w3 = vreinterpretq_u32_u16(vzip2q_u16(h1, z16));
            vst1q_u64(r + i + 0,  vreinterpretq_u64_u32(vzip1q_u32(w0, z32)));
            vst1q_u64(r + i + 2,  vreinterpretq_u64_u32(vzip2q_u32(w0, z32)));
            vst1q_u64(r + i + 4,  vreinterpretq_u64_u32(vzip1q_u32(w1, z32)));
            vst1q_u64(r + i + 6,  vreinterpretq_u64_u32(vzip2q_u32(w1, z32)));
            vst1q_u64(r + i + 8,  vreinterpretq_u64_u32(vzip1q_u32(w2, z32)));
            vst1q_u64(r + i + 10, vreinterpretq_u64_u32(vzip2q_u32(w2, z32)));
            vst1q_u64(r + i + 12, vreinterpretq_u64_u32(vzip1q_u32(w3, z32)));
            vst1q_u64(r + i + 14, vreinterpretq_u64_u32(vzip2q_u32(w3, z32)));
        }
#endif
        for (; i < n; i++) r[i] = (uint64_t)p0[i] | ((uint64_t)p1[i] << 8);
        return;
    }
    if (wb == 8) {
        uint8_t *rb = (uint8_t *)r;
        (void)rb;
        size_t i = 0;
#if AXIOM_HAS_NEON
        for (; i + 16 <= n; i += 16) {
            uint8x16x4_t lo, hi;
            for (int k = 0; k < 4; k++) {
                uint8x16_t p_lo = vld1q_u8(planes + (size_t)k * n + i);
                uint8x16_t p_hi = vld1q_u8(planes + (size_t)(k + 4) * n + i);
                lo.val[k] = vzip1q_u8(p_lo, p_hi);
                hi.val[k] = vzip2q_u8(p_lo, p_hi);
            }
            vst4q_u8(rb + i * 8,      lo);
            vst4q_u8(rb + i * 8 + 64, hi);
        }
#endif
        for (; i < n; i++) {
            uint64_t v = 0;
            for (int j = 0; j < 8; j++) v |= ((uint64_t)planes[(size_t)j * n + i]) << (j * 8);
            r[i] = v;
        }
        return;
    }
    memset(r, 0, n * sizeof(uint64_t));
    for (int j = 0; j < wb; j++) {
        const uint8_t *pj = planes + (size_t)j * n;
        int sh = j * 8;
        for (size_t i = 0; i < n; i++) r[i] |= ((uint64_t)pj[i]) << sh;
    }
}

/* NEON fast-path integerization for zero-anchor exact decimal/dyadic lattices!
 * Returns count of off-grid exceptions (excl -0.0). Bit-exact IEEE-754! */
static inline size_t simd_integerize_zero_anchor(const double *x, size_t n,
                                                 uint8_t kind, int8_t exp,
                                                 int64_t *q_out, uint64_t *recon_out) {
    double inv_step = (kind == LAT_DEC) ? pow10_pos((int)exp) : pow2_signed((int)exp);
    double fwd_step = (kind == LAT_DEC) ? pow10_pos((int)exp) : pow2_signed(-(int)exp);
    int is_dec = (kind == LAT_DEC);
    size_t n_exc = 0;
    size_t i = 0;

#if AXIOM_HAS_NEON
    float64x2_t v_inv = vdupq_n_f64(inv_step);
    float64x2_t v_fwd = vdupq_n_f64(fwd_step);
    float64x2_t v_lim = vdupq_n_f64(4503599627370496.0); /* 2^52 */
    for (; i + 2 <= n; i += 2) {
        float64x2_t vx = vld1q_f64(x + i);
        float64x2_t vqf = vrndnq_f64(vmulq_f64(vx, v_inv));
        uint64x2_t in_rng = vcltq_f64(vabsq_f64(vqf), v_lim);
        int64x2_t vqi = vcvtq_s64_f64(vqf);
        float64x2_t vqfd = vcvtq_f64_s64(vqi); /* exact decoder path: -0.0 -> 0 -> +0.0 */
        float64x2_t vrec = is_dec ? vdivq_f64(vqfd, v_fwd) : vmulq_f64(vqfd, v_fwd);
        uint64x2_t eq = vceqq_u64(vreinterpretq_u64_f64(vrec), vreinterpretq_u64_f64(vx));
        uint64x2_t ok = vandq_u64(in_rng, eq);
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) == ~0ULL) {
            vst1q_s64(q_out + i, vqi);
            vst1q_u64(recon_out + i, vreinterpretq_u64_f64(vrec));
            continue;
        }
        /* Rare slow path: handle -0.0 or +/-1..2 ULP or exception scalarly */
        for (size_t k = 0; k < 2; k++) {
            double v = x[i + k];
            uint64_t uv = f64_to_u64(v);
            if (uv == (1ULL << 63)) { q_out[i + k] = 0; recon_out[i + k] = 0ULL; continue; }
            double qf = rint(v * inv_step);
            if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0) {
                q_out[i + k] = 0; recon_out[i + k] = 0ULL;
                if (uv != 0ULL) n_exc++;
                continue;
            }
            int64_t q = (int64_t)qf;
            double rec = is_dec ? ((double)q / fwd_step) : ((double)q * fwd_step);
            uint64_t ur = f64_to_u64(rec);
            if (ur != uv) {
                int found = 0;
                for (int dk = -1; dk <= 1; dk += 2) {
                    double r2 = is_dec ? ((double)(q + dk) / fwd_step) : ((double)(q + dk) * fwd_step);
                    uint64_t u2 = f64_to_u64(r2);
                    if (u2 == uv) { q += dk; ur = u2; found = 1; break; }
                }
                if (!found) n_exc++;
            }
            q_out[i + k] = q;
            recon_out[i + k] = ur;
        }
    }
#elif AXIOM_HAS_AVX2
    const __m256d v_inv = _mm256_set1_pd(inv_step);
    const __m256d v_fwd = _mm256_set1_pd(fwd_step);
    const __m256d v_lim = _mm256_set1_pd(2251799813685248.0); /* 2^51 for exact AVX2 magic cvt */
    const __m256d v_absm = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
    for (; i + 4 <= n; i += 4) {
        __m256d vx = _mm256_loadu_pd(x + i);
        __m256d vqf = _mm256_round_pd(_mm256_mul_pd(vx, v_inv),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256d in_rng = _mm256_cmp_pd(_mm256_and_pd(vqf, v_absm), v_lim, _CMP_LT_OQ);
        __m256i vqi = axiom_avx2_f64_to_i64_51(vqf);
        __m256d vqfd = axiom_avx2_i64_to_f64_51(vqi);
        __m256d vrec = is_dec ? _mm256_div_pd(vqfd, v_fwd) : _mm256_mul_pd(vqfd, v_fwd);
        __m256i eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(vrec), _mm256_castpd_si256(vx));
        int mask = _mm256_movemask_pd(_mm256_and_pd(in_rng, _mm256_castsi256_pd(eq)));
        if (mask == 0xF) {
            _mm256_storeu_si256((__m256i *)(q_out + i), vqi);
            _mm256_storeu_si256((__m256i *)(recon_out + i), _mm256_castpd_si256(vrec));
            continue;
        }
        for (size_t k = 0; k < 4; k++) {
            double v = x[i + k];
            uint64_t uv = f64_to_u64(v);
            if (uv == (1ULL << 63)) { q_out[i + k] = 0; recon_out[i + k] = 0ULL; continue; }
            double qf = rint(v * inv_step);
            if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0) {
                q_out[i + k] = 0; recon_out[i + k] = 0ULL;
                if (uv != 0ULL) n_exc++;
                continue;
            }
            int64_t q = (int64_t)qf;
            double rec = is_dec ? ((double)q / fwd_step) : ((double)q * fwd_step);
            uint64_t ur = f64_to_u64(rec);
            if (ur != uv) {
                int found = 0;
                for (int dk = -1; dk <= 1; dk += 2) {
                    double r2 = is_dec ? ((double)(q + dk) / fwd_step) : ((double)(q + dk) * fwd_step);
                    uint64_t u2 = f64_to_u64(r2);
                    if (u2 == uv) { q += dk; ur = u2; found = 1; break; }
                }
                if (!found) n_exc++;
            }
            q_out[i + k] = q;
            recon_out[i + k] = ur;
        }
    }
#endif
    for (; i < n; i++) {
        double v = x[i];
        uint64_t uv = f64_to_u64(v);
        if (uv == (1ULL << 63)) { q_out[i] = 0; recon_out[i] = 0ULL; continue; }
        double qf = rint(v * inv_step);
        if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0) {
            q_out[i] = 0; recon_out[i] = 0ULL;
            if (uv != 0ULL) n_exc++;
            continue;
        }
        int64_t q = (int64_t)qf;
        double rec = is_dec ? ((double)q / fwd_step) : ((double)q * fwd_step);
        uint64_t ur = f64_to_u64(rec);
        if (ur != uv) {
            int found = 0;
            for (int dk = -1; dk <= 1; dk += 2) {
                double r2 = is_dec ? ((double)(q + dk) / fwd_step) : ((double)(q + dk) * fwd_step);
                uint64_t u2 = f64_to_u64(r2);
                if (u2 == uv) { q += dk; ur = u2; found = 1; break; }
            }
            if (!found) n_exc++;
        }
        q_out[i] = q;
        recon_out[i] = ur;
    }
    return n_exc;
}

/* NEON fast-path reconstruction for zero-anchor exact decimal/dyadic lattices! */
static inline void simd_reconstruct_zero_anchor(const int64_t *q, double *x, size_t n,
                                                uint8_t kind, int8_t exp) {
    double fwd_step = (kind == LAT_DEC) ? pow10_pos((int)exp) : pow2_signed(-(int)exp);
    int is_dec = (kind == LAT_DEC);
    size_t i = 0;
#if AXIOM_HAS_NEON
    float64x2_t v_fwd = vdupq_n_f64(fwd_step);
    for (; i + 4 <= n; i += 4) {
        float64x2_t q0 = vcvtq_f64_s64(vld1q_s64(q + i));
        float64x2_t q1 = vcvtq_f64_s64(vld1q_s64(q + i + 2));
        if (is_dec) {
            vst1q_f64(x + i,     vdivq_f64(q0, v_fwd));
            vst1q_f64(x + i + 2, vdivq_f64(q1, v_fwd));
        } else {
            vst1q_f64(x + i,     vmulq_f64(q0, v_fwd));
            vst1q_f64(x + i + 2, vmulq_f64(q1, v_fwd));
        }
    }
#elif AXIOM_HAS_AVX2
    const __m256d v_fwd = _mm256_set1_pd(fwd_step);
    const __m256i v_lim = _mm256_set1_epi64x(2251799813685247LL); /* 2^51 - 1 */
    const __m256i v_neg_lim = _mm256_set1_epi64x(-2251799813685247LL);
    for (; i + 4 <= n; i += 4) {
        __m256i qi = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i hi = _mm256_cmpgt_epi64(qi, v_lim);
        __m256i lo = _mm256_cmpgt_epi64(v_neg_lim, qi);
        if (_mm256_testz_si256(_mm256_or_si256(hi, lo), _mm256_set1_epi64x(-1LL))) {
            __m256d qd = axiom_avx2_i64_to_f64_51(qi);
            __m256d res = is_dec ? _mm256_div_pd(qd, v_fwd) : _mm256_mul_pd(qd, v_fwd);
            _mm256_storeu_pd(x + i, res);
        } else {
            for (size_t k = 0; k < 4; k++) {
                x[i + k] = is_dec ? ((double)q[i + k] / fwd_step) : ((double)q[i + k] * fwd_step);
            }
        }
    }
#endif
    for (; i < n; i++) {
        x[i] = is_dec ? ((double)q[i] / fwd_step) : ((double)q[i] * fwd_step);
    }
}

#endif /* AXIOM_SIMD_H */
