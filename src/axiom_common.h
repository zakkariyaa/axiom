/*
 * axiom_common.h -- Deterministic IEEE-754 binary64 primitives, buffer,
 * XXH64 checksum, and reusable Zstd context management for Axiom.
 *
 * Strictly disables FP contraction so every float64 operation is bit-identical
 * between encoder and decoder on every IEEE-754 platform.
 */
#ifndef AXIOM_COMMON_H
#define AXIOM_COMMON_H

#pragma STDC FP_CONTRACT OFF

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <zstd.h>

#define AXIOM_MAGIC_0 'A'
#define AXIOM_MAGIC_1 'X'
#define AXIOM_MAGIC_2 'M'
#define AXIOM_MAGIC_3 '1'
#define AXIOM_VERSION 1

#define AXIOM_MAX_ELEMS ((uint64_t)1 << 28)
#define AXIOM_HEADER_SIZE 16
#define AXIOM_TRAILER_SIZE 8

/* Pipeline IDs */
#define PIPE_RAW            0
#define PIPE_LATTICE_GLOBAL 1
#define PIPE_LATTICE_COL    2
#define PIPE_LATTICE_ROW    3
#define PIPE_FLOAT_PRED     4
#define PIPE_DUAL_ULP       5
#define PIPE_FLOAT32        6
#define PIPE_CHUNKED        7
#define PIPE_ND             8

/* N-D / multi-dtype constants */
#define AXIOM_MAX_NDIM 8
#define AXIOM_DTYPE_F64 0
#define AXIOM_DTYPE_F32 1
#define AXIOM_DTYPE_I64 2
#define AXIOM_DTYPE_U64 3
#define AXIOM_DTYPE_I32 4
#define AXIOM_DTYPE_U32 5
#define AXIOM_DTYPE_I16 6
#define AXIOM_DTYPE_U16 7
#define AXIOM_DTYPE_I8  8
#define AXIOM_DTYPE_U8  9
#define AXIOM_DTYPE_MAX 9

static inline size_t axiom_dtype_size(uint8_t dt) {
    static const uint8_t sz[10] = { 8, 4, 8, 8, 4, 4, 2, 2, 1, 1 };
    return (dt <= AXIOM_DTYPE_MAX) ? (size_t)sz[dt] : 0;
}

static inline uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline uint32_t ordered_u32(uint32_t u) {
    return (u & (1U << 31)) ? ~u : (u ^ (1U << 31));
}

static inline uint32_t unordered_u32(uint32_t o) {
    return (o & (1U << 31)) ? (o ^ (1U << 31)) : ~o;
}

static inline int is_nonfin_u64(uint64_t u) {
    return (u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL;
}

static inline int is_nonfin_u32(uint32_t u) {
    return (u & 0x7F800000U) == 0x7F800000U;
}

/* Speed/quality modes */
#define AXIOM_MODE_FAST     0
#define AXIOM_MODE_BALANCED 1
#define AXIOM_MODE_MAX      2
#define AXIOM_MODE_ULTRA    3

/* Residual entropy modes */
#define RMODE_ZERO      0
#define RMODE_SGRZ      1
#define RMODE_TBPS      2
#define RMODE_TBPS_DIFF 3
#define RMODE_DICT      4
#define RMODE_SGRZ_RANS 5
#define RMODE_RANS1     6
#define RMODE_BIN_RANS  7
#define RMODE_SIMD_BP   8

/* Lattice kinds */
#define LAT_RAW        0
#define LAT_DEC        1  /* x = anchor + double(q) / 10^d (d in 0..17) */
#define LAT_DYADIC     2  /* x = anchor + ldexp(double(q), -b) (b in -20..52) */
#define LAT_DEC_MUL    3  /* x = anchor + double(q) * 10^d (d in 1..15) */
#define LAT_STEP       4  /* x = anchor + double(q) * step (exact f64 step) */

/* Strict IEEE-754 non-FMA bit-cast & bit ops */
static inline uint64_t f64_to_u64(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

static inline double u64_to_f64(uint64_t u) {
    double x;
    memcpy(&x, &u, 8);
    return x;
}

static inline uint64_t ordered_u64(uint64_t u) {
    return (u & (1ULL << 63)) ? ~u : (u ^ (1ULL << 63));
}

static inline uint64_t unordered_u64(uint64_t o) {
    return (o & (1ULL << 63)) ? (o ^ (1ULL << 63)) : ~o;
}

static inline uint64_t zigzag_u64(uint64_t u) {
    return (u << 1) ^ (uint64_t)(-(int64_t)(u >> 63));
}

static inline uint64_t unzigzag_u64(uint64_t z) {
    return (z >> 1) ^ (uint64_t)(-(int64_t)(z & 1ULL));
}

static inline int bitlen64(uint64_t z) {
    return z ? (64 - __builtin_clzll(z)) : 0;
}

static inline int ctz64(uint64_t z) {
    return z ? __builtin_ctzll(z) : 64;
}

static inline double pow10_pos(int d) {
    static const double tab[23] = {
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
        1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
        1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
    };
    return (d >= 0 && d <= 22) ? tab[d] : pow(10.0, (double)d);
}

static inline uint64_t pow10_u64(int d) {
    static const uint64_t tab[19] = {
        1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL,
        1000000ULL, 10000000ULL, 100000000ULL, 1000000000ULL,
        10000000000ULL, 100000000000ULL, 1000000000000ULL,
        10000000000000ULL, 100000000000000ULL, 1000000000000000ULL,
        10000000000000000ULL, 100000000000000000ULL, 1000000000000000000ULL
    };
    return (d >= 0 && d <= 18) ? tab[d] : 1ULL;
}

static inline double pow2_signed(int b) {
    /* Exact IEEE-754 power of 2: 2.0^b for b in [-1022, 1023] */
    uint64_t bits = (uint64_t)(b + 1023) << 52;
    return u64_to_f64(bits);
}

/* Strictly non-FMA reconstruction from lattice integer q */
static inline double lattice_reconstruct(int64_t q, uint8_t kind, int8_t exp,
                                         double anchor, double step) {
    double qd = (double)q;
    double val;
    if (kind == LAT_DEC) {
        val = qd / pow10_pos((int)exp);
    } else if (kind == LAT_DYADIC) {
        val = qd * pow2_signed(-(int)exp);
    } else if (kind == LAT_DEC_MUL) {
        val = qd * pow10_pos((int)exp);
    } else {
        val = qd * step;
    }
    return (f64_to_u64(anchor) == 0ULL) ? val : (anchor + val);
}

/* Little-endian serialization helpers */
static inline void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
}
static inline void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
    p[3] = (uint8_t)((v >> 24) & 0xFF);
}
static inline void put_u64(uint8_t *p, uint64_t v) {
    memcpy(p, &v, 8);
}
static inline uint16_t get_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t get_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* Growable byte buffer */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} AxBuf;

static inline void buf_init(AxBuf *b, size_t init_cap) {
    b->len = 0;
    b->cap = init_cap > 64 ? init_cap : 64;
    b->data = (uint8_t *)malloc(b->cap);
}

static inline void buf_free(AxBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static inline int buf_reserve(AxBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 64;
    while (ncap < b->len + extra) {
        if (ncap > ((size_t)1 << 33)) return -1;
        ncap *= 2;
    }
    uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
    if (!nd) return -1;
    b->data = nd;
    b->cap = ncap;
    return 0;
}

static inline int buf_push(AxBuf *b, const void *src, size_t n) {
    if (n == 0) return 0;
    if (buf_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static inline int buf_push_u8(AxBuf *b, uint8_t v) {
    if (buf_reserve(b, 1) != 0) return -1;
    b->data[b->len++] = v;
    return 0;
}

static inline int buf_push_u32(AxBuf *b, uint32_t v) {
    uint8_t tmp[4];
    put_u32(tmp, v);
    return buf_push(b, tmp, 4);
}

static inline int buf_push_u64(AxBuf *b, uint64_t v) {
    uint8_t tmp[8];
    put_u64(tmp, v);
    return buf_push(b, tmp, 8);
}

static inline int buf_push_varint(AxBuf *b, uint64_t v) {
    uint8_t tmp[10];
    size_t k = 0;
    while (v >= 0x80ULL) {
        tmp[k++] = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        v >>= 7;
    }
    tmp[k++] = (uint8_t)v;
    return buf_push(b, tmp, k);
}

static inline int read_varint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    unsigned sh = 0;
    size_t p = *pos;
    while (1) {
        if (p >= len) return -1;
        uint8_t c = buf[p++];
        if (sh == 63 && (c & 0xFE)) return -1;
        v |= (uint64_t)(c & 0x7F) << sh;
        if (!(c & 0x80)) {
            *pos = p;
            *out = v;
            return 0;
        }
        sh += 7;
        if (sh > 63) return -1;
    }
}

/* Fast XXH64 checksum (standard specification, ~12 GB/s on M1 Pro) */
static inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t xxh64_round(uint64_t acc, uint64_t input) {
    acc += input * 14029467366897019727ULL;
    acc = rotl64(acc, 31);
    acc *= 11400714785074694791ULL;
    return acc;
}

static inline uint64_t xxh64_merge(uint64_t acc, uint64_t val) {
    val = xxh64_round(0, val);
    acc ^= val;
    acc = acc * 11400714785074694791ULL + 9650029242287828579ULL;
    return acc;
}

static uint64_t axiom_xxh64(const uint8_t *data, size_t len, uint64_t seed) {
    static const uint64_t P1 = 11400714785074694791ULL;
    static const uint64_t P2 = 14029467366897019727ULL;
    static const uint64_t P3 = 1609587929392839161ULL;
    static const uint64_t P4 = 9650029242287828579ULL;
    static const uint64_t P5 = 2870177450012600261ULL;
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    uint64_t h64;

    if (len >= 32) {
        const uint8_t *limit = end - 32;
        uint64_t v1 = seed + P1 + P2;
        uint64_t v2 = seed + P2;
        uint64_t v3 = seed + 0;
        uint64_t v4 = seed - P1;
        do {
            v1 = xxh64_round(v1, get_u64(p));      p += 8;
            v2 = xxh64_round(v2, get_u64(p));      p += 8;
            v3 = xxh64_round(v3, get_u64(p));      p += 8;
            v4 = xxh64_round(v4, get_u64(p));      p += 8;
        } while (p <= limit);
        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h64 = xxh64_merge(h64, v1);
        h64 = xxh64_merge(h64, v2);
        h64 = xxh64_merge(h64, v3);
        h64 = xxh64_merge(h64, v4);
    } else {
        h64 = seed + P5;
    }
    h64 += (uint64_t)len;
    while (p + 8 <= end) {
        uint64_t k1 = xxh64_round(0, get_u64(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= (uint64_t)get_u32(p) * P1;
        h64 = rotl64(h64, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h64 ^= (uint64_t)(*p++) * P5;
        h64 = rotl64(h64, 11) * P1;
    }
    h64 ^= h64 >> 33;
    h64 *= P2;
    h64 ^= h64 >> 29;
    h64 *= P3;
    h64 ^= h64 >> 32;
    return h64;
}

/* Thread-local reusable Zstd contexts (zero malloc overhead across calls) */
static _Thread_local ZSTD_CCtx *g_cctx = NULL;
static _Thread_local ZSTD_DCtx *g_dctx = NULL;

static inline ZSTD_CCtx *get_cctx(void) {
    if (!g_cctx) g_cctx = ZSTD_createCCtx();
    return g_cctx;
}

static inline ZSTD_DCtx *get_dctx(void) {
    if (!g_dctx) g_dctx = ZSTD_createDCtx();
    return g_dctx;
}

static inline int zstd_comp_into(AxBuf *dst, const void *src, size_t src_len, int level) {
    size_t bound = ZSTD_compressBound(src_len);
    if (buf_reserve(dst, bound) != 0) return -1;
    size_t res = ZSTD_compressCCtx(get_cctx(), dst->data + dst->len, bound,
                                   src, src_len, level);
    if (ZSTD_isError(res)) return -1;
    dst->len += res;
    return 0;
}

static inline int zstd_decomp_exact(void *dst, size_t expected_len,
                                    const void *src, size_t src_len) {
    if (expected_len == 0) return (src_len == 0) ? 0 : -1;
    if (src_len == 0) return -1;
    unsigned long long fcs = ZSTD_getFrameContentSize(src, src_len);
    if (fcs != ZSTD_CONTENTSIZE_UNKNOWN && fcs != ZSTD_CONTENTSIZE_ERROR) {
        if (fcs != (unsigned long long)expected_len) return -1;
    }
    size_t res = ZSTD_decompressDCtx(get_dctx(), dst, expected_len, src, src_len);
    if (ZSTD_isError(res) || res != expected_len) return -1;
    return 0;
}

static inline int zstd_decomp_bounded(AxBuf *dst, size_t max_len,
                                      const void *src, size_t src_len) {
    if (src_len == 0) {
        dst->len = 0;
        return 0;
    }
    unsigned long long fcs = ZSTD_getFrameContentSize(src, src_len);
    if (fcs == ZSTD_CONTENTSIZE_ERROR || fcs == ZSTD_CONTENTSIZE_UNKNOWN) return -1;
    if (fcs > (unsigned long long)max_len) return -1;
    size_t out_len = (size_t)fcs;
    dst->len = 0;
    if (buf_reserve(dst, out_len > 0 ? out_len : 1) != 0) return -1;
    size_t res = ZSTD_decompressDCtx(get_dctx(), dst->data, out_len, src, src_len);
    if (ZSTD_isError(res) || res != out_len) return -1;
    dst->len = out_len;
    return 0;
}

#endif /* AXIOM_COMMON_H */
