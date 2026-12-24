/*
 * axiom_nd.h -- Universal N-D (1-D..8-D), Multi-Dtype (f64/f32/i64/u64/i32/u32/
 *              i16/u16/i8/u8), and Bit-Exact NaN/Inf Engine for Axiom.
 *
 * Included at the end of axiom_core.c so it shares all SIMD, rANS, Zstd,
 * 15-predictor integer manifold, and core 2-D float64 pipelines directly.
 */
#ifndef AXIOM_ND_H
#define AXIOM_ND_H

#include "axiom_pred3d.h"

#define ND_MODE_F64_CORE   0
#define ND_MODE_INT_NATIVE 1
#define ND_MODE_F32_NATIVE 2

#define NONFIN_NONE        0
#define NONFIN_ALL_CONST   1
#define NONFIN_ALL_RAW     2
#define NONFIN_MIX_CONST   3
#define NONFIN_MIX_RAW     4

/* ---- Shape validation & 2-D folding helpers ---- */
static int nd_validate_shape(uint8_t dtype, uint8_t ndim, const uint32_t *dims,
                             uint32_t *out_total) {
    if (dtype > AXIOM_DTYPE_MAX || ndim == 0 || ndim > AXIOM_MAX_NDIM || !dims) return -1;
    uint64_t prod = 1;
    for (uint8_t k = 0; k < ndim; k++) {
        if (dims[k] == 0) return -1;
        if (prod > AXIOM_MAX_ELEMS / (uint64_t)dims[k]) return -1;
        prod *= (uint64_t)dims[k];
    }
    if (prod == 0 || prod > AXIOM_MAX_ELEMS) return -1;
    *out_total = (uint32_t)prod;
    return 0;
}

static void nd_fold_dims(uint8_t ndim, const uint32_t *dims, uint32_t total,
                         uint8_t view_axis, uint32_t *out_rows, uint32_t *out_cols) {
    if (ndim == 1) {
        *out_rows = total;
        *out_cols = 1;
    } else if (ndim == 2) {
        *out_rows = dims[0];
        *out_cols = dims[1];
    } else if (view_axis == 1) {
        *out_cols = dims[ndim - 1];
        *out_rows = total / (*out_cols);
    } else {
        *out_rows = dims[0];
        *out_cols = total / (*out_rows);
    }
}

/* ---- Generic byte-shuffle fallback for arbitrary element width (1, 2, 4, 8) ---- */
static int nd_encode_raw_bshuf(AxBuf *out, const uint8_t *raw, size_t n, size_t esz, int zlvl) {
    size_t raw_bytes = n * esz;
    AxBuf z_raw, z_shuf;
    buf_init(&z_raw, raw_bytes / 2 + 64);
    if (zstd_comp_into(&z_raw, raw, raw_bytes, zlvl) != 0) {
        buf_free(&z_raw);
        return -1;
    }
    int use_shuf = 0;
    buf_init(&z_shuf, 64);
    if (esz > 1) {
        uint8_t *shuf = (uint8_t *)malloc(raw_bytes);
        if (shuf) {
            for (size_t b = 0; b < esz; b++) {
                uint8_t *dst_b = shuf + b * n;
                for (size_t i = 0; i < n; i++) dst_b[i] = raw[i * esz + b];
            }
            if (zstd_comp_into(&z_shuf, shuf, raw_bytes, zlvl) == 0 && z_shuf.len < z_raw.len) {
                use_shuf = 1;
            }
            free(shuf);
        }
    }
    const AxBuf *best = use_shuf ? &z_shuf : &z_raw;
    if (best->len + 1 >= raw_bytes) {
        /* Uncompressed passthrough */
        buf_push_u8(out, 0);
        buf_push(out, raw, raw_bytes);
    } else {
        buf_push_u8(out, use_shuf ? 2 : 1);
        buf_push_varint(out, best->len);
        buf_push(out, best->data, best->len);
    }
    buf_free(&z_raw);
    buf_free(&z_shuf);
    return 0;
}

static int nd_decode_raw_bshuf(uint8_t *dst, size_t n, size_t esz,
                               const uint8_t *src, size_t slen, size_t *consumed) {
    if (slen < 1) return -1;
    size_t raw_bytes = n * esz;
    uint8_t rm = src[0];
    size_t pos = 1;
    if (rm == 0) {
        if (pos + raw_bytes > slen) return -1;
        memcpy(dst, src + pos, raw_bytes);
        pos += raw_bytes;
    } else if (rm == 1 || rm == 2) {
        uint64_t clen = 0;
        if (read_varint(src, slen, &pos, &clen) != 0) return -1;
        if (clen > slen - pos) return -1;
        if (rm == 1 || esz == 1) {
            if (zstd_decomp_exact(dst, raw_bytes, src + pos, (size_t)clen) != 0) return -1;
        } else {
            uint8_t *shuf = (uint8_t *)malloc(raw_bytes);
            if (!shuf) return -1;
            int rc = zstd_decomp_exact(shuf, raw_bytes, src + pos, (size_t)clen);
            if (rc == 0) {
                for (size_t b = 0; b < esz; b++) {
                    const uint8_t *sb = shuf + b * n;
                    for (size_t i = 0; i < n; i++) dst[i * esz + b] = sb[i];
                }
            }
            free(shuf);
            if (rc != 0) return -1;
        }
        pos += (size_t)clen;
    } else {
        return -1;
    }
    *consumed = pos;
    return 0;
}

/* ---- Bit-exact Non-Finite (NaN/Inf) strip, vertical-hold inpaint, & restore ---- */
static int encode_nonfin_f64(AxBuf *out, const double *src, uint32_t rows, uint32_t cols,
                             int zlvl, double **out_clean, uint8_t *out_nf_kind) {
    size_t n = (size_t)rows * (size_t)cols;
    size_t n_nf = 0;
    uint64_t first_word = 0;
    int same_word = 1;
    for (size_t i = 0; i < n; i++) {
        uint64_t u = f64_to_u64(src[i]);
        if (is_nonfin_u64(u)) {
            if (n_nf == 0) first_word = u;
            else if (u != first_word) same_word = 0;
            n_nf++;
        }
    }
    if (n_nf == 0) {
        *out_nf_kind = NONFIN_NONE;
        *out_clean = NULL;
        return buf_push_u8(out, NONFIN_NONE);
    }
    if (n_nf == n) {
        *out_clean = NULL;
        if (same_word) {
            *out_nf_kind = NONFIN_ALL_CONST;
            buf_push_u8(out, NONFIN_ALL_CONST);
            return buf_push_u64(out, first_word);
        } else {
            *out_nf_kind = NONFIN_ALL_RAW;
            buf_push_u8(out, NONFIN_ALL_RAW);
            return nd_encode_raw_bshuf(out, (const uint8_t *)src, n, 8, zlvl);
        }
    }

    /* Mixed finite + non-finite: build bitmask + vertical-hold inpainted clean buffer */
    size_t mbytes = (n + 7) >> 3;
    uint8_t *mask = (uint8_t *)calloc(mbytes, 1);
    uint64_t *nf_words = same_word ? NULL : (uint64_t *)malloc(n_nf * 8);
    double *clean = (double *)malloc(n * sizeof(double));
    if (!mask || (!same_word && !nf_words) || !clean) {
        free(mask); free(nf_words); free(clean);
        return -1;
    }

    size_t nf_idx = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t u = f64_to_u64(src[i]);
        if (is_nonfin_u64(u)) {
            mask[i >> 3] |= (uint8_t)(1U << (i & 7));
            if (nf_words) nf_words[nf_idx++] = u;
        }
    }

    /* Vertical-hold inpainting (preserves column lattice purity & gives T1==0 at NaNs!) */
    if (rows == 1) {
        double fill = 0.0;
        for (uint32_t j = 0; j < cols; j++) {
            if (!is_nonfin_u64(f64_to_u64(src[j]))) { fill = src[j]; break; }
        }
        for (uint32_t j = 0; j < cols; j++) {
            if (!is_nonfin_u64(f64_to_u64(src[j]))) fill = src[j];
            clean[j] = fill;
        }
    } else {
        for (uint32_t j = 0; j < cols; j++) {
            double fill = 0.0;
            for (uint32_t i = 0; i < rows; i++) {
                double v = src[(size_t)i * cols + j];
                if (!is_nonfin_u64(f64_to_u64(v))) { fill = v; break; }
            }
            for (uint32_t i = 0; i < rows; i++) {
                size_t idx = (size_t)i * cols + j;
                double v = src[idx];
                if (!is_nonfin_u64(f64_to_u64(v))) fill = v;
                clean[idx] = fill;
            }
        }
    }

    AxBuf zmask;
    buf_init(&zmask, mbytes / 2 + 64);
    int rc = zstd_comp_into(&zmask, mask, mbytes, zlvl);
    free(mask);
    if (rc != 0) {
        buf_free(&zmask); free(nf_words); free(clean);
        return -1;
    }

    if (same_word) {
        *out_nf_kind = NONFIN_MIX_CONST;
        buf_push_u8(out, NONFIN_MIX_CONST);
        buf_push_u64(out, first_word);
        buf_push_varint(out, zmask.len);
        buf_push(out, zmask.data, zmask.len);
    } else {
        *out_nf_kind = NONFIN_MIX_RAW;
        buf_push_u8(out, NONFIN_MIX_RAW);
        buf_push_varint(out, n_nf);
        buf_push_varint(out, zmask.len);
        buf_push(out, zmask.data, zmask.len);
        rc = nd_encode_raw_bshuf(out, (const uint8_t *)nf_words, n_nf, 8, zlvl);
        free(nf_words);
    }
    buf_free(&zmask);
    if (rc != 0) { free(clean); return -1; }
    *out_clean = clean;
    return 0;
}

static int encode_nonfin_f32(AxBuf *out, const float *src, uint32_t rows, uint32_t cols,
                             int zlvl, float **out_clean, uint8_t *out_nf_kind) {
    size_t n = (size_t)rows * (size_t)cols;
    size_t n_nf = 0;
    uint32_t first_word = 0;
    int same_word = 1;
    for (size_t i = 0; i < n; i++) {
        uint32_t u = f32_to_u32(src[i]);
        if (is_nonfin_u32(u)) {
            if (n_nf == 0) first_word = u;
            else if (u != first_word) same_word = 0;
            n_nf++;
        }
    }
    if (n_nf == 0) {
        *out_nf_kind = NONFIN_NONE;
        *out_clean = NULL;
        return buf_push_u8(out, NONFIN_NONE);
    }
    if (n_nf == n) {
        *out_clean = NULL;
        if (same_word) {
            *out_nf_kind = NONFIN_ALL_CONST;
            buf_push_u8(out, NONFIN_ALL_CONST);
            return buf_push_u32(out, first_word);
        } else {
            *out_nf_kind = NONFIN_ALL_RAW;
            buf_push_u8(out, NONFIN_ALL_RAW);
            return nd_encode_raw_bshuf(out, (const uint8_t *)src, n, 4, zlvl);
        }
    }

    size_t mbytes = (n + 7) >> 3;
    uint8_t *mask = (uint8_t *)calloc(mbytes, 1);
    uint32_t *nf_words = same_word ? NULL : (uint32_t *)malloc(n_nf * 4);
    float *clean = (float *)malloc(n * sizeof(float));
    if (!mask || (!same_word && !nf_words) || !clean) {
        free(mask); free(nf_words); free(clean);
        return -1;
    }

    size_t nf_idx = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t u = f32_to_u32(src[i]);
        if (is_nonfin_u32(u)) {
            mask[i >> 3] |= (uint8_t)(1U << (i & 7));
            if (nf_words) nf_words[nf_idx++] = u;
        }
    }

    if (rows == 1) {
        float fill = 0.0f;
        for (uint32_t j = 0; j < cols; j++) {
            if (!is_nonfin_u32(f32_to_u32(src[j]))) { fill = src[j]; break; }
        }
        for (uint32_t j = 0; j < cols; j++) {
            if (!is_nonfin_u32(f32_to_u32(src[j]))) fill = src[j];
            clean[j] = fill;
        }
    } else {
        for (uint32_t j = 0; j < cols; j++) {
            float fill = 0.0f;
            for (uint32_t i = 0; i < rows; i++) {
                float v = src[(size_t)i * cols + j];
                if (!is_nonfin_u32(f32_to_u32(v))) { fill = v; break; }
            }
            for (uint32_t i = 0; i < rows; i++) {
                size_t idx = (size_t)i * cols + j;
                float v = src[idx];
                if (!is_nonfin_u32(f32_to_u32(v))) fill = v;
                clean[idx] = fill;
            }
        }
    }

    AxBuf zmask;
    buf_init(&zmask, mbytes / 2 + 64);
    int rc = zstd_comp_into(&zmask, mask, mbytes, zlvl);
    free(mask);
    if (rc != 0) {
        buf_free(&zmask); free(nf_words); free(clean);
        return -1;
    }

    if (same_word) {
        *out_nf_kind = NONFIN_MIX_CONST;
        buf_push_u8(out, NONFIN_MIX_CONST);
        buf_push_u32(out, first_word);
        buf_push_varint(out, zmask.len);
        buf_push(out, zmask.data, zmask.len);
    } else {
        *out_nf_kind = NONFIN_MIX_RAW;
        buf_push_u8(out, NONFIN_MIX_RAW);
        buf_push_varint(out, n_nf);
        buf_push_varint(out, zmask.len);
        buf_push(out, zmask.data, zmask.len);
        rc = nd_encode_raw_bshuf(out, (const uint8_t *)nf_words, n_nf, 4, zlvl);
        free(nf_words);
    }
    buf_free(&zmask);
    if (rc != 0) { free(clean); return -1; }
    *out_clean = clean;
    return 0;
}

typedef struct {
    uint8_t nf_kind;
    uint64_t const_word;
    uint8_t *mask;
    uint8_t *nf_words; /* uint64_t* for esz==8, uint32_t* for esz==4 */
    size_t n_nf;
} NonFinState;

static void nonfin_state_free(NonFinState *st) {
    free(st->mask);
    free(st->nf_words);
    st->mask = NULL;
    st->nf_words = NULL;
}

static int parse_nonfin_section(NonFinState *st, size_t n, size_t esz,
                                const uint8_t *src, size_t slen, size_t *consumed,
                                void *dst_if_all) {
    memset(st, 0, sizeof(*st));
    if (slen < 1) return -1;
    uint8_t k = src[0];
    size_t pos = 1;
    st->nf_kind = k;

    if (k == NONFIN_NONE) {
        *consumed = pos;
        return 0;
    }
    if (k == NONFIN_ALL_CONST) {
        if (pos + esz > slen) return -1;
        if (esz == 8) {
            uint64_t w = get_u64(src + pos);
            uint64_t *d = (uint64_t *)dst_if_all;
            for (size_t i = 0; i < n; i++) d[i] = w;
        } else {
            uint32_t w = get_u32(src + pos);
            uint32_t *d = (uint32_t *)dst_if_all;
            for (size_t i = 0; i < n; i++) d[i] = w;
        }
        pos += esz;
        *consumed = pos;
        return 0;
    }
    if (k == NONFIN_ALL_RAW) {
        size_t c = 0;
        if (nd_decode_raw_bshuf((uint8_t *)dst_if_all, n, esz, src + pos, slen - pos, &c) != 0)
            return -1;
        *consumed = pos + c;
        return 0;
    }
    if (k == NONFIN_MIX_CONST || k == NONFIN_MIX_RAW) {
        size_t mbytes = (n + 7) >> 3;
        if (k == NONFIN_MIX_CONST) {
            if (pos + esz > slen) return -1;
            st->const_word = (esz == 8) ? get_u64(src + pos) : (uint64_t)get_u32(src + pos);
            pos += esz;
        } else {
            uint64_t nnf = 0;
            if (read_varint(src, slen, &pos, &nnf) != 0) return -1;
            if (nnf == 0 || nnf > n) return -1;
            st->n_nf = (size_t)nnf;
        }
        uint64_t mclen = 0;
        if (read_varint(src, slen, &pos, &mclen) != 0 || mclen > slen - pos) return -1;
        st->mask = (uint8_t *)malloc(mbytes);
        if (!st->mask) return -1;
        if (zstd_decomp_exact(st->mask, mbytes, src + pos, (size_t)mclen) != 0) {
            nonfin_state_free(st);
            return -1;
        }
        pos += (size_t)mclen;
        if (k == NONFIN_MIX_RAW) {
            /* Verify popcount of mask equals n_nf */
            size_t pop = 0;
            for (size_t i = 0; i < n; i++) pop += (st->mask[i >> 3] >> (i & 7)) & 1U;
            if (pop != st->n_nf) { nonfin_state_free(st); return -1; }
            st->nf_words = (uint8_t *)malloc(st->n_nf * esz);
            if (!st->nf_words) { nonfin_state_free(st); return -1; }
            size_t c = 0;
            if (nd_decode_raw_bshuf(st->nf_words, st->n_nf, esz, src + pos, slen - pos, &c) != 0) {
                nonfin_state_free(st);
                return -1;
            }
            pos += c;
        }
        *consumed = pos;
        return 0;
    }
    return -1;
}

static void apply_nonfin_overlay(void *dst, size_t n, size_t esz, const NonFinState *st) {
    if (st->nf_kind != NONFIN_MIX_CONST && st->nf_kind != NONFIN_MIX_RAW) return;
    if (esz == 8) {
        uint64_t *d = (uint64_t *)dst;
        if (st->nf_kind == NONFIN_MIX_CONST) {
            uint64_t w = st->const_word;
            for (size_t i = 0; i < n; i++) {
                if ((st->mask[i >> 3] >> (i & 7)) & 1U) d[i] = w;
            }
        } else {
            const uint64_t *ws = (const uint64_t *)st->nf_words;
            size_t k = 0;
            for (size_t i = 0; i < n; i++) {
                if ((st->mask[i >> 3] >> (i & 7)) & 1U) d[i] = ws[k++];
            }
        }
    } else {
        uint32_t *d = (uint32_t *)dst;
        if (st->nf_kind == NONFIN_MIX_CONST) {
            uint32_t w = (uint32_t)st->const_word;
            for (size_t i = 0; i < n; i++) {
                if ((st->mask[i >> 3] >> (i & 7)) & 1U) d[i] = w;
            }
        } else {
            const uint32_t *ws = (const uint32_t *)st->nf_words;
            size_t k = 0;
            for (size_t i = 0; i < n; i++) {
                if ((st->mask[i >> 3] >> (i & 7)) & 1U) d[i] = ws[k++];
            }
        }
    }
}

/* ---- Native Integer 2-D Block Encoder / Decoder (shared with F32 ordered_u32!) ---- */
static void load_int_to_i64(const void *src, uint8_t dtype, size_t n, int64_t *q) {
    switch (dtype) {
        case AXIOM_DTYPE_I64: memcpy(q, src, n * 8); break;
        case AXIOM_DTYPE_U64: memcpy(q, src, n * 8); break;
        case AXIOM_DTYPE_I32: { const int32_t *s = (const int32_t *)src; for (size_t i = 0; i < n; i++) q[i] = (int64_t)s[i]; break; }
        case AXIOM_DTYPE_U32: { const uint32_t *s = (const uint32_t *)src; for (size_t i = 0; i < n; i++) q[i] = (int64_t)s[i]; break; }
        case AXIOM_DTYPE_I16: { const int16_t *s = (const int16_t *)src; for (size_t i = 0; i < n; i++) q[i] = (int64_t)s[i]; break; }
        case AXIOM_DTYPE_U16: { const uint16_t *s = (const uint16_t *)src; for (size_t i = 0; i < n; i++) q[i] = (int64_t)s[i]; break; }
        case AXIOM_DTYPE_I8:  { const int8_t *s = (const int8_t *)src; for (size_t i = 0; i < n; i++) q[i] = (int64_t)s[i]; break; }
        case AXIOM_DTYPE_U8:  { const uint8_t *s = (const uint8_t *)src; for (size_t i = 0; i < n; i++) q[i] = (int64_t)s[i]; break; }
        case AXIOM_DTYPE_F32: {
            const float *s = (const float *)src;
            for (size_t i = 0; i < n; i++) q[i] = (int64_t)(uint64_t)ordered_u32(f32_to_u32(s[i]));
            break;
        }
        default: break;
    }
}

static void store_i64_to_int(const int64_t *q, uint8_t dtype, size_t n, void *dst) {
    switch (dtype) {
        case AXIOM_DTYPE_I64: memcpy(dst, q, n * 8); break;
        case AXIOM_DTYPE_U64: memcpy(dst, q, n * 8); break;
        case AXIOM_DTYPE_I32: { int32_t *d = (int32_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (int32_t)q[i]; break; }
        case AXIOM_DTYPE_U32: { uint32_t *d = (uint32_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (uint32_t)q[i]; break; }
        case AXIOM_DTYPE_I16: { int16_t *d = (int16_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (int16_t)q[i]; break; }
        case AXIOM_DTYPE_U16: { uint16_t *d = (uint16_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (uint16_t)q[i]; break; }
        case AXIOM_DTYPE_I8:  { int8_t *d = (int8_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (int8_t)q[i]; break; }
        case AXIOM_DTYPE_U8:  { uint8_t *d = (uint8_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (uint8_t)q[i]; break; }
        case AXIOM_DTYPE_F32: {
            float *d = (float *)dst;
            for (size_t i = 0; i < n; i++) d[i] = u32_to_f32(unordered_u32((uint32_t)(uint64_t)q[i]));
            break;
        }
        default: break;
    }
}

/* Forward declarations for recursive quasi-divisor block codec */
static int nd_encode_i64_block_core(AxBuf *out, const int64_t *q, const void *raw_src,
                                    uint8_t dtype, uint32_t d0, uint32_t d1, uint32_t d2,
                                    int mode, int allow_qdiv);
static int nd_decode_i64_block_core(int64_t *q, void *raw_dst, uint8_t dtype,
                                    uint32_t d0, uint32_t d1, uint32_t d2,
                                    const uint8_t *src, size_t slen, int depth);

static int nd_encode_i64_block_core(AxBuf *out, const int64_t *q, const void *raw_src,
                                    uint8_t dtype, uint32_t d0, uint32_t d1, uint32_t d2,
                                    int mode, int allow_qdiv) {
    uint32_t rows = d0;
    uint32_t cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t n = (size_t)rows * (size_t)cols;
    size_t esz = axiom_dtype_size(dtype);
    int has_3d = (d2 >= 2 && d1 >= 2 && d0 >= 2);

    AxBuf best = {NULL, 0, 0};

    /* 1. Centered Quasi-Divisor (IntMult) decomposition (e.g. packed NetCDF ...0/...9!) */
    if (allow_qdiv) {
        uint64_t M = detect_quasidiv(q, n, dtype);
        if (M >= 2) {
            int64_t *kq = (int64_t *)malloc(n * sizeof(int64_t));
            uint64_t *r_zz = (uint64_t *)malloc(n * sizeof(uint64_t));
            if (kq && r_zz) {
                for (size_t i = 0; i < n; i++) {
                    int64_t kv = qdiv_quot(q[i], M);
                    kq[i] = kv;
                    int64_t rv = (int64_t)((__int128)q[i] - (__int128)M * (__int128)kv);
                    r_zz[i] = zigzag_u64((uint64_t)rv);
                }
                AxBuf qbuf;
                buf_init(&qbuf, n * esz / 3 + 128);
                buf_push_u8(&qbuf, 254); /* tag 254 = centered quasi-divisor */
                buf_push_varint(&qbuf, M);
                int qrc = encode_qdiv_rem(&qbuf, r_zz, n, mode);
                if (qrc == 0) {
                    qrc = nd_encode_i64_block_core(&qbuf, kq, NULL, AXIOM_DTYPE_I64,
                                                   d0, d1, d2, mode, 0);
                }
                if (qrc == 0) {
                    best = qbuf;
                } else {
                    buf_free(&qbuf);
                }
            }
            free(kq);
            free(r_zz);
            /* In FAST or BALANCED mode, commit immediately when quasi-divisor crushed it! */
            if (best.data && (AXIOM_IS_FAST(mode) ||
                              (mode == AXIOM_MODE_BALANCED && best.len * 10 < n * esz * 45 / 10))) {
                int rc = buf_push(out, best.data, best.len);
                buf_free(&best);
                return rc;
            }
        }
    }

    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *tr = NULL;
    if (!res) { buf_free(&best); return -1; }

    /* 2. Rank 2-D predictors and (when has_3d) 3-D spatiotemporal predictors */
    int16_t la = 0, lb = 1024, lc = 0;
    if (rows >= 2 && cols >= 2 && !AXIOM_IS_FAST(mode)) {
        fit_lift2d(q, rows, cols, &la, &lb, &lc);
    }
    int top2 = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 2 : 3);
    int cand2[4];
    int n2 = rank_int_predictors(q, rows, cols, la, lb, lc, cand2, top2);

    Lift3DParams lp3 = {0, 0, 0, 0, 2};
    int cand3[4];
    int n3 = 0;
    uint64_t score3 = ~0ULL;
    if (has_3d) {
        fit_lift3d(q, d0, d1, d2, mode, &lp3);
        int top3 = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 2 : 3);
        n3 = rank_pred3d(q, d0, d1, d2, &lp3, cand3, top3, &score3);
    }

    /* In FAST mode with 3-D, compare analytical bit-score of best 2-D vs best 3-D */
    int try_2d = 1, try_3d = (n3 > 0);
    if (AXIOM_IS_FAST(mode) && n2 > 0 && n3 > 0) {
        size_t st = (rows > 128) ? 128 : rows;
        size_t sw = (cols > 256) ? 256 : cols;
        if (st * sw > 32768) st = 32768 / sw;
        if (st < 1) st = 1;
        int64_t *sub = (int64_t *)malloc(st * sw * sizeof(int64_t));
        uint64_t *tmp = (uint64_t *)malloc(st * sw * sizeof(uint64_t));
        uint64_t score2 = ~0ULL;
        if (sub && tmp) {
            size_t r0 = (rows - st) / 2, c0 = (cols - sw) / 2;
            for (size_t i = 0; i < st; i++)
                memcpy(sub + i * sw, q + (r0 + i) * cols + c0, sw * sizeof(int64_t));
            intpred_forward(sub, tmp, st, sw, cand2[0], la, lb, lc);
            score2 = score_zigzag_bits(tmp, st * sw);
        }
        free(sub);
        free(tmp);
        if (score3 < score2) try_2d = 0;
        else try_3d = 0;
    }

    /* Evaluate 3-D spatiotemporal candidates */
    if (try_3d) {
        for (int ci = 0; ci < n3; ci++) {
            int p3 = cand3[ci];
            pred3d_forward(q, res, d0, d1, d2, p3, &lp3);
            AxBuf tmp;
            buf_init(&tmp, n * esz / 4 + 64);
            buf_push_u8(&tmp, (uint8_t)(32 + p3)); /* tag 32..37 = 3-D predictors */
            if (p3 == IP3D_LIFT_3D) {
                uint8_t lp9[9];
                put_u16(lp9 + 0, (uint16_t)lp3.a);
                put_u16(lp9 + 2, (uint16_t)lp3.b);
                put_u16(lp9 + 4, (uint16_t)lp3.c);
                put_u16(lp9 + 6, (uint16_t)lp3.d);
                lp9[8] = lp3.lag;
                buf_push(&tmp, lp9, 9);
            }
            if (encode_u64_stream(&tmp, res, n, mode) == 0) {
                if (!best.data || tmp.len < best.len) {
                    buf_free(&best); best = tmp;
                } else {
                    buf_free(&tmp);
                }
            } else {
                buf_free(&tmp);
            }
        }
    }

    /* Evaluate 2-D candidates */
    if (try_2d) {
        for (int ci = 0; ci < n2; ci++) {
            int pid = cand2[ci];
            intpred_forward(q, res, rows, cols, pid, la, lb, lc);
            int col_major = (pid >= IPRED_T1 && pid <= IPRED_T4 && cols > 1 && rows >= 8) ? 1 : 0;
            const uint64_t *stream_src = res;
            if (col_major) {
                if (!tr) tr = (uint64_t *)malloc(n * sizeof(uint64_t));
                if (tr) {
                    transpose_u64(res, tr, rows, cols);
                    stream_src = tr;
                } else {
                    col_major = 0;
                }
            }
            AxBuf tmp;
            buf_init(&tmp, n * esz / 4 + 64);
            buf_push_u8(&tmp, (uint8_t)(pid | (col_major ? 0x80 : 0)));
            if (pid == IPRED_LIFT_2D) {
                uint8_t lp6[6];
                put_u16(lp6 + 0, (uint16_t)la);
                put_u16(lp6 + 2, (uint16_t)lb);
                put_u16(lp6 + 4, (uint16_t)lc);
                buf_push(&tmp, lp6, 6);
            }
            if (encode_u64_stream(&tmp, stream_src, n, mode) == 0) {
                if (!best.data || tmp.len < best.len) {
                    buf_free(&best); best = tmp;
                } else {
                    buf_free(&tmp);
                }
            } else {
                buf_free(&tmp);
            }
        }
    }
    free(tr);
    free(res);

    /* Raw byte-shuffle fallback if predictive residuals didn't compress well */
    size_t raw_bytes = n * esz;
    if (raw_src && (!best.data || best.len * 10 > raw_bytes * 7 || mode == AXIOM_MODE_MAX)) {
        int zlvl = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);
        AxBuf rtmp;
        buf_init(&rtmp, raw_bytes / 2 + 64);
        buf_push_u8(&rtmp, 255);
        if (nd_encode_raw_bshuf(&rtmp, (const uint8_t *)raw_src, n, esz, zlvl) == 0) {
            if (!best.data || rtmp.len < best.len) {
                buf_free(&best); best = rtmp;
            } else {
                buf_free(&rtmp);
            }
        } else {
            buf_free(&rtmp);
        }
    }

    if (!best.data) return -1;
    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

/* ---- Native 32-Bit Direct SIMD-BP128 Fast Path (ZERO int64 widening!) ----
 * Tags 40..44: 0=ID, 1=T1, 2=S1, 3=LORENZO, 4=3D_LORENZO (mod 2^32 exact!) */
static inline uint32_t zigzag_u32(uint32_t u) {
    return (u << 1) ^ (uint32_t)(-(int32_t)(u >> 31));
}
static inline uint32_t unzigzag_u32(uint32_t z) {
    return (z >> 1) ^ (uint32_t)(-(int32_t)(z & 1U));
}

static void load_to_u32(const void *src, uint8_t dtype, size_t n, uint32_t *u) {
    switch (dtype) {
        case AXIOM_DTYPE_I32: memcpy(u, src, n * 4); break;
        case AXIOM_DTYPE_U32: memcpy(u, src, n * 4); break;
        case AXIOM_DTYPE_I16: { const int16_t *s = (const int16_t *)src; for (size_t i = 0; i < n; i++) u[i] = (uint32_t)(int32_t)s[i]; break; }
        case AXIOM_DTYPE_U16: { const uint16_t *s = (const uint16_t *)src; for (size_t i = 0; i < n; i++) u[i] = (uint32_t)s[i]; break; }
        case AXIOM_DTYPE_I8:  { const int8_t *s = (const int8_t *)src; for (size_t i = 0; i < n; i++) u[i] = (uint32_t)(int32_t)s[i]; break; }
        case AXIOM_DTYPE_U8:  { const uint8_t *s = (const uint8_t *)src; for (size_t i = 0; i < n; i++) u[i] = (uint32_t)s[i]; break; }
        case AXIOM_DTYPE_F32: {
            const uint32_t *s = (const uint32_t *)src;
            for (size_t i = 0; i < n; i++) u[i] = ordered_u32(s[i]);
            break;
        }
        default: break;
    }
}

static void store_from_u32(const uint32_t *u, uint8_t dtype, size_t n, void *dst) {
    switch (dtype) {
        case AXIOM_DTYPE_I32: memcpy(dst, u, n * 4); break;
        case AXIOM_DTYPE_U32: memcpy(dst, u, n * 4); break;
        case AXIOM_DTYPE_I16: { int16_t *d = (int16_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (int16_t)u[i]; break; }
        case AXIOM_DTYPE_U16: { uint16_t *d = (uint16_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (uint16_t)u[i]; break; }
        case AXIOM_DTYPE_I8:  { int8_t *d = (int8_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (int8_t)u[i]; break; }
        case AXIOM_DTYPE_U8:  { uint8_t *d = (uint8_t *)dst; for (size_t i = 0; i < n; i++) d[i] = (uint8_t)u[i]; break; }
        case AXIOM_DTYPE_F32: {
            uint32_t *d = (uint32_t *)dst;
            for (size_t i = 0; i < n; i++) d[i] = unordered_u32(u[i]);
            break;
        }
        default: break;
    }
}

static void pred32_forward(const uint32_t *u, uint32_t *out,
                           uint32_t d0, uint32_t d1, uint32_t d2, int p) {
    uint32_t rows = d0, cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t n = (size_t)rows * cols;
    if (p == 0) {
        for (size_t i = 0; i < n; i++) out[i] = zigzag_u32(u[i]);
    } else if (p == 1) { /* T1 */
        for (uint32_t j = 0; j < cols; j++) out[j] = zigzag_u32(u[j]);
        for (uint32_t i = 1; i < rows; i++) {
            const uint32_t *cur = u + (size_t)i * cols;
            const uint32_t *prv = u + (size_t)(i - 1) * cols;
            uint32_t *dst = out + (size_t)i * cols;
            for (uint32_t j = 0; j < cols; j++) dst[j] = zigzag_u32(cur[j] - prv[j]);
        }
    } else if (p == 2) { /* S1 */
        for (uint32_t i = 0; i < rows; i++) {
            const uint32_t *cur = u + (size_t)i * cols;
            uint32_t *dst = out + (size_t)i * cols;
            dst[0] = zigzag_u32(cur[0]);
            for (uint32_t j = 1; j < cols; j++) dst[j] = zigzag_u32(cur[j] - cur[j - 1]);
        }
    } else if (p == 3) { /* 2D LORENZO */
        out[0] = zigzag_u32(u[0]);
        for (uint32_t j = 1; j < cols; j++) out[j] = zigzag_u32(u[j] - u[j - 1]);
        for (uint32_t i = 1; i < rows; i++) {
            const uint32_t *cur = u + (size_t)i * cols;
            const uint32_t *prv = u + (size_t)(i - 1) * cols;
            uint32_t *dst = out + (size_t)i * cols;
            dst[0] = zigzag_u32(cur[0] - prv[0]);
            for (uint32_t j = 1; j < cols; j++) {
                dst[j] = zigzag_u32(cur[j] - prv[j] - cur[j - 1] + prv[j - 1]);
            }
        }
    } else { /* 4 = 3D LORENZO */
        size_t plane = (size_t)d1 * d2;
        /* Slice 0: 2D Lorenzo */
        out[0] = zigzag_u32(u[0]);
        for (uint32_t w = 1; w < d2; w++) out[w] = zigzag_u32(u[w] - u[w - 1]);
        for (uint32_t h = 1; h < d1; h++) {
            size_t r = (size_t)h * d2, pr = (size_t)(h - 1) * d2;
            out[r] = zigzag_u32(u[r] - u[pr]);
            for (uint32_t w = 1; w < d2; w++)
                out[r + w] = zigzag_u32(u[r + w] - u[pr + w] - u[r + w - 1] + u[pr + w - 1]);
        }
        for (uint32_t t = 1; t < d0; t++) {
            const uint32_t *pt = u + (size_t)t * plane;
            const uint32_t *pt1 = u + (size_t)(t - 1) * plane;
            uint32_t *ot = out + (size_t)t * plane;
            ot[0] = zigzag_u32(pt[0] - pt1[0]);
            for (uint32_t w = 1; w < d2; w++)
                ot[w] = zigzag_u32(pt[w] - pt1[w] - pt[w - 1] + pt1[w - 1]);
            for (uint32_t h = 1; h < d1; h++) {
                size_t r = (size_t)h * d2, pr = (size_t)(h - 1) * d2;
                ot[r] = zigzag_u32(pt[r] - pt1[r] - pt[pr] + pt1[pr]);
                for (uint32_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    uint32_t pred = pt1[i] + pt[ip] + pt[i - 1] - pt1[ip] - pt1[i - 1] - pt[ip - 1] + pt1[ip - 1];
                    ot[i] = zigzag_u32(pt[i] - pred);
                }
            }
        }
    }
}

static void pred32_inverse_inplace(uint32_t *u, uint32_t d0, uint32_t d1, uint32_t d2, int p) {
    uint32_t rows = d0, cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t n = (size_t)rows * cols;
    for (size_t i = 0; i < n; i++) u[i] = unzigzag_u32(u[i]);
    if (p == 0) return;
    if (p == 1) { /* T1 */
        for (uint32_t i = 1; i < rows; i++) {
            uint32_t *cur = u + (size_t)i * cols;
            const uint32_t *prv = u + (size_t)(i - 1) * cols;
            for (uint32_t j = 0; j < cols; j++) cur[j] += prv[j];
        }
    } else if (p == 2) { /* S1 */
        for (uint32_t i = 0; i < rows; i++) {
            uint32_t *cur = u + (size_t)i * cols;
            for (uint32_t j = 1; j < cols; j++) cur[j] += cur[j - 1];
        }
    } else if (p == 3) { /* 2D LORENZO */
        for (uint32_t j = 1; j < cols; j++) u[j] += u[j - 1];
        for (uint32_t i = 1; i < rows; i++) {
            uint32_t *cur = u + (size_t)i * cols;
            const uint32_t *prv = u + (size_t)(i - 1) * cols;
            cur[0] += prv[0];
            for (uint32_t j = 1; j < cols; j++) cur[j] += prv[j] + cur[j - 1] - prv[j - 1];
        }
    } else { /* 4 = 3D LORENZO */
        size_t plane = (size_t)d1 * d2;
        for (uint32_t w = 1; w < d2; w++) u[w] += u[w - 1];
        for (uint32_t h = 1; h < d1; h++) {
            size_t r = (size_t)h * d2, pr = (size_t)(h - 1) * d2;
            u[r] += u[pr];
            for (uint32_t w = 1; w < d2; w++) u[r + w] += u[pr + w] + u[r + w - 1] - u[pr + w - 1];
        }
        for (uint32_t t = 1; t < d0; t++) {
            uint32_t *pt = u + (size_t)t * plane;
            const uint32_t *pt1 = u + (size_t)(t - 1) * plane;
            pt[0] += pt1[0];
            for (uint32_t w = 1; w < d2; w++) pt[w] += pt1[w] + pt[w - 1] - pt1[w - 1];
            for (uint32_t h = 1; h < d1; h++) {
                size_t r = (size_t)h * d2, pr = (size_t)(h - 1) * d2;
                pt[r] += pt1[r] + pt[pr] - pt1[pr];
                for (uint32_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    pt[i] += pt1[i] + pt[ip] + pt[i - 1] - pt1[ip] - pt1[i - 1] - pt[ip - 1] + pt1[ip - 1];
                }
            }
        }
    }
}

static int nd_encode_u32_ultra_block(AxBuf *out, const void *raw_src, uint8_t dtype,
                                     uint32_t d0, uint32_t d1, uint32_t d2) {
    uint32_t rows = d0, cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t n = (size_t)rows * cols;
    uint32_t *u = (uint32_t *)malloc(n * 4);
    uint32_t *res = (uint32_t *)malloc(n * 4);
    if (!u || !res) { free(u); free(res); return -1; }
    load_to_u32(raw_src, dtype, n, u);

    /* Pick best fast predictor on tiny sample in < 0.01 ms! */
    int has_3d = (d2 >= 2 && d1 >= 2 && d0 >= 2);
    int best_p = 0;
    uint64_t best_sc = ~0ULL;
    size_t st = (rows > 32) ? 32 : rows;
    size_t sw = (cols > 64) ? 64 : cols;
    size_t sn = st * sw;
    for (int p = 0; p <= (has_3d ? 4 : 3); p++) {
        if (p == 1 && rows < 2) continue;
        if (p == 2 && cols < 2) continue;
        if (p == 3 && (rows < 2 || cols < 2)) continue;
        uint64_t sc = 0;
        if (p == 4) {
            size_t plane = (size_t)d1 * d2;
            size_t s0 = (d0 > 8) ? 8 : d0, s1 = (d1 > 16) ? 16 : d1, s2 = (d2 > 16) ? 16 : d2;
            size_t cnt = 0;
            for (size_t t = 1; t < s0; t++) {
                const uint32_t *pt = u + t * plane, *pt1 = u + (t - 1) * plane;
                for (size_t h = 1; h < s1; h++) {
                    for (size_t w = 1; w < s2; w++) {
                        size_t i = h * d2 + w, ip = (h - 1) * d2 + w;
                        uint32_t pr = pt1[i] + pt[ip] + pt[i - 1] - pt1[ip] - pt1[i - 1] - pt[ip - 1] + pt1[ip - 1];
                        sc += (uint64_t)bitlen32(zigzag_u32(pt[i] - pr));
                        cnt++;
                    }
                }
            }
            sc = cnt ? (sc * 1024ULL / cnt) : ~0ULL;
        } else {
            size_t cnt = 0;
            size_t r0 = (rows - st) / 2, c0 = (cols - sw) / 2;
            for (size_t i = (p == 1 || p == 3) ? 1 : 0; i < st; i++) {
                const uint32_t *cur = u + (r0 + i) * cols + c0;
                const uint32_t *prv = (i > 0) ? (u + (r0 + i - 1) * cols + c0) : cur;
                for (size_t j = (p == 2 || p == 3) ? 1 : 0; j < sw; j++) {
                    uint32_t d = (p == 0) ? cur[j]
                               : (p == 1) ? (cur[j] - prv[j])
                               : (p == 2) ? (cur[j] - cur[j - 1])
                               : (cur[j] - prv[j] - cur[j - 1] + prv[j - 1]);
                    sc += (uint64_t)bitlen32(zigzag_u32(d));
                    cnt++;
                }
            }
            sc = cnt ? (sc * 1024ULL / cnt) : ~0ULL;
        }
        (void)sn;
        if (sc < best_sc) { best_sc = sc; best_p = p; }
    }

    pred32_forward(u, res, d0, d1, d2, best_p);
    free(u);

    AxBuf tmp;
    buf_init(&tmp, n * axiom_dtype_size(dtype) + 64);
    buf_push_u8(&tmp, (uint8_t)(40 + best_p));
    int rc = encode_simd_bp_u32(&tmp, res, n);
    free(res);

    /* Guard against expansion on pure random bytes */
    size_t raw_bytes = n * axiom_dtype_size(dtype);
    if (rc == 0 && tmp.len >= raw_bytes + 2) {
        buf_free(&tmp);
        buf_push_u8(out, 255);
        buf_push_u8(out, 0); /* uncompressed raw */
        return buf_push(out, raw_src, raw_bytes);
    }
    if (rc == 0) rc = buf_push(out, tmp.data, tmp.len);
    buf_free(&tmp);
    return rc;
}

static int nd_encode_i64_block(AxBuf *out, const void *raw_src, uint8_t dtype,
                               uint32_t d0, uint32_t d1, uint32_t d2, int mode) {
    /* Native 32-bit direct SIMD-BP128 fast path for ULTRA mode (ZERO int64 widening!) */
    if (mode == AXIOM_MODE_ULTRA && dtype != AXIOM_DTYPE_I64 && dtype != AXIOM_DTYPE_U64) {
        return nd_encode_u32_ultra_block(out, raw_src, dtype, d0, d1, d2);
    }
    size_t n = (size_t)d0 * (size_t)((d2 > 0) ? (d1 * d2) : d1);
    int64_t *q = (int64_t *)malloc(n * sizeof(int64_t));
    if (!q) return -1;
    load_int_to_i64(raw_src, dtype, n, q);
    int rc = nd_encode_i64_block_core(out, q, raw_src, dtype, d0, d1, d2, mode, 1);
    free(q);
    return rc;
}

static int nd_decode_i64_block_core(int64_t *q, void *raw_dst, uint8_t dtype,
                                    uint32_t d0, uint32_t d1, uint32_t d2,
                                    const uint8_t *src, size_t slen, int depth) {
    if (slen < 1 || depth > 2) return -1;
    uint32_t rows = d0;
    uint32_t cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t n = (size_t)rows * (size_t)cols;
    size_t esz = axiom_dtype_size(dtype);
    uint8_t tag = src[0];
    size_t pos = 1;

    if (tag == 255) {
        if (!raw_dst) return -1;
        size_t consumed = 0;
        if (nd_decode_raw_bshuf((uint8_t *)raw_dst, n, esz, src + pos, slen - pos, &consumed) != 0)
            return -1;
        return (pos + consumed == slen) ? 0 : -1;
    }

    if (tag == 254) {
        uint64_t M = 0;
        if (read_varint(src, slen, &pos, &M) != 0 || M < 2) return -1;
        uint64_t *r_zz = (uint64_t *)malloc(n * sizeof(uint64_t));
        int64_t *kq = (int64_t *)malloc(n * sizeof(int64_t));
        if (!r_zz || !kq) { free(r_zz); free(kq); return -1; }
        size_t rcons = 0;
        int rc = decode_qdiv_rem(r_zz, n, src + pos, slen - pos, &rcons);
        if (rc == 0) {
            pos += rcons;
            rc = nd_decode_i64_block_core(kq, NULL, AXIOM_DTYPE_I64, d0, d1, d2,
                                          src + pos, slen - pos, depth + 1);
        }
        if (rc == 0) {
            if (M <= 0xFFFFFFFFULL && dtype != AXIOM_DTYPE_I64 && dtype != AXIOM_DTYPE_U64) {
                int64_t m64 = (int64_t)M;
                for (size_t i = 0; i < n; i++) {
                    q[i] = m64 * kq[i] + (int64_t)unzigzag_u64(r_zz[i]);
                }
            } else {
                for (size_t i = 0; i < n; i++) {
                    int64_t rv = (int64_t)unzigzag_u64(r_zz[i]);
                    __int128 val = (__int128)M * (__int128)kq[i] + (__int128)rv;
                    q[i] = (int64_t)val;
                }
            }
            if (raw_dst) store_i64_to_int(q, dtype, n, raw_dst);
        }
        free(r_zz);
        free(kq);
        return rc;
    }

    if (tag >= 32 && tag < 32 + IP3D_COUNT) {
        int p3 = (int)(tag - 32);
        if (d2 < 2 || d1 < 2 || d0 < 2) return -1;
        Lift3DParams lp3 = {0, 0, 0, 0, 2};
        if (p3 == IP3D_LIFT_3D) {
            if (pos + 9 > slen) return -1;
            lp3.a = (int16_t)get_u16(src + pos);
            lp3.b = (int16_t)get_u16(src + pos + 2);
            lp3.c = (int16_t)get_u16(src + pos + 4);
            lp3.d = (int16_t)get_u16(src + pos + 6);
            lp3.lag = src[pos + 8];
            if (lp3.lag == 0) return -1;
            pos += 9;
        }
        uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
        if (!res) return -1;
        int rc = decode_u64_stream(res, n, src + pos, slen - pos);
        if (rc == 0) {
            rc = pred3d_inverse(res, q, d0, d1, d2, p3, &lp3);
            if (rc == 0 && raw_dst) store_i64_to_int(q, dtype, n, raw_dst);
        }
        free(res);
        return rc;
    }

    int col_major = (tag & 0x80) ? 1 : 0;
    int pid = (int)(tag & 0x7F);
    if (pid >= IPRED_COUNT) return -1;

    int16_t la = 0, lb = 1024, lc = 0;
    if (pid == IPRED_LIFT_2D) {
        if (pos + 6 > slen) return -1;
        la = (int16_t)get_u16(src + pos);
        lb = (int16_t)get_u16(src + pos + 2);
        lc = (int16_t)get_u16(src + pos + 4);
        pos += 6;
    }

    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!res) return -1;
    int rc = decode_u64_stream(res, n, src + pos, slen - pos);
    if (rc == 0) {
        if (col_major) {
            uint64_t *untr = (uint64_t *)malloc(n * sizeof(uint64_t));
            if (!untr) rc = -1;
            else {
                transpose_u64(res, untr, cols, rows);
                rc = intpred_inverse(untr, q, rows, cols, pid, la, lb, lc);
                free(untr);
            }
        } else {
            rc = intpred_inverse(res, q, rows, cols, pid, la, lb, lc);
        }
        if (rc == 0 && raw_dst) store_i64_to_int(q, dtype, n, raw_dst);
    }
    free(res);
    return rc;
}

static int nd_decode_i64_block(void *dst, uint8_t dtype,
                               uint32_t d0, uint32_t d1, uint32_t d2,
                               const uint8_t *src, size_t slen) {
    if (slen < 1) return -1;
    uint8_t tag = src[0];
    /* Native 32-bit direct SIMD-BP128 decode (ZERO int64 allocation!) */
    if (tag >= 40 && tag <= 44) {
        if (dtype == AXIOM_DTYPE_I64 || dtype == AXIOM_DTYPE_U64) return -1;
        int p = (int)(tag - 40);
        if (p == 4 && (d2 < 2 || d1 < 2 || d0 < 2)) return -1;
        size_t n = (size_t)d0 * (size_t)((d2 > 0) ? (d1 * d2) : d1);
        uint32_t *u = (uint32_t *)malloc(n * 4);
        if (!u) return -1;
        int rc = decode_simd_bp_u32(u, n, src + 1, slen - 1);
        if (rc == 0) {
            pred32_inverse_inplace(u, d0, d1, d2, p);
            store_from_u32(u, dtype, n, dst);
        }
        free(u);
        return rc;
    }
    size_t n = (size_t)d0 * (size_t)((d2 > 0) ? (d1 * d2) : d1);
    int64_t *q = (int64_t *)malloc(n * sizeof(int64_t));
    if (!q) return -1;
    int rc = nd_decode_i64_block_core(q, dst, dtype, d0, d1, d2, src, slen, 0);
    free(q);
    return rc;
}

/* Compute 3-D cube dims (d0, d1, d2) when ndim >= 3 and view_axis == 0; else d2 = 0 */
static void nd_get_3d_dims(uint8_t ndim, const uint32_t *dims, uint32_t total,
                           uint8_t view_axis, uint32_t *od0, uint32_t *od1, uint32_t *od2) {
    uint32_t rows = 0, cols = 0;
    nd_fold_dims(ndim, dims, total, view_axis, &rows, &cols);
    *od0 = rows;
    if (ndim >= 3 && view_axis == 0) {
        uint32_t d2 = dims[ndim - 1];
        uint32_t d1 = (d2 > 0) ? (cols / d2) : 0;
        if (d1 >= 2 && d2 >= 2 && d1 * d2 == cols) {
            *od1 = d1;
            *od2 = d2;
            return;
        }
    }
    *od1 = cols;
    *od2 = 0;
}

/* ---- Multithreaded Chunked Driver for Native Integer & F32 Ordered-U32 ---- */
typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    const uint8_t *cblob;
    size_t clen;
    uint8_t dtype;
    size_t esz;
    uint32_t rows;
    uint32_t cols;
    uint32_t d1;
    uint32_t d2;
    uint32_t off_row;
    int mode;
    AxBuf out;
    int rc;
} NdChunkTask;

static void nd_enc_task_fn(void *ctx, uint32_t idx) {
    NdChunkTask *tk = &((NdChunkTask *)ctx)[idx];
    const uint8_t *sub = tk->src + (size_t)tk->off_row * tk->cols * tk->esz;
    buf_init(&tk->out, (size_t)tk->rows * tk->cols * tk->esz / 4 + 64);
    tk->rc = nd_encode_i64_block(&tk->out, sub, tk->dtype, tk->rows, tk->d1, tk->d2, tk->mode);
}

static void nd_dec_task_fn(void *ctx, uint32_t idx) {
    NdChunkTask *tk = &((NdChunkTask *)ctx)[idx];
    uint8_t *sub = tk->dst + (size_t)tk->off_row * tk->cols * tk->esz;
    tk->rc = nd_decode_i64_block(sub, tk->dtype, tk->rows, tk->d1, tk->d2, tk->cblob, tk->clen);
}

static int nd_encode_i64_mt(AxBuf *out, const void *raw_src, uint8_t dtype,
                            uint8_t ndim, const uint32_t *dims, uint32_t total,
                            uint8_t view_axis, int mode, int nthreads) {
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    nd_get_3d_dims(ndim, dims, total, view_axis, &d0, &d1, &d2);
    uint32_t rows = d0;
    uint32_t cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t n = (size_t)rows * (size_t)cols;
    size_t esz = axiom_dtype_size(dtype);
    size_t raw_bytes = n * esz;
    init_nlog2n();
    init_qoct_tables();

    if (nthreads <= 1 || raw_bytes < 262144 || rows < 32) {
        buf_push_u8(out, view_axis); /* 0 or 1 = single block */
        return nd_encode_i64_block(out, raw_src, dtype, d0, d1, d2, mode);
    }
    if (nthreads > 64) nthreads = 64;

    /* Deterministic thread-count-independent chunk count */
    uint32_t target = (uint32_t)((raw_bytes + 1048575ULL) / 1048576ULL); /* ~1 MB/chunk */
    if (target < 8U) target = 8U;
    if (target > 64U) target = 64U;
    uint32_t max_c = rows / 8;
    uint32_t nchunks = (target < max_c) ? target : max_c;
    if (nchunks < 2) {
        buf_push_u8(out, view_axis);
        return nd_encode_i64_block(out, raw_src, dtype, d0, d1, d2, mode);
    }

    NdChunkTask tasks[64];
    uint32_t base_r = rows / nchunks, rem_r = rows % nchunks, cur = 0;
    for (uint32_t c = 0; c < nchunks; c++) {
        uint32_t dr = base_r + (c < rem_r ? 1U : 0U);
        memset(&tasks[c], 0, sizeof(tasks[c]));
        tasks[c].src = (const uint8_t *)raw_src;
        tasks[c].dtype = dtype;
        tasks[c].esz = esz;
        tasks[c].rows = dr;
        tasks[c].cols = cols;
        tasks[c].d1 = d1;
        tasks[c].d2 = d2;
        tasks[c].off_row = cur;
        tasks[c].mode = mode;
        tasks[c].rc = -1;
        cur += dr;
    }

    axiom_pool_run(nchunks, nthreads, nd_enc_task_fn, tasks);

    int err = 0;
    for (uint32_t c = 0; c < nchunks; c++) if (tasks[c].rc != 0) err = -1;
    if (err != 0) {
        for (uint32_t c = 0; c < nchunks; c++) buf_free(&tasks[c].out);
        return -1;
    }

    /* Emit chunked tag: 2 | view_axis(1B) | nchunks(2B) | dims[c](4B) | lens[c](4B) | blocks */
    buf_push_u8(out, 2);
    buf_push_u8(out, view_axis);
    uint8_t nc2[2];
    put_u16(nc2, (uint16_t)nchunks);
    buf_push(out, nc2, 2);
    for (uint32_t c = 0; c < nchunks; c++) buf_push_u32(out, tasks[c].rows);
    for (uint32_t c = 0; c < nchunks; c++) buf_push_u32(out, (uint32_t)tasks[c].out.len);
    for (uint32_t c = 0; c < nchunks; c++) {
        buf_push(out, tasks[c].out.data, tasks[c].out.len);
        buf_free(&tasks[c].out);
    }
    return 0;
}

static int nd_decode_i64_mt(void *dst, uint8_t dtype, uint8_t ndim, const uint32_t *dims,
                            uint32_t total, const uint8_t *src, size_t slen, int nthreads) {
    if (slen < 1) return -1;
    init_qoct_tables();
    uint8_t vm = src[0];
    if (vm == 0 || vm == 1) {
        uint32_t d0 = 0, d1 = 0, d2 = 0;
        nd_get_3d_dims(ndim, dims, total, vm, &d0, &d1, &d2);
        return nd_decode_i64_block(dst, dtype, d0, d1, d2, src + 1, slen - 1);
    }
    if (vm != 2 || slen < 4) return -1;
    uint8_t view_axis = src[1];
    if (view_axis > 1) return -1;
    uint16_t nchunks = get_u16(src + 2);
    if (nchunks < 2 || nchunks > 64) return -1;
    size_t tlen = 4 + (size_t)nchunks * 8;
    if (tlen > slen) return -1;

    uint32_t d0 = 0, d1 = 0, d2 = 0;
    nd_get_3d_dims(ndim, dims, total, view_axis, &d0, &d1, &d2);
    uint32_t rows = d0;
    uint32_t cols = (d2 > 0) ? (d1 * d2) : d1;
    size_t esz = axiom_dtype_size(dtype);

    NdChunkTask tasks[64];
    uint32_t sum_r = 0;
    size_t coff = tlen;
    for (uint16_t c = 0; c < nchunks; c++) {
        uint32_t dr = get_u32(src + 4 + (size_t)c * 4);
        uint32_t clen = get_u32(src + 4 + (size_t)nchunks * 4 + (size_t)c * 4);
        if (dr == 0 || clen == 0 || coff + clen > slen) return -1;
        memset(&tasks[c], 0, sizeof(tasks[c]));
        tasks[c].dst = (uint8_t *)dst;
        tasks[c].cblob = src + coff;
        tasks[c].clen = clen;
        tasks[c].dtype = dtype;
        tasks[c].esz = esz;
        tasks[c].rows = dr;
        tasks[c].cols = cols;
        tasks[c].d1 = d1;
        tasks[c].d2 = d2;
        tasks[c].off_row = sum_r;
        tasks[c].rc = -1;
        sum_r += dr;
        coff += clen;
    }
    if (sum_r != rows || coff != slen) return -1;

    if (nthreads <= 1) {
        for (uint16_t c = 0; c < nchunks; c++) {
            uint8_t *sub = (uint8_t *)dst + (size_t)tasks[c].off_row * cols * esz;
            if (nd_decode_i64_block(sub, dtype, tasks[c].rows, d1, d2, tasks[c].cblob, tasks[c].clen) != 0)
                return -1;
        }
        return 0;
    }

    axiom_pool_run((uint32_t)nchunks, nthreads, nd_dec_task_fn, tasks);
    for (uint16_t c = 0; c < nchunks; c++) if (tasks[c].rc != 0) return -1;
    return 0;
}

/* Quick check whether float32 array looks decimal-lattice quantized */
static int f32_looks_decimal(const float *x, size_t n) {
    size_t step = (n > 256) ? (n / 256) : 1;
    size_t cnt = 0;
    for (int d = 0; d <= 5; d++) {
        double s = pow10_pos(d);
        size_t hit = 0;
        cnt = 0;
        for (size_t i = 0; i < n; i += step) {
            double v = (double)x[i];
            double q = rint(v * s);
            if (fabs(q) < 16777216.0 && (float)(q / s) == x[i]) hit++;
            cnt++;
        }
        if (cnt > 0 && hit * 100 >= cnt * 95) return 1;
    }
    return 0;
}

/* ---- Wrap PIPE_ND outer container ---- */
static int wrap_nd_archive(AxBuf *dst, uint32_t total_elems, uint8_t dtype, uint8_t ndim,
                           const uint8_t *payload, size_t plen, uint64_t data_hash) {
    uint8_t hdr[AXIOM_HEADER_SIZE];
    hdr[0] = AXIOM_MAGIC_0;
    hdr[1] = AXIOM_MAGIC_1;
    hdr[2] = AXIOM_MAGIC_2;
    hdr[3] = AXIOM_MAGIC_3;
    hdr[4] = AXIOM_VERSION;
    hdr[5] = PIPE_ND;
    put_u32(hdr + 6, total_elems);
    put_u32(hdr + 10, 1U);
    hdr[14] = dtype;
    hdr[15] = ndim;
    if (buf_push(dst, hdr, AXIOM_HEADER_SIZE) != 0) return -1;
    if (buf_push(dst, payload, plen) != 0) return -1;
    if (buf_push_u64(dst, data_hash) != 0) return -1;
    return 0;
}

/* =========================================================================
 * PUBLIC UNIVERSAL N-D / MULTI-DTYPE / NaN-INF API
 * ========================================================================= */
int axiom_encode_nd(const void *data, uint8_t dtype, uint8_t ndim, const uint32_t *dims,
                   int mode, int nthreads,
                   uint8_t **out_buf, size_t *out_len, int *out_pipe) {
    uint32_t total = 0;
    if (!data || !out_buf || !out_len) return -1;
    if (nd_validate_shape(dtype, ndim, dims, &total) != 0) return -1;
    if (mode < AXIOM_MODE_FAST || mode > AXIOM_MODE_ULTRA) return -1;

    size_t esz = axiom_dtype_size(dtype);
    size_t raw_bytes = (size_t)total * esz;

    /* Zero-overhead fast path: finite 2-D float64 uses core Axiom directly! */
    if (dtype == AXIOM_DTYPE_F64 && ndim == 2) {
        const double *xd = (const double *)data;
        int has_nf = 0;
        for (size_t i = 0; i < (size_t)total; i++) {
            if (is_nonfin_u64(f64_to_u64(xd[i]))) { has_nf = 1; break; }
        }
        if (!has_nf) {
            return axiom_encode_mt(xd, dims[0], dims[1], mode, nthreads,
                                  out_buf, out_len, out_pipe);
        }
    }

    uint64_t data_hash = axiom_xxh64((const uint8_t *)data, raw_bytes, 0xA707C0DEULL);
    int zlvl = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);

    AxBuf pay;
    buf_init(&pay, raw_bytes / 4 + 128);
    for (uint8_t k = 0; k < ndim; k++) buf_push_u32(&pay, dims[k]);

    int rc = 0;
    if (dtype >= AXIOM_DTYPE_I64 && dtype <= AXIOM_DTYPE_U8) {
        /* Native integer pipeline (with 2-D, 3-D spatiotemporal, and quasi-divisor!) */
        buf_push_u8(&pay, ND_MODE_INT_NATIVE);
        uint8_t view_axis = (ndim >= 3 && dims[0] <= 4 && (total / dims[ndim - 1]) >= 16) ? 1 : 0;
        rc = nd_encode_i64_mt(&pay, data, dtype, ndim, dims, total, view_axis, mode, nthreads);
    } else if (dtype == AXIOM_DTYPE_F32) {
        /* Native float32 pipeline */
        buf_push_u8(&pay, ND_MODE_F32_NATIVE);
        uint8_t view_axis = (ndim >= 3 && dims[0] <= 4 && (total / dims[ndim - 1]) >= 16) ? 1 : 0;
        uint32_t rows = 0, cols = 0;
        nd_fold_dims(ndim, dims, total, view_axis, &rows, &cols);

        const float *xf = (const float *)data;
        float *clean = NULL;
        uint8_t nf_kind = 0;
        rc = encode_nonfin_f32(&pay, xf, rows, cols, zlvl, &clean, &nf_kind);
        if (rc == 0 && nf_kind != NONFIN_ALL_CONST && nf_kind != NONFIN_ALL_RAW) {
            const float *src_f = clean ? clean : xf;
            /* Candidate 0: native ordered_u32 2-D / 3-D predictive manifold */
            AxBuf c0;
            buf_init(&c0, raw_bytes / 4 + 128);
            buf_push_u8(&c0, 0); /* f32_sub = 0: native ordered_u32 */
            int rc0 = nd_encode_i64_mt(&c0, src_f, AXIOM_DTYPE_F32, ndim, dims, total, view_axis, mode, nthreads);

            /* Candidate 1: exact f64 lattice delegation (if decimal-quantized or MAX mode) */
            AxBuf c1 = {NULL, 0, 0};
            if (rc0 == 0 && ((!AXIOM_IS_FAST(mode) && f32_looks_decimal(src_f, total)) ||
                             (mode == AXIOM_MODE_MAX && total <= 2000000))) {
                double *wid = (double *)malloc((size_t)total * sizeof(double));
                if (wid) {
                    for (size_t i = 0; i < (size_t)total; i++) wid[i] = (double)src_f[i];
                    uint8_t *ebuf = NULL;
                    size_t elen = 0;
                    int ep = 0;
                    if (axiom_encode_mt(wid, rows, cols, mode, nthreads, &ebuf, &elen, &ep) == 0) {
                        buf_init(&c1, elen + 16);
                        buf_push_u8(&c1, 1); /* f32_sub = 1: exact f64 core */
                        buf_push_u8(&c1, view_axis);
                        buf_push_varint(&c1, elen);
                        buf_push(&c1, ebuf, elen);
                        free(ebuf);
                    }
                    free(wid);
                }
            }

            if (rc0 != 0) {
                rc = -1;
            } else if (c1.data && c1.len < c0.len) {
                rc = buf_push(&pay, c1.data, c1.len);
            } else {
                rc = buf_push(&pay, c0.data, c0.len);
            }
            buf_free(&c0);
            buf_free(&c1);
        }
        free(clean);
    } else {
        /* ND_MODE_F64_CORE (1-D, 3-D..8-D, or any shape with NaN/Inf) */
        buf_push_u8(&pay, ND_MODE_F64_CORE);
        uint8_t view_axis = (ndim >= 3 && dims[0] <= 4 && (total / dims[ndim - 1]) >= 16) ? 1 : 0;
        buf_push_u8(&pay, view_axis);
        uint32_t rows = 0, cols = 0;
        nd_fold_dims(ndim, dims, total, view_axis, &rows, &cols);

        const double *xd = (const double *)data;
        double *clean = NULL;
        uint8_t nf_kind = 0;
        rc = encode_nonfin_f64(&pay, xd, rows, cols, zlvl, &clean, &nf_kind);
        if (rc == 0 && nf_kind != NONFIN_ALL_CONST && nf_kind != NONFIN_ALL_RAW) {
            const double *src_d = clean ? clean : xd;
            uint8_t *ebuf = NULL;
            size_t elen = 0;
            int ep = 0;
            rc = axiom_encode_mt(src_d, rows, cols, mode, nthreads, &ebuf, &elen, &ep);
            if (rc == 0) {
                buf_push_varint(&pay, elen);
                buf_push(&pay, ebuf, elen);
                free(ebuf);
            }
        }
        free(clean);
    }

    if (rc != 0) { buf_free(&pay); return -1; }

    AxBuf final_blob;
    buf_init(&final_blob, AXIOM_HEADER_SIZE + pay.len + AXIOM_TRAILER_SIZE);
    rc = wrap_nd_archive(&final_blob, total, dtype, ndim, pay.data, pay.len, data_hash);
    buf_free(&pay);
    if (rc != 0) { buf_free(&final_blob); return -1; }

    *out_buf = final_blob.data;
    *out_len = final_blob.len;
    if (out_pipe) *out_pipe = PIPE_ND;
    return 0;
}

int axiom_peek_nd(const uint8_t *blob, size_t blob_len,
                 uint8_t *out_dtype, uint8_t *out_ndim, uint32_t *out_dims, int *out_pipe) {
    if (!blob || blob_len < AXIOM_HEADER_SIZE + AXIOM_TRAILER_SIZE) return -1;
    if (blob[0] != AXIOM_MAGIC_0 || blob[1] != AXIOM_MAGIC_1 ||
        blob[2] != AXIOM_MAGIC_2 || blob[3] != AXIOM_MAGIC_3) return -1;
    if (blob[4] != AXIOM_VERSION) return -1;

    uint8_t pipe_id = blob[5];
    if (pipe_id != PIPE_ND) {
        uint32_t r = 0, c = 0;
        int p = -1;
        if (axiom_peek_header(blob, blob_len, &r, &c, &p) != 0) return -1;
        if (out_dtype) *out_dtype = AXIOM_DTYPE_F64;
        if (out_ndim) *out_ndim = 2;
        if (out_dims) { out_dims[0] = r; out_dims[1] = c; }
        if (out_pipe) *out_pipe = p;
        return 0;
    }

    uint32_t total = get_u32(blob + 6);
    uint32_t c_res = get_u32(blob + 10);
    uint8_t dtype = blob[14];
    uint8_t ndim = blob[15];
    if (c_res != 1U || dtype > AXIOM_DTYPE_MAX || ndim == 0 || ndim > AXIOM_MAX_NDIM) return -1;
    size_t plen = blob_len - AXIOM_HEADER_SIZE - AXIOM_TRAILER_SIZE;
    if (plen < (size_t)ndim * 4 + 1) return -1;

    uint32_t dims[AXIOM_MAX_NDIM];
    const uint8_t *pay = blob + AXIOM_HEADER_SIZE;
    for (uint8_t k = 0; k < ndim; k++) dims[k] = get_u32(pay + (size_t)k * 4);
    uint32_t prod = 0;
    if (nd_validate_shape(dtype, ndim, dims, &prod) != 0 || prod != total) return -1;

    if (out_dtype) *out_dtype = dtype;
    if (out_ndim) *out_ndim = ndim;
    if (out_dims) memcpy(out_dims, dims, (size_t)ndim * 4);
    if (out_pipe) *out_pipe = PIPE_ND;
    return 0;
}

int axiom_decode_nd_into(const uint8_t *blob, size_t blob_len,
                        void *dst, size_t dst_bytes, int nthreads, int *out_pipe) {
    uint8_t dtype = 0, ndim = 0;
    uint32_t dims[AXIOM_MAX_NDIM];
    int pipe_id = -1;
    if (axiom_peek_nd(blob, blob_len, &dtype, &ndim, dims, &pipe_id) != 0) return -1;

    uint32_t total = 0;
    if (nd_validate_shape(dtype, ndim, dims, &total) != 0) return -1;
    size_t esz = axiom_dtype_size(dtype);
    size_t expected_bytes = (size_t)total * esz;
    if (!dst || dst_bytes != expected_bytes) return -1;

    if (pipe_id != PIPE_ND) {
        return axiom_decode_into_mt(blob, blob_len, (double *)dst, (size_t)total, nthreads, out_pipe);
    }

    uint64_t stored_hash = get_u64(blob + blob_len - AXIOM_TRAILER_SIZE);
    const uint8_t *pay = blob + AXIOM_HEADER_SIZE;
    size_t plen = blob_len - AXIOM_HEADER_SIZE - AXIOM_TRAILER_SIZE;
    size_t pos = (size_t)ndim * 4;
    if (pos >= plen) return -1;

    uint8_t nd_mode = pay[pos++];
    int rc = -1;

    if (nd_mode == ND_MODE_INT_NATIVE) {
        if (dtype < AXIOM_DTYPE_I64 || dtype > AXIOM_DTYPE_U8) return -1;
        rc = nd_decode_i64_mt(dst, dtype, ndim, dims, total, pay + pos, plen - pos, nthreads);
    } else if (nd_mode == ND_MODE_F32_NATIVE) {
        if (dtype != AXIOM_DTYPE_F32) return -1;
        NonFinState nf;
        size_t consumed = 0;
        rc = parse_nonfin_section(&nf, total, 4, pay + pos, plen - pos, &consumed, dst);
        if (rc == 0) {
            pos += consumed;
            if (nf.nf_kind == NONFIN_ALL_CONST || nf.nf_kind == NONFIN_ALL_RAW) {
                if (pos != plen) rc = -1;
            } else {
                if (pos >= plen) { rc = -1; }
                else {
                    uint8_t f32_sub = pay[pos++];
                    if (f32_sub == 0) {
                        rc = nd_decode_i64_mt(dst, AXIOM_DTYPE_F32, ndim, dims, total,
                                              pay + pos, plen - pos, nthreads);
                    } else if (f32_sub == 1) {
                        if (pos >= plen) rc = -1;
                        else {
                            uint8_t view_axis = pay[pos++];
                            uint64_t elen = 0;
                            if (view_axis > 1 || read_varint(pay, plen, &pos, &elen) != 0 ||
                                pos + elen != plen) {
                                rc = -1;
                            } else {
                                double *wid = (double *)malloc((size_t)total * sizeof(double));
                                if (!wid) rc = -1;
                                else {
                                    rc = axiom_decode_into_mt(pay + pos, (size_t)elen, wid,
                                                             total, nthreads, NULL);
                                    if (rc == 0) {
                                        float *df = (float *)dst;
                                        for (size_t i = 0; i < (size_t)total; i++) df[i] = (float)wid[i];
                                    }
                                    free(wid);
                                }
                            }
                        }
                    } else {
                        rc = -1;
                    }
                }
                if (rc == 0) apply_nonfin_overlay(dst, total, 4, &nf);
            }
            nonfin_state_free(&nf);
        }
    } else if (nd_mode == ND_MODE_F64_CORE) {
        if (dtype != AXIOM_DTYPE_F64) return -1;
        if (pos >= plen) return -1;
        uint8_t view_axis = pay[pos++];
        if (view_axis > 1) return -1;
        NonFinState nf;
        size_t consumed = 0;
        rc = parse_nonfin_section(&nf, total, 8, pay + pos, plen - pos, &consumed, dst);
        if (rc == 0) {
            pos += consumed;
            if (nf.nf_kind == NONFIN_ALL_CONST || nf.nf_kind == NONFIN_ALL_RAW) {
                if (pos != plen) rc = -1;
            } else {
                uint64_t elen = 0;
                if (read_varint(pay, plen, &pos, &elen) != 0 || pos + elen != plen) {
                    rc = -1;
                } else {
                    rc = axiom_decode_into_mt(pay + pos, (size_t)elen, (double *)dst,
                                             total, nthreads, NULL);
                    if (rc == 0) apply_nonfin_overlay(dst, total, 8, &nf);
                }
            }
            nonfin_state_free(&nf);
        }
    }

    if (rc == 0) {
        uint64_t got_hash = axiom_xxh64((const uint8_t *)dst, expected_bytes, 0xA707C0DEULL);
        if (got_hash != stored_hash) rc = -1;
    }
    if (rc == 0 && out_pipe) *out_pipe = PIPE_ND;
    return rc;
}

#endif /* AXIOM_ND_H */
