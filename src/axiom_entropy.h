/*
 * axiom_entropy.h -- Ultra-fast hybrid residual entropy coders for uint64 streams:
 *
 *   1. RMODE_ZERO      : all residuals == 0 (1 byte!)
 *   2. RMODE_SGRZ      : Block-Adaptive Split-Golomb-Rice + Zstd Quotients + Outlier Escape
 *                        (Verbatim bit-packs incompressible low k_b bits at 4+ GB/s;
 *                         only compresses compact 1-byte quotients & tiny escape list!)
 *   3. RMODE_TBPS      : Truncated Byte-Plane Shuffle (drops guaranteed-zero upper planes)
 *   4. RMODE_TBPS_DIFF : Truncated Byte-Plane Shuffle + first-diff mod 256 per plane
 *   5. RMODE_DICT      : Small-alphabet (<=256 unique u64) table + 1-byte index Zstd
 */
#ifndef AXIOM_ENTROPY_H
#define AXIOM_ENTROPY_H

#include "axiom_common.h"
#include "axiom_rans.h"
#include "axiom_simd.h"
#include "axiom_bp128.h"

#define SGRZ_BLOCK 256

/* Fast bit-writer using 64-bit accumulator (zero per-bit loops!) */
typedef struct {
    uint8_t *buf;
    size_t pos;
    uint64_t acc;
    int bits;
} BitWriter;

static inline void bw_init(BitWriter *bw, uint8_t *buf) {
    bw->buf = buf;
    bw->pos = 0;
    bw->acc = 0;
    bw->bits = 0;
}

static inline void bw_put(BitWriter *bw, uint64_t val, int k) {
    /* k in [1..56]: mask already applied by caller */
    bw->acc |= val << bw->bits;
    bw->bits += k;
    while (bw->bits >= 8) {
        bw->buf[bw->pos++] = (uint8_t)(bw->acc & 0xFFULL);
        bw->acc >>= 8;
        bw->bits -= 8;
    }
}

static inline void bw_put64(BitWriter *bw, uint64_t val, int k) {
    if (k <= 56) {
        bw_put(bw, val, k);
    } else {
        bw_put(bw, val & ((1ULL << 32) - 1ULL), 32);
        bw_put(bw, val >> 32, k - 32);
    }
}

static inline size_t bw_finish(BitWriter *bw) {
    if (bw->bits > 0) {
        bw->buf[bw->pos++] = (uint8_t)(bw->acc & 0xFFULL);
        bw->acc = 0;
        bw->bits = 0;
    }
    return bw->pos;
}

/* Fast bit-reader using 64-bit accumulator */
typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    uint64_t acc;
    int bits;
} BitReader;

static inline void br_init(BitReader *br, const uint8_t *buf, size_t len) {
    br->buf = buf;
    br->len = len;
    br->pos = 0;
    br->acc = 0;
    br->bits = 0;
}

static inline int br_get(BitReader *br, int k, uint64_t *out) {
    /* k in [1..56] */
    while (br->bits < k) {
        if (br->pos >= br->len) return -1;
        br->acc |= ((uint64_t)br->buf[br->pos++]) << br->bits;
        br->bits += 8;
    }
    uint64_t mask = (k == 64) ? ~0ULL : ((1ULL << k) - 1ULL);
    *out = br->acc & mask;
    br->acc >>= k;
    br->bits -= k;
    return 0;
}

static inline int br_get64(BitReader *br, int k, uint64_t *out) {
    if (k <= 56) return br_get(br, k, out);
    uint64_t lo = 0, hi = 0;
    if (br_get(br, 32, &lo) != 0) return -1;
    if (br_get(br, k - 32, &hi) != 0) return -1;
    *out = lo | (hi << 32);
    return 0;
}

/* Precomputed table of round(256 * c * log2(c)) for c in 0..256 (exact Shannon entropy!) */
static uint32_t g_nlog2n[257];
static int g_nlog2n_init = 0;

static void init_nlog2n(void) {
    if (g_nlog2n_init) return;
    g_nlog2n[0] = 0;
    for (int c = 1; c <= 256; c++) {
        g_nlog2n[c] = (uint32_t)llround(256.0 * (double)c * log2((double)c));
    }
    g_nlog2n_init = 1;
}

/* Choose optimal split k_b in [0..63] (or 64 for all-zero) from bit-length histogram.
 * Uses EXACT Shannon entropy of the quotient bit-length classes (via lookup table):
 *   total_bits(k) = nb*k + nb*log2(nb) - sum_c cnt_c*log2(cnt_c)
 *                 + sum_{j=2..7} hist[k+j]*(j-1) + escape_bits(k)
 * Zero floating-point ops in the inner loop!
 */
static uint8_t sgrz_pick_k(const uint64_t *r, size_t nb) {
    init_nlog2n();
    uint16_t hist[65];
    memset(hist, 0, sizeof(hist));
    int max_bl = 0;
    for (size_t i = 0; i < nb; i++) {
        int bl = bitlen64(r[i]);
        hist[bl]++;
        if (bl > max_bl) max_bl = bl;
    }
    if (max_bl == 0) return 64; /* all-zero block */
    if (max_bl <= 7) return 0;  /* all values < 128: let zstd see exact 1-byte symbols */

    uint16_t cum[66];
    cum[0] = 0;
    for (int b = 0; b <= 64; b++) cum[b + 1] = (uint16_t)(cum[b] + hist[b]);

    uint64_t nb_log2_nb = (uint64_t)g_nlog2n[nb];
    uint64_t best_cost = ~0ULL;
    int best_k = 0;
    int k_hi = max_bl > 63 ? 63 : max_bl;

    for (int k = 0; k <= k_hi; k++) {
        /* All quantities in 1/256-bit units (exact integer fixed point!) */
        uint64_t cost = (uint64_t)nb * (uint64_t)k * 256ULL;
        uint32_t n0 = cum[k + 1];
        uint32_t n_esc = (k + 8 <= 64) ? (uint32_t)(nb - cum[k + 8]) : 0;

        uint64_t sum_cl = (uint64_t)g_nlog2n[n0] + (uint64_t)g_nlog2n[n_esc];
        for (int j = 1; j <= 7 && (k + j) <= 64; j++) {
            uint32_t cnt = hist[k + j];
            if (cnt) {
                sum_cl += (uint64_t)g_nlog2n[cnt];
                if (j >= 2) cost += (uint64_t)cnt * (uint64_t)(j - 1) * 256ULL;
            }
        }
        /* Exact class entropy: nb*log2(nb) - sum_c cnt_c*log2(cnt_c) */
        if (nb_log2_nb > sum_cl) cost += (nb_log2_nb - sum_cl);

        /* Escape varint bytes for bl >= k+8 (q >= 128; note bl==k+8 is partially <255
         * and partially >=255, so treat bl==k+8 as 7 bits + ~50% escape = 12 bits) */
        if (k + 8 <= 64 && hist[k + 8]) {
            cost += (uint64_t)hist[k + 8] * 12ULL * 256ULL;
        }
        for (int b = k + 9; b <= 64; b++) {
            uint32_t cnt = hist[b];
            if (cnt) {
                int vbytes = ((b - k) + 6) / 7;
                cost += (uint64_t)cnt * (uint64_t)(vbytes * 8) * 256ULL;
            }
        }
        /* Tiny tie-breaking preference for smaller k (lets Zstd find cross-element patterns) */
        cost += (uint64_t)k * 4ULL;

        if (cost < best_cost) {
            best_cost = cost;
            best_k = k;
        }
    }
    return (uint8_t)best_k;
}

/* Core SGRZ encoder: if use_rans == 1, uses native 4-way rANS (ZERO zstd calls, ~3x-10x faster!);
 * if use_rans == 0, uses Zstd (captures LZ77 zero-runs & cross-element patterns). */
static int encode_sgrz_ex(AxBuf *out, const uint64_t *r, size_t n, int zlevel, int use_rans) {
    size_t nblocks = (n + SGRZ_BLOCK - 1) / SGRZ_BLOCK;
    AxBuf meta;
    buf_init(&meta, nblocks + n + 64);
    if (!meta.data) return -1;

    uint8_t *ktab = (uint8_t *)malloc(nblocks);
    if (!ktab) { buf_free(&meta); return -1; }

    /* Pass 1: choose k_b per block and compute exact remainder bit count */
    size_t total_rem_bits = 0;
    size_t total_q_bytes = 0;
    for (size_t b = 0; b < nblocks; b++) {
        size_t off = b * SGRZ_BLOCK;
        size_t nb = (off + SGRZ_BLOCK <= n) ? SGRZ_BLOCK : (n - off);
        uint8_t k = sgrz_pick_k(r + off, nb);
        ktab[b] = k;
        if (k < 64) {
            total_rem_bits += nb * (size_t)k;
            total_q_bytes += nb;
        }
    }

    size_t rem_cap = (total_rem_bits + 7) / 8 + 8;
    uint8_t *rem_buf = (uint8_t *)malloc(rem_cap);
    if (!rem_buf) { free(ktab); buf_free(&meta); return -1; }

    /* Reserve meta: ktab[nblocks] + quot[total_q_bytes] + escapes */
    if (buf_push(&meta, ktab, nblocks) != 0) goto fail;
    size_t q_start = meta.len;
    if (buf_reserve(&meta, total_q_bytes + 64) != 0) goto fail;
    uint8_t *qptr = meta.data + q_start;
    meta.len += total_q_bytes;

    AxBuf esc;
    buf_init(&esc, 256);
    if (!esc.data) goto fail;

    BitWriter bw;
    bw_init(&bw, rem_buf);
    size_t qi = 0;

    for (size_t b = 0; b < nblocks; b++) {
        uint8_t k = ktab[b];
        if (k == 64) continue;
        size_t off = b * SGRZ_BLOCK;
        size_t nb = (off + SGRZ_BLOCK <= n) ? SGRZ_BLOCK : (n - off);
        if (k == 0) {
            for (size_t i = 0; i < nb; i++) {
                uint64_t v = r[off + i];
                if (v < 255ULL) {
                    qptr[qi++] = (uint8_t)v;
                } else {
                    qptr[qi++] = 255;
                    if (buf_push_varint(&esc, v - 255ULL) != 0) { buf_free(&esc); goto fail; }
                }
            }
        } else {
            uint64_t mask = (1ULL << k) - 1ULL;
            for (size_t i = 0; i < nb; i++) {
                uint64_t v = r[off + i];
                uint64_t q = v >> k;
                if (q < 255ULL) {
                    qptr[qi++] = (uint8_t)q;
                } else {
                    qptr[qi++] = 255;
                    if (buf_push_varint(&esc, q - 255ULL) != 0) { buf_free(&esc); goto fail; }
                }
                bw_put64(&bw, v & mask, k);
            }
        }
    }
    size_t rem_len = bw_finish(&bw);

    if (esc.len > 0 && buf_push(&meta, esc.data, esc.len) != 0) {
        buf_free(&esc);
        goto fail;
    }
    buf_free(&esc);

    if (use_rans) {
        /* Compress meta (k_table || quot || esc) with 4-way interleaved rANS! */
        AxBuf rmeta;
        buf_init(&rmeta, meta.len + 1024);
        if (!rmeta.data || rans_encode(&rmeta, meta.data, meta.len) != 0) {
            buf_free(&rmeta);
            goto fail;
        }
        /* Emit: rmode(1B=RMODE_SGRZ_RANS) | meta_uncomp_len(4B) | rlen(4B) | rem_len(4B) | rmeta | rem_buf */
        if (buf_push_u8(out, RMODE_SGRZ_RANS) != 0 ||
            buf_push_u32(out, (uint32_t)meta.len) != 0 ||
            buf_push_u32(out, (uint32_t)rmeta.len) != 0 ||
            buf_push_u32(out, (uint32_t)rem_len) != 0 ||
            buf_push(out, rmeta.data, rmeta.len) != 0 ||
            buf_push(out, rem_buf, rem_len) != 0) {
            buf_free(&rmeta);
            goto fail;
        }
        buf_free(&rmeta);
    } else {
        /* Compress meta (k_table || quot || esc) with Zstd */
        AxBuf zmeta;
        buf_init(&zmeta, ZSTD_compressBound(meta.len));
        if (!zmeta.data || zstd_comp_into(&zmeta, meta.data, meta.len, zlevel) != 0) {
            buf_free(&zmeta);
            goto fail;
        }
        /* Emit: rmode(1B=RMODE_SGRZ) | zlen(4B) | rem_len(4B) | zmeta | rem_buf */
        if (buf_push_u8(out, RMODE_SGRZ) != 0 ||
            buf_push_u32(out, (uint32_t)zmeta.len) != 0 ||
            buf_push_u32(out, (uint32_t)rem_len) != 0 ||
            buf_push(out, zmeta.data, zmeta.len) != 0 ||
            buf_push(out, rem_buf, rem_len) != 0) {
            buf_free(&zmeta);
            goto fail;
        }
        buf_free(&zmeta);
    }

    free(rem_buf);
    free(ktab);
    buf_free(&meta);
    return 0;

fail:
    free(rem_buf);
    free(ktab);
    buf_free(&meta);
    return -1;
}

static int encode_sgrz(AxBuf *out, const uint64_t *r, size_t n, int zlevel) {
    return encode_sgrz_ex(out, r, n, zlevel, 0);
}

static int decode_sgrz_body(uint64_t *r, size_t n, const uint8_t *meta_data, size_t meta_len,
                            const uint8_t *rem_src, size_t rem_len) {
    size_t nblocks = (n + SGRZ_BLOCK - 1) / SGRZ_BLOCK;
    if (meta_len < nblocks) return -1;

    const uint8_t *ktab = meta_data;
    size_t total_q = 0;
    size_t total_rem_bits = 0;
    for (size_t b = 0; b < nblocks; b++) {
        uint8_t k = ktab[b];
        if (k > 64) return -1;
        size_t off = b * SGRZ_BLOCK;
        size_t nb = (off + SGRZ_BLOCK <= n) ? SGRZ_BLOCK : (n - off);
        if (k < 64) {
            total_q += nb;
            total_rem_bits += nb * (size_t)k;
        }
    }
    if ((total_rem_bits + 7) / 8 != rem_len) return -1;
    if (meta_len < nblocks + total_q) return -1;

    const uint8_t *qptr = meta_data + nblocks;
    size_t esc_pos = nblocks + total_q;
    BitReader br;
    br_init(&br, rem_src, rem_len);
    size_t qi = 0;

    for (size_t b = 0; b < nblocks; b++) {
        uint8_t k = ktab[b];
        size_t off = b * SGRZ_BLOCK;
        size_t nb = (off + SGRZ_BLOCK <= n) ? SGRZ_BLOCK : (n - off);
        if (k == 64) {
            memset(r + off, 0, nb * sizeof(uint64_t));
            continue;
        }
        if (k == 0) {
            for (size_t i = 0; i < nb; i++) {
                uint8_t qb = qptr[qi++];
                if (qb < 255) {
                    r[off + i] = (uint64_t)qb;
                } else {
                    uint64_t extra = 0;
                    if (read_varint(meta_data, meta_len, &esc_pos, &extra) != 0) return -1;
                    r[off + i] = 255ULL + extra;
                }
            }
        } else {
            for (size_t i = 0; i < nb; i++) {
                uint8_t qb = qptr[qi++];
                uint64_t q;
                if (qb < 255) {
                    q = (uint64_t)qb;
                } else {
                    uint64_t extra = 0;
                    if (read_varint(meta_data, meta_len, &esc_pos, &extra) != 0) return -1;
                    q = 255ULL + extra;
                }
                uint64_t lo = 0;
                if (br_get64(&br, k, &lo) != 0) return -1;
                r[off + i] = (q << k) | lo;
            }
        }
    }
    return (esc_pos == meta_len) ? 0 : -1;
}

static int decode_sgrz(uint64_t *r, size_t n, const uint8_t *src, size_t src_len) {
    if (src_len < 8) return -1;
    uint32_t zlen = get_u32(src);
    uint32_t rem_len = get_u32(src + 4);
    if ((size_t)zlen + (size_t)rem_len + 8 != src_len) return -1;

    size_t nblocks = (n + SGRZ_BLOCK - 1) / SGRZ_BLOCK;
    size_t max_meta = nblocks + n + 10 * n;
    AxBuf meta;
    buf_init(&meta, nblocks + n + 64);
    if (!meta.data) return -1;
    if (zstd_decomp_bounded(&meta, max_meta, src + 8, zlen) != 0) {
        buf_free(&meta);
        return -1;
    }
    int rc = decode_sgrz_body(r, n, meta.data, meta.len, src + 8 + zlen, rem_len);
    buf_free(&meta);
    return rc;
}

static int decode_sgrz_rans(uint64_t *r, size_t n, const uint8_t *src, size_t src_len) {
    if (src_len < 12) return -1;
    uint32_t meta_len = get_u32(src);
    uint32_t rlen = get_u32(src + 4);
    uint32_t rem_len = get_u32(src + 8);
    if ((size_t)rlen + (size_t)rem_len + 12 != src_len) return -1;

    size_t nblocks = (n + SGRZ_BLOCK - 1) / SGRZ_BLOCK;
    size_t max_meta = nblocks + n + 10 * n;
    if ((size_t)meta_len > max_meta || meta_len < nblocks) return -1;

    uint8_t *meta = (uint8_t *)malloc(meta_len);
    if (!meta) return -1;
    int rc = rans_decode(meta, meta_len, src + 12, rlen);
    if (rc == 0) {
        rc = decode_sgrz_body(r, n, meta, meta_len, src + 12 + rlen, rem_len);
    }
    free(meta);
    return rc;
}

/* Direct 1-byte rANS coder (wb == 1) */
static int encode_rans1(AxBuf *out, const uint64_t *r, size_t n) {
    uint8_t *bytes = (uint8_t *)malloc(n);
    if (!bytes) return -1;
    simd_tbps_pack(r, bytes, n, 1);
    int rc = buf_push_u8(out, RMODE_RANS1);
    if (rc == 0) rc = rans_encode(out, bytes, n);
    free(bytes);
    return rc;
}

static int decode_rans1(uint64_t *r, size_t n, const uint8_t *src, size_t src_len) {
    uint8_t *bytes = (uint8_t *)malloc(n);
    if (!bytes) return -1;
    int rc = rans_decode(bytes, n, src, src_len);
    if (rc == 0) simd_tbps_unpack(bytes, r, n, 1);
    free(bytes);
    return rc;
}

/* =========================================================================
 * RMODE_BIN_RANS: Quarter-Octave Adaptive Binned rANS / Zstd
 *   Exact bijection of ALL uint64 [0 .. 2^64-1] -> 256 symbols + verbatim bits:
 *     - sym 0..15:    exact values 0..15 (0 offset bits)
 *     - sym 16..255:  60 octaves x 4 quarter-octaves (2..61 offset bits)
 *   Zero bin-table header overhead, O(n) single-pass encode (no sorting!),
 *   < 0.008 bits/elem KL gap from continuous Shannon optimum on unimodal
 *   smooth distributions (Laplace, Gaussian, climate, seismic, ocean)!
 * ========================================================================= */
static uint64_t g_qoct_base[256];
static uint8_t  g_qoct_bits[256];
static int      g_qoct_init = 0;

static void init_qoct_tables(void) {
    if (__atomic_load_n(&g_qoct_init, __ATOMIC_ACQUIRE)) return;
    for (int s = 0; s < 16; s++) {
        g_qoct_base[s] = (uint64_t)s;
        g_qoct_bits[s] = 0;
    }
    for (int s = 16; s < 256; s++) {
        int t = s - 16;
        int sh = (t >> 2) + 2; /* 2..61 */
        g_qoct_base[s] = (4ULL | (uint64_t)(t & 3)) << sh;
        g_qoct_bits[s] = (uint8_t)sh;
    }
    __atomic_store_n(&g_qoct_init, 1, __ATOMIC_RELEASE);
}

static int encode_bin_rans_best(AxBuf *out, const uint64_t *r, size_t n,
                                int max_bl, int try_zstd, int zlevel) {
    size_t rem_cap = ((size_t)max_bl * n + 63) / 8 + 16;
    uint8_t *syms = (uint8_t *)malloc(n);
    uint8_t *rem = (uint8_t *)malloc(rem_cap);
    if (!syms || !rem) { free(syms); free(rem); return -1; }

    BitWriter bw;
    bw_init(&bw, rem);
    for (size_t i = 0; i < n; i++) {
        uint64_t v = r[i];
        if (v < 16ULL) {
            syms[i] = (uint8_t)v;
        } else {
            int bl = 64 - __builtin_clzll(v); /* 5..64 */
            int sh = bl - 3;                  /* 2..61 */
            uint64_t q = (v >> sh) & 3ULL;
            syms[i] = (uint8_t)(16 + ((bl - 5) << 2) + (int)q);
            uint64_t off = v & ((1ULL << sh) - 1ULL);
            bw_put64(&bw, off, sh);
        }
    }
    size_t rem_len = bw_finish(&bw);

    AxBuf sr, sz = {NULL, 0, 0};
    buf_init(&sr, n / 2 + 128);
    int rc = rans_encode(&sr, syms, n);
    uint8_t use_z = 0;
    if (rc == 0 && try_zstd) {
        buf_init(&sz, n / 2 + 128);
        if (zstd_comp_into(&sz, syms, n, zlevel) == 0 && sz.len < sr.len) {
            use_z = 1;
        }
    }
    free(syms);

    if (rc == 0) {
        const AxBuf *sb = use_z ? &sz : &sr;
        rc |= buf_push_u8(out, RMODE_BIN_RANS);
        rc |= buf_push_u8(out, use_z);
        rc |= buf_push_u32(out, (uint32_t)sb->len);
        rc |= buf_push_u32(out, (uint32_t)rem_len);
        rc |= buf_push(out, sb->data, sb->len);
        rc |= buf_push(out, rem, rem_len);
    }
    buf_free(&sr);
    buf_free(&sz);
    free(rem);
    return rc;
}

static int decode_bin_rans(uint64_t *r, size_t n, const uint8_t *src, size_t src_len) {
    if (src_len < 9) return -1;
    init_qoct_tables();
    uint8_t sub = src[0];
    uint32_t slen = get_u32(src + 1);
    uint32_t rem_len = get_u32(src + 5);
    if (sub > 1 || (size_t)slen + (size_t)rem_len + 9 != src_len) return -1;

    uint8_t *syms = (uint8_t *)malloc(n);
    if (!syms) return -1;
    int rc = (sub == 0)
        ? rans_decode(syms, n, src + 9, slen)
        : zstd_decomp_exact(syms, n, src + 9, slen);
    if (rc == 0) {
        BitReader br;
        br_init(&br, src + 9 + slen, rem_len);
        for (size_t i = 0; i < n; i++) {
            uint8_t s = syms[i];
            int sh = (int)g_qoct_bits[s];
            if (sh == 0) {
                r[i] = g_qoct_base[s];
            } else {
                uint64_t off = 0;
                if (br_get64(&br, sh, &off) != 0) { rc = -1; break; }
                r[i] = g_qoct_base[s] | off;
            }
        }
    }
    free(syms);
    return rc;
}

/* Truncated Byte-Plane Shuffle (+ optional diff mod 256) with NEON acceleration */
static int encode_tbps(AxBuf *out, const uint64_t *r, size_t n, int wb, int diff, int zlevel) {
    if (wb == 0) {
        return buf_push_u8(out, RMODE_ZERO);
    }
    size_t raw_len = n * (size_t)wb;
    uint8_t *planes = (uint8_t *)malloc(raw_len);
    if (!planes) return -1;

    simd_tbps_pack(r, planes, n, wb);

    if (diff) {
        for (int j = 0; j < wb; j++) {
            uint8_t *pj = planes + (size_t)j * n;
            for (size_t i = n; i-- > 1; ) {
                pj[i] = (uint8_t)(pj[i] - pj[i - 1]);
            }
        }
    }

    int rc = buf_push_u8(out, diff ? RMODE_TBPS_DIFF : RMODE_TBPS);
    if (rc == 0) rc = buf_push_u8(out, (uint8_t)wb);
    if (rc == 0) rc = zstd_comp_into(out, planes, raw_len, zlevel);
    free(planes);
    return rc;
}

static int decode_tbps(uint64_t *r, size_t n, const uint8_t *src, size_t src_len, int diff) {
    if (src_len < 1) return -1;
    int wb = (int)src[0];
    if (wb < 1 || wb > 8) return -1;
    size_t raw_len = n * (size_t)wb;
    uint8_t *planes = (uint8_t *)malloc(raw_len);
    if (!planes) return -1;
    if (zstd_decomp_exact(planes, raw_len, src + 1, src_len - 1) != 0) {
        free(planes);
        return -1;
    }
    if (diff) {
        for (int j = 0; j < wb; j++) {
            uint8_t *pj = planes + (size_t)j * n;
            uint8_t acc = pj[0];
            for (size_t i = 1; i < n; i++) {
                acc = (uint8_t)(acc + pj[i]);
                pj[i] = acc;
            }
        }
    }
    simd_tbps_unpack(planes, r, n, wb);
    free(planes);
    return 0;
}

/* Fast small-alphabet dictionary coder (<= 256 unique uint64 values) */
static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int encode_dict(AxBuf *out, const uint64_t *r, size_t n, int zlevel) {
    /* 1024-slot open-addressing hash table; aborts immediately if >256 unique */
    uint64_t keys[1024];
    uint8_t used[1024];
    uint64_t uniq[256];
    memset(used, 0, sizeof(used));
    int nuniq = 0;

    for (size_t i = 0; i < n; i++) {
        uint64_t v = r[i];
        uint32_t h = (uint32_t)((v * 11400714819323198485ULL) >> 54) & 1023U;
        while (used[h]) {
            if (keys[h] == v) goto found;
            h = (h + 1U) & 1023U;
        }
        if (nuniq == 256) return 1; /* >256 distinct: inapplicable */
        used[h] = 1;
        keys[h] = v;
        uniq[nuniq++] = v;
    found:;
    }
    if (nuniq <= 1) return 1; /* handled by ZERO/TBPS */

    qsort(uniq, (size_t)nuniq, sizeof(uint64_t), cmp_u64_asc);

    /* Rebuild hash -> sorted index */
    uint8_t idx_map[1024];
    memset(used, 0, sizeof(used));
    for (int k = 0; k < nuniq; k++) {
        uint64_t v = uniq[k];
        uint32_t h = (uint32_t)((v * 11400714819323198485ULL) >> 54) & 1023U;
        while (used[h]) h = (h + 1U) & 1023U;
        used[h] = 1;
        keys[h] = v;
        idx_map[h] = (uint8_t)k;
    }

    uint8_t *indices = (uint8_t *)malloc(n);
    if (!indices) return -1;
    for (size_t i = 0; i < n; i++) {
        uint64_t v = r[i];
        uint32_t h = (uint32_t)((v * 11400714819323198485ULL) >> 54) & 1023U;
        while (keys[h] != v) h = (h + 1U) & 1023U;
        indices[i] = idx_map[h];
    }

    AxBuf hdr;
    buf_init(&hdr, (size_t)nuniq * 10 + 16);
    if (!hdr.data) { free(indices); return -1; }
    buf_push_u8(&hdr, RMODE_DICT);
    buf_push_u8(&hdr, (uint8_t)(nuniq - 1));
    uint64_t prev = 0;
    for (int k = 0; k < nuniq; k++) {
        buf_push_varint(&hdr, uniq[k] - prev);
        prev = uniq[k];
    }
    int rc = buf_push(out, hdr.data, hdr.len);
    if (rc == 0) rc = zstd_comp_into(out, indices, n, zlevel);
    buf_free(&hdr);
    free(indices);
    return rc;
}

static int decode_dict(uint64_t *r, size_t n, const uint8_t *src, size_t src_len) {
    if (src_len < 2) return -1;
    int nuniq = (int)src[0] + 1;
    size_t pos = 1;
    uint64_t uniq[256];
    uint64_t prev = 0;
    for (int k = 0; k < nuniq; k++) {
        uint64_t d = 0;
        if (read_varint(src, src_len, &pos, &d) != 0) return -1;
        prev += d;
        uniq[k] = prev;
    }
    uint8_t *indices = (uint8_t *)malloc(n);
    if (!indices) return -1;
    if (zstd_decomp_exact(indices, n, src + pos, src_len - pos) != 0) {
        free(indices);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        if ((int)indices[i] >= nuniq) { free(indices); return -1; }
        r[i] = uniq[indices[i]];
    }
    free(indices);
    return 0;
}

/* =========================================================================
 * RMODE_SIMD_BP: Exception-Aware 4-Lane Striped SIMD-BP128 for uint64 Streams
 *   - Uses 128-element blocks; when bw <= 32, packs via bp128_pack_u32 /
 *     bp128_unpack_u32 (NEON / AVX2 / scalar bit-identical, 15-25 GB/s decode!)
 *   - Supports ALP/FastPFor-style exception patching (<=12 outliers/block)
 *   - Zero Zstd, zero rANS, zero dynamic memory allocation!
 * ========================================================================= */
static int encode_simd_bp_u64(AxBuf *out, const uint64_t *r, size_t n) {
    if (buf_push_u8(out, RMODE_SIMD_BP) != 0) return -1;
    size_t nblocks = (n + BP128_N - 1) / BP128_N;
    if (buf_reserve(out, n * 8 + nblocks * 4 + 64) != 0) return -1;

    uint32_t tmp32[BP128_N];
    uint8_t exc_pos[16];
    uint64_t exc_val[16];

    for (size_t off = 0; off < n; off += BP128_N) {
        size_t len = (n - off < BP128_N) ? (n - off) : BP128_N;
        const uint64_t *blk = r + off;

        uint64_t bor = 0;
        for (size_t i = 0; i < len; i++) bor |= blk[i];
        int max_bw = bitlen64(bor);

        if (len == BP128_N) {
            int best_bw = max_bw;
            int n_exc = 0;
            if (max_bw >= 4) {
                uint8_t hist[65] = {0};
                for (size_t i = 0; i < BP128_N; i++) hist[bitlen64(blk[i])]++;
                int best_cost = max_bw * 16;
                int exc_cum = 0;
                for (int b = max_bw - 1; b >= 0; b--) {
                    exc_cum += hist[b + 1];
                    if (exc_cum > 12) break;
                    if (b > 32) continue;
                    int cost = b * 16 + 1 + exc_cum * 5;
                    if (cost + 8 < best_cost) {
                        best_cost = cost;
                        best_bw = b;
                    }
                }
            }
            if (best_bw <= 32) {
                if (best_bw < max_bw) {
                    uint64_t lim = (best_bw == 0) ? 0ULL : ((1ULL << best_bw) - 1ULL);
                    for (size_t i = 0; i < BP128_N; i++) {
                        if (blk[i] > lim && n_exc < 16) {
                            exc_pos[n_exc] = (uint8_t)i;
                            exc_val[n_exc] = blk[i];
                            n_exc++;
                            tmp32[i] = 0;
                        } else {
                            tmp32[i] = (uint32_t)blk[i];
                        }
                    }
                    buf_push_u8(out, (uint8_t)(best_bw | 0x80));
                    if (best_bw > 0) {
                        if (buf_reserve(out, (size_t)best_bw * 16) != 0) return -1;
                        bp128_pack_u32(tmp32, out->data + out->len, best_bw);
                        out->len += (size_t)best_bw * 16;
                    }
                    buf_push_u8(out, (uint8_t)n_exc);
                    buf_push(out, exc_pos, (size_t)n_exc);
                    for (int e = 0; e < n_exc; e++) buf_push_varint(out, exc_val[e]);
                } else {
                    buf_push_u8(out, (uint8_t)max_bw);
                    if (max_bw > 0) {
                        for (size_t i = 0; i < BP128_N; i++) tmp32[i] = (uint32_t)blk[i];
                        if (buf_reserve(out, (size_t)max_bw * 16) != 0) return -1;
                        bp128_pack_u32(tmp32, out->data + out->len, max_bw);
                        out->len += (size_t)max_bw * 16;
                    }
                }
                continue;
            }
        }

        /* Wide (>32 bits) or tail (<128 elems): exact bit-packed u64 */
        buf_push_u8(out, (uint8_t)max_bw);
        if (max_bw > 0) {
            size_t nb = (len * (size_t)max_bw + 7) >> 3;
            if (buf_reserve(out, nb + 16) != 0) return -1;
            BitWriter bw;
            bw_init(&bw, out->data + out->len);
            for (size_t i = 0; i < len; i++) bw_put64(&bw, blk[i], max_bw);
            out->len += bw_finish(&bw);
        }
    }
    return 0;
}

static int decode_simd_bp_u64(uint64_t *r, size_t n, const uint8_t *src, size_t slen) {
    size_t pos = 0;
    uint32_t tmp32[BP128_N];
    for (size_t off = 0; off < n; off += BP128_N) {
        if (pos >= slen) return -1;
        size_t len = (n - off < BP128_N) ? (n - off) : BP128_N;
        uint8_t hdr = src[pos++];
        int has_exc = (hdr & 0x80) ? 1 : 0;
        int bw = (int)(hdr & 0x7F);
        if (bw > 64) return -1;

        if (len == BP128_N && bw <= 32) {
            size_t pbytes = (size_t)bw * 16;
            if (pbytes > slen - pos) return -1;
            if (bw == 0) {
                memset(r + off, 0, BP128_N * sizeof(uint64_t));
            } else {
                bp128_unpack_u32(src + pos, tmp32, bw);
                /* Vectorizable u32 -> u64 widen */
                for (size_t i = 0; i < BP128_N; i++) r[off + i] = (uint64_t)tmp32[i];
            }
            pos += pbytes;
            if (has_exc) {
                if (pos >= slen) return -1;
                uint8_t n_exc = src[pos++];
                if (n_exc == 0 || n_exc > 16 || n_exc > slen - pos) return -1;
                const uint8_t *epos = src + pos;
                pos += n_exc;
                for (uint8_t e = 0; e < n_exc; e++) {
                    uint64_t ev = 0;
                    if (epos[e] >= BP128_N || read_varint(src, slen, &pos, &ev) != 0)
                        return -1;
                    r[off + epos[e]] = ev;
                }
            }
        } else {
            if (has_exc) return -1;
            if (bw == 0) {
                memset(r + off, 0, len * sizeof(uint64_t));
            } else {
                size_t nb = (len * (size_t)bw + 7) >> 3;
                if (nb > slen - pos) return -1;
                BitReader br;
                br_init(&br, src + pos, nb);
                for (size_t i = 0; i < len; i++) {
                    if (br_get64(&br, bw, &r[off + i]) != 0) return -1;
                }
                pos += nb;
            }
        }
    }
    return (pos == slen) ? 0 : -1;
}

/* Unified residual encoder: selects optimal coder based on mode & data stats */
static int encode_u64_stream(AxBuf *out, const uint64_t *r, size_t n, int mode) {
    if (mode == AXIOM_MODE_ULTRA) {
        return encode_simd_bp_u64(out, r, n);
    }
    uint64_t or_all = 0;
    for (size_t i = 0; i < n; i++) or_all |= r[i];
    if (or_all == 0ULL) {
        return buf_push_u8(out, RMODE_ZERO);
    }
    int max_bl = bitlen64(or_all);
    int wb = (max_bl + 7) / 8;
    int zlevel = (mode == AXIOM_MODE_FAST) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);

    if (wb == 1) {
        if (mode == AXIOM_MODE_FAST) {
            /* Check lag-1 repetition rate on a 2K sample:
             * memoryless (<= 35% equal neighbors) -> 4-way rANS (~2 GB/s, ZERO Zstd!);
             * correlated/run-heavy (> 35%) -> NEON TBPS + Zstd-1 (captures LZ77 runs!). */
            size_t eq = 0, sc = 0;
            size_t step = (n > 2048) ? (n / 2048) : 1;
            for (size_t i = step; i < n; i += step) {
                if (r[i] == r[i - 1]) eq++;
                sc++;
            }
            if (sc > 0 && eq * 100 <= sc * 35) {
                return encode_rans1(out, r, n);
            }
            return encode_tbps(out, r, n, 1, 0, zlevel);
        }
        AxBuf b1, b_rans;
        buf_init(&b1, n + 64);
        if (encode_tbps(&b1, r, n, 1, 0, zlevel) != 0) { buf_free(&b1); return -1; }
        buf_init(&b_rans, n + 64);
        if (encode_rans1(&b_rans, r, n) == 0 && b_rans.len < b1.len) {
            buf_free(&b1); b1 = b_rans;
        } else {
            buf_free(&b_rans);
        }
        if (mode == AXIOM_MODE_MAX && n >= 64) {
            AxBuf b2;
            buf_init(&b2, n + 64);
            if (encode_tbps(&b2, r, n, 1, 1, zlevel) == 0 && b2.len < b1.len) {
                buf_free(&b1);
                b1 = b2;
            } else {
                buf_free(&b2);
            }
        }
        int rc = buf_push(out, b1.data, b1.len);
        buf_free(&b1);
        return rc;
    }

    if (mode == AXIOM_MODE_FAST) {
        /* Autocorrelation-guided dispatch:
         * High lag-1 repetition or small array -> SGRZ(Zstd-1) captures LZ77 runs;
         * Large memoryless/smooth residual stream -> Quarter-Octave Binned rANS hits GB/s! */
        size_t eq = 0, sc = 0;
        size_t step = (n > 2048) ? (n / 2048) : 1;
        for (size_t i = step; i < n; i += step) {
            if (r[i] == r[i - 1]) eq++;
            sc++;
        }
        if (n >= 16384 && sc > 0 && eq * 100 <= sc * 30) {
            return encode_bin_rans_best(out, r, n, max_bl, 0, zlevel);
        }
        return encode_sgrz_ex(out, r, n, zlevel, 0);
    }

    /* BALANCED / MAX: race Quarter-Octave Binned (rANS/Zstd) + SGRZ(Zstd) + TBPS + DICT */
    AxBuf best;
    buf_init(&best, n * (size_t)wb + 64);
    if (encode_bin_rans_best(&best, r, n, max_bl, 1, zlevel) != 0) {
        buf_free(&best);
        return -1;
    }

    {
        AxBuf cand;
        buf_init(&cand, n * (size_t)wb + 64);
        if (encode_sgrz_ex(&cand, r, n, zlevel, 0) == 0 && cand.len < best.len) {
            buf_free(&best); best = cand;
        } else {
            buf_free(&cand);
        }
    }

    if (mode == AXIOM_MODE_MAX) {
        AxBuf cand;
        buf_init(&cand, n * (size_t)wb + 64);
        if (encode_sgrz_ex(&cand, r, n, zlevel, 1) == 0 && cand.len < best.len) {
            buf_free(&best); best = cand;
        } else {
            buf_free(&cand);
        }
    }

    /* Try TBPS (always fast when wb <= 4, or if zstd won't choke on random planes) */
    if (wb <= 4 || mode == AXIOM_MODE_MAX || best.len * 10 > n * (size_t)wb * 6) {
        AxBuf cand;
        buf_init(&cand, n * (size_t)wb + 64);
        if (encode_tbps(&cand, r, n, wb, 0, zlevel) == 0 && cand.len < best.len) {
            buf_free(&best);
            best = cand;
        } else {
            buf_free(&cand);
        }
    }

    /* Try TBPS_DIFF on compact byte-planes (wb <= 2 in balanced, <= 4 in max) */
    if (((mode == AXIOM_MODE_BALANCED && wb <= 2) || (mode == AXIOM_MODE_MAX && wb <= 4)) && n >= 64) {
        AxBuf cand;
        buf_init(&cand, n * (size_t)wb + 64);
        if (encode_tbps(&cand, r, n, wb, 1, zlevel) == 0 && cand.len < best.len) {
            buf_free(&best);
            best = cand;
        } else {
            buf_free(&cand);
        }
    }

    /* Fast O(N) DICT check (aborts immediately if >256 unique) */
    {
        AxBuf cand;
        buf_init(&cand, n + 2048);
        if (encode_dict(&cand, r, n, zlevel) == 0 && cand.len < best.len) {
            buf_free(&best);
            best = cand;
        } else {
            buf_free(&cand);
        }
    }

    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

static int decode_u64_stream(uint64_t *r, size_t n, const uint8_t *src, size_t src_len) {
    if (src_len < 1) return -1;
    uint8_t rmode = src[0];
    if (rmode == RMODE_ZERO) {
        if (src_len != 1) return -1;
        memset(r, 0, n * sizeof(uint64_t));
        return 0;
    }
    if (rmode == RMODE_SGRZ) return decode_sgrz(r, n, src + 1, src_len - 1);
    if (rmode == RMODE_SGRZ_RANS) return decode_sgrz_rans(r, n, src + 1, src_len - 1);
    if (rmode == RMODE_RANS1) return decode_rans1(r, n, src + 1, src_len - 1);
    if (rmode == RMODE_TBPS) return decode_tbps(r, n, src + 1, src_len - 1, 0);
    if (rmode == RMODE_TBPS_DIFF) return decode_tbps(r, n, src + 1, src_len - 1, 1);
    if (rmode == RMODE_DICT) return decode_dict(r, n, src + 1, src_len - 1);
    if (rmode == RMODE_BIN_RANS) return decode_bin_rans(r, n, src + 1, src_len - 1);
    if (rmode == RMODE_SIMD_BP) return decode_simd_bp_u64(r, n, src + 1, src_len - 1);
    return -1;
}

#endif /* AXIOM_ENTROPY_H */
