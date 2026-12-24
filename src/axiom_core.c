/*
 * axiom_core.c -- Axiom: Unified High-Speed Lossless IEEE-754 Binary64 Compressor.
 *
 * Pure C11 + libzstd. Zero subprocesses, zero Python loops, strict non-FMA
 * determinism (#pragma STDC FP_CONTRACT OFF), bit-exact reconstruction across
 * all finite binary64 bit patterns (including -0.0, subnormals, +-1e308).
 *
 * Exports:
 *   int axiom_encode(const double *x, uint32_t rows, uint32_t cols, int mode,
 *                   uint8_t **out_buf, size_t *out_len, int *out_pipe);
 *   int axiom_decode(const uint8_t *blob, size_t blob_len,
 *                   double **out_x, uint32_t *out_rows, uint32_t *out_cols,
 *                   int *out_pipe);
 *   void axiom_free(void *p);
 */
#pragma STDC FP_CONTRACT OFF

#include <pthread.h>
#include "axiom_common.h"
#include "axiom_entropy.h"
#include "axiom_intpred.h"

#define AXIOM_IS_FAST(m) ((m) == AXIOM_MODE_FAST || (m) == AXIOM_MODE_ULTRA)

static void thread_cleanup_zstd(void) {
    if (g_cctx) { ZSTD_freeCCtx(g_cctx); g_cctx = NULL; }
    if (g_dctx) { ZSTD_freeDCtx(g_dctx); g_dctx = NULL; }
}

#include "axiom_pool.h"

/* =========================================================================
 * Helper: Sparse patch stream for off-grid exceptions + negative zeros
 * ========================================================================= */
static int encode_patches(AxBuf *out, const uint64_t *orig, const uint64_t *recon,
                          size_t n, int zlevel) {
    /* Collect positions where orig[i] != recon[i] */
    AxBuf raw;
    buf_init(&raw, 128);
    if (!raw.data) return -1;

    /* Separate -0.0 patches (recon == +0.0, orig == -0.0) from general word patches */
    size_t n_nz = 0, n_exc = 0;
    for (size_t i = 0; i < n; i++) {
        if (orig[i] != recon[i]) {
            if (orig[i] == (1ULL << 63) && recon[i] == 0ULL) n_nz++;
            else n_exc++;
        }
    }
    if (n_nz == 0 && n_exc == 0) {
        buf_free(&raw);
        return buf_push_u8(out, 0); /* 0 = no patches */
    }

    /* Emit flags: bit0 = has_nz, bit1 = has_exc, bit2 = nz_as_bitmap */
    uint8_t pflags = (n_nz ? 1 : 0) | (n_exc ? 2 : 0);
    int nz_bitmap = (n_nz > 0 && n_nz * 2 > (n + 7) / 8);
    if (nz_bitmap) pflags |= 4;
    if (buf_push_u8(&raw, pflags) != 0) { buf_free(&raw); return -1; }

    if (n_nz > 0) {
        if (nz_bitmap) {
            size_t nb = (n + 7) / 8;
            uint8_t *bm = (uint8_t *)calloc(nb, 1);
            if (!bm) { buf_free(&raw); return -1; }
            for (size_t i = 0; i < n; i++) {
                if (orig[i] == (1ULL << 63) && recon[i] == 0ULL) {
                    bm[i >> 3] |= (uint8_t)(1U << (i & 7));
                }
            }
            int rc = buf_push(&raw, bm, nb);
            free(bm);
            if (rc != 0) { buf_free(&raw); return -1; }
        } else {
            buf_push_varint(&raw, (uint64_t)n_nz);
            size_t prev = 0;
            for (size_t i = 0; i < n; i++) {
                if (orig[i] == (1ULL << 63) && recon[i] == 0ULL) {
                    buf_push_varint(&raw, (uint64_t)(i - prev));
                    prev = i + 1;
                }
            }
        }
    }

    if (n_exc > 0) {
        buf_push_varint(&raw, (uint64_t)n_exc);
        size_t prev = 0;
        for (size_t i = 0; i < n; i++) {
            if (orig[i] != recon[i] && !(orig[i] == (1ULL << 63) && recon[i] == 0ULL)) {
                buf_push_varint(&raw, (uint64_t)(i - prev));
                prev = i + 1;
            }
        }
        /* Store signed ordered-ULP delta as zigzag varint (far smaller than raw 8B!) */
        for (size_t i = 0; i < n; i++) {
            if (orig[i] != recon[i] && !(orig[i] == (1ULL << 63) && recon[i] == 0ULL)) {
                uint64_t d = ordered_u64(orig[i]) - ordered_u64(recon[i]);
                buf_push_varint(&raw, zigzag_u64(d));
            }
        }
    }

    /* Compress patch blob with zstd if beneficial */
    AxBuf zraw;
    buf_init(&zraw, ZSTD_compressBound(raw.len));
    int rc = 0;
    if (zraw.data && zstd_comp_into(&zraw, raw.data, raw.len, zlevel) == 0 && zraw.len < raw.len) {
        rc = buf_push_u8(out, 2); /* 2 = zstd compressed patches */
        if (rc == 0) rc = buf_push_u32(out, (uint32_t)zraw.len);
        if (rc == 0) rc = buf_push(out, zraw.data, zraw.len);
    } else {
        rc = buf_push_u8(out, 1); /* 1 = raw patches */
        if (rc == 0) rc = buf_push_u32(out, (uint32_t)raw.len);
        if (rc == 0) rc = buf_push(out, raw.data, raw.len);
    }
    buf_free(&zraw);
    buf_free(&raw);
    return rc;
}

static int decode_patches(uint64_t *recon, size_t n, const uint8_t *src, size_t src_len,
                          size_t *consumed) {
    if (src_len < 1) return -1;
    uint8_t mode = src[0];
    if (mode == 0) {
        *consumed = 1;
        return 0;
    }
    if (mode != 1 && mode != 2) return -1;
    if (src_len < 5) return -1;
    uint32_t plen = get_u32(src + 1);
    if (5 + (size_t)plen > src_len) return -1;
    *consumed = 5 + (size_t)plen;

    AxBuf dec;
    const uint8_t *pbuf;
    size_t pbuf_len;
    dec.data = NULL;
    if (mode == 2) {
        buf_init(&dec, 256);
        size_t cap = n * 16 + 4096;
        if (zstd_decomp_bounded(&dec, cap, src + 5, plen) != 0) {
            buf_free(&dec);
            return -1;
        }
        pbuf = dec.data;
        pbuf_len = dec.len;
    } else {
        pbuf = src + 5;
        pbuf_len = plen;
    }

    size_t pos = 0;
    if (pos >= pbuf_len) { buf_free(&dec); return -1; }
    uint8_t pflags = pbuf[pos++];
    if (pflags & ~7) { buf_free(&dec); return -1; }

    if (pflags & 1) {
        if (pflags & 4) {
            size_t nb = (n + 7) / 8;
            if (pos + nb > pbuf_len) { buf_free(&dec); return -1; }
            const uint8_t *bm = pbuf + pos;
            pos += nb;
            for (size_t i = 0; i < n; i++) {
                if (bm[i >> 3] & (1U << (i & 7))) {
                    recon[i] = (1ULL << 63);
                }
            }
        } else {
            uint64_t n_nz = 0;
            if (read_varint(pbuf, pbuf_len, &pos, &n_nz) != 0 || n_nz > n) {
                buf_free(&dec); return -1;
            }
            size_t idx = 0;
            for (uint64_t k = 0; k < n_nz; k++) {
                uint64_t gap = 0;
                if (read_varint(pbuf, pbuf_len, &pos, &gap) != 0) { buf_free(&dec); return -1; }
                idx += (size_t)gap;
                if (idx >= n) { buf_free(&dec); return -1; }
                recon[idx] = (1ULL << 63);
                idx++;
            }
        }
    }

    if (pflags & 2) {
        uint64_t n_exc = 0;
        if (read_varint(pbuf, pbuf_len, &pos, &n_exc) != 0 || n_exc > n) {
            buf_free(&dec); return -1;
        }
        size_t *idxs = (size_t *)malloc((size_t)n_exc * sizeof(size_t));
        if (!idxs) { buf_free(&dec); return -1; }
        size_t idx = 0;
        for (uint64_t k = 0; k < n_exc; k++) {
            uint64_t gap = 0;
            if (read_varint(pbuf, pbuf_len, &pos, &gap) != 0) { free(idxs); buf_free(&dec); return -1; }
            idx += (size_t)gap;
            if (idx >= n) { free(idxs); buf_free(&dec); return -1; }
            idxs[k] = idx;
            idx++;
        }
        for (uint64_t k = 0; k < n_exc; k++) {
            uint64_t zz = 0;
            if (read_varint(pbuf, pbuf_len, &pos, &zz) != 0) { free(idxs); buf_free(&dec); return -1; }
            uint64_t d = unzigzag_u64(zz);
            size_t ii = idxs[k];
            recon[ii] = unordered_u64(ordered_u64(recon[ii]) + d);
        }
        free(idxs);
    }

    int ok = (pos == pbuf_len) ? 0 : -1;
    buf_free(&dec);
    return ok;
}

/* =========================================================================
 * Helper: URAL Lattice Discovery on a 1D sample (O(K log K), < 0.05 ms)
 * ========================================================================= */
typedef struct {
    uint8_t kind;
    int8_t exp;
    double anchor;
    double step;
    double match_frac;
    int max_bits;
} LatticeCand;

static int cmp_f64_asc(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static int eval_lattice_sample(const double *samp, size_t K, LatticeCand *cand) {
    size_t good = 0;
    int max_b = 0;
    double inv_step = 0.0;
    if (cand->kind == LAT_DEC) inv_step = pow10_pos((int)cand->exp);
    else if (cand->kind == LAT_DYADIC) inv_step = pow2_signed((int)cand->exp);
    else if (cand->kind == LAT_DEC_MUL) inv_step = 1.0 / pow10_pos((int)cand->exp);
    else if (cand->kind == LAT_STEP && cand->step > 0.0) inv_step = 1.0 / cand->step;
    else return 0;

    int has_anchor = (f64_to_u64(cand->anchor) != 0ULL);
    for (size_t i = 0; i < K; i++) {
        double v = samp[i];
        uint64_t uv = f64_to_u64(v);
        if (uv == (1ULL << 63)) { good++; continue; } /* -0.0 handled cheaply */
        double diff = has_anchor ? (v - cand->anchor) : v;
        double qf = rint(diff * inv_step);
        if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0) continue; /* 2^52 */
        int64_t q = (int64_t)qf;
        double rec = lattice_reconstruct(q, cand->kind, cand->exp, cand->anchor, cand->step);
        int ok = (f64_to_u64(rec) == uv);
        if (!ok) {
            for (int dk = -1; dk <= 1; dk += 2) {
                double r2 = lattice_reconstruct(q + dk, cand->kind, cand->exp, cand->anchor, cand->step);
                if (f64_to_u64(r2) == uv) { q += dk; ok = 1; break; }
            }
        }
        if (ok) {
            good++;
            int bl = bitlen64(zigzag_u64((uint64_t)q));
            if (bl > max_b) max_b = bl;
        }
    }
    cand->match_frac = (double)good / (double)K;
    cand->max_bits = max_b;
    return good > 0;
}

/* Discover top 1..2 lattice candidates for a sample array `samp[0..K-1]` */
static int discover_lattices(const double *samp, size_t K, LatticeCand *out_cands, int max_out) {
    if (K == 0) return 0;

    /* 1. Exact/robust dyadic probe via 1-cycle ctz64 */
    int b_vals[1024];
    size_t n_nz = 0;
    size_t K_lim = K < 1024 ? K : 1024;
    for (size_t i = 0; i < K_lim; i++) {
        uint64_t u = f64_to_u64(samp[i]);
        if ((u & ~(1ULL << 63)) == 0ULL) continue;
        int e = (int)((u >> 52) & 0x7FFULL);
        uint64_t frac = u & ((1ULL << 52) - 1ULL);
        uint64_t m = (e > 0) ? (frac | (1ULL << 52)) : frac;
        int tz = ctz64(m);
        int eff_e = (e > 0) ? e : 1;
        int req = 1075 - eff_e - tz; /* x = odd_int * 2^(-req) */
        b_vals[n_nz++] = req;
    }

    LatticeCand pool[16];
    int npool = 0;

    if (n_nz > 0) {
        /* Find max and 98th percentile of req */
        int bmax = b_vals[0];
        for (size_t i = 1; i < n_nz; i++) if (b_vals[i] > bmax) bmax = b_vals[i];
        /* Simple partial selection for 98% quantile */
        int b98 = bmax;
        if (n_nz >= 20) {
            /* Insertion sort on small array or quick copy */
            int tmp[1024];
            memcpy(tmp, b_vals, n_nz * sizeof(int));
            for (size_t i = 1; i < n_nz; i++) {
                int key = tmp[i];
                size_t j = i;
                while (j > 0 && tmp[j - 1] > key) { tmp[j] = tmp[j - 1]; j--; }
                tmp[j] = key;
            }
            b98 = tmp[(n_nz * 98) / 100];
        }
        int try_b[2] = { bmax, b98 };
        for (int t = 0; t < 2; t++) {
            int b = try_b[t];
            if (t == 1 && b == try_b[0]) continue;
            if (b >= -20 && b <= 52) {
                LatticeCand c = { LAT_DYADIC, (int8_t)b, 0.0, 0.0, 0.0, 64 };
                if (eval_lattice_sample(samp, K, &c) && c.match_frac >= 0.90) {
                    pool[npool++] = c;
                }
            }
        }
    } else {
        /* All zeros! */
        LatticeCand c = { LAT_DYADIC, 0, 0.0, 0.0, 1.0, 0 };
        pool[npool++] = c;
    }

    /* 2. Exact/robust decimal probe (anchor = 0, d = 0..15) */
    for (int d = 0; d <= 15 && npool < 12; d++) {
        LatticeCand c = { LAT_DEC, (int8_t)d, 0.0, 0.0, 0.0, 64 };
        if (eval_lattice_sample(samp, K, &c) && c.match_frac >= 0.85) {
            pool[npool++] = c;
            if (c.match_frac >= 0.999) break; /* smallest exact decimal exponent found */
        }
    }

    /* 3. Difference-Annihilated Affine Lattice Discovery (Original Approach 1!)
     *    Sort up to 512 unique sample values -> positive diffs annihilate any offset `a`! */
    if (npool == 0 || pool[0].match_frac < 0.995) {
        size_t nu = K < 512 ? K : 512;
        double uvals[512];
        memcpy(uvals, samp, nu * sizeof(double));
        qsort(uvals, nu, sizeof(double), cmp_f64_asc);
        /* Deduplicate */
        size_t m = 0;
        for (size_t i = 0; i < nu; i++) {
            if (m == 0 || uvals[i] != uvals[m - 1]) uvals[m++] = uvals[i];
        }
        if (m >= 4) {
            double diffs[512];
            size_t nd = 0;
            for (size_t i = 1; i < m; i++) {
                double df = uvals[i] - uvals[i - 1];
                if (df > 0.0 && isfinite(df)) diffs[nd++] = df;
            }
            if (nd >= 3) {
                qsort(diffs, nd, sizeof(double), cmp_f64_asc);
                /* Candidate anchor: first element samp[0] and median uvals[m/2] */
                double anchors[2] = { samp[0], uvals[m / 2] };
                int n_anc = (anchors[1] == anchors[0]) ? 1 : 2;
                /* Candidate steps from smallest & 5th-percentile positive diff */
                double d_cands[2] = { diffs[0], diffs[nd / 20] };
                int n_dc = (d_cands[1] == d_cands[0]) ? 1 : 2;
                int tried_dec[16] = {0};

                for (int di = 0; di < n_dc && npool < 15; di++) {
                    double step = d_cands[di];
                    if (step <= 0.0) continue;
                    double inv = 1.0 / step;
                    if (!isfinite(inv)) continue;
                    /* Check nearest decimal exponent d in 0..14 */
                    double l10 = log10(inv);
                    int d0 = (int)llround(l10);
                    for (int dd = d0 - 1; dd <= d0 + 1; dd++) {
                        if (dd >= 0 && dd <= 14 && !tried_dec[dd]) {
                            tried_dec[dd] = 1;
                            for (int ai = 0; ai < n_anc && npool < 15; ai++) {
                                LatticeCand c = { LAT_DEC, (int8_t)dd, anchors[ai], 0.0, 0.0, 64 };
                                if (eval_lattice_sample(samp, K, &c) && c.match_frac >= 0.95) {
                                    pool[npool++] = c;
                                    break;
                                }
                            }
                        }
                    }
                    /* Check nearest dyadic exponent b in -14..42 */
                    int b0 = (int)llround(log2(inv));
                    if (b0 >= -14 && b0 <= 42) {
                        for (int ai = 0; ai < n_anc && npool < 15; ai++) {
                            LatticeCand c = { LAT_DYADIC, (int8_t)b0, anchors[ai], 0.0, 0.0, 64 };
                            if (eval_lattice_sample(samp, K, &c) && c.match_frac >= 0.95) {
                                pool[npool++] = c;
                                break;
                            }
                        }
                    }
                    /* Also check exact step itself (captures 0.5, 0.25, 0.005, 1/12, arbitrary ADC step!) */
                    if (npool < 15) {
                        LatticeCand c = { LAT_STEP, 0, anchors[0], step, 0.0, 64 };
                        if (eval_lattice_sample(samp, K, &c) && c.match_frac >= 0.98) {
                            pool[npool++] = c;
                        }
                    }
                }
            }
        }
    }

    if (npool == 0) return 0;

    /* Rank pool: prefer highest match_frac (within 0.005), then smallest max_bits, then zero anchor */
    int chosen = 0;
    int used[16] = {0};
    for (int k = 0; k < max_out && k < npool; k++) {
        int best_i = -1;
        double best_score = 1e30;
        for (int i = 0; i < npool; i++) {
            if (used[i]) continue;
            /* Estimated total bits/elem: match_frac * max_bits + (1-match_frac)*64 */
            double sc = pool[i].match_frac * (double)pool[i].max_bits
                      + (1.0 - pool[i].match_frac) * 72.0
                      + (f64_to_u64(pool[i].anchor) != 0ULL ? 0.05 : 0.0);
            if (sc < best_score) {
                best_score = sc;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        used[best_i] = 1;
        out_cands[chosen++] = pool[best_i];
    }
    return chosen;
}

/* Integerize full array on a lattice; returns count of off-grid exceptions (excl -0.0) */
static size_t integerize_lattice(const double *x, size_t n, const LatticeCand *c,
                                 int64_t *q_out, uint64_t *recon_out) {
    int has_anchor = (f64_to_u64(c->anchor) != 0ULL);
    if (!has_anchor && (c->kind == LAT_DEC || c->kind == LAT_DYADIC)) {
        return simd_integerize_zero_anchor(x, n, c->kind, c->exp, q_out, recon_out);
    }
    double inv_step = 0.0;
    if (c->kind == LAT_DEC) inv_step = pow10_pos((int)c->exp);
    else if (c->kind == LAT_DYADIC) inv_step = pow2_signed((int)c->exp);
    else if (c->kind == LAT_DEC_MUL) inv_step = 1.0 / pow10_pos((int)c->exp);
    else inv_step = 1.0 / c->step;

    size_t n_exc = 0;
    for (size_t i = 0; i < n; i++) {
        double v = x[i];
        uint64_t uv = f64_to_u64(v);
        if (uv == (1ULL << 63) && !has_anchor) {
            q_out[i] = 0;
            recon_out[i] = 0ULL;
            continue;
        }
        double diff = has_anchor ? (v - c->anchor) : v;
        double qf = rint(diff * inv_step);
        if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0) {
            q_out[i] = 0;
            recon_out[i] = f64_to_u64(lattice_reconstruct(0, c->kind, c->exp, c->anchor, c->step));
            if (recon_out[i] != uv) n_exc++;
            continue;
        }
        int64_t q = (int64_t)qf;
        double rec = lattice_reconstruct(q, c->kind, c->exp, c->anchor, c->step);
        uint64_t ur = f64_to_u64(rec);
        if (ur != uv) {
            int found = 0;
            for (int dk = -1; dk <= 1; dk += 2) {
                double r2 = lattice_reconstruct(q + dk, c->kind, c->exp, c->anchor, c->step);
                uint64_t u2 = f64_to_u64(r2);
                if (u2 == uv) { q += dk; ur = u2; found = 1; break; }
            }
            if (!found) {
                for (int dk = -2; dk <= 2; dk += 4) {
                    double r2 = lattice_reconstruct(q + dk, c->kind, c->exp, c->anchor, c->step);
                    uint64_t u2 = f64_to_u64(r2);
                    if (u2 == uv) { q += dk; ur = u2; found = 1; break; }
                }
            }
            if (!found) n_exc++;
        }
        q_out[i] = q;
        recon_out[i] = ur;
    }
    return n_exc;
}

/* =========================================================================
 * PIPELINE 0: RAW / Shuffled Zstd (row-major, col-major, raw)
 * ========================================================================= */
static int encode_pipe_raw(AxBuf *out, const double *x, uint32_t t, uint32_t w, int mode) {
    size_t n = (size_t)t * (size_t)w;
    int zlevel = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);
    const uint64_t *xu = (const uint64_t *)x;

    AxBuf best;
    buf_init(&best, n * 8 + 64);

    /* Submode 0: raw unshuffled (zero expansion on random bytes via zstd raw block) */
    buf_push_u8(&best, 0);
    if (zstd_comp_into(&best, x, n * 8, zlevel) != 0) { buf_free(&best); return -1; }

    /* Submode 1: byte-shuffled row-major */
    {
        AxBuf c;
        buf_init(&c, n * 8 + 64);
        buf_push_u8(&c, 1);
        if (encode_tbps(&c, xu, n, 8, 0, zlevel) == 0 && c.len < best.len) {
            buf_free(&best); best = c;
        } else {
            buf_free(&c);
        }
    }

    /* Submode 2: byte-shuffled column-major (when t > 1 && w > 1) */
    if (t > 1 && w > 1 && !AXIOM_IS_FAST(mode)) {
        uint64_t *xt = (uint64_t *)malloc(n * sizeof(uint64_t));
        if (xt) {
            transpose_u64(xu, xt, t, w);
            AxBuf c;
            buf_init(&c, n * 8 + 64);
            buf_push_u8(&c, 2);
            if (encode_tbps(&c, xt, n, 8, 0, zlevel) == 0 && c.len < best.len) {
                buf_free(&best); best = c;
            } else {
                buf_free(&c);
            }
            free(xt);
        }
    }

    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

static int decode_pipe_raw(double *x, uint32_t t, uint32_t w,
                           const uint8_t *src, size_t len) {
    if (len < 1) return -1;
    size_t n = (size_t)t * (size_t)w;
    uint8_t sub = src[0];
    if (sub == 0) {
        return zstd_decomp_exact(x, n * 8, src + 1, len - 1);
    }
    if (sub == 1) {
        return decode_u64_stream((uint64_t *)x, n, src + 1, len - 1);
    }
    if (sub == 2) {
        uint64_t *xt = (uint64_t *)malloc(n * sizeof(uint64_t));
        if (!xt) return -1;
        int rc = decode_u64_stream(xt, n, src + 1, len - 1);
        if (rc == 0) transpose_u64(xt, (uint64_t *)x, w, t);
        free(xt);
        return rc;
    }
    if (sub == 3) {
        if (len - 1 != n * 8) return -1;
        memcpy(x, src + 1, n * 8);
        return 0;
    }
    return -1;
}

/* =========================================================================
 * PIPELINE 1: URAL Global / Affine Lattice + 15-Predictor 2-D Bank
 * ========================================================================= */
static int encode_pipe_lattice_global(AxBuf *out, const double *x, uint32_t t, uint32_t w,
                                      const LatticeCand *cands, int ncands, int mode) {
    size_t n = (size_t)t * (size_t)w;
    int zlevel = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);
    const uint64_t *xu = (const uint64_t *)x;

    int64_t *q = (int64_t *)malloc(n * sizeof(int64_t));
    uint64_t *recon = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *res_t = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!q || !recon || !res || !res_t) {
        free(q); free(recon); free(res); free(res_t);
        return -1;
    }

    AxBuf best;
    best.data = NULL;
    best.len = (size_t)-1;
    int top_p = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 2 : 4);

    for (int ci = 0; ci < ncands; ci++) {
        const LatticeCand *c = &cands[ci];
        size_t n_exc = integerize_lattice(x, n, c, q, recon);
        /* Reject if too many off-grid elements (>15%) */
        if (n_exc * 100 > n * 15 && n_exc > 4) continue;

        /* Encode sparse patches once for this lattice */
        AxBuf pbuf;
        buf_init(&pbuf, 64);
        if (encode_patches(&pbuf, xu, recon, n, zlevel) != 0) { buf_free(&pbuf); continue; }

        /* Fit 2-D fixed-point lifting weights (a, b, c) in < 10 us */
        int16_t la = 0, lb = 1024, lc = 0;
        fit_lift2d(q, t, w, &la, &lb, &lc);

        int pids[4];
        int npids = rank_int_predictors(q, t, w, la, lb, lc, pids, top_p);

        for (int pi = 0; pi < npids; pi++) {
            int pid = pids[pi];
            intpred_forward(q, res, t, w, pid, la, lb, lc);
            /* Temporal predictors (1..4) benefit hugely from col-major ordering! */
            int col_major = (pid >= IPRED_T1 && pid <= IPRED_T4 && w > 1 && t > 1) ? 1 : 0;
            const uint64_t *stream_in = res;
            if (col_major) {
                transpose_u64(res, res_t, t, w);
                stream_in = res_t;
            }

            AxBuf cand;
            buf_init(&cand, n * 2 + 128);
            uint8_t flags = (uint8_t)((f64_to_u64(c->anchor) != 0ULL ? 1 : 0)
                                    | (col_major ? 2 : 0)
                                    | (pid == IPRED_LIFT_2D ? 4 : 0));
            buf_push_u8(&cand, c->kind);
            buf_push_u8(&cand, (uint8_t)c->exp);
            buf_push_u8(&cand, (uint8_t)pid);
            buf_push_u8(&cand, flags);
            if (flags & 1) buf_push_u64(&cand, f64_to_u64(c->anchor));
            if (c->kind == LAT_STEP) buf_push_u64(&cand, f64_to_u64(c->step));
            if (flags & 4) {
                uint8_t ltmp[6];
                put_u16(ltmp, (uint16_t)la);
                put_u16(ltmp + 2, (uint16_t)lb);
                put_u16(ltmp + 4, (uint16_t)lc);
                buf_push(&cand, ltmp, 6);
            }
            buf_push(&cand, pbuf.data, pbuf.len);
            if (encode_u64_stream(&cand, stream_in, n, mode) == 0) {
                if (!best.data || cand.len < best.len) {
                    buf_free(&best);
                    best = cand;
                } else {
                    buf_free(&cand);
                }
            } else {
                buf_free(&cand);
            }
        }
        buf_free(&pbuf);
    }

    free(q); free(recon); free(res); free(res_t);
    if (!best.data) return -1;
    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

static int decode_pipe_lattice_global(double *x, uint32_t t, uint32_t w,
                                      const uint8_t *src, size_t len) {
    if (len < 4) return -1;
    size_t pos = 0;
    uint8_t kind = src[pos++];
    int8_t exp = (int8_t)src[pos++];
    int pid = (int)src[pos++];
    uint8_t flags = src[pos++];
    if (kind < LAT_DEC || kind > LAT_STEP || pid >= IPRED_COUNT || (flags & ~7)) return -1;

    double anchor = 0.0, step = 0.0;
    if (flags & 1) {
        if (pos + 8 > len) return -1;
        anchor = u64_to_f64(get_u64(src + pos));
        pos += 8;
    }
    if (kind == LAT_STEP) {
        if (pos + 8 > len) return -1;
        step = u64_to_f64(get_u64(src + pos));
        pos += 8;
    }
    int16_t la = 0, lb = 1024, lc = 0;
    if (flags & 4) {
        if (pos + 6 > len) return -1;
        la = (int16_t)get_u16(src + pos);
        lb = (int16_t)get_u16(src + pos + 2);
        lc = (int16_t)get_u16(src + pos + 4);
        pos += 6;
    }
    size_t n = (size_t)t * (size_t)w;
    size_t p_off = pos;
    /* Defer applying patches until after lattice reconstruction; first find patch size */
    if (p_off >= len) return -1;
    size_t p_len = 0;
    uint8_t pmode = src[p_off];
    if (pmode == 0) p_len = 1;
    else if (pmode == 1 || pmode == 2) {
        if (p_off + 5 > len) return -1;
        p_len = 5 + (size_t)get_u32(src + p_off + 1);
    } else return -1;
    if (p_off + p_len > len) return -1;
    pos = p_off + p_len;

    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    int64_t *q = (int64_t *)malloc(n * sizeof(int64_t));
    if (!res || !q) { free(res); free(q); return -1; }

    int rc = decode_u64_stream(res, n, src + pos, len - pos);
    if (rc == 0) {
        if (flags & 2) {
            uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
            if (!tmp) { rc = -1; }
            else {
                transpose_u64(res, tmp, w, t);
                rc = intpred_inverse(tmp, q, t, w, pid, la, lb, lc);
                free(tmp);
            }
        } else {
            rc = intpred_inverse(res, q, t, w, pid, la, lb, lc);
        }
    }
    if (rc == 0) {
        if (!(flags & 1) && (kind == LAT_DEC || kind == LAT_DYADIC)) {
            simd_reconstruct_zero_anchor(q, x, n, kind, exp);
        } else {
            for (size_t i = 0; i < n; i++) {
                x[i] = lattice_reconstruct(q[i], kind, exp, anchor, step);
            }
        }
        size_t consumed = 0;
        rc = decode_patches((uint64_t *)x, n, src + p_off, p_len, &consumed);
        if (consumed != p_len) rc = -1;
    }
    free(res);
    free(q);
    return rc;
}

/* =========================================================================
 * PIPELINE 2: Per-Column Heterogeneous Lattice + Cross-Column Lifting
 *   (Built for real-world multi-channel tables: motor, weather, seismic, etc.)
 * ========================================================================= */
static int encode_pipe_lattice_col(AxBuf *out, const double *x, uint32_t t, uint32_t w, int mode) {
    if (w < 2 || w > 512 || t < 8) return -1;
    int zlevel = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);

    /* Discover best lattice per column independently */
    LatticeCand *cols = (LatticeCand *)calloc(w, sizeof(LatticeCand));
    uint8_t *col_kp = (uint8_t *)calloc(w, 1); /* 0..4 temporal diff, or 5 = cross-col lift */
    uint16_t *col_ref = (uint16_t *)calloc(w, sizeof(uint16_t));
    int16_t *col_a = (int16_t *)calloc(w, sizeof(int16_t));
    int16_t *col_b = (int16_t *)calloc(w, sizeof(int16_t));
    double *samp = (double *)malloc(512 * sizeof(double));
    double *col_x = (double *)malloc((size_t)t * sizeof(double));
    int64_t **col_q = (int64_t **)calloc(w, sizeof(int64_t *));
    uint64_t *col_rec = (uint64_t *)malloc((size_t)t * sizeof(uint64_t));
    uint64_t *col_res = (uint64_t *)malloc((size_t)t * sizeof(uint64_t));
    uint64_t *col_tmp = (uint64_t *)malloc((size_t)t * sizeof(uint64_t));
    if (!cols || !col_kp || !col_ref || !col_a || !col_b || !samp || !col_x || !col_q || !col_rec || !col_res || !col_tmp) {
        free(cols); free(col_kp); free(col_ref); free(col_a); free(col_b);
        free(samp); free(col_x); free(col_q); free(col_rec); free(col_res); free(col_tmp);
        return -1;
    }

    size_t K = (t < 512) ? t : 512;
    int n_lat_cols = 0;

    AxBuf body;
    buf_init(&body, (size_t)t * w * 2 + 256);

    for (uint32_t j = 0; j < w; j++) {
        for (uint32_t i = 0; i < t; i++) col_x[i] = x[(size_t)i * w + j];
        for (size_t s = 0; s < K; s++) {
            size_t idx = (K == t) ? s : (s * (t - 1) / (K - 1));
            samp[s] = col_x[idx];
        }
        LatticeCand lc;
        int found = discover_lattices(samp, K, &lc, 1);
        if (found > 0 && lc.match_frac >= 0.90) {
            col_q[j] = (int64_t *)malloc((size_t)t * sizeof(int64_t));
            size_t n_exc = integerize_lattice(col_x, t, &lc, col_q[j], col_rec);
            if (n_exc * 100 <= (size_t)t * 10 || n_exc <= 2) {
                cols[j] = lc;
                n_lat_cols++;
                continue;
            }
            free(col_q[j]);
            col_q[j] = NULL;
        }
        cols[j].kind = LAT_RAW;
    }

    if (n_lat_cols == 0) {
        buf_free(&body);
        for (uint32_t j = 0; j < w; j++) free(col_q[j]);
        free(cols); free(col_kp); free(col_ref); free(col_a); free(col_b);
        free(samp); free(col_x); free(col_q); free(col_rec); free(col_res); free(col_tmp);
        return -1;
    }

    /* Check if all columns have identical lattice (handled better by Pipeline 1!) */
    int all_same = (n_lat_cols == (int)w);
    if (all_same) {
        for (uint32_t j = 1; j < w; j++) {
            if (cols[j].kind != cols[0].kind || cols[j].exp != cols[0].exp ||
                f64_to_u64(cols[j].anchor) != f64_to_u64(cols[0].anchor) ||
                f64_to_u64(cols[j].step) != f64_to_u64(cols[0].step)) {
                all_same = 0;
                break;
            }
        }
    }
    if (all_same && w > 16) {
        /* Pipeline 1 handles uniform grids with 2D predictors; only run per-col for small W */
        buf_free(&body);
        for (uint32_t j = 0; j < w; j++) free(col_q[j]);
        free(cols); free(col_kp); free(col_ref); free(col_a); free(col_b);
        free(samp); free(col_x); free(col_q); free(col_rec); free(col_res); free(col_tmp);
        return -1;
    }

    /* Encode each column cleanly */
    AxBuf col_meta;
    buf_init(&col_meta, (size_t)w * 20 + 16);

    for (uint32_t j = 0; j < w; j++) {
        for (uint32_t i = 0; i < t; i++) col_x[i] = x[(size_t)i * w + j];

        if (cols[j].kind == LAT_RAW) {
            /* Predict raw float64 column with best temporal k in {0, 1, 2} ordered-ULP! */
            const uint64_t *xu = (const uint64_t *)col_x;
            int best_fk = 0;
            uint64_t best_sc = ~0ULL;
            for (int fk = 0; fk <= 2; fk++) {
                if (fk == 0) {
                    for (uint32_t i = 0; i < t; i++) col_tmp[i] = xu[i];
                } else if (fk == 1) {
                    col_tmp[0] = ordered_u64(xu[0]);
                    for (uint32_t i = 1; i < t; i++) {
                        col_tmp[i] = zigzag_u64(ordered_u64(xu[i]) - ordered_u64(xu[i - 1]));
                    }
                } else {
                    col_tmp[0] = ordered_u64(xu[0]);
                    col_tmp[1] = zigzag_u64(ordered_u64(xu[1]) - ordered_u64(xu[0]));
                    for (uint32_t i = 2; i < t; i++) {
                        double p = 2.0 * col_x[i - 1] - col_x[i - 2];
                        col_tmp[i] = zigzag_u64(ordered_u64(xu[i]) - ordered_u64(f64_to_u64(p)));
                    }
                }
                uint64_t sc = score_zigzag_bits(col_tmp, t);
                if (sc < best_sc) { best_sc = sc; best_fk = fk; }
            }
            if (best_fk == 0) {
                for (uint32_t i = 0; i < t; i++) col_res[i] = xu[i];
            } else if (best_fk == 1) {
                col_res[0] = ordered_u64(xu[0]);
                for (uint32_t i = 1; i < t; i++) {
                    col_res[i] = zigzag_u64(ordered_u64(xu[i]) - ordered_u64(xu[i - 1]));
                }
            } else {
                col_res[0] = ordered_u64(xu[0]);
                col_res[1] = zigzag_u64(ordered_u64(xu[1]) - ordered_u64(xu[0]));
                for (uint32_t i = 2; i < t; i++) {
                    double p = 2.0 * col_x[i - 1] - col_x[i - 2];
                    col_res[i] = zigzag_u64(ordered_u64(xu[i]) - ordered_u64(f64_to_u64(p)));
                }
            }
            buf_push_u8(&col_meta, LAT_RAW);
            buf_push_u8(&col_meta, (uint8_t)best_fk);
            AxBuf cb;
            buf_init(&cb, (size_t)t * 8 + 64);
            encode_u64_stream(&cb, col_res, t, mode);
            buf_push_u32(&body, (uint32_t)cb.len);
            buf_push(&body, cb.data, cb.len);
            buf_free(&cb);
            continue;
        }

        /* Integerized column j: re-compute recon for patches */
        integerize_lattice(col_x, t, &cols[j], col_q[j], col_rec);

        /* Pick best 1-D temporal predictor k in 0..4 analytically */
        int best_k = 0;
        uint64_t best_sc = ~0ULL;
        for (int k = 0; k <= 4; k++) {
            if (t <= (uint32_t)k) break;
            intpred_forward(col_q[j], col_tmp, t, 1, k, 0, 0, 0);
            uint64_t sc = score_zigzag_bits(col_tmp, t);
            if (sc < best_sc) { best_sc = sc; best_k = k; }
        }
        col_kp[j] = (uint8_t)best_k;

        /* Original Approach 2: Cross-Channel Fixed-Point Lifting!
         * Test predicting q[t, j] from best earlier integer column ref < j:
         *   pred = floor((a * q[t, ref] + b * q[t-1, j] + 512) / 1024) */
        if (j > 0 && w <= 64 && t >= 16) {
            int max_prev = (j < 8) ? (int)j : 8;
            for (int rj = (int)j - 1; rj >= (int)j - max_prev; rj--) {
                if (!col_q[rj]) continue;
                /* 2x2 OLS on sample: y = q[i, j] - q[i-1, j] vs x0 = q[i, rj] - q[i-1, rj] */
                double sxx = 0, sxy = 0;
                size_t step = (t > 256) ? (t / 256) : 1;
                for (size_t i = 1; i < t; i += step) {
                    double dx = (double)(col_q[rj][i] - col_q[rj][i - 1]);
                    double dy = (double)(col_q[j][i] - col_q[j][i - 1]);
                    sxx += dx * dx;
                    sxy += dx * dy;
                }
                if (sxx > 1e-6) {
                    double alpha = sxy / sxx;
                    if (isfinite(alpha) && fabs(alpha) > 0.05 && fabs(alpha) < 15.0) {
                        int16_t qa = (int16_t)llround(alpha * 1024.0);
                        if (qa != 0) {
                            /* Evaluate residual: dq_j - floor((qa * dq_ref + 512)/1024) */
                            col_tmp[0] = zigzag_u64((uint64_t)col_q[j][0]);
                            for (uint32_t i = 1; i < t; i++) {
                                int64_t dref = col_q[rj][i] - col_q[rj][i - 1];
                                int64_t dj = col_q[j][i] - col_q[j][i - 1];
                                __int128 num = (__int128)qa * (__int128)dref + 512;
                                int64_t pr = (int64_t)((num >= 0) ? (num >> 10) : -(((-num) + 1023) >> 10));
                                col_tmp[i] = zigzag_u64((uint64_t)dj - (uint64_t)pr);
                            }
                            uint64_t sc = score_zigzag_bits(col_tmp, t) + 16; /* model penalty */
                            if (sc < best_sc) {
                                best_sc = sc;
                                col_kp[j] = 5; /* cross-col diff lifting */
                                col_ref[j] = (uint16_t)rj;
                                col_a[j] = qa;
                            }
                        }
                    }
                }
            }
        }

        /* Compute final column residuals */
        if (col_kp[j] == 5) {
            int rj = col_ref[j];
            int16_t qa = col_a[j];
            col_res[0] = zigzag_u64((uint64_t)col_q[j][0]);
            for (uint32_t i = 1; i < t; i++) {
                int64_t dref = col_q[rj][i] - col_q[rj][i - 1];
                int64_t dj = col_q[j][i] - col_q[j][i - 1];
                __int128 num = (__int128)qa * (__int128)dref + 512;
                int64_t pr = (int64_t)((num >= 0) ? (num >> 10) : -(((-num) + 1023) >> 10));
                col_res[i] = zigzag_u64((uint64_t)dj - (uint64_t)pr);
            }
        } else {
            intpred_forward(col_q[j], col_res, t, 1, col_kp[j], 0, 0, 0);
        }

        uint8_t cflags = (f64_to_u64(cols[j].anchor) != 0ULL) ? 1 : 0;
        buf_push_u8(&col_meta, (uint8_t)(cols[j].kind | (cflags << 4)));
        buf_push_u8(&col_meta, (uint8_t)cols[j].exp);
        buf_push_u8(&col_meta, col_kp[j]);
        if (cflags & 1) buf_push_u64(&col_meta, f64_to_u64(cols[j].anchor));
        if (cols[j].kind == LAT_STEP) buf_push_u64(&col_meta, f64_to_u64(cols[j].step));
        if (col_kp[j] == 5) {
            uint8_t xtmp[4];
            put_u16(xtmp, col_ref[j]);
            put_u16(xtmp + 2, (uint16_t)col_a[j]);
            buf_push(&col_meta, xtmp, 4);
        }

        AxBuf cb;
        buf_init(&cb, (size_t)t * 2 + 64);
        encode_patches(&cb, (const uint64_t *)col_x, col_rec, t, zlevel);
        encode_u64_stream(&cb, col_res, t, mode);
        buf_push_u32(&body, (uint32_t)cb.len);
        buf_push(&body, cb.data, cb.len);
        buf_free(&cb);
    }

    int rc = buf_push_u32(out, (uint32_t)col_meta.len);
    if (rc == 0) rc = buf_push(out, col_meta.data, col_meta.len);
    if (rc == 0) rc = buf_push(out, body.data, body.len);

    buf_free(&col_meta);
    buf_free(&body);
    for (uint32_t j = 0; j < w; j++) free(col_q[j]);
    free(cols); free(col_kp); free(col_ref); free(col_a); free(col_b);
    free(samp); free(col_x); free(col_q); free(col_rec); free(col_res); free(col_tmp);
    return rc;
}

static int decode_pipe_lattice_col(double *x, uint32_t t, uint32_t w,
                                   const uint8_t *src, size_t len) {
    if (len < 4 || w > 512) return -1;
    uint32_t mlen = get_u32(src);
    if (4 + (size_t)mlen > len) return -1;
    const uint8_t *meta = src + 4;
    size_t mpos = 0;
    size_t bpos = 4 + (size_t)mlen;

    int64_t **col_q = (int64_t **)calloc(w, sizeof(int64_t *));
    uint64_t *col_res = (uint64_t *)malloc((size_t)t * sizeof(uint64_t));
    uint64_t *col_u = (uint64_t *)malloc((size_t)t * sizeof(uint64_t));
    if (!col_q || !col_res || !col_u) {
        free(col_q); free(col_res); free(col_u);
        return -1;
    }

    int rc = 0;
    for (uint32_t j = 0; j < w && rc == 0; j++) {
        if (mpos >= mlen || bpos + 4 > len) { rc = -1; break; }
        uint8_t tag = meta[mpos++];
        uint8_t kind = tag & 0x0F;
        uint8_t cflags = tag >> 4;
        uint32_t clen = get_u32(src + bpos);
        bpos += 4;
        if (bpos + clen > len) { rc = -1; break; }
        const uint8_t *cb = src + bpos;
        bpos += clen;

        if (kind == LAT_RAW) {
            if (mpos >= mlen) { rc = -1; break; }
            uint8_t fk = meta[mpos++];
            if (fk > 2) { rc = -1; break; }
            if (decode_u64_stream(col_res, t, cb, clen) != 0) { rc = -1; break; }
            if (fk == 0) {
                for (uint32_t i = 0; i < t; i++) x[(size_t)i * w + j] = u64_to_f64(col_res[i]);
            } else if (fk == 1) {
                uint64_t o = col_res[0];
                x[j] = u64_to_f64(unordered_u64(o));
                for (uint32_t i = 1; i < t; i++) {
                    o += unzigzag_u64(col_res[i]);
                    x[(size_t)i * w + j] = u64_to_f64(unordered_u64(o));
                }
            } else {
                uint64_t o0 = col_res[0];
                x[j] = u64_to_f64(unordered_u64(o0));
                if (t > 1) {
                    uint64_t o1 = o0 + unzigzag_u64(col_res[1]);
                    x[(size_t)w + j] = u64_to_f64(unordered_u64(o1));
                }
                for (uint32_t i = 2; i < t; i++) {
                    double p = 2.0 * x[(size_t)(i - 1) * w + j] - x[(size_t)(i - 2) * w + j];
                    uint64_t o = ordered_u64(f64_to_u64(p)) + unzigzag_u64(col_res[i]);
                    x[(size_t)i * w + j] = u64_to_f64(unordered_u64(o));
                }
            }
            continue;
        }

        if (kind < LAT_DEC || kind > LAT_STEP || mpos + 2 > mlen) { rc = -1; break; }
        int8_t exp = (int8_t)meta[mpos++];
        uint8_t kp = meta[mpos++];
        double anchor = 0.0, step = 0.0;
        if (cflags & 1) {
            if (mpos + 8 > mlen) { rc = -1; break; }
            anchor = u64_to_f64(get_u64(meta + mpos));
            mpos += 8;
        }
        if (kind == LAT_STEP) {
            if (mpos + 8 > mlen) { rc = -1; break; }
            step = u64_to_f64(get_u64(meta + mpos));
            mpos += 8;
        }
        uint16_t rj = 0;
        int16_t qa = 0;
        if (kp == 5) {
            if (mpos + 4 > mlen) { rc = -1; break; }
            rj = get_u16(meta + mpos);
            qa = (int16_t)get_u16(meta + mpos + 2);
            mpos += 4;
            if (rj >= j || !col_q[rj]) { rc = -1; break; }
        } else if (kp > 4) { rc = -1; break; }

        /* Parse patch size */
        size_t p_len = 0;
        if (clen < 1) { rc = -1; break; }
        if (cb[0] == 0) p_len = 1;
        else if (cb[0] == 1 || cb[0] == 2) {
            if (clen < 5) { rc = -1; break; }
            p_len = 5 + (size_t)get_u32(cb + 1);
        } else { rc = -1; break; }
        if (p_len > clen) { rc = -1; break; }

        if (decode_u64_stream(col_res, t, cb + p_len, clen - p_len) != 0) { rc = -1; break; }

        col_q[j] = (int64_t *)malloc((size_t)t * sizeof(int64_t));
        if (!col_q[j]) { rc = -1; break; }

        if (kp == 5) {
            col_q[j][0] = (int64_t)unzigzag_u64(col_res[0]);
            for (uint32_t i = 1; i < t; i++) {
                int64_t dref = col_q[rj][i] - col_q[rj][i - 1];
                __int128 num = (__int128)qa * (__int128)dref + 512;
                int64_t pr = (int64_t)((num >= 0) ? (num >> 10) : -(((-num) + 1023) >> 10));
                int64_t dj = (int64_t)(unzigzag_u64(col_res[i]) + (uint64_t)pr);
                col_q[j][i] = (int64_t)((uint64_t)col_q[j][i - 1] + (uint64_t)dj);
            }
        } else {
            intpred_inverse(col_res, col_q[j], t, 1, kp, 0, 0, 0);
        }

        for (uint32_t i = 0; i < t; i++) {
            col_u[i] = f64_to_u64(lattice_reconstruct(col_q[j][i], kind, exp, anchor, step));
        }
        size_t consumed = 0;
        if (decode_patches(col_u, t, cb, p_len, &consumed) != 0 || consumed != p_len) {
            rc = -1; break;
        }
        for (uint32_t i = 0; i < t; i++) x[(size_t)i * w + j] = u64_to_f64(col_u[i]);
    }
    if (mpos != mlen || bpos != len) rc = -1;

    for (uint32_t j = 0; j < w; j++) free(col_q[j]);
    free(col_q); free(col_res); free(col_u);
    return rc;
}

/* =========================================================================
 * PIPELINE 3: Linear-Time O(R * 19) Viterbi Row-Precision Segmentation
 *   (Fixes A6RD/A62D's O(R^2) timeout AND wasted all-zero bitmap bug!)
 * ========================================================================= */
#define ROW_MAX_D 17
#define ROW_RAW   18

static inline int64_t vert_scale_pred(int64_t nprev, int dp, int dcur) {
    if (dp <= dcur) {
        int k = dcur - dp;
        __int128 p = (__int128)nprev * (__int128)pow10_u64(k);
        return (int64_t)(uint64_t)p;
    } else {
        int k = dp - dcur;
        int64_t pk = (int64_t)pow10_u64(k);
        __int128 num = (__int128)nprev + (pk >> 1);
        /* Exact floor division by positive pk */
        if (num >= 0) return (int64_t)(num / pk);
        return (int64_t)(-(((-num) + pk - 1) / pk));
    }
}

static int encode_pipe_lattice_row(AxBuf *out, const double *x, uint32_t t, uint32_t w, int mode) {
    if (t < 2 || t > (1U << 20)) return -1;
    int zlevel = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);

    /* Quick check: test a sample of 32 rows; only proceed if rows have varying decimal scales */
    uint8_t *row_min_d = (uint8_t *)malloc(t);
    int64_t *cost_mat = (int64_t *)malloc((size_t)t * 19 * sizeof(int64_t));
    if (!row_min_d || !cost_mat) { free(row_min_d); free(cost_mat); return -1; }

    int n_fit_rows = 0;
    int seen_mask = 0;
    const uint64_t *xu = (const uint64_t *)x;

    for (uint32_t i = 0; i < t; i++) {
        const double *row = x + (size_t)i * w;
        const uint64_t *ru = xu + (size_t)i * w;
        double amax = 0.0;
        for (uint32_t j = 0; j < w; j++) {
            double a = fabs(row[j]);
            if (a > amax) amax = a;
        }
        int64_t *cm = cost_mat + (size_t)i * 19;
        cm[ROW_RAW] = (int64_t)w * 64;
        uint8_t best_d = ROW_RAW;
        for (int d = 0; d <= ROW_MAX_D; d++) {
            double s = pow10_pos(d);
            double bound = amax * s;
            if (!isfinite(bound) || bound >= 4503599627370496.0) {
                cm[d] = (int64_t)1 << 50;
                continue;
            }
            int ok = 1;
            for (uint32_t j = 0; j < w; j++) {
                uint64_t uv = ru[j];
                if (uv == (1ULL << 63)) continue; /* -0.0 handled by sparse patch */
                double qf = rint(row[j] * s);
                double rec = qf / s;
                if (f64_to_u64(rec) != uv) { ok = 0; break; }
            }
            if (ok) {
                int bl = bitlen64((uint64_t)(2.0 * bound + 2.0));
                int wb = (bl + 7) / 8;
                if (wb < 1) wb = 1;
                cm[d] = (int64_t)w * (int64_t)(wb * 8);
                if (best_d == ROW_RAW) best_d = (uint8_t)d;
            } else {
                cm[d] = (int64_t)1 << 50;
            }
        }
        row_min_d[i] = best_d;
        if (best_d != ROW_RAW) { n_fit_rows++; seen_mask |= (1 << best_d); }
    }

    /* If fewer than 25% of rows fit OR all rows share one scale, Pipeline 1 is better! */
    if (n_fit_rows * 4 < (int)t || __builtin_popcount((unsigned)seen_mask) <= 1) {
        free(row_min_d); free(cost_mat);
        return -1;
    }

    /* EXACT O(R * 19) Viterbi DP (replaces A6RD's O(R^2) DP!) */
    int64_t dp_prev[19], dp_cur[19];
    uint8_t *back = (uint8_t *)malloc((size_t)t * 19);
    if (!back) { free(row_min_d); free(cost_mat); return -1; }

    int64_t switch_pen = 24; /* 3 bytes = 24 bits penalty to start a new segment */
    for (int s = 0; s < 19; s++) dp_prev[s] = cost_mat[s];

    for (uint32_t i = 1; i < t; i++) {
        int best_prev_s = 0;
        int64_t best_prev_v = dp_prev[0];
        for (int s = 1; s < 19; s++) {
            if (dp_prev[s] < best_prev_v) { best_prev_v = dp_prev[s]; best_prev_s = s; }
        }
        const int64_t *cm = cost_mat + (size_t)i * 19;
        uint8_t *bk = back + (size_t)i * 19;
        for (int s = 0; s < 19; s++) {
            int64_t stay = dp_prev[s];
            int64_t sw = best_prev_v + switch_pen;
            if (stay <= sw) {
                dp_cur[s] = cm[s] + stay;
                bk[s] = (uint8_t)s;
            } else {
                dp_cur[s] = cm[s] + sw;
                bk[s] = (uint8_t)best_prev_s;
            }
        }
        memcpy(dp_prev, dp_cur, sizeof(dp_prev));
    }

    uint8_t *labels = (uint8_t *)malloc(t);
    int cur_s = 0;
    for (int s = 1; s < 19; s++) if (dp_prev[s] < dp_prev[cur_s]) cur_s = s;
    for (uint32_t i = t; i-- > 0; ) {
        labels[i] = (uint8_t)cur_s;
        if (i > 0) cur_s = back[(size_t)i * 19 + cur_s];
    }
    free(back); free(row_min_d); free(cost_mat);

    /* Encode label sequence: uniform(0), periodic p=2..8 (1), or RLE (2) */
    AxBuf lsec;
    buf_init(&lsec, 64);
    int all_eq = 1;
    for (uint32_t i = 1; i < t; i++) if (labels[i] != labels[0]) { all_eq = 0; break; }
    if (all_eq) {
        buf_push_u8(&lsec, 0);
        buf_push_u8(&lsec, labels[0]);
    } else {
        int found_p = 0;
        for (uint32_t p = 2; p <= 8 && 2 * p <= t; p++) {
            int ok = 1;
            for (uint32_t i = p; i < t; i++) {
                if (labels[i] != labels[i % p]) { ok = 0; break; }
            }
            if (ok) {
                buf_push_u8(&lsec, 1);
                buf_push_u8(&lsec, (uint8_t)p);
                buf_push(&lsec, labels, p);
                found_p = 1;
                break;
            }
        }
        if (!found_p) {
            buf_push_u8(&lsec, 2);
            AxBuf rle;
            buf_init(&rle, 64);
            uint32_t runs = 0;
            for (uint32_t i = 0; i < t; ) {
                uint8_t lb = labels[i];
                uint32_t j = i + 1;
                while (j < t && labels[j] == lb) j++;
                buf_push_u8(&rle, lb);
                buf_push_varint(&rle, (uint64_t)(j - i));
                runs++;
                i = j;
            }
            buf_push_varint(&lsec, (uint64_t)runs);
            buf_push(&lsec, rle.data, rle.len);
            buf_free(&rle);
        }
    }

    /* Per-row prediction: 0=none, 1=horiz, 2=scale-aligned vertical.
     * Group grid rows by scale label L so mixed-precision rows (e.g. d=2 vs d=6)
     * NEVER share the same SGRZ block or byte-plane width! */
    size_t n_grid = 0, n_raw = 0;
    size_t lab_cnt[ROW_RAW] = {0};
    for (uint32_t i = 0; i < t; i++) {
        if (labels[i] == ROW_RAW) n_raw++;
        else { n_grid++; lab_cnt[labels[i]]++; }
    }
    size_t lab_off[ROW_RAW] = {0};
    {
        size_t acc = 0;
        for (int d = 0; d < ROW_RAW; d++) { lab_off[d] = acc; acc += lab_cnt[d]; }
    }
    size_t lab_cur[ROW_RAW];
    memcpy(lab_cur, lab_off, sizeof(lab_off));

    uint8_t *rmodes = (uint8_t *)malloc(t);
    uint64_t *gres = (uint64_t *)malloc((n_grid * w + 1) * sizeof(uint64_t));
    uint64_t *rraw = (uint64_t *)malloc((n_raw * w + 1) * sizeof(uint64_t));
    int64_t *nprev = (int64_t *)malloc(w * sizeof(int64_t));
    int64_t *ncur = (int64_t *)malloc(w * sizeof(int64_t));
    uint64_t *recon = (uint64_t *)malloc((size_t)t * w * sizeof(uint64_t));
    int has_prev = 0, dp_prev_lab = 0;
    size_t ri = 0;

    for (uint32_t i = 0; i < t; i++) {
        uint8_t L = labels[i];
        const double *row = x + (size_t)i * w;
        if (L == ROW_RAW) {
            rmodes[i] = 255;
            memcpy(rraw + ri * w, row, w * 8);
            memcpy(recon + (size_t)i * w, row, w * 8);
            ri++;
            has_prev = 0;
            continue;
        }
        double s = pow10_pos(L);
        for (uint32_t j = 0; j < w; j++) {
            int64_t qv = (int64_t)rint(row[j] * s);
            ncur[j] = qv;
            recon[(size_t)i * w + j] = f64_to_u64((double)qv / s);
        }
        /* Score modes 0, 1, 2 */
        uint64_t c0 = 0, c1 = 0, c2 = ~0ULL;
        for (uint32_t j = 0; j < w; j++) c0 += (uint64_t)bitlen64(zigzag_u64((uint64_t)ncur[j]));
        c1 += (uint64_t)bitlen64(zigzag_u64((uint64_t)ncur[0]));
        for (uint32_t j = 1; j < w; j++) {
            c1 += (uint64_t)bitlen64(zigzag_u64((uint64_t)ncur[j] - (uint64_t)ncur[j - 1]));
        }
        if (has_prev) {
            c2 = 0;
            for (uint32_t j = 0; j < w; j++) {
                int64_t p = vert_scale_pred(nprev[j], dp_prev_lab, L);
                c2 += (uint64_t)bitlen64(zigzag_u64((uint64_t)ncur[j] - (uint64_t)p));
            }
        }
        uint8_t bm = 0;
        uint64_t bc = c0;
        if (c1 < bc) { bc = c1; bm = 1; }
        if (c2 < bc) { bc = c2; bm = 2; }
        rmodes[i] = bm;

        uint64_t *dst = gres + (lab_cur[L]++) * w;
        if (bm == 0) {
            for (uint32_t j = 0; j < w; j++) dst[j] = zigzag_u64((uint64_t)ncur[j]);
        } else if (bm == 1) {
            dst[0] = zigzag_u64((uint64_t)ncur[0]);
            for (uint32_t j = 1; j < w; j++) {
                dst[j] = zigzag_u64((uint64_t)ncur[j] - (uint64_t)ncur[j - 1]);
            }
        } else {
            for (uint32_t j = 0; j < w; j++) {
                int64_t p = vert_scale_pred(nprev[j], dp_prev_lab, L);
                dst[j] = zigzag_u64((uint64_t)ncur[j] - (uint64_t)p);
            }
        }
        memcpy(nprev, ncur, w * sizeof(int64_t));
        has_prev = 1;
        dp_prev_lab = L;
    }

    AxBuf mcomp, pbuf, gbuf, wbuf;
    buf_init(&mcomp, ZSTD_compressBound(t));
    zstd_comp_into(&mcomp, rmodes, t, zlevel);
    buf_init(&pbuf, 64);
    encode_patches(&pbuf, xu, recon, (size_t)t * w, zlevel);
    buf_init(&gbuf, n_grid * w * 2 + 128);
    /* Encode each non-empty scale group independently so each gets its own optimal coder! */
    for (int d = 0; d < ROW_RAW; d++) {
        if (lab_cnt[d] == 0) continue;
        AxBuf sub;
        buf_init(&sub, lab_cnt[d] * w * 2 + 64);
        encode_u64_stream(&sub, gres + lab_off[d] * w, lab_cnt[d] * w, mode);
        buf_push_u32(&gbuf, (uint32_t)sub.len);
        buf_push(&gbuf, sub.data, sub.len);
        buf_free(&sub);
    }
    buf_init(&wbuf, n_raw * w * 8 + 64);
    if (n_raw > 0) encode_tbps(&wbuf, rraw, n_raw * w, 8, 0, zlevel);

    int rc = 0;
    rc |= buf_push_u32(out, (uint32_t)lsec.len);
    rc |= buf_push_u32(out, (uint32_t)mcomp.len);
    rc |= buf_push_u32(out, (uint32_t)pbuf.len);
    rc |= buf_push_u32(out, (uint32_t)gbuf.len);
    rc |= buf_push(out, lsec.data, lsec.len);
    rc |= buf_push(out, mcomp.data, mcomp.len);
    rc |= buf_push(out, pbuf.data, pbuf.len);
    rc |= buf_push(out, gbuf.data, gbuf.len);
    rc |= buf_push(out, wbuf.data, wbuf.len);

    buf_free(&lsec); buf_free(&mcomp); buf_free(&pbuf); buf_free(&gbuf); buf_free(&wbuf);
    free(labels); free(rmodes); free(gres); free(rraw); free(nprev); free(ncur); free(recon);
    return rc;
}

static int decode_pipe_lattice_row(double *x, uint32_t t, uint32_t w,
                                   const uint8_t *src, size_t len) {
    if (len < 16) return -1;
    uint32_t llen = get_u32(src);
    uint32_t mlen = get_u32(src + 4);
    uint32_t plen = get_u32(src + 8);
    uint32_t glen = get_u32(src + 12);
    size_t pos = 16;
    if (pos + llen + mlen + plen + glen > len) return -1;
    const uint8_t *lsec = src + pos; pos += llen;
    const uint8_t *mcomp = src + pos; pos += mlen;
    const uint8_t *psec = src + pos; pos += plen;
    const uint8_t *gsec = src + pos; pos += glen;
    const uint8_t *wsec = src + pos;
    size_t wlen = len - pos;

    uint8_t *labels = (uint8_t *)malloc(t);
    if (!labels || llen < 2) { free(labels); return -1; }
    size_t lp = 0;
    uint8_t lmode = lsec[lp++];
    if (lmode == 0) {
        if (lp != llen - 1 || lsec[lp] > ROW_RAW) { free(labels); return -1; }
        memset(labels, lsec[lp], t);
    } else if (lmode == 1) {
        if (lp >= llen) { free(labels); return -1; }
        uint8_t p = lsec[lp++];
        if (p < 2 || p > 8 || lp + p != llen) { free(labels); return -1; }
        for (uint8_t k = 0; k < p; k++) if (lsec[lp + k] > ROW_RAW) { free(labels); return -1; }
        for (uint32_t i = 0; i < t; i++) labels[i] = lsec[lp + (i % p)];
    } else if (lmode == 2) {
        uint64_t runs = 0;
        if (read_varint(lsec, llen, &lp, &runs) != 0 || runs == 0 || runs > t) { free(labels); return -1; }
        uint32_t filled = 0;
        for (uint64_t r = 0; r < runs; r++) {
            if (lp >= llen) { free(labels); return -1; }
            uint8_t lb = lsec[lp++];
            uint64_t rl = 0;
            if (lb > ROW_RAW || read_varint(lsec, llen, &lp, &rl) != 0 || rl == 0 || filled + rl > t) {
                free(labels); return -1;
            }
            memset(labels + filled, lb, (size_t)rl);
            filled += (uint32_t)rl;
        }
        if (filled != t || lp != llen) { free(labels); return -1; }
    } else {
        free(labels); return -1;
    }

    size_t n_grid = 0, n_raw = 0;
    size_t lab_cnt[ROW_RAW] = {0};
    for (uint32_t i = 0; i < t; i++) {
        if (labels[i] == ROW_RAW) n_raw++;
        else { n_grid++; lab_cnt[labels[i]]++; }
    }
    size_t lab_off[ROW_RAW] = {0};
    {
        size_t acc = 0;
        for (int d = 0; d < ROW_RAW; d++) { lab_off[d] = acc; acc += lab_cnt[d]; }
    }
    size_t lab_cur[ROW_RAW];
    memcpy(lab_cur, lab_off, sizeof(lab_off));

    uint8_t *rmodes = (uint8_t *)malloc(t);
    uint64_t *gres = (uint64_t *)malloc((n_grid * w + 1) * sizeof(uint64_t));
    uint64_t *rraw = (uint64_t *)malloc((n_raw * w + 1) * sizeof(uint64_t));
    int64_t *nprev = (int64_t *)malloc(w * sizeof(int64_t));
    int64_t *ncur = (int64_t *)malloc(w * sizeof(int64_t));
    if (!rmodes || !gres || !rraw || !nprev || !ncur) {
        free(labels); free(rmodes); free(gres); free(rraw); free(nprev); free(ncur);
        return -1;
    }

    int rc = zstd_decomp_exact(rmodes, t, mcomp, mlen);
    size_t gpos = 0;
    for (int d = 0; d < ROW_RAW && rc == 0; d++) {
        if (lab_cnt[d] == 0) continue;
        if (gpos + 4 > glen) { rc = -1; break; }
        uint32_t slen = get_u32(gsec + gpos); gpos += 4;
        if (gpos + slen > glen) { rc = -1; break; }
        rc = decode_u64_stream(gres + lab_off[d] * w, lab_cnt[d] * w, gsec + gpos, slen);
        gpos += slen;
    }
    if (rc == 0 && gpos != glen) rc = -1;
    if (rc == 0 && n_raw > 0) rc = decode_u64_stream(rraw, n_raw * w, wsec, wlen);

    int has_prev = 0, dp_prev_lab = 0;
    size_t ri = 0;
    for (uint32_t i = 0; i < t && rc == 0; i++) {
        uint8_t L = labels[i];
        double *row = x + (size_t)i * w;
        if (L == ROW_RAW) {
            memcpy(row, rraw + ri * w, w * 8);
            ri++;
            has_prev = 0;
            continue;
        }
        uint8_t bm = rmodes[i];
        const uint64_t *src_r = gres + (lab_cur[L]++) * w;
        if (bm == 0) {
            for (uint32_t j = 0; j < w; j++) ncur[j] = (int64_t)unzigzag_u64(src_r[j]);
        } else if (bm == 1) {
            uint64_t acc = unzigzag_u64(src_r[0]);
            ncur[0] = (int64_t)acc;
            for (uint32_t j = 1; j < w; j++) {
                acc += unzigzag_u64(src_r[j]);
                ncur[j] = (int64_t)acc;
            }
        } else if (bm == 2 && has_prev) {
            for (uint32_t j = 0; j < w; j++) {
                int64_t p = vert_scale_pred(nprev[j], dp_prev_lab, L);
                ncur[j] = (int64_t)(unzigzag_u64(src_r[j]) + (uint64_t)p);
            }
        } else {
            rc = -1; break;
        }
        double s = pow10_pos(L);
        for (uint32_t j = 0; j < w; j++) row[j] = (double)ncur[j] / s;
        memcpy(nprev, ncur, w * sizeof(int64_t));
        has_prev = 1;
        dp_prev_lab = L;
    }

    if (rc == 0) {
        size_t consumed = 0;
        rc = decode_patches((uint64_t *)x, (size_t)t * w, psec, plen, &consumed);
        if (consumed != plen) rc = -1;
    }

    free(labels); free(rmodes); free(gres); free(rraw); free(nprev); free(ncur);
    return rc;
}

/* =========================================================================
 * PIPELINE 4: Native Binary64 Predictive Manifold + Exact Recurrence Elision
 *             + 4-Tap PDE Stencil + Ordered-Word (with Zigzag!) + Reflection
 * ========================================================================= */
#define FPRED_TEMP_K1     0
#define FPRED_TEMP_K2     1
#define FPRED_TEMP_K3     2
#define FPRED_TEMP_K4     3
#define FPRED_TEMP_K5     4
#define FPRED_TEMP_K6     5
#define FPRED_SCALED_DIFF 6  /* extrap_{k-1} + g*(extrap_k - extrap_{k-1}) */
#define FPRED_LORENZO     7
#define FPRED_MED         8
#define FPRED_PDE_4TAP    9  /* c0*v[t-1,j] + c1*v[t-1,j-1] + c2*v[t-1,j+1] + c3*v[t-2,j] */
#define FPRED_SHIFT_GAIN 10  /* g * v[t-lag, (j-shift) mod w] (with exact elision!) */
#define FPRED_ORD_K1     11  /* ordered-word 1st diff + zigzag */
#define FPRED_ORD_K2     12  /* ordered-word 2nd diff + zigzag (FIXED A6RE bug!) */
#define FPRED_ORD_K3     13  /* ordered-word 3rd diff + zigzag (FIXED A6RE bug!) */
#define FPRED_REFLECT    14  /* spatial reflection mirror + temporal k1/k2 on half */
#define FPRED_SPATIAL_K1 15  /* spatial v[i, j-1] */
#define FPRED_TEMP_K7    16
#define FPRED_TEMP_K8    17
#define FPRED_HEAT_1P    18  /* v[t-1,j] + a*(v[t-1,jl] - 2*v[t-1,j] + v[t-1,jr]) */
#define FPRED_XCOL_REG   19  /* cross-column float64 linear regression: a*v[i,p] + b */

static const double BINOM_COEF[9][9] = {
    {0},
    {0, 1},
    {0, 2, -1},
    {0, 3, -3, 1},
    {0, 4, -6, 4, -1},
    {0, 5, -10, 10, -5, 1},
    {0, 6, -15, 20, -15, 6, -1},
    {0, 7, -21, 35, -35, 21, -7, 1},
    {0, 8, -28, 56, -70, 56, -28, 8, -1}
};

static inline double fpred_extrap_val(const double *x, uint32_t i, uint32_t j, uint32_t w, int k) {
    double p = 0.0;
    for (int m = 1; m <= k; m++) {
        p = p + BINOM_COEF[k][m] * x[(size_t)(i - (uint32_t)m) * w + j];
    }
    return p;
}

static inline double fmed(double N, double W, double NW) {
    double mn = (N < W) ? N : W;
    double mx = (N > W) ? N : W;
    if (NW >= mx) return mn;
    if (NW <= mn) return mx;
    return (N + W) - NW;
}

static inline uint64_t f_res_word(uint64_t uv, uint64_t up, int use_xor) {
    if (use_xor) return uv ^ up;
    return zigzag_u64(ordered_u64(uv) - ordered_u64(up));
}

static inline uint64_t f_rec_word(uint64_t r, uint64_t up, int use_xor) {
    if (use_xor) return r ^ up;
    return unordered_u64(ordered_u64(up) + unzigzag_u64(r));
}

/* Solve 4x4 linear system for PDE 4-tap stencil */
static int fit_pde_4tap(const double *x, uint32_t t, uint32_t w, double c_out[4]) {
    if (t < 3 || w < 3) return 0;
    double A[4][4] = {{0}}, B[4] = {0};
    uint32_t step_i = (t > 64) ? (t / 64) : 1;
    uint32_t step_j = (w > 64) ? (w / 64) : 1;
    size_t cnt = 0;
    for (uint32_t i = 2; i < t; i += step_i) {
        const double *r0 = x + (size_t)i * w;
        const double *r1 = x + (size_t)(i - 1) * w;
        const double *r2 = x + (size_t)(i - 2) * w;
        for (uint32_t j = 0; j < w; j += step_j) {
            uint32_t jl = (j == 0) ? (w - 1) : (j - 1);
            uint32_t jr = (j + 1 == w) ? 0 : (j + 1);
            double f[4] = { r1[j], r1[jl], r1[jr], r2[j] };
            double y = r0[j];
            for (int a = 0; a < 4; a++) {
                B[a] += f[a] * y;
                for (int b = a; b < 4; b++) A[a][b] += f[a] * f[b];
            }
            cnt++;
        }
    }
    if (cnt < 8) return 0;
    for (int a = 0; a < 4; a++) for (int b = 0; b < a; b++) A[a][b] = A[b][a];
    double tr = (A[0][0] + A[1][1] + A[2][2] + A[3][3]) * 0.25;
    if (!(tr > 0.0) || !isfinite(tr)) return 0;
    for (int a = 0; a < 4; a++) A[a][a] += tr * 1e-12;

    double M[4][5];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) M[r][c] = A[r][c];
        M[r][4] = B[r];
    }
    for (int col = 0; col < 4; col++) {
        int piv = col;
        double mx = fabs(M[col][col]);
        for (int r = col + 1; r < 4; r++) {
            if (fabs(M[r][col]) > mx) { mx = fabs(M[r][col]); piv = r; }
        }
        if (mx < 1e-24) return 0;
        if (piv != col) {
            for (int c = col; c < 5; c++) { double tmp = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = tmp; }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 4; r++) {
            double fac = M[r][col] * inv;
            for (int c = col + 1; c < 5; c++) M[r][c] -= fac * M[col][c];
        }
    }
    for (int r = 3; r >= 0; r--) {
        double s = M[r][4];
        for (int c = r + 1; c < 4; c++) s -= M[r][c] * c_out[c];
        c_out[r] = s / M[r][r];
        if (!isfinite(c_out[r]) || fabs(c_out[r]) > 1e6) return 0;
    }
    /* Snap nearly-exact clean decimals/rationals (often recovers exact PDE stencil!) */
    for (int r = 0; r < 4; r++) {
        if (fabs(c_out[r]) < 1e-11) c_out[r] = 0.0;
        else {
            double r10 = rint(c_out[r] * 1e10) / 1e10;
            if (fabs(c_out[r] - r10) < 1e-11) c_out[r] = r10;
        }
    }
    return 1;
}

/* Discover best shift+lag+gain: v[t, j] ~= g * v[t - lag, (j - shift) mod w] */
static int fit_shift_gain(const double *x, uint32_t t, uint32_t w,
                          uint32_t *out_lag, int32_t *out_shift, double *out_g) {
    if (t < 2) return 0;
    *out_lag = 1; *out_shift = 0; *out_g = 1.0;

    /* Candidate shifts: -4..+4 (and full circular scan if w <= 128 on 4 sample rows) */
    double best_err = 1e300;
    uint32_t best_lag = 1;
    int32_t best_sh = 0;
    double best_g = 1.0;

    uint32_t srows = (t - 1 < 8) ? (t - 1) : 8;
    int sh_lo = (w <= 128) ? -(int)(w / 2) : -8;
    int sh_hi = (w <= 128) ? (int)(w / 2) : 8;
    if (w == 1) { sh_lo = 0; sh_hi = 0; }

    for (int sh = sh_lo; sh <= sh_hi; sh++) {
        double sxx = 0, sxy = 0, syy = 0;
        for (uint32_t si = 0; si < srows; si++) {
            uint32_t i = 1 + (si * (t - 1)) / srows;
            const double *cur = x + (size_t)i * w;
            const double *prv = x + (size_t)(i - 1) * w;
            for (uint32_t j = 0; j < w; j++) {
                uint32_t sj = (uint32_t)(((int64_t)j - sh + (int64_t)w * 4) % (int64_t)w);
                double p = prv[sj], y = cur[j];
                sxx += p * p; sxy += p * y; syy += y * y;
            }
        }
        if (sxx > 0.0) {
            double g = sxy / sxx;
            if (isfinite(g) && fabs(g) <= 100.0) {
                double err = syy - 2.0 * g * sxy + g * g * sxx;
                if (err < best_err) { best_err = err; best_lag = 1; best_sh = sh; best_g = g; }
            }
            /* Also check exact g = 1.0 */
            double err1 = syy - 2.0 * sxy + sxx;
            if (err1 <= best_err * 1.0001) { best_err = err1; best_lag = 1; best_sh = sh; best_g = 1.0; }
        }
    }

    /* Check temporal periodic lags (lag = 2 .. min(t/2, 64)) at shift = 0 */
    uint32_t max_lag = (t / 2 < 64) ? (t / 2) : 64;
    for (uint32_t lag = 2; lag <= max_lag; lag++) {
        double sxx = 0, sxy = 0, syy = 0;
        uint32_t nr = (t - lag < 6) ? (t - lag) : 6;
        for (uint32_t si = 0; si < nr; si++) {
            uint32_t i = lag + (si * (t - lag)) / nr;
            const double *cur = x + (size_t)i * w;
            const double *prv = x + (size_t)(i - lag) * w;
            for (uint32_t j = 0; j < w; j++) {
                double p = prv[j], y = cur[j];
                sxx += p * p; sxy += p * y; syy += y * y;
            }
        }
        if (sxx > 0.0) {
            double g = sxy / sxx;
            double err = syy - 2.0 * g * sxy + g * g * sxx;
            if (isfinite(g) && fabs(g) <= 100.0 && err < best_err * 0.5) {
                best_err = err; best_lag = lag; best_sh = 0; best_g = g;
            }
        }
    }

    if (fabs(best_g - 1.0) < 1e-12) best_g = 1.0;
    else {
        double r10 = rint(best_g * 1e10) / 1e10;
        if (fabs(best_g - r10) < 1e-12) best_g = r10;
    }
    *out_lag = best_lag;
    *out_shift = best_sh;
    *out_g = best_g;
    return 1;
}

/* Check spatial reflection symmetry: v[:, j] ~= sign * v[:, (axis - j) % w] */
static int fit_reflection(const double *x, uint32_t t, uint32_t w,
                          uint32_t *out_axis, int8_t *out_sign) {
    if (w < 6) return 0;
    uint32_t srows = (t < 8) ? t : 8;
    double ref_norm = 0.0;
    for (uint32_t si = 0; si < srows; si++) {
        uint32_t i = (si * t) / srows;
        for (uint32_t j = 0; j < w; j++) ref_norm += fabs(x[(size_t)i * w + j]);
    }
    if (!(ref_norm > 0.0)) return 0;

    double best_ratio = 0.08; /* require strong symmetry (< 8% MAE) */
    int found = 0;
    /* Check common axes: w-1 (standard mirror), 0 (periodic mirror), and scan if w <= 256 */
    uint32_t max_ax = (w <= 256) ? w : 4;
    for (uint32_t ax_i = 0; ax_i < max_ax; ax_i++) {
        uint32_t axis = (w <= 256) ? ax_i : (ax_i == 0 ? w - 1 : ax_i == 1 ? 0 : ax_i == 2 ? w - 2 : 1);
        for (int sgn = 1; sgn >= -1; sgn -= 2) {
            double err = 0.0, mag = 0.0;
            for (uint32_t si = 0; si < srows; si++) {
                uint32_t i = (si * t) / srows;
                const double *row = x + (size_t)i * w;
                for (uint32_t j = 0; j < w; j++) {
                    uint32_t src_j = (axis + w - j) % w;
                    if (j > src_j) {
                        err += fabs(row[j] - (double)sgn * row[src_j]);
                        mag += fabs(row[j]);
                    }
                }
            }
            if (mag > 0.0 && (err / mag) < best_ratio) {
                best_ratio = err / mag;
                *out_axis = axis;
                *out_sign = (int8_t)sgn;
                found = 1;
            }
        }
    }
    return found;
}

typedef struct {
    int fpid;
    int use_xor;
    int sd_k;
    double g;
    double pde_c[4];
    uint32_t lag;
    int32_t shift;
    uint32_t ref_axis;
    int8_t ref_sign;
} FPredSpec;

static void fpred_forward(const double *x, uint64_t *res, uint32_t t, uint32_t w,
                          const FPredSpec *sp, int *out_elide_rows) {
    const uint64_t *xu = (const uint64_t *)x;
    size_t n = (size_t)t * (size_t)w;
    *out_elide_rows = 0;

    if (sp->fpid <= FPRED_TEMP_K6 || sp->fpid == FPRED_TEMP_K7 || sp->fpid == FPRED_TEMP_K8) {
        int k = (sp->fpid <= FPRED_TEMP_K6) ? (sp->fpid + 1) : (sp->fpid == FPRED_TEMP_K7 ? 7 : 8);
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                double p = (i >= (uint32_t)k) ? fpred_extrap_val(x, i, j, w, k) : 0.0;
                res[idx] = f_res_word(xu[idx], f64_to_u64(p), sp->use_xor);
            }
        }
        return;
    }
    if (sp->fpid == FPRED_HEAT_1P) {
        double a = sp->g;
        int all_zero = (t > 1);
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                if (i == 0) {
                    res[idx] = f_res_word(xu[idx], 0ULL, sp->use_xor);
                } else {
                    uint32_t jl = (j == 0) ? (w - 1) : (j - 1);
                    uint32_t jr = (j + 1 == w) ? 0 : (j + 1);
                    size_t r1 = (size_t)(i - 1) * w;
                    double p = x[r1 + j] + a * ((x[r1 + jl] - 2.0 * x[r1 + j]) + x[r1 + jr]);
                    uint64_t rw = f_res_word(xu[idx], f64_to_u64(p), sp->use_xor);
                    res[idx] = rw;
                    if (rw != 0ULL) all_zero = 0;
                }
            }
        }
        if (all_zero) *out_elide_rows = 1;
        return;
    }
    if (sp->fpid == FPRED_SCALED_DIFF) {
        int k = sp->sd_k;
        double g = sp->g;
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                double p = 0.0;
                if (i >= (uint32_t)k) {
                    double lo = fpred_extrap_val(x, i, j, w, k - 1);
                    double hi = fpred_extrap_val(x, i, j, w, k);
                    p = lo + g * (hi - lo);
                }
                res[idx] = f_res_word(xu[idx], f64_to_u64(p), sp->use_xor);
            }
        }
        return;
    }
    if (sp->fpid == FPRED_LORENZO || sp->fpid == FPRED_MED) {
        res[0] = f_res_word(xu[0], 0ULL, sp->use_xor);
        for (uint32_t j = 1; j < w; j++) res[j] = f_res_word(xu[j], xu[j - 1], sp->use_xor);
        for (uint32_t i = 1; i < t; i++) {
            size_t r0 = (size_t)i * w;
            size_t r1 = (size_t)(i - 1) * w;
            res[r0] = f_res_word(xu[r0], xu[r1], sp->use_xor);
            for (uint32_t j = 1; j < w; j++) {
                double N = x[r1 + j], W = x[r0 + j - 1], NW = x[r1 + j - 1];
                double p = (sp->fpid == FPRED_MED) ? fmed(N, W, NW) : ((N + W) - NW);
                res[r0 + j] = f_res_word(xu[r0 + j], f64_to_u64(p), sp->use_xor);
            }
        }
        return;
    }
    if (sp->fpid == FPRED_SPATIAL_K1) {
        for (uint32_t i = 0; i < t; i++) {
            size_t r0 = (size_t)i * w;
            res[r0] = f_res_word(xu[r0], 0ULL, sp->use_xor);
            for (uint32_t j = 1; j < w; j++) res[r0 + j] = f_res_word(xu[r0 + j], xu[r0 + j - 1], sp->use_xor);
        }
        return;
    }
    if (sp->fpid == FPRED_PDE_4TAP) {
        int all_zero = (t > 2);
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                if (i < 2) {
                    res[idx] = f_res_word(xu[idx], 0ULL, sp->use_xor);
                } else {
                    uint32_t jl = (j == 0) ? (w - 1) : (j - 1);
                    uint32_t jr = (j + 1 == w) ? 0 : (j + 1);
                    size_t r1 = (size_t)(i - 1) * w;
                    size_t r2 = (size_t)(i - 2) * w;
                    double p = ((sp->pde_c[0] * x[r1 + j] + sp->pde_c[1] * x[r1 + jl])
                              + sp->pde_c[2] * x[r1 + jr]) + sp->pde_c[3] * x[r2 + j];
                    uint64_t rw = f_res_word(xu[idx], f64_to_u64(p), sp->use_xor);
                    res[idx] = rw;
                    if (rw != 0ULL) all_zero = 0;
                }
            }
        }
        if (all_zero) *out_elide_rows = 2;
        return;
    }
    if (sp->fpid == FPRED_SHIFT_GAIN) {
        uint32_t lag = sp->lag;
        int32_t sh = sp->shift;
        double g = sp->g;
        int all_zero = (t > lag);
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                if (i < lag) {
                    res[idx] = f_res_word(xu[idx], 0ULL, sp->use_xor);
                } else {
                    uint32_t sj = (uint32_t)(((int64_t)j - sh + (int64_t)w * 4) % (int64_t)w);
                    double p = g * x[(size_t)(i - lag) * w + sj];
                    uint64_t rw = f_res_word(xu[idx], f64_to_u64(p), sp->use_xor);
                    res[idx] = rw;
                    if (rw != 0ULL) all_zero = 0;
                }
            }
        }
        if (all_zero) *out_elide_rows = (int)lag;
        return;
    }
    if (sp->fpid >= FPRED_ORD_K1 && sp->fpid <= FPRED_ORD_K3) {
        int k = sp->fpid - FPRED_ORD_K1 + 1;
        uint64_t *o = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0; i < n; i++) o[i] = ordered_u64(xu[i]);
        for (int pass = 0; pass < k; pass++) {
            for (size_t i = t; i-- > 1; ) {
                uint64_t *cur = o + i * w;
                const uint64_t *prv = o + (i - 1) * w;
                for (size_t j = 0; j < w; j++) cur[j] -= prv[j];
            }
        }
        /* FIXES A6RE/A62E BUG: Apply zigzag to ALL orders (k=1, 2, 3)! */
        for (size_t i = 0; i < n; i++) res[i] = zigzag_u64(o[i]);
        free(o);
        return;
    }
    if (sp->fpid == FPRED_REFLECT) {
        uint32_t axis = sp->ref_axis;
        double sgn = (double)sp->ref_sign;
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                uint32_t src_j = (axis + w - j) % w;
                if (j > src_j) {
                    double p = sgn * x[(size_t)i * w + src_j];
                    res[idx] = f_res_word(xu[idx], f64_to_u64(p), 0);
                } else {
                    double p = (i >= 2) ? (2.0 * x[(size_t)(i - 1) * w + j] - x[(size_t)(i - 2) * w + j])
                             : (i == 1 ? x[j] : 0.0);
                    res[idx] = f_res_word(xu[idx], f64_to_u64(p), 0);
                }
            }
        }
        return;
    }
}

static int fpred_inverse(const uint64_t *res, double *x, uint32_t t, uint32_t w,
                         const FPredSpec *sp, int elide_rows) {
    size_t n = (size_t)t * (size_t)w;

    if (sp->fpid <= FPRED_TEMP_K6 || sp->fpid == FPRED_TEMP_K7 || sp->fpid == FPRED_TEMP_K8) {
        int k = (sp->fpid <= FPRED_TEMP_K6) ? (sp->fpid + 1) : (sp->fpid == FPRED_TEMP_K7 ? 7 : 8);
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                double p = (i >= (uint32_t)k) ? fpred_extrap_val(x, i, j, w, k) : 0.0;
                x[idx] = u64_to_f64(f_rec_word(res[idx], f64_to_u64(p), sp->use_xor));
            }
        }
        return 0;
    }
    if (sp->fpid == FPRED_HEAT_1P) {
        double a = sp->g;
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                if (i == 0) {
                    x[idx] = u64_to_f64(f_rec_word(res[idx], 0ULL, sp->use_xor));
                } else {
                    uint32_t jl = (j == 0) ? (w - 1) : (j - 1);
                    uint32_t jr = (j + 1 == w) ? 0 : (j + 1);
                    size_t r1 = (size_t)(i - 1) * w;
                    double p = x[r1 + j] + a * ((x[r1 + jl] - 2.0 * x[r1 + j]) + x[r1 + jr]);
                    uint64_t rw = elide_rows ? 0ULL : res[idx];
                    x[idx] = u64_to_f64(f_rec_word(rw, f64_to_u64(p), sp->use_xor));
                }
            }
        }
        return 0;
    }
    if (sp->fpid == FPRED_SCALED_DIFF) {
        int k = sp->sd_k;
        double g = sp->g;
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                double p = 0.0;
                if (i >= (uint32_t)k) {
                    double lo = fpred_extrap_val(x, i, j, w, k - 1);
                    double hi = fpred_extrap_val(x, i, j, w, k);
                    p = lo + g * (hi - lo);
                }
                x[idx] = u64_to_f64(f_rec_word(res[idx], f64_to_u64(p), sp->use_xor));
            }
        }
        return 0;
    }
    if (sp->fpid == FPRED_LORENZO || sp->fpid == FPRED_MED) {
        x[0] = u64_to_f64(f_rec_word(res[0], 0ULL, sp->use_xor));
        for (uint32_t j = 1; j < w; j++) {
            x[j] = u64_to_f64(f_rec_word(res[j], f64_to_u64(x[j - 1]), sp->use_xor));
        }
        for (uint32_t i = 1; i < t; i++) {
            size_t r0 = (size_t)i * w;
            size_t r1 = (size_t)(i - 1) * w;
            x[r0] = u64_to_f64(f_rec_word(res[r0], f64_to_u64(x[r1]), sp->use_xor));
            for (uint32_t j = 1; j < w; j++) {
                double N = x[r1 + j], W = x[r0 + j - 1], NW = x[r1 + j - 1];
                double p = (sp->fpid == FPRED_MED) ? fmed(N, W, NW) : ((N + W) - NW);
                x[r0 + j] = u64_to_f64(f_rec_word(res[r0 + j], f64_to_u64(p), sp->use_xor));
            }
        }
        return 0;
    }
    if (sp->fpid == FPRED_SPATIAL_K1) {
        for (uint32_t i = 0; i < t; i++) {
            size_t r0 = (size_t)i * w;
            x[r0] = u64_to_f64(f_rec_word(res[r0], 0ULL, sp->use_xor));
            for (uint32_t j = 1; j < w; j++) {
                x[r0 + j] = u64_to_f64(f_rec_word(res[r0 + j], f64_to_u64(x[r0 + j - 1]), sp->use_xor));
            }
        }
        return 0;
    }
    if (sp->fpid == FPRED_PDE_4TAP) {
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                if (i < 2) {
                    x[idx] = u64_to_f64(f_rec_word(res[idx], 0ULL, sp->use_xor));
                } else {
                    uint32_t jl = (j == 0) ? (w - 1) : (j - 1);
                    uint32_t jr = (j + 1 == w) ? 0 : (j + 1);
                    size_t r1 = (size_t)(i - 1) * w;
                    size_t r2 = (size_t)(i - 2) * w;
                    double p = ((sp->pde_c[0] * x[r1 + j] + sp->pde_c[1] * x[r1 + jl])
                              + sp->pde_c[2] * x[r1 + jr]) + sp->pde_c[3] * x[r2 + j];
                    uint64_t rw = elide_rows ? 0ULL : res[idx];
                    x[idx] = u64_to_f64(f_rec_word(rw, f64_to_u64(p), sp->use_xor));
                }
            }
        }
        return 0;
    }
    if (sp->fpid == FPRED_SHIFT_GAIN) {
        uint32_t lag = sp->lag;
        int32_t sh = sp->shift;
        double g = sp->g;
        for (uint32_t i = 0; i < t; i++) {
            for (uint32_t j = 0; j < w; j++) {
                size_t idx = (size_t)i * w + j;
                if (i < lag) {
                    x[idx] = u64_to_f64(f_rec_word(res[idx], 0ULL, sp->use_xor));
                } else {
                    uint32_t sj = (uint32_t)(((int64_t)j - sh + (int64_t)w * 4) % (int64_t)w);
                    double p = g * x[(size_t)(i - lag) * w + sj];
                    uint64_t rw = elide_rows ? 0ULL : res[idx];
                    x[idx] = u64_to_f64(f_rec_word(rw, f64_to_u64(p), sp->use_xor));
                }
            }
        }
        return 0;
    }
    if (sp->fpid >= FPRED_ORD_K1 && sp->fpid <= FPRED_ORD_K3) {
        int k = sp->fpid - FPRED_ORD_K1 + 1;
        uint64_t *o = (uint64_t *)malloc(n * sizeof(uint64_t));
        for (size_t i = 0; i < n; i++) o[i] = unzigzag_u64(res[i]);
        for (int pass = 0; pass < k; pass++) {
            for (size_t i = 1; i < t; i++) {
                uint64_t *cur = o + i * w;
                const uint64_t *prv = o + (i - 1) * w;
                for (size_t j = 0; j < w; j++) cur[j] += prv[j];
            }
        }
        for (size_t i = 0; i < n; i++) x[i] = u64_to_f64(unordered_u64(o[i]));
        free(o);
        return 0;
    }
    if (sp->fpid == FPRED_REFLECT) {
        uint32_t axis = sp->ref_axis;
        double sgn = (double)sp->ref_sign;
        for (uint32_t i = 0; i < t; i++) {
            /* First reconstruct anchor columns (j <= src_j) */
            for (uint32_t j = 0; j < w; j++) {
                uint32_t src_j = (axis + w - j) % w;
                if (j <= src_j) {
                    size_t idx = (size_t)i * w + j;
                    double p = (i >= 2) ? (2.0 * x[(size_t)(i - 1) * w + j] - x[(size_t)(i - 2) * w + j])
                             : (i == 1 ? x[j] : 0.0);
                    x[idx] = u64_to_f64(f_rec_word(res[idx], f64_to_u64(p), 0));
                }
            }
            /* Then mirror columns (j > src_j) */
            for (uint32_t j = 0; j < w; j++) {
                uint32_t src_j = (axis + w - j) % w;
                if (j > src_j) {
                    size_t idx = (size_t)i * w + j;
                    double p = sgn * x[(size_t)i * w + src_j];
                    x[idx] = u64_to_f64(f_rec_word(res[idx], f64_to_u64(p), 0));
                }
            }
        }
        return 0;
    }
    return -1;
}

static int encode_pipe_float_pred(AxBuf *out, const double *x, uint32_t t, uint32_t w, int mode) {
    size_t n = (size_t)t * (size_t)w;
    if (n < 4) return -1;

    /* Build candidate specs */
    FPredSpec specs[24];
    int nspec = 0;

    int max_tk = AXIOM_IS_FAST(mode) ? 4 : 8;
    for (int k = 1; k <= max_tk; k++) {
        if (t > (uint32_t)k) {
            int fpid = (k <= 6) ? (k - 1) : (k == 7 ? FPRED_TEMP_K7 : FPRED_TEMP_K8);
            FPredSpec sp = { fpid, 0, 0, 0.0, {0}, 0, 0, 0, 0 };
            specs[nspec++] = sp;
        }
    }
    /* Symmetric 1-parameter explicit heat/diffusion stencil (never singular!) */
    if (t >= 2 && w >= 3) {
        double sll = 0.0, sly = 0.0;
        uint32_t si_step = (t > 32) ? (t / 32) : 1;
        for (uint32_t i = 1; i < t; i += si_step) {
            const double *r0 = x + (size_t)i * w;
            const double *r1 = x + (size_t)(i - 1) * w;
            for (uint32_t j = 0; j < w; j++) {
                uint32_t jl = (j == 0) ? (w - 1) : (j - 1);
                uint32_t jr = (j + 1 == w) ? 0 : (j + 1);
                double lap = (r1[jl] - 2.0 * r1[j]) + r1[jr];
                double dy = r0[j] - r1[j];
                sll += lap * lap;
                sly += lap * dy;
            }
        }
        if (sll > 0.0) {
            double a = sly / sll;
            if (isfinite(a) && fabs(a) > 1e-12 && fabs(a) <= 1.0) {
                double r10 = rint(a * 1e10) / 1e10;
                if (fabs(a - r10) < 1e-11) a = r10;
                FPredSpec sp = { FPRED_HEAT_1P, 0, 0, a, {0}, 0, 0, 0, 0 };
                specs[nspec++] = sp;
            }
        }
    }
    if (t >= 2 && w >= 2) {
        FPredSpec sp1 = { FPRED_LORENZO, 0, 0, 0.0, {0}, 0, 0, 0, 0 };
        FPredSpec sp2 = { FPRED_MED,     0, 0, 0.0, {0}, 0, 0, 0, 0 };
        specs[nspec++] = sp1;
        specs[nspec++] = sp2;
    }
    if (w >= 2) {
        FPredSpec sp = { FPRED_SPATIAL_K1, 0, 0, 0.0, {0}, 0, 0, 0, 0 };
        specs[nspec++] = sp;
    }
    /* Ordered-word k=1..3 (fixed with zigzag!) */
    for (int k = 1; k <= 3; k++) {
        if (t > (uint32_t)k) {
            FPredSpec sp = { FPRED_ORD_K1 + k - 1, 0, 0, 0.0, {0}, 0, 0, 0, 0 };
            specs[nspec++] = sp;
        }
    }
    /* Scaled difference recurrence (for k=2..5) */
    if (t >= 5) {
        int best_sdk = 2;
        double best_sdg = 1.0, best_err = 1e300;
        uint32_t srows = (t < 32) ? t : 32;
        for (int k = 2; k <= 5; k++) {
            if (t <= (uint32_t)(k + 1)) break;
            double sdd = 0, sdt = 0, stt = 0;
            for (uint32_t i = (uint32_t)k; i < srows; i++) {
                for (uint32_t j = 0; j < w; j += (w > 64 ? w / 64 : 1)) {
                    double lo = fpred_extrap_val(x, i, j, w, k - 1);
                    double hi = fpred_extrap_val(x, i, j, w, k);
                    double dl = hi - lo;
                    double tg = x[(size_t)i * w + j] - lo;
                    sdd += dl * dl; sdt += dl * tg; stt += tg * tg;
                }
            }
            if (sdd > 0.0) {
                double g = sdt / sdd;
                if (isfinite(g) && fabs(g) <= 10.0) {
                    double err = stt - 2.0 * g * sdt + g * g * sdd;
                    if (err < best_err) { best_err = err; best_sdk = k; best_sdg = g; }
                }
            }
        }
        FPredSpec sp = { FPRED_SCALED_DIFF, 0, best_sdk, best_sdg, {0}, 0, 0, 0, 0 };
        specs[nspec++] = sp;
    }
    /* 4-tap PDE stencil */
    {
        double c4[4] = {0};
        if (fit_pde_4tap(x, t, w, c4)) {
            FPredSpec sp = { FPRED_PDE_4TAP, 0, 0, 0.0, {c4[0], c4[1], c4[2], c4[3]}, 0, 0, 0, 0 };
            specs[nspec++] = sp;
        }
    }
    /* Shift + Lag + Gain */
    {
        uint32_t lag = 1; int32_t sh = 0; double g = 1.0;
        if (fit_shift_gain(x, t, w, &lag, &sh, &g)) {
            FPredSpec sp = { FPRED_SHIFT_GAIN, 0, 0, g, {0}, lag, sh, 0, 0 };
            specs[nspec++] = sp;
        }
    }
    /* Spatial reflection symmetry */
    {
        uint32_t ax = 0; int8_t sgn = 1;
        if (fit_reflection(x, t, w, &ax, &sgn)) {
            FPredSpec sp = { FPRED_REFLECT, 0, 0, 0.0, {0}, 0, 0, ax, sgn };
            specs[nspec++] = sp;
        }
    }

    /* Fast analytical ranking on a bounded slice (or full array if <= 32768) */
    uint32_t st = t, sw = w;
    const double *sub = x;
    double *sub_alloc = NULL;
    if (n > 32768) {
        st = (t > 128) ? 128 : t;
        sw = w; /* keep full width for reflection/PDE boundary accuracy if <= 512 */
        if (sw > 512) sw = 512;
        if ((size_t)st * sw > 32768) st = (uint32_t)(32768 / sw);
        if (st < 6 && t >= 6) st = 6;
        sub_alloc = (double *)malloc((size_t)st * sw * sizeof(double));
        for (uint32_t i = 0; i < st; i++) {
            memcpy(sub_alloc + (size_t)i * sw, x + (size_t)i * w, sw * sizeof(double));
        }
        sub = sub_alloc;
    }

    uint64_t *tmp = (uint64_t *)malloc((size_t)st * sw * sizeof(uint64_t));
    uint64_t scores[24];
    int elides[24];
    for (int s = 0; s < nspec; s++) {
        if ((specs[s].fpid == FPRED_PDE_4TAP || specs[s].fpid == FPRED_HEAT_1P ||
             specs[s].fpid == FPRED_SHIFT_GAIN || specs[s].fpid == FPRED_REFLECT) && sw != w) {
            /* Needs full width; evaluate full or skip in sub-window */
            scores[s] = ~0ULL - 1;
            elides[s] = 0;
            continue;
        }
        int el = 0;
        fpred_forward(sub, tmp, st, sw, &specs[s], &el);
        elides[s] = el;
        scores[s] = el ? 0ULL : score_zigzag_bits(tmp, (size_t)st * sw);
        if (specs[s].fpid == FPRED_PDE_4TAP) scores[s] += 8;
    }
    free(tmp);
    free(sub_alloc);

    /* Compress top K candidates */
    int top_k = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 2 : 4);
    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *res_t = (uint64_t *)malloc(n * sizeof(uint64_t));
    AxBuf best;
    best.data = NULL;
    best.len = (size_t)-1;
    int used[24] = {0};

    for (int k = 0; k < top_k && k < nspec; k++) {
        int bi = -1;
        uint64_t bs = ~0ULL;
        for (int s = 0; s < nspec; s++) {
            if (!used[s] && scores[s] < bs) { bs = scores[s]; bi = s; }
        }
        if (bi < 0) break;
        used[bi] = 1;

        FPredSpec sp = specs[bi];
        int elide = 0;
        fpred_forward(x, res, t, w, &sp, &elide);

        /* Also test XOR residual if ordered-ULP isn't elided and mode != fast */
        int n_xtry = (elide || sp.fpid >= FPRED_ORD_K1 || AXIOM_IS_FAST(mode)) ? 1 : 2;
        for (int xt = 0; xt < n_xtry; xt++) {
            if (xt == 1) {
                sp.use_xor = 1;
                fpred_forward(x, res, t, w, &sp, &elide);
            }
            size_t count = elide ? ((size_t)elide * w) : n;
            int col_major = (!elide && (sp.fpid <= FPRED_SCALED_DIFF ||
                             sp.fpid == FPRED_TEMP_K7 || sp.fpid == FPRED_TEMP_K8 ||
                             (sp.fpid >= FPRED_ORD_K1 && sp.fpid <= FPRED_ORD_K3)) &&
                             t > 1 && w > 1) ? 1 : 0;
            const uint64_t *sin = res;
            if (col_major) {
                transpose_u64(res, res_t, t, w);
                sin = res_t;
            }

            AxBuf cand;
            buf_init(&cand, count * 4 + 128);
            uint8_t flags = (uint8_t)((sp.use_xor ? 1 : 0) | (col_major ? 2 : 0) | (elide ? 4 : 0));
            buf_push_u8(&cand, (uint8_t)sp.fpid);
            buf_push_u8(&cand, flags);
            if (sp.fpid == FPRED_SCALED_DIFF) {
                buf_push_u8(&cand, (uint8_t)sp.sd_k);
                buf_push_u64(&cand, f64_to_u64(sp.g));
            } else if (sp.fpid == FPRED_HEAT_1P) {
                buf_push_u64(&cand, f64_to_u64(sp.g));
            } else if (sp.fpid == FPRED_PDE_4TAP) {
                for (int m = 0; m < 4; m++) buf_push_u64(&cand, f64_to_u64(sp.pde_c[m]));
            } else if (sp.fpid == FPRED_SHIFT_GAIN) {
                buf_push_u32(&cand, sp.lag);
                buf_push_u32(&cand, (uint32_t)sp.shift);
                buf_push_u64(&cand, f64_to_u64(sp.g));
            } else if (sp.fpid == FPRED_REFLECT) {
                buf_push_u32(&cand, sp.ref_axis);
                buf_push_u8(&cand, (uint8_t)sp.ref_sign);
            }
            if (encode_u64_stream(&cand, sin, count, mode) == 0) {
                if (!best.data || cand.len < best.len) {
                    buf_free(&best);
                    best = cand;
                } else {
                    buf_free(&cand);
                }
            } else {
                buf_free(&cand);
            }
        }
    }

    /* Cross-column float64 linear regression for multi-column tables (2 <= w <= 32, t >= 8) */
    if (!AXIOM_IS_FAST(mode) && w >= 2 && w <= 32 && t >= 8) {
        uint8_t cmode[32];  /* 0=temp_k1, 1=temp_k2, 2=linear(parent, a, b) */
        uint8_t cpar[32];
        double ca[32], cb[32];
        int any_xcol = 0;
        uint32_t sstep = (t > 256) ? (t / 256) : 1;

        for (uint32_t j = 0; j < w; j++) {
            /* Baseline temporal k1 and k2 residual bit scores */
            uint64_t best_sc = ~0ULL;
            cmode[j] = 0; cpar[j] = 0; ca[j] = 0.0; cb[j] = 0.0;
            for (int m = 0; m < 2; m++) {
                uint64_t sc = 0;
                for (uint32_t i = 2; i < t; i += sstep) {
                    double p = (m == 0) ? x[(size_t)(i - 1) * w + j]
                                        : (2.0 * x[(size_t)(i - 1) * w + j] - x[(size_t)(i - 2) * w + j]);
                    uint64_t rw = f_res_word(f64_to_u64(x[(size_t)i * w + j]), f64_to_u64(p), 0);
                    sc += (rw == 0ULL) ? 1ULL : (uint64_t)(4 * bitlen64(rw) + 6);
                }
                if (sc < best_sc) { best_sc = sc; cmode[j] = (uint8_t)m; }
            }
            /* Try linear regression against each earlier column p < j */
            for (uint32_t p = 0; p < j; p++) {
                double sx = 0, sy = 0, sxx = 0, sxy = 0;
                size_t cnt = 0;
                for (uint32_t i = 0; i < t; i += sstep) {
                    double vx = x[(size_t)i * w + p];
                    double vy = x[(size_t)i * w + j];
                    sx += vx; sy += vy; sxx += vx * vx; sxy += vx * vy;
                    cnt++;
                }
                double den = (double)cnt * sxx - sx * sx;
                if (fabs(den) < 1e-24 || !isfinite(den)) continue;
                double a = ((double)cnt * sxy - sx * sy) / den;
                double b = (sy - a * sx) / (double)cnt;
                if (!isfinite(a) || !isfinite(b) || fabs(a) > 1e8 || fabs(b) > 1e12) continue;
                /* Snap near-exact simple coefficients */
                double a_sn = rint(a * 1e6) / 1e6;
                if (fabs(a - a_sn) < 1e-11) a = a_sn;
                double b_sn = rint(b * 1e6) / 1e6;
                if (fabs(b - b_sn) < 1e-11) b = b_sn;

                uint64_t sc = 0;
                for (uint32_t i = 2; i < t; i += sstep) {
                    double pred = (a * x[(size_t)i * w + p]) + b;
                    uint64_t rw = f_res_word(f64_to_u64(x[(size_t)i * w + j]), f64_to_u64(pred), 0);
                    sc += (rw == 0ULL) ? 1ULL : (uint64_t)(4 * bitlen64(rw) + 6);
                }
                /* Require meaningful win over temporal to pay for 17B params */
                if (sc * 100ULL < best_sc * 92ULL) {
                    best_sc = sc;
                    cmode[j] = 2; cpar[j] = (uint8_t)p; ca[j] = a; cb[j] = b;
                    any_xcol = 1;
                }
            }
        }

        if (any_xcol) {
            /* Encode per-column residuals (column-major layout) */
            for (uint32_t j = 0; j < w; j++) {
                uint64_t *col_out = res_t + (size_t)j * t;
                if (cmode[j] == 2) {
                    uint32_t p = cpar[j];
                    double a = ca[j], b = cb[j];
                    for (uint32_t i = 0; i < t; i++) {
                        double pred = (a * x[(size_t)i * w + p]) + b;
                        col_out[i] = f_res_word(f64_to_u64(x[(size_t)i * w + j]), f64_to_u64(pred), 0);
                    }
                } else if (cmode[j] == 1) {
                    for (uint32_t i = 0; i < t; i++) {
                        double pred = (i >= 2) ? (2.0 * x[(size_t)(i - 1) * w + j] - x[(size_t)(i - 2) * w + j])
                                               : (i == 1 ? x[j] : 0.0);
                        col_out[i] = f_res_word(f64_to_u64(x[(size_t)i * w + j]), f64_to_u64(pred), 0);
                    }
                } else {
                    for (uint32_t i = 0; i < t; i++) {
                        double pred = (i >= 1) ? x[(size_t)(i - 1) * w + j] : 0.0;
                        col_out[i] = f_res_word(f64_to_u64(x[(size_t)i * w + j]), f64_to_u64(pred), 0);
                    }
                }
            }
            AxBuf cand;
            buf_init(&cand, n * 4 + 256);
            buf_push_u8(&cand, (uint8_t)FPRED_XCOL_REG);
            buf_push_u8(&cand, 2); /* col_major flag */
            for (uint32_t j = 0; j < w; j++) {
                buf_push_u8(&cand, cmode[j]);
                if (cmode[j] == 2) {
                    buf_push_u8(&cand, cpar[j]);
                    buf_push_u64(&cand, f64_to_u64(ca[j]));
                    buf_push_u64(&cand, f64_to_u64(cb[j]));
                }
            }
            if (encode_u64_stream(&cand, res_t, n, mode) == 0 && (!best.data || cand.len < best.len)) {
                buf_free(&best);
                best = cand;
            } else {
                buf_free(&cand);
            }
        }
    }

    free(res); free(res_t);
    if (!best.data) return -1;
    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

static int decode_pipe_float_pred(double *x, uint32_t t, uint32_t w,
                                  const uint8_t *src, size_t len) {
    if (len < 2) return -1;
    size_t pos = 0;
    FPredSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.fpid = (int)src[pos++];
    uint8_t flags = src[pos++];
    if (sp.fpid == FPRED_XCOL_REG) {
        if (w < 2 || w > 32 || flags != 2) return -1;
        uint8_t cmode[32], cpar[32];
        double ca[32], cb[32];
        for (uint32_t j = 0; j < w; j++) {
            if (pos >= len) return -1;
            cmode[j] = src[pos++];
            if (cmode[j] > 2) return -1;
            if (cmode[j] == 2) {
                if (pos + 17 > len) return -1;
                cpar[j] = src[pos++];
                if (cpar[j] >= j) return -1;
                ca[j] = u64_to_f64(get_u64(src + pos)); pos += 8;
                cb[j] = u64_to_f64(get_u64(src + pos)); pos += 8;
            }
        }
        size_t n = (size_t)t * (size_t)w;
        uint64_t *res_t = (uint64_t *)malloc(n * sizeof(uint64_t));
        if (!res_t) return -1;
        int rc = decode_u64_stream(res_t, n, src + pos, len - pos);
        if (rc == 0) {
            for (uint32_t j = 0; j < w; j++) {
                const uint64_t *col_in = res_t + (size_t)j * t;
                if (cmode[j] == 2) {
                    uint32_t p = cpar[j];
                    double a = ca[j], b = cb[j];
                    for (uint32_t i = 0; i < t; i++) {
                        double pred = (a * x[(size_t)i * w + p]) + b;
                        x[(size_t)i * w + j] = u64_to_f64(f_rec_word(col_in[i], f64_to_u64(pred), 0));
                    }
                } else if (cmode[j] == 1) {
                    for (uint32_t i = 0; i < t; i++) {
                        double pred = (i >= 2) ? (2.0 * x[(size_t)(i - 1) * w + j] - x[(size_t)(i - 2) * w + j])
                                               : (i == 1 ? x[j] : 0.0);
                        x[(size_t)i * w + j] = u64_to_f64(f_rec_word(col_in[i], f64_to_u64(pred), 0));
                    }
                } else {
                    for (uint32_t i = 0; i < t; i++) {
                        double pred = (i >= 1) ? x[(size_t)(i - 1) * w + j] : 0.0;
                        x[(size_t)i * w + j] = u64_to_f64(f_rec_word(col_in[i], f64_to_u64(pred), 0));
                    }
                }
            }
        }
        free(res_t);
        return rc;
    }
    if (sp.fpid > FPRED_HEAT_1P || (flags & ~7)) return -1;
    sp.use_xor = (flags & 1) ? 1 : 0;
    int col_major = (flags & 2) ? 1 : 0;
    int elide = (flags & 4) ? 1 : 0;
    int elide_rows = 0;

    if (sp.fpid == FPRED_SCALED_DIFF) {
        if (pos + 9 > len) return -1;
        sp.sd_k = (int)src[pos++];
        if (sp.sd_k < 2 || sp.sd_k > 8) return -1;
        sp.g = u64_to_f64(get_u64(src + pos)); pos += 8;
    } else if (sp.fpid == FPRED_HEAT_1P) {
        if (pos + 8 > len) return -1;
        sp.g = u64_to_f64(get_u64(src + pos)); pos += 8;
        if (elide) elide_rows = 1;
    } else if (sp.fpid == FPRED_PDE_4TAP) {
        if (pos + 32 > len) return -1;
        for (int m = 0; m < 4; m++) { sp.pde_c[m] = u64_to_f64(get_u64(src + pos)); pos += 8; }
        if (elide) elide_rows = 2;
    } else if (sp.fpid == FPRED_SHIFT_GAIN) {
        if (pos + 16 > len) return -1;
        sp.lag = get_u32(src + pos); pos += 4;
        sp.shift = (int32_t)get_u32(src + pos); pos += 4;
        sp.g = u64_to_f64(get_u64(src + pos)); pos += 8;
        if (sp.lag == 0 || sp.lag >= t) return -1;
        if (elide) elide_rows = (int)sp.lag;
    } else if (sp.fpid == FPRED_REFLECT) {
        if (pos + 5 > len) return -1;
        sp.ref_axis = get_u32(src + pos); pos += 4;
        sp.ref_sign = (int8_t)src[pos++];
        if (sp.ref_sign != 1 && sp.ref_sign != -1) return -1;
    }

    size_t n = (size_t)t * (size_t)w;
    size_t count = elide ? ((size_t)elide_rows * w) : n;
    if (count > n) return -1;

    uint64_t *res = (uint64_t *)malloc(count * sizeof(uint64_t));
    if (!res) return -1;
    int rc = decode_u64_stream(res, count, src + pos, len - pos);
    if (rc == 0) {
        if (col_major && !elide) {
            uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
            if (!tmp) rc = -1;
            else {
                transpose_u64(res, tmp, w, t);
                rc = fpred_inverse(tmp, x, t, w, &sp, 0);
                free(tmp);
            }
        } else {
            rc = fpred_inverse(res, x, t, w, &sp, elide_rows);
        }
    }
    free(res);
    return rc;
}

/* =========================================================================
 * PIPELINE 5: Dual-Channel Decimal Base + Structured 2-D ULP Delta (T5!)
 *   Fast C replacement for A63C: 100x-1000x faster, zero Python varint loops!
 * ========================================================================= */
static int encode_pipe_dual_ulp(AxBuf *out, const double *x, uint32_t t, uint32_t w,
                                const double *samp, size_t K, int mode) {
    size_t n = (size_t)t * (size_t)w;
    /* Probe sample over d = 0..10 to find top 1..2 decimal exponents with small ULP deltas */
    double d_score[11];
    int d_valid[11] = {0};
    double samp_max = 0.0;
    for (size_t i = 0; i < K; i++) {
        double a = fabs(samp[i]);
        if (a > samp_max) samp_max = a;
    }
    for (int d = 0; d <= 10; d++) {
        double s = pow10_pos(d);
        if (!isfinite(samp_max * s) || samp_max * s >= 4503599627370496.0) continue;
        uint64_t sum_b = 0;
        uint64_t sum_q = 0;
        for (size_t i = 0; i < K; i++) {
            double qf = rint(samp[i] * s);
            double base = qf / s;
            uint64_t delta = ordered_u64(f64_to_u64(samp[i])) - ordered_u64(f64_to_u64(base));
            sum_b += (uint64_t)bitlen64(zigzag_u64(delta));
            sum_q += (uint64_t)bitlen64(zigzag_u64((uint64_t)(int64_t)qf));
        }
        double avg_ulp = (double)sum_b / (double)K;
        double avg_q = (double)sum_q / (double)K;
        /* Only useful if ULP residual is substantially smaller than 34 bits */
        if (avg_ulp < 34.0) {
            d_valid[d] = 1;
            d_score[d] = avg_ulp + 0.35 * avg_q;
        }
    }

    int try_ds[2];
    int ntry = 0;
    int max_d_try = AXIOM_IS_FAST(mode) ? 1 : 2;
    for (int k = 0; k < max_d_try; k++) {
        int bd = -1;
        double bs = 1e30;
        for (int d = 0; d <= 10; d++) {
            if (d_valid[d] && d_score[d] < bs) { bs = d_score[d]; bd = d; }
        }
        if (bd < 0) break;
        d_valid[bd] = 0;
        try_ds[ntry++] = bd;
    }
    if (ntry == 0) return -1;

    int64_t *q = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *delta = (int64_t *)malloc(n * sizeof(int64_t));
    uint64_t *qres = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *qres_t = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *dres = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!q || !delta || !qres || !qres_t || !dres) {
        free(q); free(delta); free(qres); free(qres_t); free(dres);
        return -1;
    }

    const uint64_t *xu = (const uint64_t *)x;
    AxBuf best;
    best.data = NULL;
    best.len = (size_t)-1;

    for (int ti = 0; ti < ntry; ti++) {
        int d = try_ds[ti];
        double s = pow10_pos(d);
        int ok = 1;
        for (size_t i = 0; i < n; i++) {
            double qf = rint(x[i] * s);
            if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0) { ok = 0; break; }
            int64_t qi = (int64_t)qf;
            q[i] = qi;
            double base = (double)qi / s;
            delta[i] = (int64_t)(ordered_u64(xu[i]) - ordered_u64(f64_to_u64(base)));
        }
        if (!ok) continue;

        /* Best predictor for base integer q */
        int16_t la = 0, lb = 1024, lc = 0;
        fit_lift2d(q, t, w, &la, &lb, &lc);
        int pids[2];
        int npids = rank_int_predictors(q, t, w, la, lb, lc, pids, 1);
        int qpid = npids ? pids[0] : 0;
        intpred_forward(q, qres, t, w, qpid, la, lb, lc);
        int q_cm = (qpid >= IPRED_T1 && qpid <= IPRED_T4 && w > 1 && t > 1) ? 1 : 0;
        const uint64_t *qsin = qres;
        if (q_cm) { transpose_u64(qres, qres_t, t, w); qsin = qres_t; }

        AxBuf qblob;
        buf_init(&qblob, n * 2 + 64);
        if (encode_u64_stream(&qblob, qsin, n, mode) != 0) { buf_free(&qblob); continue; }

        /* Best predictor for ULP delta: 0=identity, 1=T1, 5=S1, 7=Lorenzo(planar 2D) */
        int d_cands[4] = { IPRED_ID, IPRED_T1, IPRED_S1, IPRED_LORENZO };
        int best_dpid = IPRED_ID;
        uint64_t best_dsc = ~0ULL;
        for (int m = 0; m < 4; m++) {
            int dp = d_cands[m];
            if (dp == IPRED_T1 && t < 2) continue;
            if (dp == IPRED_S1 && w < 2) continue;
            if (dp == IPRED_LORENZO && (t < 2 || w < 2)) continue;
            intpred_forward(delta, dres, t, w, dp, 0, 0, 0);
            uint64_t sc = score_zigzag_bits(dres, n);
            if (sc < best_dsc) { best_dsc = sc; best_dpid = dp; }
        }
        intpred_forward(delta, dres, t, w, best_dpid, 0, 0, 0);

        AxBuf dblob;
        buf_init(&dblob, n * 2 + 64);
        if (encode_u64_stream(&dblob, dres, n, mode) != 0) { buf_free(&qblob); buf_free(&dblob); continue; }

        AxBuf cand;
        buf_init(&cand, qblob.len + dblob.len + 32);
        uint8_t flags = (uint8_t)((q_cm ? 1 : 0) | (qpid == IPRED_LIFT_2D ? 2 : 0));
        buf_push_u8(&cand, (uint8_t)d);
        buf_push_u8(&cand, (uint8_t)qpid);
        buf_push_u8(&cand, (uint8_t)best_dpid);
        buf_push_u8(&cand, flags);
        if (flags & 2) {
            uint8_t ltmp[6];
            put_u16(ltmp, (uint16_t)la);
            put_u16(ltmp + 2, (uint16_t)lb);
            put_u16(ltmp + 4, (uint16_t)lc);
            buf_push(&cand, ltmp, 6);
        }
        buf_push_u32(&cand, (uint32_t)qblob.len);
        buf_push(&cand, qblob.data, qblob.len);
        buf_push(&cand, dblob.data, dblob.len);
        buf_free(&qblob);
        buf_free(&dblob);

        if (!best.data || cand.len < best.len) {
            buf_free(&best);
            best = cand;
        } else {
            buf_free(&cand);
        }
    }

    free(q); free(delta); free(qres); free(qres_t); free(dres);
    if (!best.data) return -1;
    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

static int decode_pipe_dual_ulp(double *x, uint32_t t, uint32_t w,
                                const uint8_t *src, size_t len) {
    if (len < 8) return -1;
    size_t pos = 0;
    int d = (int)src[pos++];
    int qpid = (int)src[pos++];
    int dpid = (int)src[pos++];
    uint8_t flags = src[pos++];
    if (d > 10 || qpid >= IPRED_COUNT || dpid >= IPRED_COUNT || (flags & ~3)) return -1;
    int16_t la = 0, lb = 1024, lc = 0;
    if (flags & 2) {
        if (pos + 6 > len) return -1;
        la = (int16_t)get_u16(src + pos);
        lb = (int16_t)get_u16(src + pos + 2);
        lc = (int16_t)get_u16(src + pos + 4);
        pos += 6;
    }
    if (pos + 4 > len) return -1;
    uint32_t qlen = get_u32(src + pos); pos += 4;
    if (pos + qlen > len) return -1;

    size_t n = (size_t)t * (size_t)w;
    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    int64_t *q = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *delta = (int64_t *)malloc(n * sizeof(int64_t));
    if (!res || !q || !delta) { free(res); free(q); free(delta); return -1; }

    int rc = decode_u64_stream(res, n, src + pos, qlen);
    if (rc == 0) {
        if (flags & 1) {
            uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
            if (!tmp) rc = -1;
            else {
                transpose_u64(res, tmp, w, t);
                rc = intpred_inverse(tmp, q, t, w, qpid, la, lb, lc);
                free(tmp);
            }
        } else {
            rc = intpred_inverse(res, q, t, w, qpid, la, lb, lc);
        }
    }
    if (rc == 0) rc = decode_u64_stream(res, n, src + pos + qlen, len - pos - qlen);
    if (rc == 0) rc = intpred_inverse(res, delta, t, w, dpid, 0, 0, 0);
    if (rc == 0) {
        double s = pow10_pos(d);
        uint64_t *xu = (uint64_t *)x;
        for (size_t i = 0; i < n; i++) {
            double base = (double)q[i] / s;
            xu[i] = unordered_u64(ordered_u64(f64_to_u64(base)) + (uint64_t)delta[i]);
        }
    }
    free(res); free(q); free(delta);
    return rc;
}

/* =========================================================================
 * PIPELINE 6: Exact Float32-in-Float64 Narrowing + 32-bit Ordered 2-D Bank
 *   Handles float32-upcast scientific/ocean/satellite fields across ALL 38
 *   orders of magnitude (where fixed-point dyadic lattices overflow!).
 * ========================================================================= */
static int encode_pipe_float32(AxBuf *out, const double *x, uint32_t t, uint32_t w, int mode) {
    size_t n = (size_t)t * (size_t)w;
    int zlevel = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);
    const uint64_t *xu = (const uint64_t *)x;

    int64_t *ord32 = (int64_t *)malloc(n * sizeof(int64_t));
    uint64_t *recon = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *res_t = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!ord32 || !recon || !res || !res_t) {
        free(ord32); free(recon); free(res); free(res_t);
        return -1;
    }

    size_t n_exc = 0;
    for (size_t i = 0; i < n; i++) {
        float f = (float)x[i];
        double back = (double)f;
        uint64_t ub = f64_to_u64(back);
        if (ub != xu[i]) {
            n_exc++;
            if (n_exc * 50 > n && n_exc > 4) { /* >2% non-f32 -> abort immediately */
                free(ord32); free(recon); free(res); free(res_t);
                return -1;
            }
            f = 0.0f;
            ub = 0ULL;
        }
        uint32_t fu;
        memcpy(&fu, &f, 4);
        /* Store ordered uint32 as signed int64 offset from 2^31 for 2-D integer predictors */
        ord32[i] = (int64_t)ordered_u32(fu) - (int64_t)(1ULL << 31);
        recon[i] = ub;
    }

    /* Rank 2-D predictors on the 32-bit ordered field */
    int16_t la = 0, lb = 1024, lc = 0;
    fit_lift2d(ord32, t, w, &la, &lb, &lc);
    int pids[3];
    int top_p = AXIOM_IS_FAST(mode) ? 1 : (mode == AXIOM_MODE_BALANCED ? 2 : 3);
    int npids = rank_int_predictors(ord32, t, w, la, lb, lc, pids, top_p);

    AxBuf pbuf;
    buf_init(&pbuf, 64);
    encode_patches(&pbuf, xu, recon, n, zlevel);

    AxBuf best;
    best.data = NULL;
    best.len = (size_t)-1;

    for (int pi = 0; pi < npids; pi++) {
        int pid = pids[pi];
        intpred_forward(ord32, res, t, w, pid, la, lb, lc);
        int col_major = (pid >= IPRED_T1 && pid <= IPRED_T4 && w > 1 && t > 1) ? 1 : 0;
        const uint64_t *sin = res;
        if (col_major) { transpose_u64(res, res_t, t, w); sin = res_t; }

        AxBuf cand;
        buf_init(&cand, n * 4 + 128);
        uint8_t flags = (uint8_t)((col_major ? 1 : 0) | (pid == IPRED_LIFT_2D ? 2 : 0));
        buf_push_u8(&cand, (uint8_t)pid);
        buf_push_u8(&cand, flags);
        if (flags & 2) {
            uint8_t ltmp[6];
            put_u16(ltmp, (uint16_t)la);
            put_u16(ltmp + 2, (uint16_t)lb);
            put_u16(ltmp + 4, (uint16_t)lc);
            buf_push(&cand, ltmp, 6);
        }
        buf_push(&cand, pbuf.data, pbuf.len);
        if (encode_u64_stream(&cand, sin, n, mode) == 0) {
            if (!best.data || cand.len < best.len) {
                buf_free(&best); best = cand;
            } else {
                buf_free(&cand);
            }
        } else {
            buf_free(&cand);
        }
    }

    buf_free(&pbuf);
    free(ord32); free(recon); free(res); free(res_t);
    if (!best.data) return -1;
    int rc = buf_push(out, best.data, best.len);
    buf_free(&best);
    return rc;
}

static int decode_pipe_float32(double *x, uint32_t t, uint32_t w,
                               const uint8_t *src, size_t len) {
    if (len < 3) return -1;
    size_t pos = 0;
    int pid = (int)src[pos++];
    uint8_t flags = src[pos++];
    if (pid >= IPRED_COUNT || (flags & ~3)) return -1;
    int16_t la = 0, lb = 1024, lc = 0;
    if (flags & 2) {
        if (pos + 6 > len) return -1;
        la = (int16_t)get_u16(src + pos);
        lb = (int16_t)get_u16(src + pos + 2);
        lc = (int16_t)get_u16(src + pos + 4);
        pos += 6;
    }
    size_t p_off = pos;
    if (p_off >= len) return -1;
    size_t p_len = 0;
    if (src[p_off] == 0) p_len = 1;
    else if (src[p_off] == 1 || src[p_off] == 2) {
        if (p_off + 5 > len) return -1;
        p_len = 5 + (size_t)get_u32(src + p_off + 1);
    } else return -1;
    if (p_off + p_len > len) return -1;
    pos = p_off + p_len;

    size_t n = (size_t)t * (size_t)w;
    uint64_t *res = (uint64_t *)malloc(n * sizeof(uint64_t));
    int64_t *ord32 = (int64_t *)malloc(n * sizeof(int64_t));
    if (!res || !ord32) { free(res); free(ord32); return -1; }

    int rc = decode_u64_stream(res, n, src + pos, len - pos);
    if (rc == 0) {
        if (flags & 1) {
            uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
            if (!tmp) rc = -1;
            else {
                transpose_u64(res, tmp, w, t);
                rc = intpred_inverse(tmp, ord32, t, w, pid, la, lb, lc);
                free(tmp);
            }
        } else {
            rc = intpred_inverse(res, ord32, t, w, pid, la, lb, lc);
        }
    }
    if (rc == 0) {
        for (size_t i = 0; i < n; i++) {
            uint32_t o32 = (uint32_t)((uint64_t)ord32[i] + (1ULL << 31));
            uint32_t fu = unordered_u32(o32);
            float f;
            memcpy(&f, &fu, 4);
            x[i] = (double)f;
        }
        size_t consumed = 0;
        rc = decode_patches((uint64_t *)x, n, src + p_off, p_len, &consumed);
        if (consumed != p_len) rc = -1;
    }
    free(res); free(ord32);
    return rc;
}

/* =========================================================================
 * PUBLIC API: axiom_encode / axiom_decode / axiom_free
 * ========================================================================= */
static int wrap_archive(AxBuf *dst, uint8_t pipe_id, uint32_t rows, uint32_t cols,
                        const uint8_t *payload, size_t plen, uint64_t data_hash) {
    dst->len = 0;
    if (buf_reserve(dst, AXIOM_HEADER_SIZE + plen + AXIOM_TRAILER_SIZE) != 0) return -1;
    uint8_t hdr[AXIOM_HEADER_SIZE];
    hdr[0] = AXIOM_MAGIC_0; hdr[1] = AXIOM_MAGIC_1;
    hdr[2] = AXIOM_MAGIC_2; hdr[3] = AXIOM_MAGIC_3;
    hdr[4] = AXIOM_VERSION;
    hdr[5] = pipe_id;
    put_u32(hdr + 6, rows);
    put_u32(hdr + 10, cols);
    put_u16(hdr + 14, 0); /* reserved */
    buf_push(dst, hdr, AXIOM_HEADER_SIZE);
    buf_push(dst, payload, plen);
    buf_push_u64(dst, data_hash);
    return 0;
}

int axiom_encode(const double *x, uint32_t rows, uint32_t cols, int mode,
                uint8_t **out_buf, size_t *out_len, int *out_pipe) {
    if (!x || rows == 0 || cols == 0) return -1;
    uint64_t n64 = (uint64_t)rows * (uint64_t)cols;
    if (n64 > AXIOM_MAX_ELEMS) return -1;
    size_t n = (size_t)n64;
    if (mode < AXIOM_MODE_FAST || mode > AXIOM_MODE_ULTRA) return -1;

    /* Validate finite + compute data XXH64 checksum in ONE fast pass */
    const uint64_t *xu = (const uint64_t *)x;
    for (size_t i = 0; i < n; i++) {
        if (((xu[i] >> 52) & 0x7FFULL) == 0x7FFULL) return -2; /* NaN/Inf */
    }
    uint64_t data_hash = axiom_xxh64((const uint8_t *)x, n * 8, 0xA707C0DEULL);

    /* Fast strided sample (<= 1024 elements) for structural probing (< 0.03 ms) */
    size_t K = (n < 1024) ? n : 1024;
    double samp[1024];
    for (size_t s = 0; s < K; s++) {
        size_t idx = (K == n) ? s : (s * (n - 1) / (K - 1));
        samp[s] = x[idx];
    }

    /* Probe exact float32-in-float64 on sample (2 cycles/elem!) */
    size_t f32_exact = 0;
    for (size_t s = 0; s < K; s++) {
        float f = (float)samp[s];
        if (f64_to_u64((double)f) == f64_to_u64(samp[s])) f32_exact++;
    }
    int is_f32 = (f32_exact * 100 >= K * 98);

    /* Probe global / affine lattices */
    LatticeCand glats[2];
    int n_glat = discover_lattices(samp, K, glats, AXIOM_IS_FAST(mode) ? 1 : 2);

    AxBuf best_pay;
    best_pay.data = NULL;
    best_pay.len = (size_t)-1;
    int best_pipe = PIPE_RAW;

    /* Helper macro to offer a pipeline payload */
    #define TRY_PIPE(PID, EXPR) do { \
        AxBuf _p; buf_init(&_p, 256); \
        if ((EXPR) == 0 && (!best_pay.data || _p.len < best_pay.len)) { \
            buf_free(&best_pay); best_pay = _p; best_pipe = (PID); \
        } else { buf_free(&_p); } \
    } while (0)

    /* ULTRA mode: single-shot ALP-style SIMD bit-packing (ZERO Zstd/rANS!) */
    if (mode == AXIOM_MODE_ULTRA) {
        if (n_glat > 0 && glats[0].match_frac >= 0.90) {
            TRY_PIPE(PIPE_LATTICE_GLOBAL,
                     encode_pipe_lattice_global(&_p, x, rows, cols, glats, 1, AXIOM_MODE_ULTRA));
        } else if (is_f32) {
            TRY_PIPE(PIPE_FLOAT32, encode_pipe_float32(&_p, x, rows, cols, AXIOM_MODE_ULTRA));
        } else if (cols >= 2 && cols <= 32 && rows >= 8) {
            TRY_PIPE(PIPE_LATTICE_COL, encode_pipe_lattice_col(&_p, x, rows, cols, AXIOM_MODE_ULTRA));
        } else {
            TRY_PIPE(PIPE_FLOAT_PRED, encode_pipe_float_pred(&_p, x, rows, cols, AXIOM_MODE_ULTRA));
        }
        /* Uncompressed passthrough guard if random white noise expanded */
        if (!best_pay.data || best_pay.len >= n * 8) {
            AxBuf rawp;
            buf_init(&rawp, n * 8 + 4);
            buf_push_u8(&rawp, 3); /* raw uncompressed passthrough */
            buf_push(&rawp, x, n * 8);
            buf_free(&best_pay);
            best_pay = rawp;
            best_pipe = PIPE_RAW;
        }
        AxBuf final_blob;
        buf_init(&final_blob, AXIOM_HEADER_SIZE + best_pay.len + AXIOM_TRAILER_SIZE);
        int rc = wrap_archive(&final_blob, (uint8_t)best_pipe, rows, cols,
                              best_pay.data, best_pay.len, data_hash);
        buf_free(&best_pay);
        if (rc != 0) { buf_free(&final_blob); return -1; }
        *out_buf = final_blob.data;
        *out_len = final_blob.len;
        if (out_pipe) *out_pipe = best_pipe;
        return 0;
    }

    /* 1. If a strong global/affine lattice exists (>= 90% match), run Pipeline 1! */
    if (n_glat > 0) {
        TRY_PIPE(PIPE_LATTICE_GLOBAL,
                 encode_pipe_lattice_global(&_p, x, rows, cols, glats, n_glat, mode));
    }

    /* 1b. If float32-in-float64 AND global lattice didn't already give compact <=24-bit ints,
     *     run Pipeline 6 (crushes wide-range f32 like ocean/T2 without duplicating int16 work!) */
    int need_f32 = is_f32 && (n_glat == 0 || glats[0].match_frac < 0.99 || glats[0].max_bits > 24);
    if (need_f32) {
        TRY_PIPE(PIPE_FLOAT32, encode_pipe_float32(&_p, x, rows, cols, mode));
    }

    /* Smart pruning: when an exact global lattice (or f32) ALREADY achieved strong
     * compression (< 30% of raw), skip unrelated pipelines in fast & balanced! */
    int exact_lat_won = (best_pay.data && n_glat > 0 && glats[0].match_frac >= 0.999 &&
                         best_pay.len * 10 < n * 8 * 3);
    int early_done = (mode == AXIOM_MODE_FAST && best_pay.data &&
                      ((n_glat > 0 && glats[0].match_frac >= 0.999) || need_f32) &&
                      best_pay.len * 5 < n * 8 * 2);

    if (!early_done) {
        /* 2. Per-column heterogeneous lattice (great for multi-channel real tables!) */
        if (!exact_lat_won && cols >= 2 && cols <= 512 && rows >= 8 &&
            (n_glat == 0 || glats[0].match_frac < 0.995 || cols <= 32)) {
            TRY_PIPE(PIPE_LATTICE_COL, encode_pipe_lattice_col(&_p, x, rows, cols, mode));
        }

        /* Only skip float_pred/raw (NEVER dual_ulp!) when heterogeneous columns crushed it */
        int col_won_fast = (best_pipe == PIPE_LATTICE_COL && best_pay.data &&
                            mode != AXIOM_MODE_MAX && cols <= 32 &&
                            best_pay.len * 10 < n * 8 * 35 / 10);

        if (!exact_lat_won) {
            /* 3. Linear-time O(R) Viterbi per-row precision segmentation (T4!) */
            if (!col_won_fast && rows >= 2 && rows <= (1U << 20) &&
                (n_glat == 0 || glats[0].match_frac < 0.999)) {
                /* Quick 16-row pre-check to skip O(R) scan on pure native float64 */
                int any_row_dec = 0;
                int prev_d = -2, diff_d = 0;
                uint32_t step = (rows > 16) ? (rows / 16) : 1;
                for (uint32_t i = 0; i < rows; i += step) {
                    int rd = -1;
                    for (int d = 0; d <= 12; d++) {
                        double s = pow10_pos(d);
                        int ok = 1;
                        uint32_t jstep = (cols > 32) ? (cols / 32) : 1;
                        for (uint32_t j = 0; j < cols; j += jstep) {
                            double v = x[(size_t)i * cols + j];
                            uint64_t uv = f64_to_u64(v);
                            if (uv == (1ULL << 63)) continue;
                            double qf = rint(v * s);
                            if (!isfinite(qf) || fabs(qf) >= 4503599627370496.0 ||
                                f64_to_u64(qf / s) != uv) { ok = 0; break; }
                        }
                        if (ok) { rd = d; break; }
                    }
                    if (rd >= 0) any_row_dec++;
                    if (prev_d != -2 && rd != prev_d) diff_d = 1;
                    prev_d = rd;
                }
                if (any_row_dec >= 2 && diff_d) {
                    TRY_PIPE(PIPE_LATTICE_ROW, encode_pipe_lattice_row(&_p, x, rows, cols, mode));
                }
            }

            /* 4. Dual-channel decimal base + 2-D ULP delta (T5!) */
            if (!col_won_fast && (n_glat == 0 || glats[0].match_frac < 0.99)) {
                TRY_PIPE(PIPE_DUAL_ULP, encode_pipe_dual_ulp(&_p, x, rows, cols, samp, K, mode));
            } else if (col_won_fast && rows < 10000 && (n_glat == 0 || glats[0].match_frac < 0.99)) {
                TRY_PIPE(PIPE_DUAL_ULP, encode_pipe_dual_ulp(&_p, x, rows, cols, samp, K, mode));
            }

            /* 5. Native binary64 predictive manifold (T0 smooth PDEs / trajectories!) */
            if (!col_won_fast && (n_glat == 0 || glats[0].match_frac < 0.98) && !is_f32) {
                TRY_PIPE(PIPE_FLOAT_PRED, encode_pipe_float_pred(&_p, x, rows, cols, mode));
            } else if (mode == AXIOM_MODE_MAX) {
                TRY_PIPE(PIPE_FLOAT_PRED, encode_pipe_float_pred(&_p, x, rows, cols, mode));
            }

            /* 6. Raw / byte-shuffled fallback (prevents expansion on white noise!) */
            if ((!col_won_fast && (!best_pay.data || best_pay.len * 10 > n * 8 * 4)) ||
                mode == AXIOM_MODE_MAX) {
                TRY_PIPE(PIPE_RAW, encode_pipe_raw(&_p, x, rows, cols, mode));
            }
        } else if (mode == AXIOM_MODE_MAX) {
            TRY_PIPE(PIPE_RAW, encode_pipe_raw(&_p, x, rows, cols, mode));
        }
    }

    #undef TRY_PIPE

    if (!best_pay.data) return -1;

    AxBuf final_blob;
    buf_init(&final_blob, AXIOM_HEADER_SIZE + best_pay.len + AXIOM_TRAILER_SIZE);
    int rc = wrap_archive(&final_blob, (uint8_t)best_pipe, rows, cols,
                          best_pay.data, best_pay.len, data_hash);
    buf_free(&best_pay);
    if (rc != 0) { buf_free(&final_blob); return -1; }

    *out_buf = final_blob.data;
    *out_len = final_blob.len;
    if (out_pipe) *out_pipe = best_pipe;
    return 0;
}

/* =========================================================================
 * PIPELINE 7: Deterministic Chunked Multithreaded Engine + Random-Access Seek
 *   - 100% deterministic output (chunk boundaries depend ONLY on shape & nchunks)
 *   - Zero lock contention (each pthread encodes/decodes an independent Axiom chunk)
 *   - O(chunk) random-access row slicing via axiom_decode_rows()!
 * ========================================================================= */
int axiom_decode_into_mt(const uint8_t *blob, size_t blob_len,
                        double *dst, size_t dst_elems, int nthreads, int *out_pipe);

typedef struct {
    const double *src;
    uint32_t total_rows;
    uint32_t total_cols;
    uint8_t axis;       /* 0 = row-split, 1 = col-split */
    uint32_t off;       /* start row or start col */
    uint32_t dim;       /* chunk rows or chunk cols */
    int mode;
    uint8_t *out_buf;
    size_t out_len;
    int rc;
} ChunkEncTask;

static void chunk_enc_task_fn(void *ctx, uint32_t idx) {
    ChunkEncTask *tk = &((ChunkEncTask *)ctx)[idx];
    int pipe = 0;
    if (tk->axis == 0) {
        const double *sub = tk->src + (size_t)tk->off * (size_t)tk->total_cols;
        tk->rc = axiom_encode(sub, tk->dim, tk->total_cols, tk->mode,
                             &tk->out_buf, &tk->out_len, &pipe);
    } else {
        size_t cn = (size_t)tk->total_rows * (size_t)tk->dim;
        double *sub = (double *)malloc(cn * sizeof(double));
        if (!sub) { tk->rc = -1; return; }
        for (uint32_t r = 0; r < tk->total_rows; r++) {
            memcpy(sub + (size_t)r * tk->dim,
                   tk->src + (size_t)r * tk->total_cols + tk->off,
                   (size_t)tk->dim * sizeof(double));
        }
        tk->rc = axiom_encode(sub, tk->total_rows, tk->dim, tk->mode,
                             &tk->out_buf, &tk->out_len, &pipe);
        free(sub);
    }
}

typedef struct {
    const uint8_t *chunk_blob;
    size_t chunk_len;
    double *dst;
    uint32_t total_rows;
    uint32_t total_cols;
    uint8_t axis;
    uint32_t off;
    uint32_t dim;
    int rc;
} ChunkDecTask;

static void chunk_dec_task_fn(void *ctx, uint32_t idx) {
    ChunkDecTask *tk = &((ChunkDecTask *)ctx)[idx];
    if (tk->axis == 0) {
        double *sub = tk->dst + (size_t)tk->off * (size_t)tk->total_cols;
        size_t cn = (size_t)tk->dim * (size_t)tk->total_cols;
        tk->rc = axiom_decode_into_mt(tk->chunk_blob, tk->chunk_len, sub, cn, 1, NULL);
    } else {
        size_t cn = (size_t)tk->total_rows * (size_t)tk->dim;
        double *sub = (double *)malloc(cn * sizeof(double));
        if (!sub) { tk->rc = -1; return; }
        tk->rc = axiom_decode_into_mt(tk->chunk_blob, tk->chunk_len, sub, cn, 1, NULL);
        if (tk->rc == 0) {
            for (uint32_t r = 0; r < tk->total_rows; r++) {
                memcpy(tk->dst + (size_t)r * tk->total_cols + tk->off,
                       sub + (size_t)r * tk->dim,
                       (size_t)tk->dim * sizeof(double));
            }
        }
        free(sub);
    }
}

int axiom_encode_mt(const double *x, uint32_t rows, uint32_t cols, int mode, int nthreads,
                   uint8_t **out_buf, size_t *out_len, int *out_pipe) {
    if (!x || rows == 0 || cols == 0) return -1;
    uint64_t n64 = (uint64_t)rows * (uint64_t)cols;
    if (n64 > AXIOM_MAX_ELEMS) return -1;
    if (mode < AXIOM_MODE_FAST || mode > AXIOM_MODE_ULTRA) return -1;

    /* Ensure global tables initialized before any workers run */
    init_nlog2n();
    init_qoct_tables();

    /* Fall back to single-threaded path for small arrays (< 256 KB) or nthreads <= 1 */
    if (nthreads <= 1 || n64 < 32768ULL) {
        return axiom_encode(x, rows, cols, mode, out_buf, out_len, out_pipe);
    }
    if (nthreads > 64) nthreads = 64;

    /* Chunk count is a PURE function of (rows, cols) -> 100% deterministic across ANY nthreads >= 2! */
    uint32_t target_chunks = (uint32_t)((n64 + 262143ULL) / 262144ULL); /* ~2 MB/chunk */
    if (target_chunks < 8U) target_chunks = 8U;
    if (target_chunks > 64U) target_chunks = 64U;

    uint8_t axis = 0;
    uint32_t nchunks = 0;
    /* Wide spatiotemporal cubes (e.g. 81 x 14400): split along cols to avoid
     * multiplying unpredicted t=0 seed planes across every chunk! */
    if (cols >= 4096 && rows < 256 && (uint64_t)cols >= (uint64_t)rows * 8ULL) {
        axis = 1;
        uint32_t max_c = cols / 512;
        nchunks = (target_chunks < max_c) ? target_chunks : max_c;
    } else if (rows >= 32) {
        axis = 0;
        uint32_t max_c = rows / 8;
        nchunks = (target_chunks < max_c) ? target_chunks : max_c;
    } else if (cols >= 16384) {
        axis = 1;
        uint32_t max_c = cols / 4096;
        nchunks = (target_chunks < max_c) ? target_chunks : max_c;
    }
    if (nchunks < 2) {
        return axiom_encode(x, rows, cols, mode, out_buf, out_len, out_pipe);
    }

    ChunkEncTask tasks[64];
    uint32_t total_dim = (axis == 0) ? rows : cols;
    uint32_t base_dim = total_dim / nchunks;
    uint32_t rem_dim = total_dim % nchunks;
    uint32_t cur_off = 0;

    for (uint32_t c = 0; c < nchunks; c++) {
        uint32_t d = base_dim + (c < rem_dim ? 1U : 0U);
        tasks[c].src = x;
        tasks[c].total_rows = rows;
        tasks[c].total_cols = cols;
        tasks[c].axis = axis;
        tasks[c].off = cur_off;
        tasks[c].dim = d;
        tasks[c].mode = mode;
        tasks[c].out_buf = NULL;
        tasks[c].out_len = 0;
        tasks[c].rc = -1;
        cur_off += d;
    }

    axiom_pool_run(nchunks, nthreads, chunk_enc_task_fn, tasks);

    int err = 0;
    size_t total_chunks_bytes = 0;
    for (uint32_t c = 0; c < nchunks; c++) {
        if (tasks[c].rc != 0) err = tasks[c].rc;
        total_chunks_bytes += tasks[c].out_len;
    }
    if (err != 0) {
        for (uint32_t c = 0; c < nchunks; c++) free(tasks[c].out_buf);
        return err;
    }

    /* Assemble PIPE_CHUNKED payload:
     *   axis(1B) | nchunks(2B) | chunk_dims[nchunks](4B each) | chunk_lens[nchunks](4B each) | chunks...
     * Trailer hash = XXH64 over the chunk table + chunk hashes (each chunk verifies its own exact XXH64!) */
    size_t table_len = 3 + (size_t)nchunks * 8;
    AxBuf pay;
    buf_init(&pay, table_len + total_chunks_bytes + 16);
    buf_push_u8(&pay, axis);
    uint8_t nc2[2];
    put_u16(nc2, (uint16_t)nchunks);
    buf_push(&pay, nc2, 2);
    for (uint32_t c = 0; c < nchunks; c++) buf_push_u32(&pay, tasks[c].dim);
    for (uint32_t c = 0; c < nchunks; c++) buf_push_u32(&pay, (uint32_t)tasks[c].out_len);
    for (uint32_t c = 0; c < nchunks; c++) {
        buf_push(&pay, tasks[c].out_buf, tasks[c].out_len);
        free(tasks[c].out_buf);
    }

    /* Fast outer integrity digest over the seek table + each chunk's 8-byte data hash (0 extra pass over x!) */
    AxBuf hmix;
    buf_init(&hmix, table_len + (size_t)nchunks * 8);
    buf_push(&hmix, pay.data, table_len);
    size_t coff = table_len;
    for (uint32_t c = 0; c < nchunks; c++) {
        uint32_t clen = get_u32(pay.data + 3 + (size_t)nchunks * 4 + (size_t)c * 4);
        buf_push(&hmix, pay.data + coff + clen - 8, 8);
        coff += clen;
    }
    uint64_t outer_hash = axiom_xxh64(hmix.data, hmix.len, 0xC40C7A07ULL);
    buf_free(&hmix);

    AxBuf final_blob;
    buf_init(&final_blob, AXIOM_HEADER_SIZE + pay.len + AXIOM_TRAILER_SIZE);
    int rc = wrap_archive(&final_blob, PIPE_CHUNKED, rows, cols, pay.data, pay.len, outer_hash);
    buf_free(&pay);
    if (rc != 0) { buf_free(&final_blob); return -1; }

    *out_buf = final_blob.data;
    *out_len = final_blob.len;
    if (out_pipe) *out_pipe = PIPE_CHUNKED;
    return 0;
}

static int decode_pipe_chunked(double *x, uint32_t rows, uint32_t cols,
                               const uint8_t *payload, size_t plen,
                               uint64_t stored_hash, int nthreads) {
    if (plen < 3) return -1;
    uint8_t axis = payload[0];
    uint16_t nchunks = get_u16(payload + 1);
    if (axis > 1 || nchunks < 2 || nchunks > 64) return -1;
    size_t table_len = 3 + (size_t)nchunks * 8;
    if (table_len > plen) return -1;

    ChunkDecTask tasks[64];
    uint32_t sum_dim = 0;
    size_t coff = table_len;
    AxBuf hmix;
    buf_init(&hmix, table_len + (size_t)nchunks * 8);
    buf_push(&hmix, payload, table_len);

    for (uint16_t c = 0; c < nchunks; c++) {
        uint32_t dim = get_u32(payload + 3 + (size_t)c * 4);
        uint32_t clen = get_u32(payload + 3 + (size_t)nchunks * 4 + (size_t)c * 4);
        if (dim == 0 || clen < AXIOM_HEADER_SIZE + AXIOM_TRAILER_SIZE || coff + clen > plen) {
            buf_free(&hmix);
            return -1;
        }
        tasks[c].chunk_blob = payload + coff;
        tasks[c].chunk_len = clen;
        tasks[c].dst = x;
        tasks[c].total_rows = rows;
        tasks[c].total_cols = cols;
        tasks[c].axis = axis;
        tasks[c].off = sum_dim;
        tasks[c].dim = dim;
        tasks[c].rc = -1;
        buf_push(&hmix, payload + coff + clen - 8, 8);
        sum_dim += dim;
        coff += clen;
    }
    uint64_t outer_hash = axiom_xxh64(hmix.data, hmix.len, 0xC40C7A07ULL);
    buf_free(&hmix);

    if (coff != plen || sum_dim != ((axis == 0) ? rows : cols) || outer_hash != stored_hash) {
        return -1;
    }

    if (nthreads <= 1) {
        for (uint16_t c = 0; c < nchunks; c++) {
            if (axis == 0) {
                double *sub = x + (size_t)tasks[c].off * (size_t)cols;
                size_t cn = (size_t)tasks[c].dim * (size_t)cols;
                if (axiom_decode_into_mt(tasks[c].chunk_blob, tasks[c].chunk_len, sub, cn, 1, NULL) != 0)
                    return -1;
            } else {
                size_t cn = (size_t)rows * (size_t)tasks[c].dim;
                double *sub = (double *)malloc(cn * sizeof(double));
                if (!sub) return -1;
                int rc = axiom_decode_into_mt(tasks[c].chunk_blob, tasks[c].chunk_len, sub, cn, 1, NULL);
                if (rc == 0) {
                    for (uint32_t r = 0; r < rows; r++) {
                        memcpy(x + (size_t)r * cols + tasks[c].off,
                               sub + (size_t)r * tasks[c].dim,
                               (size_t)tasks[c].dim * sizeof(double));
                    }
                }
                free(sub);
                if (rc != 0) return -1;
            }
        }
        return 0;
    }

    axiom_pool_run((uint32_t)nchunks, nthreads, chunk_dec_task_fn, tasks);
    for (uint16_t c = 0; c < nchunks; c++) if (tasks[c].rc != 0) return -1;
    return 0;
}

int axiom_peek_header(const uint8_t *blob, size_t blob_len,
                     uint32_t *out_rows, uint32_t *out_cols, int *out_pipe) {
    if (!blob || blob_len < AXIOM_HEADER_SIZE + AXIOM_TRAILER_SIZE) return -1;
    if (blob[0] != AXIOM_MAGIC_0 || blob[1] != AXIOM_MAGIC_1 ||
        blob[2] != AXIOM_MAGIC_2 || blob[3] != AXIOM_MAGIC_3) return -1;
    if (blob[4] != AXIOM_VERSION) return -1;
    uint8_t pipe_id = blob[5];
    uint32_t rows = get_u32(blob + 6);
    uint32_t cols = get_u32(blob + 10);
    uint16_t resv = get_u16(blob + 14);
    if (resv != 0 || rows == 0 || cols == 0) return -1;
    if ((uint64_t)rows * (uint64_t)cols > AXIOM_MAX_ELEMS) return -1;
    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    if (out_pipe) *out_pipe = (int)pipe_id;
    return 0;
}

int axiom_decode_into_mt(const uint8_t *blob, size_t blob_len,
                        double *dst, size_t dst_elems, int nthreads, int *out_pipe) {
    uint32_t rows = 0, cols = 0;
    int pipe_id = -1;
    if (axiom_peek_header(blob, blob_len, &rows, &cols, &pipe_id) != 0) return -1;
    size_t n = (size_t)rows * (size_t)cols;
    if (!dst || dst_elems != n) return -1;

    uint64_t stored_hash = get_u64(blob + blob_len - AXIOM_TRAILER_SIZE);
    const uint8_t *payload = blob + AXIOM_HEADER_SIZE;
    size_t plen = blob_len - AXIOM_HEADER_SIZE - AXIOM_TRAILER_SIZE;

    if (pipe_id == PIPE_CHUNKED) {
        int rc = decode_pipe_chunked(dst, rows, cols, payload, plen, stored_hash, nthreads);
        if (rc == 0 && out_pipe) *out_pipe = pipe_id;
        return rc;
    }

    int rc = -1;
    switch (pipe_id) {
        case PIPE_RAW:            rc = decode_pipe_raw(dst, rows, cols, payload, plen); break;
        case PIPE_LATTICE_GLOBAL: rc = decode_pipe_lattice_global(dst, rows, cols, payload, plen); break;
        case PIPE_LATTICE_COL:    rc = decode_pipe_lattice_col(dst, rows, cols, payload, plen); break;
        case PIPE_LATTICE_ROW:    rc = decode_pipe_lattice_row(dst, rows, cols, payload, plen); break;
        case PIPE_FLOAT_PRED:     rc = decode_pipe_float_pred(dst, rows, cols, payload, plen); break;
        case PIPE_DUAL_ULP:       rc = decode_pipe_dual_ulp(dst, rows, cols, payload, plen); break;
        case PIPE_FLOAT32:        rc = decode_pipe_float32(dst, rows, cols, payload, plen); break;
        default: rc = -1; break;
    }
    if (rc == 0) {
        uint64_t got_hash = axiom_xxh64((const uint8_t *)dst, n * 8, 0xA707C0DEULL);
        if (got_hash != stored_hash) rc = -1;
    }
    if (rc == 0 && out_pipe) *out_pipe = pipe_id;
    return rc;
}

/* Random-access row slice decoder: decodes ONLY chunks overlapping [r0, r1) in O(slice)! */
int axiom_decode_rows(const uint8_t *blob, size_t blob_len,
                     uint32_t r0, uint32_t r1, double *dst) {
    uint32_t rows = 0, cols = 0;
    int pipe_id = -1;
    if (axiom_peek_header(blob, blob_len, &rows, &cols, &pipe_id) != 0) return -1;
    if (r0 >= r1 || r1 > rows || !dst) return -1;

    if (pipe_id == PIPE_CHUNKED) {
        const uint8_t *payload = blob + AXIOM_HEADER_SIZE;
        size_t plen = blob_len - AXIOM_HEADER_SIZE - AXIOM_TRAILER_SIZE;
        if (plen < 3) return -1;
        if (payload[0] == 0) { /* row-split chunked archive! */
            uint16_t nchunks = get_u16(payload + 1);
            size_t table_len = 3 + (size_t)nchunks * 8;
            if (nchunks < 2 || nchunks > 64 || table_len > plen) return -1;

            /* Pre-validate entire seek table & outer digest before allocating anything */
            uint32_t sum_r = 0;
            size_t v_off = table_len;
            AxBuf hmix;
            buf_init(&hmix, table_len + (size_t)nchunks * 8);
            buf_push(&hmix, payload, table_len);
            for (uint16_t c = 0; c < nchunks; c++) {
                uint32_t dim = get_u32(payload + 3 + (size_t)c * 4);
                uint32_t clen = get_u32(payload + 3 + (size_t)nchunks * 4 + (size_t)c * 4);
                if (dim == 0 || dim > rows - sum_r ||
                    clen < AXIOM_HEADER_SIZE + AXIOM_TRAILER_SIZE || clen > plen - v_off) {
                    buf_free(&hmix);
                    return -1;
                }
                buf_push(&hmix, payload + v_off + clen - 8, 8);
                sum_r += dim;
                v_off += clen;
            }
            uint64_t stored_hash = get_u64(blob + blob_len - AXIOM_TRAILER_SIZE);
            uint64_t outer_hash = axiom_xxh64(hmix.data, hmix.len, 0xC40C7A07ULL);
            buf_free(&hmix);
            if (sum_r != rows || v_off != plen || outer_hash != stored_hash) return -1;

            uint32_t cur_r = 0;
            size_t coff = table_len;
            for (uint16_t c = 0; c < nchunks; c++) {
                uint32_t dim = get_u32(payload + 3 + (size_t)c * 4);
                uint32_t clen = get_u32(payload + 3 + (size_t)nchunks * 4 + (size_t)c * 4);
                uint32_t c_end = cur_r + dim;
                if (c_end > r0 && cur_r < r1) {
                    /* Only decode THIS overlapping chunk! */
                    double *tmp = (double *)malloc((size_t)dim * cols * sizeof(double));
                    if (!tmp) return -1;
                    int rc = axiom_decode_into_mt(payload + coff, clen, tmp, (size_t)dim * cols, 1, NULL);
                    if (rc != 0) { free(tmp); return -1; }
                    uint32_t lo = (r0 > cur_r) ? r0 : cur_r;
                    uint32_t hi = (r1 < c_end) ? r1 : c_end;
                    memcpy(dst + (size_t)(lo - r0) * cols,
                           tmp + (size_t)(lo - cur_r) * cols,
                           (size_t)(hi - lo) * cols * sizeof(double));
                    free(tmp);
                }
                cur_r = c_end;
                coff += clen;
            }
            return 0;
        }
    }

    /* Fallback for non-chunked archives: full decode then copy slice */
    size_t n = (size_t)rows * (size_t)cols;
    double *full = (double *)malloc(n * sizeof(double));
    if (!full) return -1;
    int rc = axiom_decode_into_mt(blob, blob_len, full, n, 1, NULL);
    if (rc == 0) {
        memcpy(dst, full + (size_t)r0 * cols, (size_t)(r1 - r0) * cols * sizeof(double));
    }
    free(full);
    return rc;
}

int axiom_decode(const uint8_t *blob, size_t blob_len,
                double **out_x, uint32_t *out_rows, uint32_t *out_cols,
                int *out_pipe) {
    uint32_t rows = 0, cols = 0;
    int pipe_id = -1;
    if (axiom_peek_header(blob, blob_len, &rows, &cols, &pipe_id) != 0) return -1;
    size_t n = (size_t)rows * (size_t)cols;
    double *x = (double *)malloc(n * sizeof(double));
    if (!x) return -1;
    int rc = axiom_decode_into_mt(blob, blob_len, x, n, 1, out_pipe);
    if (rc != 0) { free(x); return -1; }
    *out_x = x;
    *out_rows = rows;
    *out_cols = cols;
    return 0;
}

void axiom_free(void *p) {
    free(p);
}

#include "axiom_nd.h"
