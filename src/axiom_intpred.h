/*
 * axiom_intpred.h -- Exact reversible 2-D integer predictor bank (all mod 2^64
 * or exact __int128 fixed-point lifting; zero float arithmetic, 100% bit-exact).
 *
 * Predictors (pid 0..14):
 *   0  IDENTITY        q[i,j]
 *   1  T1              (1-T) q
 *   2  T2              (1-T)^2 q
 *   3  T3              (1-T)^3 q
 *   4  T4              (1-T)^4 q
 *   5  S1              (1-S) q
 *   6  S2              (1-S)^2 q
 *   7  LORENZO         (1-T)(1-S) q
 *   8  MED             q - median(N, W, N+W-NW)       [NEW: edge-adaptive 64-bit MED]
 *   9  T2S1            (1-T)^2 (1-S) q
 *  10  T1S2            (1-T) (1-S)^2 q
 *  11  DIAG_L          (1-TS) q      (clamped col 0)
 *  12  DIAG_R          (1-TS^-1) q   (clamped col w-1)
 *  13  DIAG_L2         (1-TS)^2 q    (zero extended)
 *  14  LIFT_2D         q - floor((a*W + b*N + c*NW + 512)/1024) [NEW: exact __int128 lifting]
 *
 * Note on serialization order:
 *   Temporal predictors (1..4) serialize column-major (col0[0..t-1], col1[0..t-1], ...)
 *   when `col_major=1` so each time series stays contiguous for Zstd/SGRZ!
 */
#ifndef AXIOM_INTPRED_H
#define AXIOM_INTPRED_H

#include "axiom_common.h"
#include "axiom_simd.h"

#define IPRED_ID       0
#define IPRED_T1       1
#define IPRED_T2       2
#define IPRED_T3       3
#define IPRED_T4       4
#define IPRED_S1       5
#define IPRED_S2       6
#define IPRED_LORENZO  7
#define IPRED_MED      8
#define IPRED_T2S1     9
#define IPRED_T1S2    10
#define IPRED_DIAG_L  11
#define IPRED_DIAG_R  12
#define IPRED_DIAG_L2 13
#define IPRED_LIFT_2D 14
#define IPRED_COUNT   15

/* Exact 64-bit signed MED predictor using __int128 to prevent any overflow */
static inline int64_t med64(int64_t N, int64_t W, int64_t NW) {
    int64_t mn = (N < W) ? N : W;
    int64_t mx = (N > W) ? N : W;
    if (NW >= mx) return mn;
    if (NW <= mn) return mx;
    __int128 p = (__int128)N + (__int128)W - (__int128)NW;
    return (int64_t)p; /* always in (mn, mx), so strictly fits in int64! */
}

/* Exact 2-D fixed-point dyadic lifting predictor:
 * pred = floor((a*W + b*N + c*NW + 512) / 1024) using exact __int128 arithmetic */
static inline int64_t lift2d_pred(int64_t W, int64_t N, int64_t NW,
                                  int16_t a, int16_t b, int16_t c) {
    __int128 num = (__int128)a * (__int128)W
                 + (__int128)b * (__int128)N
                 + (__int128)c * (__int128)NW
                 + 512;
    /* Arithmetic right shift of __int128 = exact floor division by 1024 */
    __int128 p = (num >= 0) ? (num >> 10) : -(((-num) + 1023) >> 10);
    return (int64_t)(uint64_t)p;
}

/* Fit 3-tap 2-D fixed-point weights (a, b, c) in Q10 (denom 1024) by tiny 3x3 OLS on sample */
static void fit_lift2d(const int64_t *q, size_t t, size_t w,
                       int16_t *oa, int16_t *ob, int16_t *oc) {
    *oa = 0; *ob = 1024; *oc = 0;
    if (t < 3 || w < 3) return;

    double A[3][3] = {{0}}, B[3] = {0};
    size_t step_i = (t > 64) ? (t / 64) : 1;
    size_t step_j = (w > 64) ? (w / 64) : 1;
    size_t cnt = 0;
    for (size_t i = 1; i < t; i += step_i) {
        const int64_t *row = q + i * w;
        const int64_t *prev = q + (i - 1) * w;
        for (size_t j = 1; j < w; j += step_j) {
            double x0 = (double)row[j - 1];   /* W */
            double x1 = (double)prev[j];      /* N */
            double x2 = (double)prev[j - 1];  /* NW */
            double y  = (double)row[j];
            A[0][0] += x0 * x0; A[0][1] += x0 * x1; A[0][2] += x0 * x2; B[0] += x0 * y;
            A[1][1] += x1 * x1; A[1][2] += x1 * x2; B[1] += x1 * y;
            A[2][2] += x2 * x2; B[2] += x2 * y;
            cnt++;
        }
    }
    if (cnt < 8) return;
    A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];

    /* Tiny ridge regularization relative to trace */
    double tr = (A[0][0] + A[1][1] + A[2][2]) / 3.0;
    if (!(tr > 0.0) || !isfinite(tr)) return;
    double reg = tr * 1e-10;
    A[0][0] += reg; A[1][1] += reg; A[2][2] += reg;

    /* 3x3 Gaussian elimination with partial pivoting */
    double M[3][4];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) M[r][c] = A[r][c];
        M[r][3] = B[r];
    }
    for (int col = 0; col < 3; col++) {
        int piv = col;
        double mx = fabs(M[col][col]);
        for (int r = col + 1; r < 3; r++) {
            if (fabs(M[r][col]) > mx) { mx = fabs(M[r][col]); piv = r; }
        }
        if (mx < 1e-18) return;
        if (piv != col) {
            for (int c = col; c < 4; c++) {
                double tmp = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = tmp;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; r++) {
            double f = M[r][col] * inv;
            for (int c = col + 1; c < 4; c++) M[r][c] -= f * M[col][c];
        }
    }
    double sol[3];
    for (int r = 2; r >= 0; r--) {
        double s = M[r][3];
        for (int c = r + 1; c < 3; c++) s -= M[r][c] * sol[c];
        sol[r] = s / M[r][r];
        if (!isfinite(sol[r]) || fabs(sol[r]) > 15.0) return;
    }
    *oa = (int16_t)llround(sol[0] * 1024.0);
    *ob = (int16_t)llround(sol[1] * 1024.0);
    *oc = (int16_t)llround(sol[2] * 1024.0);
}

/* Apply forward 2-D integer predictor -> zigzagged uint64 residuals (row-major) */
static void intpred_forward(const int64_t *q, uint64_t *out, size_t t, size_t w,
                            int pid, int16_t la, int16_t lb, int16_t lc) {
    size_t n = t * w;
    if (pid == IPRED_ID) {
        simd_zigzag_u64((const uint64_t *)q, out, n);
        return;
    }
    if (pid >= IPRED_T1 && pid <= IPRED_T4) {
        int k = pid; /* 1..4 */
        uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
        memcpy(tmp, q, n * sizeof(uint64_t));
        for (int pass = 0; pass < k; pass++) {
            for (size_t i = t; i-- > 1; ) {
                simd_row_sub_u64(tmp + i * w, tmp + (i - 1) * w, w);
            }
        }
        simd_zigzag_u64(tmp, out, n);
        free(tmp);
        return;
    }
    if (pid == IPRED_S1 || pid == IPRED_S2) {
        int k = (pid == IPRED_S1) ? 1 : 2;
        uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
        memcpy(tmp, q, n * sizeof(uint64_t));
        for (int pass = 0; pass < k; pass++) {
            for (size_t i = 0; i < t; i++) {
                uint64_t *row = tmp + i * w;
                for (size_t j = w; j-- > 1; ) row[j] -= row[j - 1];
            }
        }
        for (size_t i = 0; i < n; i++) out[i] = zigzag_u64(tmp[i]);
        free(tmp);
        return;
    }
    if (pid == IPRED_LORENZO || pid == IPRED_T2S1 || pid == IPRED_T1S2) {
        uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
        memcpy(tmp, q, n * sizeof(uint64_t));
        int kt = (pid == IPRED_T2S1) ? 2 : 1;
        int ks = (pid == IPRED_T1S2) ? 2 : 1;
        for (int p = 0; p < kt; p++) {
            for (size_t i = t; i-- > 1; ) {
                uint64_t *cur = tmp + i * w;
                const uint64_t *prv = tmp + (i - 1) * w;
                for (size_t j = 0; j < w; j++) cur[j] -= prv[j];
            }
        }
        for (int p = 0; p < ks; p++) {
            for (size_t i = 0; i < t; i++) {
                uint64_t *row = tmp + i * w;
                for (size_t j = w; j-- > 1; ) row[j] -= row[j - 1];
            }
        }
        for (size_t i = 0; i < n; i++) out[i] = zigzag_u64(tmp[i]);
        free(tmp);
        return;
    }
    if (pid == IPRED_MED) {
        /* Row 0: spatial first diff */
        out[0] = zigzag_u64((uint64_t)q[0]);
        for (size_t j = 1; j < w; j++) {
            out[j] = zigzag_u64((uint64_t)q[j] - (uint64_t)q[j - 1]);
        }
        for (size_t i = 1; i < t; i++) {
            const int64_t *row = q + i * w;
            const int64_t *prv = q + (i - 1) * w;
            uint64_t *orow = out + i * w;
            orow[0] = zigzag_u64((uint64_t)row[0] - (uint64_t)prv[0]);
            for (size_t j = 1; j < w; j++) {
                int64_t p = med64(prv[j], row[j - 1], prv[j - 1]);
                orow[j] = zigzag_u64((uint64_t)row[j] - (uint64_t)p);
            }
        }
        return;
    }
    if (pid == IPRED_DIAG_L) {
        for (size_t j = 0; j < w; j++) out[j] = zigzag_u64((uint64_t)q[j]);
        for (size_t i = 1; i < t; i++) {
            const uint64_t *row = (const uint64_t *)(q + i * w);
            const uint64_t *prv = (const uint64_t *)(q + (i - 1) * w);
            uint64_t *orow = out + i * w;
            orow[0] = zigzag_u64(row[0] - prv[0]);
            for (size_t j = 1; j < w; j++) orow[j] = zigzag_u64(row[j] - prv[j - 1]);
        }
        return;
    }
    if (pid == IPRED_DIAG_R) {
        for (size_t j = 0; j < w; j++) out[j] = zigzag_u64((uint64_t)q[j]);
        for (size_t i = 1; i < t; i++) {
            const uint64_t *row = (const uint64_t *)(q + i * w);
            const uint64_t *prv = (const uint64_t *)(q + (i - 1) * w);
            uint64_t *orow = out + i * w;
            for (size_t j = 0; j + 1 < w; j++) orow[j] = zigzag_u64(row[j] - prv[j + 1]);
            orow[w - 1] = zigzag_u64(row[w - 1] - prv[w - 1]);
        }
        return;
    }
    if (pid == IPRED_DIAG_L2) {
        uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
        memcpy(tmp, q, n * sizeof(uint64_t));
        for (int pass = 0; pass < 2; pass++) {
            for (size_t i = t; i-- > 1; ) {
                uint64_t *row = tmp + i * w;
                const uint64_t *prv = tmp + (i - 1) * w;
                for (size_t j = w; j-- > 1; ) row[j] -= prv[j - 1];
            }
        }
        for (size_t i = 0; i < n; i++) out[i] = zigzag_u64(tmp[i]);
        free(tmp);
        return;
    }
    if (pid == IPRED_LIFT_2D) {
        out[0] = zigzag_u64((uint64_t)q[0]);
        for (size_t j = 1; j < w; j++) {
            out[j] = zigzag_u64((uint64_t)q[j] - (uint64_t)q[j - 1]);
        }
        for (size_t i = 1; i < t; i++) {
            const int64_t *row = q + i * w;
            const int64_t *prv = q + (i - 1) * w;
            uint64_t *orow = out + i * w;
            orow[0] = zigzag_u64((uint64_t)row[0] - (uint64_t)prv[0]);
            for (size_t j = 1; j < w; j++) {
                int64_t p = lift2d_pred(row[j - 1], prv[j], prv[j - 1], la, lb, lc);
                orow[j] = zigzag_u64((uint64_t)row[j] - (uint64_t)p);
            }
        }
        return;
    }
}

/* Exact left inverse of intpred_forward: zigzagged uint64 -> int64 */
static int intpred_inverse(const uint64_t *in, int64_t *q, size_t t, size_t w,
                           int pid, int16_t la, int16_t lb, int16_t lc) {
    size_t n = t * w;
    uint64_t *u = (uint64_t *)q;
    simd_unzigzag_u64(in, u, n);

    if (pid == IPRED_ID) return 0;
    if (pid >= IPRED_T1 && pid <= IPRED_T4) {
        int k = pid;
        for (int pass = 0; pass < k; pass++) {
            for (size_t i = 1; i < t; i++) {
                simd_row_add_u64(u + i * w, u + (i - 1) * w, w);
            }
        }
        return 0;
    }
    if (pid == IPRED_S1 || pid == IPRED_S2) {
        int k = (pid == IPRED_S1) ? 1 : 2;
        for (int pass = 0; pass < k; pass++) {
            for (size_t i = 0; i < t; i++) {
                uint64_t *row = u + i * w;
                for (size_t j = 1; j < w; j++) row[j] += row[j - 1];
            }
        }
        return 0;
    }
    if (pid == IPRED_LORENZO || pid == IPRED_T2S1 || pid == IPRED_T1S2) {
        int kt = (pid == IPRED_T2S1) ? 2 : 1;
        int ks = (pid == IPRED_T1S2) ? 2 : 1;
        for (int p = 0; p < ks; p++) {
            for (size_t i = 0; i < t; i++) {
                uint64_t *row = u + i * w;
                for (size_t j = 1; j < w; j++) row[j] += row[j - 1];
            }
        }
        for (int p = 0; p < kt; p++) {
            for (size_t i = 1; i < t; i++) {
                uint64_t *cur = u + i * w;
                const uint64_t *prv = u + (i - 1) * w;
                for (size_t j = 0; j < w; j++) cur[j] += prv[j];
            }
        }
        return 0;
    }
    if (pid == IPRED_MED) {
        for (size_t j = 1; j < w; j++) u[j] += u[j - 1];
        for (size_t i = 1; i < t; i++) {
            uint64_t *row = u + i * w;
            const uint64_t *prv = u + (i - 1) * w;
            row[0] += prv[0];
            for (size_t j = 1; j < w; j++) {
                int64_t p = med64((int64_t)prv[j], (int64_t)row[j - 1], (int64_t)prv[j - 1]);
                row[j] += (uint64_t)p;
            }
        }
        return 0;
    }
    if (pid == IPRED_DIAG_L) {
        for (size_t i = 1; i < t; i++) {
            uint64_t *row = u + i * w;
            const uint64_t *prv = u + (i - 1) * w;
            row[0] += prv[0];
            for (size_t j = 1; j < w; j++) row[j] += prv[j - 1];
        }
        return 0;
    }
    if (pid == IPRED_DIAG_R) {
        for (size_t i = 1; i < t; i++) {
            uint64_t *row = u + i * w;
            const uint64_t *prv = u + (i - 1) * w;
            for (size_t j = 0; j + 1 < w; j++) row[j] += prv[j + 1];
            row[w - 1] += prv[w - 1];
        }
        return 0;
    }
    if (pid == IPRED_DIAG_L2) {
        for (int pass = 0; pass < 2; pass++) {
            for (size_t i = 1; i < t; i++) {
                uint64_t *row = u + i * w;
                const uint64_t *prv = u + (i - 1) * w;
                for (size_t j = 1; j < w; j++) row[j] += prv[j - 1];
            }
        }
        return 0;
    }
    if (pid == IPRED_LIFT_2D) {
        for (size_t j = 1; j < w; j++) u[j] += u[j - 1];
        for (size_t i = 1; i < t; i++) {
            uint64_t *row = u + i * w;
            const uint64_t *prv = u + (i - 1) * w;
            row[0] += prv[0];
            for (size_t j = 1; j < w; j++) {
                int64_t p = lift2d_pred((int64_t)row[j - 1], (int64_t)prv[j],
                                        (int64_t)prv[j - 1], la, lb, lc);
                row[j] += (uint64_t)p;
            }
        }
        return 0;
    }
    return -1;
}

/* Fast analytical entropy proxy of a zigzagged uint64 array (zero compression!)
 * Counts exact bits + small reward for exact zeros (which RLE/LZ77 crush). */
static uint64_t score_zigzag_bits(const uint64_t *z, size_t n) {
    uint64_t sum = 0;
    size_t stride = (n > 16384) ? (n / 16384) : 1;
    size_t cnt = 0;
    for (size_t i = 0; i < n; i += stride) {
        uint64_t v = z[i];
        /* v == 0 -> 1 unit (0.25 bit); nonzero -> 4*bitlen + 6 units */
        sum += (v == 0ULL) ? 1ULL : (uint64_t)(4 * bitlen64(v) + 6);
        cnt++;
    }
    return cnt ? (sum * 1024ULL / cnt) : 0;
}

/* Transpose (t, w) uint64 -> (w, t) uint64 */
static void transpose_u64(const uint64_t *src, uint64_t *dst, size_t t, size_t w) {
    /* Cache-friendly 16x16 blocked transpose */
    for (size_t i0 = 0; i0 < t; i0 += 16) {
        size_t imax = (i0 + 16 < t) ? (i0 + 16) : t;
        for (size_t j0 = 0; j0 < w; j0 += 16) {
            size_t jmax = (j0 + 16 < w) ? (j0 + 16) : w;
            for (size_t i = i0; i < imax; i++) {
                const uint64_t *srow = src + i * w;
                for (size_t j = j0; j < jmax; j++) {
                    dst[j * t + i] = srow[j];
                }
            }
        }
    }
}

/* Pick top-K predictors analytically (no zstd calls!) in < 0.3 ms */
static int rank_int_predictors(const int64_t *q, size_t t, size_t w,
                               int16_t la, int16_t lb, int16_t lc,
                               int *out_pids, int max_k) {
    /* Evaluate on a bounded contiguous central window if huge, or full array if <= 32768 */
    size_t st = t, sw = w;
    const int64_t *sub = q;
    int64_t *sub_alloc = NULL;
    if (t * w > 32768) {
        st = (t > 128) ? 128 : t;
        sw = (w > 256) ? 256 : w;
        if (st * sw > 32768) st = 32768 / sw;
        if (st < 1) st = 1;
        sub_alloc = (int64_t *)malloc(st * sw * sizeof(int64_t));
        size_t r0 = (t - st) / 2;
        size_t c0 = (w - sw) / 2;
        for (size_t i = 0; i < st; i++) {
            memcpy(sub_alloc + i * sw, q + (r0 + i) * w + c0, sw * sizeof(int64_t));
        }
        sub = sub_alloc;
    }

    uint64_t *tmp = (uint64_t *)malloc(st * sw * sizeof(uint64_t));
    uint64_t scores[IPRED_COUNT];
    int valid[IPRED_COUNT];
    for (int p = 0; p < IPRED_COUNT; p++) {
        valid[p] = 1;
        if (p >= IPRED_T1 && p <= IPRED_T4 && st <= (size_t)p) valid[p] = 0;
        if (p == IPRED_S1 && sw < 2) valid[p] = 0;
        if (p == IPRED_S2 && sw < 3) valid[p] = 0;
        if ((p == IPRED_LORENZO || p == IPRED_MED || p == IPRED_DIAG_L ||
             p == IPRED_DIAG_R || p == IPRED_LIFT_2D) && (st < 2 || sw < 2)) valid[p] = 0;
        if (p == IPRED_T2S1 && (st < 3 || sw < 2)) valid[p] = 0;
        if (p == IPRED_T1S2 && (st < 2 || sw < 3)) valid[p] = 0;
        if (p == IPRED_DIAG_L2 && (st < 3 || sw < 3)) valid[p] = 0;
        if (p == IPRED_LIFT_2D && la == 0 && lb == 1024 && lc == 0) valid[p] = 0;

        if (!valid[p]) {
            scores[p] = ~0ULL;
            continue;
        }
        intpred_forward(sub, tmp, st, sw, p, la, lb, lc);
        scores[p] = score_zigzag_bits(tmp, st * sw);
        /* Add small model penalty for LIFT_2D (6 bytes) */
        if (p == IPRED_LIFT_2D) scores[p] += 8;
    }

    free(tmp);
    free(sub_alloc);

    /* Select top max_k unique predictors */
    int chosen = 0;
    for (int k = 0; k < max_k; k++) {
        int best_p = -1;
        uint64_t best_s = ~0ULL;
        for (int p = 0; p < IPRED_COUNT; p++) {
            if (!valid[p]) continue;
            if (scores[p] < best_s) {
                best_s = scores[p];
                best_p = p;
            }
        }
        if (best_p < 0) break;
        out_pids[chosen++] = best_p;
        valid[best_p] = 0;
    }
    return chosen;
}

#endif /* AXIOM_INTPRED_H */
