/*
 * axiom_pred3d.h -- Exact reversible 3-D spatiotemporal integer predictor bank
 *                  + Centered Quasi-Divisor (IntMult) decomposition for Axiom.
 *
 * Predictors for 3-D cube (D0, D1, D2) (all mod 2^64 or exact __int128):
 *   0  IP3D_LORENZO  : (1-Dt)(1-Dh)(1-Dw) q = T + N + W - TN - TW - NW + TNW
 *   1  IP3D_T1_MED   : temporal delta dt = q - T predicted spatially by 64-bit MED
 *   2  IP3D_T1_W1    : (1-Dt)(1-Dw) q = T + W - TW
 *   3  IP3D_T1_H1    : (1-Dt)(1-Dh) q = T + N - TN
 *   4  IP3D_S2D_MED  : per-slice 2-D 64-bit MED(N, W, NW)
 *   5  IP3D_LIFT_3D  : T + floor((a*(W-TW) + b*(N-TN) + c*(NW-TNW) + d*(T-Tlag) + 512)/1024)
 */
#ifndef AXIOM_PRED3D_H
#define AXIOM_PRED3D_H

#include "axiom_intpred.h"

#define IP3D_LORENZO  0
#define IP3D_T1_MED   1
#define IP3D_T1_W1    2
#define IP3D_T1_H1    3
#define IP3D_S2D_MED  4
#define IP3D_LIFT_3D  5
#define IP3D_COUNT    6

typedef struct {
    int16_t a, b, c, d; /* Q10 fixed-point weights (denom 1024) */
    uint8_t lag;        /* temporal lag >= 2 for cyclic/diurnal return (T - Tlag) */
} Lift3DParams;

static inline int64_t lift3d_pred(int64_t T, int64_t dW, int64_t dN,
                                  int64_t dNW, int64_t dTlag,
                                  const Lift3DParams *lp) {
    __int128 num = (__int128)lp->a * (__int128)dW
                 + (__int128)lp->b * (__int128)dN
                 + (__int128)lp->c * (__int128)dNW
                 + (__int128)lp->d * (__int128)dTlag
                 + 512;
    __int128 off = (num >= 0) ? (num >> 10) : -(((-num) + 1023) >> 10);
    return (int64_t)((uint64_t)T + (uint64_t)off);
}

/* Fit 4-tap Q10 3-D lifting weights via tiny 4x4 OLS on a bounded sample */
static void fit_lift3d(const int64_t *q, size_t d0, size_t d1, size_t d2,
                       int mode, Lift3DParams *out) {
    out->a = 0; out->b = 0; out->c = 0; out->d = 0; out->lag = 2;
    if (d0 < 3 || d1 < 2 || d2 < 2) return;

    size_t plane = d1 * d2;
    /* Choose best diurnal/temporal lag in {2, 4, 8} (fast: just 2 and 4) */
    uint8_t cand_lags[3] = { 2, 4, 8 };
    int nlags = (mode == AXIOM_MODE_FAST) ? 2 : 3;
    double best_mse = 1e300;
    Lift3DParams best_lp = *out;

    size_t st0 = (d0 > 48) ? (d0 / 48) : 1;
    size_t st1 = (d1 > 16) ? (d1 / 16) : 1;
    size_t st2 = (d2 > 24) ? (d2 / 24) : 1;

    for (int li = 0; li < nlags; li++) {
        uint8_t lag = cand_lags[li];
        if (d0 <= (size_t)lag) continue;

        double A[4][4] = {{0}}, B[4] = {0};
        double yy = 0.0;
        size_t cnt = 0;
        for (size_t t = lag; t < d0; t += st0) {
            const int64_t *pt  = q + t * plane;
            const int64_t *pt1 = q + (t - 1) * plane;
            const int64_t *ptl = q + (t - lag) * plane;
            for (size_t h = 1; h < d1; h += st1) {
                for (size_t w = 1; w < d2; w += st2) {
                    size_t idx = h * d2 + w;
                    size_t iW  = idx - 1;
                    size_t iN  = idx - d2;
                    size_t iNW = idx - d2 - 1;
                    double T = (double)pt1[idx];
                    double f[4] = {
                        (double)(pt[iW]  - pt1[iW]),
                        (double)(pt[iN]  - pt1[iN]),
                        (double)(pt[iNW] - pt1[iNW]),
                        (double)(pt1[idx] - ptl[idx])
                    };
                    double y = (double)pt[idx] - T;
                    yy += y * y;
                    for (int r = 0; r < 4; r++) {
                        B[r] += f[r] * y;
                        for (int c = r; c < 4; c++) A[r][c] += f[r] * f[c];
                    }
                    cnt++;
                }
            }
        }
        if (cnt < 16) continue;
        for (int r = 0; r < 4; r++) for (int c = 0; c < r; c++) A[r][c] = A[c][r];
        double tr = (A[0][0] + A[1][1] + A[2][2] + A[3][3]) * 0.25;
        if (!(tr > 0.0) || !isfinite(tr)) continue;
        double reg = tr * 1e-8;
        for (int r = 0; r < 4; r++) A[r][r] += reg;

        double M[4][5];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) M[r][c] = A[r][c];
            M[r][4] = B[r];
        }
        int ok = 1;
        for (int col = 0; col < 4; col++) {
            int piv = col;
            double mx = fabs(M[col][col]);
            for (int r = col + 1; r < 4; r++) {
                if (fabs(M[r][col]) > mx) { mx = fabs(M[r][col]); piv = r; }
            }
            if (mx < 1e-18) { ok = 0; break; }
            if (piv != col) {
                for (int c = col; c < 5; c++) { double tmp = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = tmp; }
            }
            double inv = 1.0 / M[col][col];
            for (int r = col + 1; r < 4; r++) {
                double fac = M[r][col] * inv;
                for (int c = col + 1; c < 5; c++) M[r][c] -= fac * M[col][c];
            }
        }
        if (!ok) continue;
        double wsol[4];
        for (int r = 3; r >= 0; r--) {
            double s = M[r][4];
            for (int c = r + 1; c < 4; c++) s -= M[r][c] * wsol[c];
            wsol[r] = s / M[r][r];
            if (!isfinite(wsol[r]) || fabs(wsol[r]) > 4.0) { ok = 0; break; }
        }
        if (!ok) continue;
        /* Residual sum of squares estimate = yy - w^T B */
        double rss = yy;
        for (int r = 0; r < 4; r++) rss -= wsol[r] * B[r];
        if (rss < best_mse) {
            best_mse = rss;
            best_lp.a = (int16_t)llround(wsol[0] * 1024.0);
            best_lp.b = (int16_t)llround(wsol[1] * 1024.0);
            best_lp.c = (int16_t)llround(wsol[2] * 1024.0);
            best_lp.d = (int16_t)llround(wsol[3] * 1024.0);
            best_lp.lag = lag;
        }
    }
    *out = best_lp;
}

/* Exact forward 3-D predictor: int64 q[d0,d1,d2] -> zigzagged uint64 out[d0,d1,d2] */
static void pred3d_forward(const int64_t *q, uint64_t *out,
                           size_t d0, size_t d1, size_t d2,
                           int pid, const Lift3DParams *lp) {
    size_t plane = d1 * d2;

    if (pid == IP3D_S2D_MED) {
        for (size_t t = 0; t < d0; t++) {
            const int64_t *pt = q + t * plane;
            uint64_t *ot = out + t * plane;
            ot[0] = zigzag_u64((uint64_t)pt[0]);
            for (size_t w = 1; w < d2; w++)
                ot[w] = zigzag_u64((uint64_t)pt[w] - (uint64_t)pt[w - 1]);
            for (size_t h = 1; h < d1; h++) {
                const int64_t *row = pt + h * d2;
                const int64_t *prv = pt + (h - 1) * d2;
                uint64_t *orow = ot + h * d2;
                orow[0] = zigzag_u64((uint64_t)row[0] - (uint64_t)prv[0]);
                for (size_t w = 1; w < d2; w++) {
                    int64_t p = med64(prv[w], row[w - 1], prv[w - 1]);
                    orow[w] = zigzag_u64((uint64_t)row[w] - (uint64_t)p);
                }
            }
        }
        return;
    }

    /* Slice t = 0: 2-D Lorenzo on (d1, d2) for all temporal-spatial 3-D predictors */
    {
        const int64_t *p0 = q;
        uint64_t *o0 = out;
        o0[0] = zigzag_u64((uint64_t)p0[0]);
        for (size_t w = 1; w < d2; w++)
            o0[w] = zigzag_u64((uint64_t)p0[w] - (uint64_t)p0[w - 1]);
        for (size_t h = 1; h < d1; h++) {
            const int64_t *row = p0 + h * d2;
            const int64_t *prv = p0 + (h - 1) * d2;
            uint64_t *orow = o0 + h * d2;
            orow[0] = zigzag_u64((uint64_t)row[0] - (uint64_t)prv[0]);
            for (size_t w = 1; w < d2; w++) {
                uint64_t p = (uint64_t)prv[w] + (uint64_t)row[w - 1] - (uint64_t)prv[w - 1];
                orow[w] = zigzag_u64((uint64_t)row[w] - p);
            }
        }
    }

    if (pid == IP3D_LORENZO) {
        for (size_t t = 1; t < d0; t++) {
            const int64_t *pt = q + t * plane;
            const int64_t *pt1 = q + (t - 1) * plane;
            uint64_t *ot = out + t * plane;
            ot[0] = zigzag_u64((uint64_t)pt[0] - (uint64_t)pt1[0]);
            for (size_t w = 1; w < d2; w++) {
                uint64_t p = (uint64_t)pt1[w] + (uint64_t)pt[w - 1] - (uint64_t)pt1[w - 1];
                ot[w] = zigzag_u64((uint64_t)pt[w] - p);
            }
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                uint64_t p0 = (uint64_t)pt1[r] + (uint64_t)pt[pr] - (uint64_t)pt1[pr];
                ot[r] = zigzag_u64((uint64_t)pt[r] - p0);
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    uint64_t p = (uint64_t)pt1[i] + (uint64_t)pt[ip] + (uint64_t)pt[i - 1]
                               - (uint64_t)pt1[ip] - (uint64_t)pt1[i - 1] - (uint64_t)pt[ip - 1]
                               + (uint64_t)pt1[ip - 1];
                    ot[i] = zigzag_u64((uint64_t)pt[i] - p);
                }
            }
        }
        return;
    }

    if (pid == IP3D_T1_MED) {
        for (size_t t = 1; t < d0; t++) {
            const int64_t *pt = q + t * plane;
            const int64_t *pt1 = q + (t - 1) * plane;
            uint64_t *ot = out + t * plane;
            ot[0] = zigzag_u64((uint64_t)pt[0] - (uint64_t)pt1[0]);
            for (size_t w = 1; w < d2; w++) {
                int64_t dW = (int64_t)((uint64_t)pt[w - 1] - (uint64_t)pt1[w - 1]);
                uint64_t dt = (uint64_t)pt[w] - (uint64_t)pt1[w];
                ot[w] = zigzag_u64(dt - (uint64_t)dW);
            }
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                int64_t dN0 = (int64_t)((uint64_t)pt[pr] - (uint64_t)pt1[pr]);
                ot[r] = zigzag_u64(((uint64_t)pt[r] - (uint64_t)pt1[r]) - (uint64_t)dN0);
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    int64_t dN  = (int64_t)((uint64_t)pt[ip] - (uint64_t)pt1[ip]);
                    int64_t dW  = (int64_t)((uint64_t)pt[i - 1] - (uint64_t)pt1[i - 1]);
                    int64_t dNW = (int64_t)((uint64_t)pt[ip - 1] - (uint64_t)pt1[ip - 1]);
                    int64_t p_dt = med64(dN, dW, dNW);
                    uint64_t dt = (uint64_t)pt[i] - (uint64_t)pt1[i];
                    ot[i] = zigzag_u64(dt - (uint64_t)p_dt);
                }
            }
        }
        return;
    }

    if (pid == IP3D_T1_W1) {
        for (size_t t = 1; t < d0; t++) {
            const int64_t *pt = q + t * plane;
            const int64_t *pt1 = q + (t - 1) * plane;
            uint64_t *ot = out + t * plane;
            for (size_t h = 0; h < d1; h++) {
                size_t r = h * d2;
                ot[r] = zigzag_u64((uint64_t)pt[r] - (uint64_t)pt1[r]);
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w;
                    uint64_t p = (uint64_t)pt1[i] + (uint64_t)pt[i - 1] - (uint64_t)pt1[i - 1];
                    ot[i] = zigzag_u64((uint64_t)pt[i] - p);
                }
            }
        }
        return;
    }

    if (pid == IP3D_T1_H1) {
        for (size_t t = 1; t < d0; t++) {
            const int64_t *pt = q + t * plane;
            const int64_t *pt1 = q + (t - 1) * plane;
            uint64_t *ot = out + t * plane;
            for (size_t w = 0; w < d2; w++)
                ot[w] = zigzag_u64((uint64_t)pt[w] - (uint64_t)pt1[w]);
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                for (size_t w = 0; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    uint64_t p = (uint64_t)pt1[i] + (uint64_t)pt[ip] - (uint64_t)pt1[ip];
                    ot[i] = zigzag_u64((uint64_t)pt[i] - p);
                }
            }
        }
        return;
    }

    if (pid == IP3D_LIFT_3D) {
        size_t lag = lp->lag ? (size_t)lp->lag : 2;
        for (size_t t = 1; t < d0; t++) {
            const int64_t *pt = q + t * plane;
            const int64_t *pt1 = q + (t - 1) * plane;
            const int64_t *ptl = (t >= lag) ? (q + (t - lag) * plane) : pt1;
            uint64_t *ot = out + t * plane;
            ot[0] = zigzag_u64((uint64_t)pt[0] - (uint64_t)pt1[0]);
            for (size_t w = 1; w < d2; w++) {
                uint64_t p = (uint64_t)pt1[w] + (uint64_t)pt[w - 1] - (uint64_t)pt1[w - 1];
                ot[w] = zigzag_u64((uint64_t)pt[w] - p);
            }
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                uint64_t p0 = (uint64_t)pt1[r] + (uint64_t)pt[pr] - (uint64_t)pt1[pr];
                ot[r] = zigzag_u64((uint64_t)pt[r] - p0);
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    int64_t dW    = (int64_t)((uint64_t)pt[i - 1]  - (uint64_t)pt1[i - 1]);
                    int64_t dN    = (int64_t)((uint64_t)pt[ip]     - (uint64_t)pt1[ip]);
                    int64_t dNW   = (int64_t)((uint64_t)pt[ip - 1] - (uint64_t)pt1[ip - 1]);
                    int64_t dTlag = (int64_t)((uint64_t)pt1[i]     - (uint64_t)ptl[i]);
                    int64_t p = lift3d_pred(pt1[i], dW, dN, dNW, dTlag, lp);
                    ot[i] = zigzag_u64((uint64_t)pt[i] - (uint64_t)p);
                }
            }
        }
        return;
    }
}

/* Exact left inverse of pred3d_forward: zigzagged uint64 in -> int64 q */
static int pred3d_inverse(const uint64_t *in, int64_t *q,
                          size_t d0, size_t d1, size_t d2,
                          int pid, const Lift3DParams *lp) {
    size_t plane = d1 * d2;
    size_t n = d0 * plane;
    uint64_t *u = (uint64_t *)q;
    simd_unzigzag_u64(in, u, n);

    if (pid == IP3D_S2D_MED) {
        for (size_t t = 0; t < d0; t++) {
            uint64_t *ut = u + t * plane;
            for (size_t w = 1; w < d2; w++) ut[w] += ut[w - 1];
            for (size_t h = 1; h < d1; h++) {
                uint64_t *row = ut + h * d2;
                const uint64_t *prv = ut + (h - 1) * d2;
                row[0] += prv[0];
                for (size_t w = 1; w < d2; w++) {
                    int64_t p = med64((int64_t)prv[w], (int64_t)row[w - 1], (int64_t)prv[w - 1]);
                    row[w] += (uint64_t)p;
                }
            }
        }
        return 0;
    }

    /* Slice t = 0: inverse 2-D Lorenzo */
    {
        for (size_t w = 1; w < d2; w++) u[w] += u[w - 1];
        for (size_t h = 1; h < d1; h++) {
            uint64_t *row = u + h * d2;
            const uint64_t *prv = u + (h - 1) * d2;
            row[0] += prv[0];
            for (size_t w = 1; w < d2; w++) {
                row[w] += prv[w] + row[w - 1] - prv[w - 1];
            }
        }
    }

    if (pid == IP3D_LORENZO) {
        for (size_t t = 1; t < d0; t++) {
            uint64_t *ut = u + t * plane;
            const uint64_t *ut1 = u + (t - 1) * plane;
            ut[0] += ut1[0];
            for (size_t w = 1; w < d2; w++)
                ut[w] += ut1[w] + ut[w - 1] - ut1[w - 1];
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                ut[r] += ut1[r] + ut[pr] - ut1[pr];
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    ut[i] += ut1[i] + ut[ip] + ut[i - 1]
                           - ut1[ip] - ut1[i - 1] - ut[ip - 1] + ut1[ip - 1];
                }
            }
        }
        return 0;
    }

    if (pid == IP3D_T1_MED) {
        for (size_t t = 1; t < d0; t++) {
            uint64_t *ut = u + t * plane;
            const uint64_t *ut1 = u + (t - 1) * plane;
            ut[0] += ut1[0];
            for (size_t w = 1; w < d2; w++) {
                uint64_t dW = ut[w - 1] - ut1[w - 1];
                ut[w] += ut1[w] + dW;
            }
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                uint64_t dN0 = ut[pr] - ut1[pr];
                ut[r] += ut1[r] + dN0;
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    int64_t dN  = (int64_t)(ut[ip] - ut1[ip]);
                    int64_t dW  = (int64_t)(ut[i - 1] - ut1[i - 1]);
                    int64_t dNW = (int64_t)(ut[ip - 1] - ut1[ip - 1]);
                    int64_t p_dt = med64(dN, dW, dNW);
                    ut[i] += ut1[i] + (uint64_t)p_dt;
                }
            }
        }
        return 0;
    }

    if (pid == IP3D_T1_W1) {
        for (size_t t = 1; t < d0; t++) {
            uint64_t *ut = u + t * plane;
            const uint64_t *ut1 = u + (t - 1) * plane;
            for (size_t h = 0; h < d1; h++) {
                size_t r = h * d2;
                ut[r] += ut1[r];
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w;
                    ut[i] += ut1[i] + ut[i - 1] - ut1[i - 1];
                }
            }
        }
        return 0;
    }

    if (pid == IP3D_T1_H1) {
        for (size_t t = 1; t < d0; t++) {
            uint64_t *ut = u + t * plane;
            const uint64_t *ut1 = u + (t - 1) * plane;
            for (size_t w = 0; w < d2; w++) ut[w] += ut1[w];
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                for (size_t w = 0; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    ut[i] += ut1[i] + ut[ip] - ut1[ip];
                }
            }
        }
        return 0;
    }

    if (pid == IP3D_LIFT_3D) {
        size_t lag = lp->lag ? (size_t)lp->lag : 2;
        for (size_t t = 1; t < d0; t++) {
            uint64_t *ut = u + t * plane;
            const uint64_t *ut1 = u + (t - 1) * plane;
            const uint64_t *utl = (t >= lag) ? (u + (t - lag) * plane) : ut1;
            ut[0] += ut1[0];
            for (size_t w = 1; w < d2; w++)
                ut[w] += ut1[w] + ut[w - 1] - ut1[w - 1];
            for (size_t h = 1; h < d1; h++) {
                size_t r = h * d2, pr = (h - 1) * d2;
                ut[r] += ut1[r] + ut[pr] - ut1[pr];
                for (size_t w = 1; w < d2; w++) {
                    size_t i = r + w, ip = pr + w;
                    int64_t dW    = (int64_t)(ut[i - 1]  - ut1[i - 1]);
                    int64_t dN    = (int64_t)(ut[ip]     - ut1[ip]);
                    int64_t dNW   = (int64_t)(ut[ip - 1] - ut1[ip - 1]);
                    int64_t dTlag = (int64_t)(ut1[i]     - utl[i]);
                    int64_t p = lift3d_pred((int64_t)ut1[i], dW, dN, dNW, dTlag, lp);
                    ut[i] += (uint64_t)p;
                }
            }
        }
        return 0;
    }
    return -1;
}

/* Rank top-K 3-D predictors analytically on a bounded subcube (<0.3 ms) */
static int rank_pred3d(const int64_t *q, size_t d0, size_t d1, size_t d2,
                       const Lift3DParams *lp, int *out_pids, int max_k,
                       uint64_t *out_best_score) {
    size_t s0 = (d0 > 32) ? 32 : d0;
    size_t s1 = (d1 > 32) ? 32 : d1;
    size_t s2 = (d2 > 32) ? 32 : d2;
    size_t sn = s0 * s1 * s2;
    int64_t *sub = (int64_t *)malloc(sn * sizeof(int64_t));
    uint64_t *tmp = (uint64_t *)malloc(sn * sizeof(uint64_t));
    if (!sub || !tmp) { free(sub); free(tmp); return 0; }

    size_t o0 = (d0 - s0) / 2, o1 = (d1 - s1) / 2, o2 = (d2 - s2) / 2;
    size_t plane = d1 * d2;
    for (size_t t = 0; t < s0; t++) {
        for (size_t h = 0; h < s1; h++) {
            memcpy(sub + (t * s1 + h) * s2,
                   q + (o0 + t) * plane + (o1 + h) * d2 + o2,
                   s2 * sizeof(int64_t));
        }
    }

    uint64_t scores[IP3D_COUNT];
    int valid[IP3D_COUNT];
    for (int p = 0; p < IP3D_COUNT; p++) {
        valid[p] = 1;
        if (p == IP3D_LIFT_3D && lp->a == 0 && lp->b == 0 && lp->c == 0 && lp->d == 0)
            valid[p] = 0;
        if (!valid[p]) { scores[p] = ~0ULL; continue; }
        pred3d_forward(sub, tmp, s0, s1, s2, p, lp);
        scores[p] = score_zigzag_bits(tmp, sn);
        if (p == IP3D_LIFT_3D) scores[p] += 8;
    }
    free(sub);
    free(tmp);

    int chosen = 0;
    uint64_t first_sc = ~0ULL;
    for (int k = 0; k < max_k; k++) {
        int bp = -1;
        uint64_t bs = ~0ULL;
        for (int p = 0; p < IP3D_COUNT; p++) {
            if (valid[p] && scores[p] < bs) { bs = scores[p]; bp = p; }
        }
        if (bp < 0) break;
        if (k == 0) first_sc = bs;
        out_pids[chosen++] = bp;
        valid[bp] = 0;
    }
    if (out_best_score) *out_best_score = first_sc;
    return chosen;
}

/* =========================================================================
 * Centered Quasi-Divisor (IntMult) Decomposition: q = M * k + r
 *   k = floor((q + floor(M/2)) / M),  r = q - M * k in [-M/2, (M-1)/2]
 *   100% bit-exact in __int128 for ANY integer q and ANY M >= 2!
 *   Crushes packed NetCDF/GRIB/ADC integers with truncation noise (e.g. ...0/...9)!
 * ========================================================================= */
static inline int64_t qdiv_quot(int64_t q, uint64_t M) {
    /* Fast 2-cycle exact reciprocal multiply-shift for M=10 on int32 range! */
    if (M == 10ULL && q >= -1000000000LL && q <= 1000000000LL) {
        int32_t n = (int32_t)q + 5;
        int32_t t = (int32_t)(((int64_t)n * 0x66666667LL) >> 34) - (n >> 31);
        int32_t r = n - t * 10;
        return (int64_t)(t - (r < 0));
    }
    __int128 num = (__int128)q + (__int128)(M >> 1);
    __int128 m = (__int128)M;
    /* Exact mathematical floor division of signed __int128 by positive m */
    __int128 quo = num / m;
    __int128 rem = num % m;
    if (rem < 0) quo -= 1;
    return (int64_t)quo;
}

static inline uint64_t u64_gcd(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

/* Detect beneficial exact or quasi-exact integer divisor M >= 2 on a 2K sample.
 * Returns M >= 2 if expected savings >= 0.85 bits/elem, else 0. */
static uint64_t detect_quasidiv(const int64_t *q, size_t n, uint8_t dtype) {
    /* Only for integer dtypes (not ordered_u32 f32, not 1-byte i8/u8) */
    if (dtype == AXIOM_DTYPE_F32 || dtype == AXIOM_DTYPE_I8 || dtype == AXIOM_DTYPE_U8) return 0;
    if (n < 128) return 0;

    size_t step = (n > 2048) ? (n / 2048) : 1;
    /* 1. Exact GCD of consecutive differences on sample */
    uint64_t g = 0;
    for (size_t i = step; i < n; i += step) {
        uint64_t d = (uint64_t)q[i] - (uint64_t)q[i - 1];
        if ((int64_t)d < 0) d = -d;
        if (d > 0) g = u64_gcd(g, d);
        if (g == 1) break;
    }
    if (g >= 2 && g <= 1000000ULL) {
        /* Verify exactness on a broader check */
        int64_t r0 = (int64_t)((__int128)q[0] - (__int128)g * (__int128)qdiv_quot(q[0], g));
        size_t hits = 0, tot = 0;
        for (size_t i = 0; i < n; i += step) {
            int64_t r = (int64_t)((__int128)q[i] - (__int128)g * (__int128)qdiv_quot(q[i], g));
            if (r == r0) hits++;
            tot++;
        }
        if (tot > 0 && hits * 100 >= tot * 95) return g;
    }

    /* 2. Quasi-exact scientific/decimal/binary divisors (catches 24389 / 24390 NetCDF packing!) */
    static const uint64_t CANDS[] = { 10, 100, 1000, 5, 25, 50, 2, 4, 8, 16 };
    double best_gain = 0.85; /* require at least 0.85 bits/elem saving */
    uint64_t best_M = 0;

    uint32_t hist[256];
    for (size_t ci = 0; ci < sizeof(CANDS) / sizeof(CANDS[0]); ci++) {
        uint64_t M = CANDS[ci];
        double logM = log2((double)M);
        /* Count centered remainders (bucketed if M > 256) */
        int nb = (M <= 256) ? (int)M : 256;
        memset(hist, 0, (size_t)nb * sizeof(uint32_t));
        size_t tot = 0;
        size_t in_small = 0;
        for (size_t i = 0; i < n; i += step) {
            int64_t k = qdiv_quot(q[i], M);
            int64_t r = (int64_t)((__int128)q[i] - (__int128)M * (__int128)k);
            uint64_t zr = zigzag_u64((uint64_t)r);
            if (zr < (uint64_t)nb) { hist[zr]++; in_small++; }
            tot++;
        }
        if (tot < 64) continue;
        /* If M > 256 and tail is big, skip */
        if (M > 256 && in_small * 100 < tot * 80) continue;

        double ent = 0.0;
        double inv_tot = 1.0 / (double)tot;
        for (int b = 0; b < nb; b++) {
            if (hist[b] > 0) {
                double p = (double)hist[b] * inv_tot;
                ent -= p * log2(p);
            }
        }
        if (in_small < tot) {
            double p_tail = (double)(tot - in_small) * inv_tot;
            ent += p_tail * logM;
        }
        double gain = logM - ent;
        if (gain > best_gain) {
            best_gain = gain;
            best_M = M;
        }
    }
    return best_M;
}

/* Compactly encode centered remainders r_zz[0..n-1] (0-byte if const, 1-bit if binary, else u64_stream) */
static int encode_qdiv_rem(AxBuf *out, const uint64_t *r_zz, size_t n, int mode) {
    uint64_t r0 = r_zz[0];
    int all_same = 1;
    uint64_t max_r = r0;
    for (size_t i = 1; i < n; i++) {
        if (r_zz[i] != r0) all_same = 0;
        if (r_zz[i] > max_r) max_r = r_zz[i];
    }
    if (all_same) {
        buf_push_u8(out, 0); /* const rem */
        return buf_push_varint(out, r0);
    }
    int zlvl = (mode == AXIOM_MODE_FAST) ? 1 : (mode == AXIOM_MODE_BALANCED ? 3 : 9);
    if (max_r <= 1ULL) {
        /* 1-bit packed binary remainder (e.g. {0, -1} -> 1 bit/elem + Zstd!) */
        size_t bbytes = (n + 7) >> 3;
        uint8_t *bits = (uint8_t *)calloc(bbytes, 1);
        if (!bits) return -1;
        for (size_t i = 0; i < n; i++) {
            if (r_zz[i]) bits[i >> 3] |= (uint8_t)(1U << (i & 7));
        }
        AxBuf zb;
        buf_init(&zb, bbytes / 2 + 64);
        int rc = zstd_comp_into(&zb, bits, bbytes, zlvl);
        free(bits);
        if (rc == 0) {
            rc |= buf_push_u8(out, 1); /* bitpacked zstd rem */
            rc |= buf_push_varint(out, zb.len);
            rc |= buf_push(out, zb.data, zb.len);
        }
        buf_free(&zb);
        return rc;
    }
    /* General remainder stream */
    AxBuf rb;
    buf_init(&rb, n / 2 + 64);
    int rc = encode_u64_stream(&rb, r_zz, n, mode);
    if (rc == 0) {
        rc |= buf_push_u8(out, 2);
        rc |= buf_push_varint(out, rb.len);
        rc |= buf_push(out, rb.data, rb.len);
    }
    buf_free(&rb);
    return rc;
}

static int decode_qdiv_rem(uint64_t *r_zz, size_t n,
                           const uint8_t *src, size_t slen, size_t *consumed) {
    if (slen < 1) return -1;
    uint8_t rm = src[0];
    size_t pos = 1;
    if (rm == 0) {
        uint64_t v = 0;
        if (read_varint(src, slen, &pos, &v) != 0) return -1;
        for (size_t i = 0; i < n; i++) r_zz[i] = v;
        *consumed = pos;
        return 0;
    }
    if (rm == 1) {
        uint64_t clen = 0;
        if (read_varint(src, slen, &pos, &clen) != 0 || clen > slen - pos) return -1;
        size_t bbytes = (n + 7) >> 3;
        uint8_t *bits = (uint8_t *)malloc(bbytes);
        if (!bits) return -1;
        int rc = zstd_decomp_exact(bits, bbytes, src + pos, (size_t)clen);
        if (rc == 0) {
            for (size_t i = 0; i < n; i++) r_zz[i] = (uint64_t)((bits[i >> 3] >> (i & 7)) & 1U);
        }
        free(bits);
        if (rc != 0) return -1;
        *consumed = pos + (size_t)clen;
        return 0;
    }
    if (rm == 2) {
        uint64_t rlen = 0;
        if (read_varint(src, slen, &pos, &rlen) != 0 || rlen > slen - pos) return -1;
        if (decode_u64_stream(r_zz, n, src + pos, (size_t)rlen) != 0) return -1;
        *consumed = pos + (size_t)rlen;
        return 0;
    }
    return -1;
}

#endif /* AXIOM_PRED3D_H */
