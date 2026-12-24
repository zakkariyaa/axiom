/*
 * axiom_rans.h -- Ultra-fast 4-way interleaved 32-bit rANS byte entropy coder.
 *
 * Designed specifically for Axiom's SGRZ quotient stream (and dense byte streams):
 *   - 12-bit probability scale (M = 4096)
 *   - 16-bit renormalization (L = 65536, b = 65536): half the renorm ops of 8-bit
 *   - 4-way interleaved states saturating Apple M1 / x86 out-of-order ALUs
 *   - Division-free encoding via exact 128-bit reciprocal multiply (UMULH on ARM64)
 *   - 16 KB L1-resident single-lookup decode table (sym | freq<<8 | bias<<20)
 *   - Zero external dependencies, deterministic, strict bounds checking on decode.
 *
 * Wire format:
 *   mode(1B):
 *     0 = constant single byte: val(1B)                   [total: 2 B]
 *     1 = raw uncompressed: raw[n]                        [total: 1 + n B]
 *     2 = 4-way rANS: n_active-1(1B) | active (sym u8, freq varint) |
 *                     4 x init_state(u32 LE, 16B) | words(u16 LE stream)
 */
#ifndef AXIOM_RANS_H
#define AXIOM_RANS_H

#include "axiom_common.h"

#define RANS_PROB_BITS 12
#define RANS_PROB_SCALE (1U << RANS_PROB_BITS)  /* 4096 */
#define RANS_PROB_MASK  (RANS_PROB_SCALE - 1U)  /* 4095 */
#define RANS_L          (1U << 16)              /* 65536 */

/* Normalize 256-bin histogram `cnt[256]` to sum == 4096, preserving freq >= 1
 * for every symbol with cnt[s] > 0. Returns count of active symbols. */
static int rans_normalize(const uint32_t cnt[256], size_t n, uint16_t freq[256]) {
    memset(freq, 0, 256 * sizeof(uint16_t));
    int n_active = 0;
    uint32_t sum = 0;
    int max_s = -1;
    uint32_t max_c = 0;

    for (int s = 0; s < 256; s++) {
        if (cnt[s] == 0) continue;
        n_active++;
        if (cnt[s] > max_c) { max_c = cnt[s]; max_s = s; }
        /* Initial proportional scaling */
        uint32_t f = (uint32_t)(((uint64_t)cnt[s] * RANS_PROB_SCALE + (n >> 1)) / n);
        if (f == 0) f = 1;
        freq[s] = (uint16_t)f;
        sum += f;
    }
    if (n_active <= 1) return n_active;

    /* Adjust sum to exactly RANS_PROB_SCALE (4096) */
    if (sum < RANS_PROB_SCALE) {
        freq[max_s] = (uint16_t)(freq[max_s] + (RANS_PROB_SCALE - sum));
    } else if (sum > RANS_PROB_SCALE) {
        uint32_t excess = sum - RANS_PROB_SCALE;
        /* First trim from largest symbol if possible without dropping below 1 */
        if (freq[max_s] > excess + 1) {
            freq[max_s] = (uint16_t)(freq[max_s] - excess);
            excess = 0;
        }
        /* General trim pass: reduce symbols with freq > 1 proportionally */
        while (excess > 0) {
            /* Pick symbol with largest (freq - 1) */
            int best_s = -1;
            uint16_t best_f = 1;
            for (int s = 0; s < 256; s++) {
                if (freq[s] > best_f) { best_f = freq[s]; best_s = s; }
            }
            if (best_s < 0) break;
            uint32_t take = (best_f - 1 > excess) ? excess : (uint32_t)(best_f - 1);
            if (take > 1 && excess > 4) take = (take + 1) >> 1;
            freq[best_s] = (uint16_t)(freq[best_s] - take);
            excess -= take;
        }
    }
    return n_active;
}

/* Encode byte array `src[0..n-1]` using 4-way interleaved rANS into `out`. */
static int rans_encode(AxBuf *out, const uint8_t *src, size_t n) {
    if (n == 0) return buf_push_u8(out, 1);

    uint32_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    /* Unrolled 4x histogram (avoids store-to-load forwarding stalls!) */
    uint32_t c0[256] = {0}, c1[256] = {0};
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        c0[src[i]]++;
        c1[src[i + 1]]++;
    }
    for (; i < n; i++) c0[src[i]]++;
    for (int s = 0; s < 256; s++) cnt[s] = c0[s] + c1[s];

    uint16_t freq[256];
    int n_active = rans_normalize(cnt, n, freq);
    if (n_active == 1) {
        int only_s = 0;
        for (int s = 0; s < 256; s++) if (cnt[s]) { only_s = s; break; }
        if (buf_push_u8(out, 0) != 0) return -1;
        return buf_push_u8(out, (uint8_t)only_s);
    }
    if (n < 32) {
        if (buf_push_u8(out, 1) != 0) return -1;
        return buf_push(out, src, n);
    }

    /* Build cumulative freq, x_max, and exact 48-bit reciprocal table */
    uint16_t cum[256];
    uint32_t xmax[256];
    uint64_t rcp[256];
    uint16_t acc = 0;
    for (int s = 0; s < 256; s++) {
        cum[s] = acc;
        uint16_t f = freq[s];
        acc = (uint16_t)(acc + f);
        if (f > 0) {
            xmax[s] = ((uint32_t)f) << 20; /* (RANS_L >> 12) << 16 == 1 << 20 */
            rcp[s] = (uint64_t)((((__uint128_t)1 << 48) + (uint32_t)f - 1U) / (uint32_t)f);
        } else {
            xmax[s] = 0;
            rcp[s] = 0;
        }
    }

    /* Allocate worst-case 16-bit word output buffer (written backwards!) */
    size_t max_words = n + 32;
    uint16_t *wbuf = (uint16_t *)malloc(max_words * sizeof(uint16_t));
    if (!wbuf) return -1;
    uint16_t *wp = wbuf + max_words;

    uint32_t st[4] = { RANS_L, RANS_L, RANS_L, RANS_L };

    /* Encode tail elements (n % 4) in reverse first so lanes align cleanly */
    size_t rem = n & 3;
    for (size_t k = rem; k-- > 0; ) {
        uint8_t s = src[n - rem + k];
        uint32_t x = st[k];
        if (x >= xmax[s]) { *--wp = (uint16_t)(x & 0xFFFFU); x >>= 16; }
        uint32_t q = (uint32_t)(((__uint128_t)x * rcp[s]) >> 48);
        st[k] = (q << RANS_PROB_BITS) + (uint32_t)cum[s] + (x - q * (uint32_t)freq[s]);
    }

    /* Main 4-way interleaved reverse loop */
    uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    for (size_t pos = n - rem; pos >= 4; pos -= 4) {
        uint8_t b3 = src[pos - 1];
        uint8_t b2 = src[pos - 2];
        uint8_t b1 = src[pos - 3];
        uint8_t b0 = src[pos - 4];

        if (s3 >= xmax[b3]) { *--wp = (uint16_t)(s3 & 0xFFFFU); s3 >>= 16; }
        if (s2 >= xmax[b2]) { *--wp = (uint16_t)(s2 & 0xFFFFU); s2 >>= 16; }
        if (s1 >= xmax[b1]) { *--wp = (uint16_t)(s1 & 0xFFFFU); s1 >>= 16; }
        if (s0 >= xmax[b0]) { *--wp = (uint16_t)(s0 & 0xFFFFU); s0 >>= 16; }

        uint32_t q3 = (uint32_t)(((__uint128_t)s3 * rcp[b3]) >> 48);
        uint32_t q2 = (uint32_t)(((__uint128_t)s2 * rcp[b2]) >> 48);
        uint32_t q1 = (uint32_t)(((__uint128_t)s1 * rcp[b1]) >> 48);
        uint32_t q0 = (uint32_t)(((__uint128_t)s0 * rcp[b0]) >> 48);

        s3 = (q3 << RANS_PROB_BITS) + (uint32_t)cum[b3] + (s3 - q3 * (uint32_t)freq[b3]);
        s2 = (q2 << RANS_PROB_BITS) + (uint32_t)cum[b2] + (s2 - q2 * (uint32_t)freq[b2]);
        s1 = (q1 << RANS_PROB_BITS) + (uint32_t)cum[b1] + (s1 - q1 * (uint32_t)freq[b1]);
        s0 = (q0 << RANS_PROB_BITS) + (uint32_t)cum[b0] + (s0 - q0 * (uint32_t)freq[b0]);
    }

    size_t nwords = (size_t)((wbuf + max_words) - wp);
    size_t data_bytes = nwords * 2;

    /* Serialize table header */
    AxBuf hdr;
    buf_init(&hdr, (size_t)n_active * 3 + 32);
    buf_push_u8(&hdr, 2);
    buf_push_u8(&hdr, (uint8_t)(n_active - 1));
    for (int s = 0; s < 256; s++) {
        if (freq[s] > 0) {
            buf_push_u8(&hdr, (uint8_t)s);
            buf_push_varint(&hdr, (uint64_t)freq[s]);
        }
    }
    buf_push_u32(&hdr, s0);
    buf_push_u32(&hdr, s1);
    buf_push_u32(&hdr, s2);
    buf_push_u32(&hdr, s3);

    int rc;
    if (hdr.len + data_bytes >= 1 + n) {
        /* Raw escape if incompressible */
        rc = buf_push_u8(out, 1);
        if (rc == 0) rc = buf_push(out, src, n);
    } else {
        rc = buf_push(out, hdr.data, hdr.len);
        if (rc == 0) rc = buf_push(out, wp, data_bytes);
    }
    buf_free(&hdr);
    free(wbuf);
    return rc;
}

/* Decode `n` bytes from rANS stream `src[0..src_len-1]` into `dst[0..n-1]`. */
static int rans_decode(uint8_t *dst, size_t n, const uint8_t *src, size_t src_len) {
    if (src_len < 1) return -1;
    uint8_t mode = src[0];
    if (mode == 0) {
        if (src_len != 2) return -1;
        memset(dst, src[1], n);
        return 0;
    }
    if (mode == 1) {
        if (src_len != 1 + n) return -1;
        if (n > 0) memcpy(dst, src + 1, n);
        return 0;
    }
    if (mode != 2 || src_len < 2) return -1;

    int n_active = (int)src[1] + 1;
    size_t pos = 2;
    uint32_t tab[RANS_PROB_SCALE];
    uint32_t cum = 0;
    for (int k = 0; k < n_active; k++) {
        if (pos >= src_len) return -1;
        uint8_t sym = src[pos++];
        uint64_t f64 = 0;
        if (read_varint(src, src_len, &pos, &f64) != 0 || f64 == 0 || f64 > RANS_PROB_SCALE) {
            return -1;
        }
        uint32_t f = (uint32_t)f64;
        if (cum + f > RANS_PROB_SCALE) return -1;
        uint32_t base = (uint32_t)sym | (f << 8);
        for (uint32_t j = 0; j < f; j++) {
            tab[cum + j] = base | (j << 20);
        }
        cum += f;
    }
    if (cum != RANS_PROB_SCALE) return -1;
    if (pos + 16 > src_len) return -1;

    uint32_t s0 = get_u32(src + pos);      pos += 4;
    uint32_t s1 = get_u32(src + pos);      pos += 4;
    uint32_t s2 = get_u32(src + pos);      pos += 4;
    uint32_t s3 = get_u32(src + pos);      pos += 4;
    if (s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L) return -1;

    size_t rem_bytes = src_len - pos;
    if (rem_bytes & 1) return -1;
    const uint8_t *p = src + pos;
    const uint8_t *pend = src + src_len;

    size_t n4 = n & ~(size_t)3;
    for (size_t i = 0; i < n4; i += 4) {
        uint32_t e0 = tab[s0 & RANS_PROB_MASK];
        uint32_t e1 = tab[s1 & RANS_PROB_MASK];
        uint32_t e2 = tab[s2 & RANS_PROB_MASK];
        uint32_t e3 = tab[s3 & RANS_PROB_MASK];

        dst[i]     = (uint8_t)e0;
        dst[i + 1] = (uint8_t)e1;
        dst[i + 2] = (uint8_t)e2;
        dst[i + 3] = (uint8_t)e3;

        s0 = ((e0 >> 8) & RANS_PROB_MASK) * (s0 >> RANS_PROB_BITS) + (e0 >> 20);
        s1 = ((e1 >> 8) & RANS_PROB_MASK) * (s1 >> RANS_PROB_BITS) + (e1 >> 20);
        s2 = ((e2 >> 8) & RANS_PROB_MASK) * (s2 >> RANS_PROB_BITS) + (e2 >> 20);
        s3 = ((e3 >> 8) & RANS_PROB_MASK) * (s3 >> RANS_PROB_BITS) + (e3 >> 20);

        if (s0 < RANS_L) { if (p + 2 > pend) return -1; s0 = (s0 << 16) | get_u16(p); p += 2; }
        if (s1 < RANS_L) { if (p + 2 > pend) return -1; s1 = (s1 << 16) | get_u16(p); p += 2; }
        if (s2 < RANS_L) { if (p + 2 > pend) return -1; s2 = (s2 << 16) | get_u16(p); p += 2; }
        if (s3 < RANS_L) { if (p + 2 > pend) return -1; s3 = (s3 << 16) | get_u16(p); p += 2; }
    }

    uint32_t st[4] = { s0, s1, s2, s3 };
    size_t tail = n - n4;
    for (size_t k = 0; k < tail; k++) {
        uint32_t x = st[k];
        uint32_t e = tab[x & RANS_PROB_MASK];
        dst[n4 + k] = (uint8_t)e;
        x = ((e >> 8) & RANS_PROB_MASK) * (x >> RANS_PROB_BITS) + (e >> 20);
        if (x < RANS_L) { if (p + 2 > pend) return -1; x = (x << 16) | get_u16(p); p += 2; }
        st[k] = x;
    }

    if (p != pend) return -1;
    if (st[0] != RANS_L || st[1] != RANS_L || st[2] != RANS_L || st[3] != RANS_L) return -1;
    return 0;
}

#endif /* AXIOM_RANS_H */
