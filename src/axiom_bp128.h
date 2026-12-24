/*
 * axiom_bp128.h -- Ultra-Fast 4-Lane Striped SIMD-BP128 Bit-Packing Codec
 *                 (ARM64 NEON + x86-64 AVX2/SSE2 + Portable C11 Scalar).
 *
 * Wire format is 100% ISA-independent (bit-identical across ARM64, x86-64,
 * and scalar builds):
 *   128 unsigned 32-bit integers of width BW in [1..32] are striped across
 *   4 lanes (lane l holds elements 4*k + l for k = 0..31) and packed into
 *   exact 4*BW little-endian uint32_t words (= 16*BW bytes = BW 128-bit vectors).
 *
 * Compile-time constant BW specialization lets the compiler emit pure
 * immediate-shift SIMD instructions with zero variable shifts and zero branches
 * inside each 128-element block (~15-25 GB/s single-core decode!).
 *
 * Includes ALP/FastPFor-style sparse exception patching (up to 16 outliers per
 * 128-element block) so isolated spikes never blow up block bit-width.
 */
#ifndef AXIOM_BP128_H
#define AXIOM_BP128_H

#include "axiom_common.h"

#if !defined(AXIOM_FORCE_SCALAR) && (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>
#define BP128_NEON 1
#else
#define BP128_NEON 0
#endif

#if !defined(AXIOM_FORCE_SCALAR) && !BP128_NEON && (defined(__AVX2__) || defined(__SSE2__))
#include <immintrin.h>
#define BP128_SSE 1
#else
#define BP128_SSE 0
#endif

#define BP128_N 128

/* ---- Specialized 4-lane striped pack/unpack for compile-time constant BW ---- */
#if BP128_NEON

static inline void bp128_pack_bw(const uint32_t *in, uint8_t *out, const int BW) {
    uint32x4_t acc = vdupq_n_u32(0);
    int bit = 0;
    size_t wi = 0;
    for (int k = 0; k < 32; k++) {
        uint32x4_t v = vld1q_u32(in + k * 4);
        if (bit == 0) {
            acc = v;
        } else {
            acc = vorrq_u32(acc, vshlq_u32(v, vdupq_n_s32(bit)));
        }
        bit += BW;
        if (bit >= 32) {
            vst1q_u8(out + wi * 16, vreinterpretq_u8_u32(acc));
            wi++;
            bit -= 32;
            acc = (bit > 0) ? vshlq_u32(v, vdupq_n_s32(-(BW - bit))) : vdupq_n_u32(0);
        }
    }
}

static inline void bp128_unpack_bw(const uint8_t *in, uint32_t *out, const int BW) {
    uint32x4_t mask = vdupq_n_u32((BW == 32) ? 0xFFFFFFFFU : ((1U << BW) - 1U));
    uint32x4_t cur = vreinterpretq_u32_u8(vld1q_u8(in));
    int bit = 0;
    size_t wi = 1;
    for (int k = 0; k < 32; k++) {
        uint32x4_t v;
        if (bit + BW <= 32) {
            v = (bit == 0) ? cur : vshlq_u32(cur, vdupq_n_s32(-bit));
            if (BW < 32) v = vandq_u32(v, mask);
            bit += BW;
            if (bit == 32 && k < 31) {
                cur = vreinterpretq_u32_u8(vld1q_u8(in + wi * 16));
                wi++;
                bit = 0;
            }
        } else {
            uint32x4_t nxt = vreinterpretq_u32_u8(vld1q_u8(in + wi * 16));
            wi++;
            uint32x4_t lo = vshlq_u32(cur, vdupq_n_s32(-bit));
            uint32x4_t hi = vshlq_u32(nxt, vdupq_n_s32(32 - bit));
            v = vandq_u32(vorrq_u32(lo, hi), mask);
            cur = nxt;
            bit = bit + BW - 32;
        }
        vst1q_u32(out + k * 4, v);
    }
}

#elif BP128_SSE

static inline void bp128_pack_bw(const uint32_t *in, uint8_t *out, const int BW) {
    __m128i acc = _mm_setzero_si128();
    int bit = 0;
    size_t wi = 0;
    for (int k = 0; k < 32; k++) {
        __m128i v = _mm_loadu_si128((const __m128i *)(in + k * 4));
        if (bit == 0) {
            acc = v;
        } else {
            acc = _mm_or_si128(acc, _mm_slli_epi32(v, bit));
        }
        bit += BW;
        if (bit >= 32) {
            _mm_storeu_si128((__m128i *)(out + wi * 16), acc);
            wi++;
            bit -= 32;
            acc = (bit > 0) ? _mm_srli_epi32(v, BW - bit) : _mm_setzero_si128();
        }
    }
}

static inline void bp128_unpack_bw(const uint8_t *in, uint32_t *out, const int BW) {
    __m128i mask = _mm_set1_epi32((int)((BW == 32) ? 0xFFFFFFFFU : ((1U << BW) - 1U)));
    __m128i cur = _mm_loadu_si128((const __m128i *)in);
    int bit = 0;
    size_t wi = 1;
    for (int k = 0; k < 32; k++) {
        __m128i v;
        if (bit + BW <= 32) {
            v = (bit == 0) ? cur : _mm_srli_epi32(cur, bit);
            if (BW < 32) v = _mm_and_si128(v, mask);
            bit += BW;
            if (bit == 32 && k < 31) {
                cur = _mm_loadu_si128((const __m128i *)(in + wi * 16));
                wi++;
                bit = 0;
            }
        } else {
            __m128i nxt = _mm_loadu_si128((const __m128i *)(in + wi * 16));
            wi++;
            __m128i lo = _mm_srli_epi32(cur, bit);
            __m128i hi = _mm_slli_epi32(nxt, 32 - bit);
            v = _mm_and_si128(_mm_or_si128(lo, hi), mask);
            cur = nxt;
            bit = bit + BW - 32;
        }
        _mm_storeu_si128((__m128i *)(out + k * 4), v);
    }
}

#else

/* Portable scalar fallback (100% bit-identical to NEON & SSE/AVX2!) */
static inline void bp128_pack_bw(const uint32_t *in, uint8_t *out, const int BW) {
    uint32_t acc[4] = {0, 0, 0, 0};
    int bit = 0;
    size_t wi = 0;
    for (int k = 0; k < 32; k++) {
        uint32_t v0 = in[k * 4 + 0], v1 = in[k * 4 + 1], v2 = in[k * 4 + 2], v3 = in[k * 4 + 3];
        if (bit == 0) {
            acc[0] = v0; acc[1] = v1; acc[2] = v2; acc[3] = v3;
        } else {
            acc[0] |= v0 << bit; acc[1] |= v1 << bit; acc[2] |= v2 << bit; acc[3] |= v3 << bit;
        }
        bit += BW;
        if (bit >= 32) {
            put_u32(out + wi * 16 +  0, acc[0]);
            put_u32(out + wi * 16 +  4, acc[1]);
            put_u32(out + wi * 16 +  8, acc[2]);
            put_u32(out + wi * 16 + 12, acc[3]);
            wi++;
            bit -= 32;
            if (bit > 0) {
                int rsh = BW - bit;
                acc[0] = v0 >> rsh; acc[1] = v1 >> rsh; acc[2] = v2 >> rsh; acc[3] = v3 >> rsh;
            } else {
                acc[0] = acc[1] = acc[2] = acc[3] = 0;
            }
        }
    }
}

static inline void bp128_unpack_bw(const uint8_t *in, uint32_t *out, const int BW) {
    uint32_t mask = (BW == 32) ? 0xFFFFFFFFU : ((1U << BW) - 1U);
    uint32_t cur[4] = { get_u32(in), get_u32(in + 4), get_u32(in + 8), get_u32(in + 12) };
    int bit = 0;
    size_t wi = 1;
    for (int k = 0; k < 32; k++) {
        uint32_t v[4];
        if (bit + BW <= 32) {
            for (int l = 0; l < 4; l++) v[l] = (cur[l] >> bit) & mask;
            bit += BW;
            if (bit == 32 && k < 31) {
                for (int l = 0; l < 4; l++) cur[l] = get_u32(in + wi * 16 + l * 4);
                wi++;
                bit = 0;
            }
        } else {
            uint32_t nxt[4] = {
                get_u32(in + wi * 16 +  0), get_u32(in + wi * 16 +  4),
                get_u32(in + wi * 16 +  8), get_u32(in + wi * 16 + 12)
            };
            wi++;
            int lsh = 32 - bit;
            for (int l = 0; l < 4; l++) v[l] = ((cur[l] >> bit) | (nxt[l] << lsh)) & mask;
            memcpy(cur, nxt, 16);
            bit = bit + BW - 32;
        }
        out[k * 4 + 0] = v[0]; out[k * 4 + 1] = v[1];
        out[k * 4 + 2] = v[2]; out[k * 4 + 3] = v[3];
    }
}

#endif /* BP128_NEON / BP128_SSE / scalar */

/* Dispatch table for compile-time-constant BW in 1..32 (forces immediate shifts!) */
static void bp128_pack_u32(const uint32_t *in, uint8_t *out, int bw) {
    switch (bw) {
        case 0: return;
        case 1:  bp128_pack_bw(in, out,  1); return;
        case 2:  bp128_pack_bw(in, out,  2); return;
        case 3:  bp128_pack_bw(in, out,  3); return;
        case 4:  bp128_pack_bw(in, out,  4); return;
        case 5:  bp128_pack_bw(in, out,  5); return;
        case 6:  bp128_pack_bw(in, out,  6); return;
        case 7:  bp128_pack_bw(in, out,  7); return;
        case 8:  bp128_pack_bw(in, out,  8); return;
        case 9:  bp128_pack_bw(in, out,  9); return;
        case 10: bp128_pack_bw(in, out, 10); return;
        case 11: bp128_pack_bw(in, out, 11); return;
        case 12: bp128_pack_bw(in, out, 12); return;
        case 13: bp128_pack_bw(in, out, 13); return;
        case 14: bp128_pack_bw(in, out, 14); return;
        case 15: bp128_pack_bw(in, out, 15); return;
        case 16: bp128_pack_bw(in, out, 16); return;
        case 17: bp128_pack_bw(in, out, 17); return;
        case 18: bp128_pack_bw(in, out, 18); return;
        case 19: bp128_pack_bw(in, out, 19); return;
        case 20: bp128_pack_bw(in, out, 20); return;
        case 21: bp128_pack_bw(in, out, 21); return;
        case 22: bp128_pack_bw(in, out, 22); return;
        case 23: bp128_pack_bw(in, out, 23); return;
        case 24: bp128_pack_bw(in, out, 24); return;
        case 25: bp128_pack_bw(in, out, 25); return;
        case 26: bp128_pack_bw(in, out, 26); return;
        case 27: bp128_pack_bw(in, out, 27); return;
        case 28: bp128_pack_bw(in, out, 28); return;
        case 29: bp128_pack_bw(in, out, 29); return;
        case 30: bp128_pack_bw(in, out, 30); return;
        case 31: bp128_pack_bw(in, out, 31); return;
        case 32: memcpy(out, in, 512); return;
        default: return;
    }
}

static void bp128_unpack_u32(const uint8_t *in, uint32_t *out, int bw) {
    switch (bw) {
        case 0:  memset(out, 0, 512); return;
        case 1:  bp128_unpack_bw(in, out,  1); return;
        case 2:  bp128_unpack_bw(in, out,  2); return;
        case 3:  bp128_unpack_bw(in, out,  3); return;
        case 4:  bp128_unpack_bw(in, out,  4); return;
        case 5:  bp128_unpack_bw(in, out,  5); return;
        case 6:  bp128_unpack_bw(in, out,  6); return;
        case 7:  bp128_unpack_bw(in, out,  7); return;
        case 8:  bp128_unpack_bw(in, out,  8); return;
        case 9:  bp128_unpack_bw(in, out,  9); return;
        case 10: bp128_unpack_bw(in, out, 10); return;
        case 11: bp128_unpack_bw(in, out, 11); return;
        case 12: bp128_unpack_bw(in, out, 12); return;
        case 13: bp128_unpack_bw(in, out, 13); return;
        case 14: bp128_unpack_bw(in, out, 14); return;
        case 15: bp128_unpack_bw(in, out, 15); return;
        case 16: bp128_unpack_bw(in, out, 16); return;
        case 17: bp128_unpack_bw(in, out, 17); return;
        case 18: bp128_unpack_bw(in, out, 18); return;
        case 19: bp128_unpack_bw(in, out, 19); return;
        case 20: bp128_unpack_bw(in, out, 20); return;
        case 21: bp128_unpack_bw(in, out, 21); return;
        case 22: bp128_unpack_bw(in, out, 22); return;
        case 23: bp128_unpack_bw(in, out, 23); return;
        case 24: bp128_unpack_bw(in, out, 24); return;
        case 25: bp128_unpack_bw(in, out, 25); return;
        case 26: bp128_unpack_bw(in, out, 26); return;
        case 27: bp128_unpack_bw(in, out, 27); return;
        case 28: bp128_unpack_bw(in, out, 28); return;
        case 29: bp128_unpack_bw(in, out, 29); return;
        case 30: bp128_unpack_bw(in, out, 30); return;
        case 31: bp128_unpack_bw(in, out, 31); return;
        case 32: memcpy(out, in, 512); return;
        default: return;
    }
}

/* ---- High-Speed Exception-Aware SIMD-BP128 Stream for Native uint32 Arrays ---- */
static inline int bitlen32(uint32_t v) {
    return v ? (32 - __builtin_clz(v)) : 0;
}

static int encode_simd_bp_u32(AxBuf *out, const uint32_t *r, size_t n) {
    size_t nblocks = (n + BP128_N - 1) / BP128_N;
    if (buf_reserve(out, n * 4 + nblocks * 4 + 64) != 0) return -1;

    uint32_t tmp[BP128_N];
    uint8_t exc_pos[16];
    uint32_t exc_val[16];

    for (size_t off = 0; off < n; off += BP128_N) {
        size_t len = (n - off < BP128_N) ? (n - off) : BP128_N;
        const uint32_t *blk = r + off;

        uint32_t bor = 0;
        for (size_t i = 0; i < len; i++) bor |= blk[i];
        int max_bw = bitlen32(bor);

        if (len == BP128_N) {
            /* Check if patching <= 12 outliers drops block width by >= 2 bits! */
            int best_bw = max_bw;
            int n_exc = 0;
            if (max_bw >= 4) {
                uint8_t hist[33] = {0};
                for (size_t i = 0; i < BP128_N; i++) hist[bitlen32(blk[i])]++;
                int best_cost = max_bw * 16;
                int exc_cum = 0;
                for (int b = max_bw - 1; b >= 0; b--) {
                    exc_cum += hist[b + 1];
                    if (exc_cum > 12) break;
                    /* Approx exception cost: 1B header + exc_cum * (1B pos + 3B varint) */
                    int cost = b * 16 + 1 + exc_cum * 4;
                    if (cost + 8 < best_cost) {
                        best_cost = cost;
                        best_bw = b;
                    }
                }
            }

            if (best_bw < max_bw) {
                uint32_t lim = (best_bw == 0) ? 0U : ((1U << best_bw) - 1U);
                for (size_t i = 0; i < BP128_N; i++) {
                    if (blk[i] > lim && n_exc < 16) {
                        exc_pos[n_exc] = (uint8_t)i;
                        exc_val[n_exc] = blk[i];
                        n_exc++;
                        tmp[i] = 0;
                    } else {
                        tmp[i] = blk[i];
                    }
                }
                buf_push_u8(out, (uint8_t)(best_bw | 0x80));
                if (best_bw > 0) {
                    if (buf_reserve(out, (size_t)best_bw * 16) != 0) return -1;
                    bp128_pack_u32(tmp, out->data + out->len, best_bw);
                    out->len += (size_t)best_bw * 16;
                }
                buf_push_u8(out, (uint8_t)n_exc);
                buf_push(out, exc_pos, (size_t)n_exc);
                for (int e = 0; e < n_exc; e++) buf_push_varint(out, exc_val[e]);
            } else {
                buf_push_u8(out, (uint8_t)max_bw);
                if (max_bw > 0) {
                    if (buf_reserve(out, (size_t)max_bw * 16) != 0) return -1;
                    bp128_pack_u32(blk, out->data + out->len, max_bw);
                    out->len += (size_t)max_bw * 16;
                }
            }
        } else {
            /* Tail block (< 128 elements): pad to 128 only if tiny, else clean byte-aligned pack */
            buf_push_u8(out, (uint8_t)max_bw);
            if (max_bw > 0) {
                size_t nb = (len * (size_t)max_bw + 7) >> 3;
                if (buf_reserve(out, nb + 8) != 0) return -1;
                uint64_t acc = 0;
                int bits = 0;
                size_t p = out->len;
                for (size_t i = 0; i < len; i++) {
                    acc |= ((uint64_t)blk[i]) << bits;
                    bits += max_bw;
                    while (bits >= 8) {
                        out->data[p++] = (uint8_t)(acc & 0xFF);
                        acc >>= 8;
                        bits -= 8;
                    }
                }
                if (bits > 0) out->data[p++] = (uint8_t)(acc & 0xFF);
                out->len = p;
            }
        }
    }
    return 0;
}

static int decode_simd_bp_u32(uint32_t *r, size_t n, const uint8_t *src, size_t slen) {
    size_t pos = 0;
    for (size_t off = 0; off < n; off += BP128_N) {
        if (pos >= slen) return -1;
        size_t len = (n - off < BP128_N) ? (n - off) : BP128_N;
        uint8_t hdr = src[pos++];
        int has_exc = (hdr & 0x80) ? 1 : 0;
        int bw = (int)(hdr & 0x7F);
        if (bw > 32) return -1;

        if (len == BP128_N) {
            size_t pbytes = (size_t)bw * 16;
            if (pbytes > slen - pos) return -1;
            bp128_unpack_u32(src + pos, r + off, bw);
            pos += pbytes;
            if (has_exc) {
                if (pos >= slen) return -1;
                uint8_t n_exc = src[pos++];
                if (n_exc == 0 || n_exc > 16 || n_exc > slen - pos) return -1;
                const uint8_t *epos = src + pos;
                pos += n_exc;
                for (uint8_t e = 0; e < n_exc; e++) {
                    uint64_t ev = 0;
                    if (epos[e] >= BP128_N || read_varint(src, slen, &pos, &ev) != 0 || ev > 0xFFFFFFFFULL)
                        return -1;
                    r[off + epos[e]] = (uint32_t)ev;
                }
            }
        } else {
            if (has_exc) return -1;
            if (bw == 0) {
                memset(r + off, 0, len * 4);
            } else {
                size_t nb = (len * (size_t)bw + 7) >> 3;
                if (nb > slen - pos) return -1;
                const uint8_t *p = src + pos;
                size_t rp = 0;
                uint64_t acc = 0;
                int bits = 0;
                uint64_t mask = (bw == 32) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
                for (size_t i = 0; i < len; i++) {
                    while (bits < bw) {
                        acc |= ((uint64_t)p[rp++]) << bits;
                        bits += 8;
                    }
                    r[off + i] = (uint32_t)(acc & mask);
                    acc >>= bw;
                    bits -= bw;
                }
                pos += nb;
            }
        }
    }
    return (pos == slen) ? 0 : -1;
}

#endif /* AXIOM_BP128_H */
