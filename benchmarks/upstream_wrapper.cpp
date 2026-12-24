/*
 * upstream_wrapper.cpp -- Thin C-ABI wrapper around OFFICIAL upstream C++
 * libraries:
 *   1. cwida/ALP (Afroozeh et al., SIGMOD 2024): alp::encoder, alp::rd_encoder,
 *      fastlanes::ffor/unffor, and falp (both double & float, 1T & MT).
 *   2. LLNL/fpzip (Lindstrom & Isenburg, IEEE TVCG 2006): fpzip_write / fpzip_read
 *      in lossless mode (prec=0, native 1-D/2-D/3-D float & double, 1T & MT).
 */
#include "alp.hpp"
#include "fpzip.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr size_t VEC_N = alp::config::VECTOR_SIZE;   // 1024
constexpr size_t RG_N  = alp::config::ROWGROUP_SIZE; // 102400

template <typename T>
inline void push_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    if (n == 0) return;
    size_t off = out.size();
    out.resize(off + n);
    std::memcpy(out.data() + off, p, n);
}

template <typename T>
inline void push_pod(std::vector<uint8_t>& out, const T& v) {
    push_bytes<uint8_t>(out, &v, sizeof(T));
}

template <typename T>
inline bool read_pod(const uint8_t* src, size_t slen, size_t& pos, T& v) {
    if (pos + sizeof(T) > slen) return false;
    std::memcpy(&v, src + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

template <typename PT>
void alp_encode_chunk(const PT* data, size_t n, std::vector<uint8_t>& out) {
    using UT = typename alp::inner_t<PT>::ut;
    using ST = typename alp::inner_t<PT>::st;

    std::vector<PT>  in_vec(VEC_N);
    std::vector<PT>  sample_buf(VEC_N);
    std::vector<PT>  exc_arr(VEC_N);
    std::vector<uint16_t> pos_arr(VEC_N);
    std::vector<uint16_t> exc_c_arr(1);
    std::vector<ST>  enc_arr(VEC_N);
    std::vector<ST>  base_arr(1);
    std::vector<ST>  ffor_arr(VEC_N);
    std::vector<UT>  right_arr(VEC_N);
    std::vector<UT>  ffor_right(VEC_N);
    std::vector<uint16_t> left_arr(VEC_N);
    std::vector<uint16_t> ffor_left(VEC_N);
    std::vector<uint16_t> rd_exc(VEC_N);

    out.clear();
    out.reserve(n * sizeof(PT) / 2 + 256);

    for (size_t rg_off = 0; rg_off < n; rg_off += RG_N) {
        size_t rg_len = std::min(RG_N, n - rg_off);
        // Official ALP rowgroup init
        alp::state<PT> stt;
        if (rg_len >= VEC_N) {
            alp::encoder<PT>::init(data + rg_off, 0, rg_len, sample_buf.data(), stt);
        } else {
            // Pad tiny rowgroup to VEC_N for ALP sampler
            std::memcpy(in_vec.data(), data + rg_off, rg_len * sizeof(PT));
            std::fill(in_vec.begin() + rg_len, in_vec.end(), data[rg_off + rg_len - 1]);
            alp::encoder<PT>::init(in_vec.data(), 0, VEC_N, sample_buf.data(), stt);
        }

        if (stt.scheme == alp::Scheme::ALP_RD) {
            if (rg_len >= VEC_N) {
                alp::rd_encoder<PT>::init(data + rg_off, 0, rg_len, sample_buf.data(), stt);
            } else {
                alp::rd_encoder<PT>::init(in_vec.data(), 0, VEC_N, sample_buf.data(), stt);
            }
            uint8_t scheme_tag = 2; // ALP_RD
            push_pod(out, scheme_tag);
            push_pod(out, stt.right_bit_width);
            push_pod(out, stt.left_bit_width);
            push_pod(out, stt.right_for_base);
            push_pod(out, stt.left_for_base);
            uint8_t dsz = static_cast<uint8_t>(stt.actual_dictionary_size);
            push_pod(out, dsz);
            push_bytes<uint8_t>(out, stt.left_parts_dict, dsz * sizeof(uint16_t));

            for (size_t v_off = 0; v_off < rg_len; v_off += VEC_N) {
                size_t v_len = std::min(VEC_N, rg_len - v_off);
                const PT* vp = data + rg_off + v_off;
                if (v_len < VEC_N) {
                    std::memcpy(in_vec.data(), vp, v_len * sizeof(PT));
                    std::fill(in_vec.begin() + v_len, in_vec.end(), vp[v_len - 1]);
                    vp = in_vec.data();
                }
                alp::rd_encoder<PT>::encode(vp, rd_exc.data(), pos_arr.data(), exc_c_arr.data(),
                                            right_arr.data(), left_arr.data(), stt);
                ffor::ffor(right_arr.data(), ffor_right.data(), stt.right_bit_width, &stt.right_for_base);
                ffor::ffor(left_arr.data(), ffor_left.data(), stt.left_bit_width, &stt.left_for_base);

                size_t rbytes = (static_cast<size_t>(stt.right_bit_width) * VEC_N) / 8;
                size_t lbytes = (static_cast<size_t>(stt.left_bit_width) * VEC_N) / 8;
                uint16_t ec = exc_c_arr[0];
                push_pod(out, ec);
                push_bytes<uint8_t>(out, ffor_right.data(), rbytes);
                push_bytes<uint8_t>(out, ffor_left.data(), lbytes);
                if (ec > 0) {
                    push_bytes<uint8_t>(out, rd_exc.data(), ec * sizeof(uint16_t));
                    push_bytes<uint8_t>(out, pos_arr.data(), ec * sizeof(uint16_t));
                }
            }
        } else {
            uint8_t scheme_tag = 1; // ALP decimal
            push_pod(out, scheme_tag);

            for (size_t v_off = 0; v_off < rg_len; v_off += VEC_N) {
                size_t v_len = std::min(VEC_N, rg_len - v_off);
                const PT* vp = data + rg_off + v_off;
                if (v_len < VEC_N) {
                    std::memcpy(in_vec.data(), vp, v_len * sizeof(PT));
                    std::fill(in_vec.begin() + v_len, in_vec.end(), vp[v_len - 1]);
                    vp = in_vec.data();
                }
                alp::encoder<PT>::encode(vp, exc_arr.data(), pos_arr.data(), exc_c_arr.data(),
                                         enc_arr.data(), stt);
                alp::bw_t bw = 0;
                alp::encoder<PT>::analyze_ffor(enc_arr.data(), bw, base_arr.data());
                ffor::ffor(enc_arr.data(), ffor_arr.data(), bw, base_arr.data());

                size_t fbytes = (static_cast<size_t>(bw) * VEC_N) / 8;
                uint16_t ec = exc_c_arr[0];
                push_pod(out, stt.fac);
                push_pod(out, stt.exp);
                push_pod(out, bw);
                push_pod(out, base_arr[0]);
                push_pod(out, ec);
                push_bytes<uint8_t>(out, ffor_arr.data(), fbytes);
                if (ec > 0) {
                    push_bytes<uint8_t>(out, exc_arr.data(), ec * sizeof(PT));
                    push_bytes<uint8_t>(out, pos_arr.data(), ec * sizeof(uint16_t));
                }
            }
        }
    }
}

template <typename PT>
bool alp_decode_chunk(const uint8_t* src, size_t slen, PT* dst, size_t n) {
    using UT = typename alp::inner_t<PT>::ut;
    using ST = typename alp::inner_t<PT>::st;

    std::vector<PT>  dec_vec(VEC_N);
    std::vector<PT>  exc_arr(VEC_N);
    std::vector<uint16_t> pos_arr(VEC_N);
    std::vector<ST>  ffor_arr(VEC_N);
    std::vector<UT>  ffor_right(VEC_N);
    std::vector<UT>  unffor_right(VEC_N);
    std::vector<uint16_t> ffor_left(VEC_N);
    std::vector<uint16_t> unffor_left(VEC_N);
    std::vector<uint16_t> rd_exc(VEC_N);

    size_t pos = 0;
    for (size_t rg_off = 0; rg_off < n; rg_off += RG_N) {
        size_t rg_len = std::min(RG_N, n - rg_off);
        uint8_t scheme_tag = 0;
        if (!read_pod(src, slen, pos, scheme_tag)) return false;

        if (scheme_tag == 2) {
            alp::state<PT> stt;
            uint8_t dsz = 0;
            if (!read_pod(src, slen, pos, stt.right_bit_width) ||
                !read_pod(src, slen, pos, stt.left_bit_width) ||
                !read_pod(src, slen, pos, stt.right_for_base) ||
                !read_pod(src, slen, pos, stt.left_for_base) ||
                !read_pod(src, slen, pos, dsz)) return false;
            if (dsz > alp::config::MAX_RD_DICTIONARY_SIZE) return false;
            stt.actual_dictionary_size = dsz;
            if (pos + dsz * sizeof(uint16_t) > slen) return false;
            std::memcpy(stt.left_parts_dict, src + pos, dsz * sizeof(uint16_t));
            pos += dsz * sizeof(uint16_t);

            size_t rbytes = (static_cast<size_t>(stt.right_bit_width) * VEC_N) / 8;
            size_t lbytes = (static_cast<size_t>(stt.left_bit_width) * VEC_N) / 8;
            for (size_t v_off = 0; v_off < rg_len; v_off += VEC_N) {
                size_t v_len = std::min(VEC_N, rg_len - v_off);
                uint16_t ec = 0;
                if (!read_pod(src, slen, pos, ec) || ec > VEC_N) return false;
                if (pos + rbytes + lbytes + ec * 4 > slen) return false;
                std::memcpy(ffor_right.data(), src + pos, rbytes); pos += rbytes;
                std::memcpy(ffor_left.data(), src + pos, lbytes);  pos += lbytes;
                if (ec > 0) {
                    std::memcpy(rd_exc.data(), src + pos, ec * sizeof(uint16_t)); pos += ec * sizeof(uint16_t);
                    std::memcpy(pos_arr.data(), src + pos, ec * sizeof(uint16_t)); pos += ec * sizeof(uint16_t);
                }
                unffor::unffor(ffor_right.data(), unffor_right.data(), stt.right_bit_width, &stt.right_for_base);
                unffor::unffor(ffor_left.data(), unffor_left.data(), stt.left_bit_width, &stt.left_for_base);
                PT* target = (v_len == VEC_N) ? (dst + rg_off + v_off) : dec_vec.data();
                alp::rd_encoder<PT>::decode(target, unffor_right.data(), unffor_left.data(),
                                            rd_exc.data(), pos_arr.data(), &ec, stt);
                if (v_len < VEC_N) std::memcpy(dst + rg_off + v_off, dec_vec.data(), v_len * sizeof(PT));
            }
        } else if (scheme_tag == 1) {
            for (size_t v_off = 0; v_off < rg_len; v_off += VEC_N) {
                size_t v_len = std::min(VEC_N, rg_len - v_off);
                uint8_t fac = 0, exp = 0;
                alp::bw_t bw = 0;
                ST base = 0;
                uint16_t ec = 0;
                if (!read_pod(src, slen, pos, fac) || !read_pod(src, slen, pos, exp) ||
                    !read_pod(src, slen, pos, bw) || !read_pod(src, slen, pos, base) ||
                    !read_pod(src, slen, pos, ec) || ec > VEC_N) return false;
                size_t fbytes = (static_cast<size_t>(bw) * VEC_N) / 8;
                if (pos + fbytes + ec * (sizeof(PT) + sizeof(uint16_t)) > slen) return false;
                std::memcpy(ffor_arr.data(), src + pos, fbytes); pos += fbytes;
                if (ec > 0) {
                    std::memcpy(exc_arr.data(), src + pos, ec * sizeof(PT)); pos += ec * sizeof(PT);
                    std::memcpy(pos_arr.data(), src + pos, ec * sizeof(uint16_t)); pos += ec * sizeof(uint16_t);
                }
                PT* target = (v_len == VEC_N) ? (dst + rg_off + v_off) : dec_vec.data();
                if (bw == sizeof(PT) * 8) {
                    /* Upstream cwida/ALP falp.cpp has a codegen bug for full-width bw==32/64
                     * (truncating via register_0 *= frac10); fall back to official unffor + alp::decoder. */
                    std::vector<ST> dec_int(VEC_N);
                    unffor::unffor(ffor_arr.data(), dec_int.data(), bw, &base);
                    alp::decoder<PT>::decode(dec_int.data(), fac, exp, target);
                } else {
                    generated::falp::fallback::scalar::falp(ffor_arr.data(), target, bw, &base, fac, exp);
                }
                if (ec > 0) alp::decoder<PT>::patch_exceptions(target, exc_arr.data(), pos_arr.data(), &ec);
                if (v_len < VEC_N) std::memcpy(dst + rg_off + v_off, dec_vec.data(), v_len * sizeof(PT));
            }
        } else {
            return false;
        }
    }
    return pos == slen;
}

template <typename PT>
int alp_encode_mt_impl(const PT* data, size_t n, int nthreads, uint8_t** out_buf, size_t* out_len) {
    uint32_t nc = 1;
    if (nthreads > 1 && n >= RG_N) {
        nc = static_cast<uint32_t>(std::min<size_t>(nthreads, std::min<size_t>(16, n / 16384)));
        if (nc < 1) nc = 1;
    }
    std::vector<std::vector<uint8_t>> chunks(nc);
    std::vector<uint64_t> counts(nc);
    std::vector<std::thread> ths;
    size_t base = n / nc, rem = n % nc, off = 0;
    for (uint32_t c = 0; c < nc; c++) {
        size_t cnt = base + (c < rem ? 1 : 0);
        counts[c] = cnt;
        size_t my_off = off;
        off += cnt;
        if (nc == 1) {
            alp_encode_chunk<PT>(data + my_off, cnt, chunks[c]);
        } else {
            ths.emplace_back([&, c, my_off, cnt]() {
                alp_encode_chunk<PT>(data + my_off, cnt, chunks[c]);
            });
        }
    }
    for (auto& t : ths) t.join();

    size_t total = 4 + nc * 16;
    for (auto& ch : chunks) total += ch.size();
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(total));
    if (!buf) return -1;
    size_t p = 0;
    std::memcpy(buf + p, &nc, 4); p += 4;
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(buf + p, &counts[c], 8); p += 8; }
    for (uint32_t c = 0; c < nc; c++) { uint64_t sz = chunks[c].size(); std::memcpy(buf + p, &sz, 8); p += 8; }
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(buf + p, chunks[c].data(), chunks[c].size()); p += chunks[c].size(); }
    *out_buf = buf;
    *out_len = total;
    return 0;
}

template <typename PT>
int alp_decode_mt_impl(const uint8_t* blob, size_t blen, PT* dst, size_t n, int nthreads) {
    if (blen < 4) return -1;
    uint32_t nc = 0;
    std::memcpy(&nc, blob, 4);
    if (nc < 1 || nc > 16 || blen < 4 + nc * 16) return -1;
    std::vector<uint64_t> counts(nc), lens(nc), offs(nc), boffs(nc);
    size_t p = 4;
    uint64_t sum = 0;
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(&counts[c], blob + p, 8); p += 8; offs[c] = sum; sum += counts[c]; }
    uint64_t bp = 4 + nc * 16;
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(&lens[c], blob + p, 8); p += 8; boffs[c] = bp; bp += lens[c]; }
    if (sum != n || bp != blen) return -1;

    std::vector<int> ok(nc, 0);
    if (nc == 1 || nthreads <= 1) {
        for (uint32_t c = 0; c < nc; c++) {
            ok[c] = alp_decode_chunk<PT>(blob + boffs[c], lens[c], dst + offs[c], counts[c]) ? 1 : 0;
        }
    } else {
        std::vector<std::thread> ths;
        for (uint32_t c = 0; c < nc; c++) {
            ths.emplace_back([&, c]() {
                ok[c] = alp_decode_chunk<PT>(blob + boffs[c], lens[c], dst + offs[c], counts[c]) ? 1 : 0;
            });
        }
        for (auto& t : ths) t.join();
    }
    for (int v : ok) if (!v) return -1;
    return 0;
}

} // namespace

extern "C" {

int upstream_alp_encode_f64(const double* x, size_t n, int nthreads, uint8_t** out_buf, size_t* out_len) {
    return alp_encode_mt_impl<double>(x, n, nthreads, out_buf, out_len);
}
int upstream_alp_decode_f64(const uint8_t* blob, size_t blen, double* dst, size_t n, int nthreads) {
    return alp_decode_mt_impl<double>(blob, blen, dst, n, nthreads);
}
int upstream_alp_encode_f32(const float* x, size_t n, int nthreads, uint8_t** out_buf, size_t* out_len) {
    return alp_encode_mt_impl<float>(x, n, nthreads, out_buf, out_len);
}
int upstream_alp_decode_f32(const uint8_t* blob, size_t blen, float* dst, size_t n, int nthreads) {
    return alp_decode_mt_impl<float>(blob, blen, dst, n, nthreads);
}

/* Official LLNL/fpzip lossless (prec=0), 1-D/2-D/3-D float32 or float64, 1T & MT!
 * Note: C-order (d0, d1, d2) maps to fpzip (nx=d2, ny=d1, nz=d0) (fastest-varying first). */
int upstream_fpzip_encode(const void* data, int is_f64,
                          uint32_t d0, uint32_t d1, uint32_t d2, int nthreads,
                          uint8_t** out_buf, size_t* out_len) {
    size_t esz = is_f64 ? 8 : 4;
    uint32_t c1 = d1 ? d1 : 1, c2 = d2 ? d2 : 1;
    size_t plane = static_cast<size_t>(c1) * c2;
    size_t n = static_cast<size_t>(d0) * plane;

    uint32_t nc = 1;
    if (nthreads > 1 && n >= 65536 && d0 >= 16) {
        nc = static_cast<uint32_t>(std::min<uint32_t>(nthreads, std::min<uint32_t>(16, d0 / 4)));
        if (nc < 1) nc = 1;
    }

    std::vector<std::vector<uint8_t>> chunks(nc);
    std::vector<uint32_t> dims0(nc);
    std::vector<int> errs(nc, 0);
    std::vector<std::thread> ths;

    uint32_t base = d0 / nc, rem = d0 % nc, cur = 0;
    for (uint32_t c = 0; c < nc; c++) {
        uint32_t dr = base + (c < rem ? 1 : 0);
        dims0[c] = dr;
        size_t byte_off = static_cast<size_t>(cur) * plane * esz;
        cur += dr;

        auto work = [&, c, dr, byte_off]() {
            size_t cn = static_cast<size_t>(dr) * plane;
            size_t cap = cn * esz + cn * esz / 4 + 65536;
            chunks[c].resize(cap);
            FPZ* fpz = fpzip_write_to_buffer(chunks[c].data(), cap);
            if (!fpz) { errs[c] = -1; return; }
            fpz->type = is_f64 ? FPZIP_TYPE_DOUBLE : FPZIP_TYPE_FLOAT;
            fpz->prec = 0; // lossless
            if (d1 == 0) { fpz->nx = dr; fpz->ny = 1; fpz->nz = 1; }
            else if (d2 == 0) { fpz->nx = d1; fpz->ny = dr; fpz->nz = 1; }
            else { fpz->nx = d2; fpz->ny = d1; fpz->nz = dr; }
            fpz->nf = 1;
            size_t written = fpzip_write(fpz, static_cast<const uint8_t*>(data) + byte_off);
            fpzip_write_close(fpz);
            if (written == 0) { errs[c] = -1; return; }
            chunks[c].resize(written);
        };
        if (nc == 1) work();
        else ths.emplace_back(work);
    }
    for (auto& t : ths) t.join();
    for (int e : errs) if (e != 0) return -1;

    size_t total = 4 + nc * 12;
    for (auto& ch : chunks) total += ch.size();
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(total));
    if (!buf) return -1;
    size_t p = 0;
    std::memcpy(buf + p, &nc, 4); p += 4;
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(buf + p, &dims0[c], 4); p += 4; }
    for (uint32_t c = 0; c < nc; c++) { uint64_t sz = chunks[c].size(); std::memcpy(buf + p, &sz, 8); p += 8; }
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(buf + p, chunks[c].data(), chunks[c].size()); p += chunks[c].size(); }
    *out_buf = buf;
    *out_len = total;
    return 0;
}

int upstream_fpzip_decode(const uint8_t* blob, size_t blen, void* dst, int is_f64,
                          uint32_t d0, uint32_t d1, uint32_t d2, int nthreads) {
    if (blen < 4) return -1;
    uint32_t nc = 0;
    std::memcpy(&nc, blob, 4);
    if (nc < 1 || nc > 16 || blen < 4 + nc * 12) return -1;
    size_t esz = is_f64 ? 8 : 4;
    uint32_t c1 = d1 ? d1 : 1, c2 = d2 ? d2 : 1;
    size_t plane = static_cast<size_t>(c1) * c2;

    std::vector<uint32_t> dims0(nc), offs0(nc);
    std::vector<uint64_t> lens(nc), boffs(nc);
    size_t p = 4;
    uint32_t sum = 0;
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(&dims0[c], blob + p, 4); p += 4; offs0[c] = sum; sum += dims0[c]; }
    uint64_t bp = 4 + nc * 12;
    for (uint32_t c = 0; c < nc; c++) { std::memcpy(&lens[c], blob + p, 8); p += 8; boffs[c] = bp; bp += lens[c]; }
    if (sum != d0 || bp != blen) return -1;

    std::vector<int> errs(nc, 0);
    std::vector<std::thread> ths;
    for (uint32_t c = 0; c < nc; c++) {
        auto work = [&, c]() {
            FPZ* fpz = fpzip_read_from_buffer(blob + boffs[c]);
            if (!fpz) { errs[c] = -1; return; }
            fpz->type = is_f64 ? FPZIP_TYPE_DOUBLE : FPZIP_TYPE_FLOAT;
            fpz->prec = 0;
            if (d1 == 0) { fpz->nx = dims0[c]; fpz->ny = 1; fpz->nz = 1; }
            else if (d2 == 0) { fpz->nx = d1; fpz->ny = dims0[c]; fpz->nz = 1; }
            else { fpz->nx = d2; fpz->ny = d1; fpz->nz = dims0[c]; }
            fpz->nf = 1;
            size_t byte_off = static_cast<size_t>(offs0[c]) * plane * esz;
            size_t got = fpzip_read(fpz, static_cast<uint8_t*>(dst) + byte_off);
            fpzip_read_close(fpz);
            if (got == 0) errs[c] = -1;
        };
        if (nc == 1 || nthreads <= 1) work();
        else ths.emplace_back(work);
    }
    for (auto& t : ths) t.join();
    for (int e : errs) if (e != 0) return -1;
    return 0;
}

void upstream_free(void* p) { std::free(p); }

} // extern "C"
