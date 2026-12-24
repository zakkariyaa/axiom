/*
 * hdf5_filter.c -- Dynamically Loadable HDF5 (H5Z / H5PL) Filter Plugin for AX07.
 *
 * Build as a real HDF5 filter plugin (when HDF5 headers are installed):
 *   clang -O3 -shared -fPIC hdf5_filter.c -I/path/to/hdf5/include -L. -lax07 \
 *         -lhdf5 -o libH5Zax07.dylib
 *   export HDF5_PLUGIN_PATH=/path/to/ax07
 *
 * cd_values layout (set automatically by ax07_h5z_set_local when creating dataset):
 *   cd_values[0] = mode (0=fast, 1=balanced, 2=max) [user-configurable, default 1]
 *   cd_values[1] = threads (default 1; HDF5 chunks are often already parallelized)
 *   cd_values[2] = dtype (AX07_DTYPE_*, auto-populated by set_local)
 *   cd_values[3] = ndim (1..8, auto-populated by set_local)
 *   cd_values[4 .. 4+ndim-1] = chunk dims[0..ndim-1] (auto-populated by set_local)
 *
 * Also supports standalone compilation (-DAX07_HDF5_STANDALONE) to unit-test
 * the exact H5Z filter buffer callback without requiring libhdf5.
 */
#include "ax07_api.h"
#include <stdlib.h>
#include <string.h>

#define H5Z_FILTER_AX07 32767U /* Experimental/registered range; update on HDF Group registration */

#ifndef AX07_HDF5_STANDALONE
#include <hdf5.h>
#include <H5PLextern.h>
#else
/* Minimal ABI-compatible definitions for standalone testing without libhdf5 */
#define H5Z_FLAG_REVERSE 0x0100U
#define H5Z_CLASS_T_VERS 1
#define H5PL_TYPE_FILTER 0
typedef int H5PL_type_t;
typedef int herr_t;
typedef int64_t hid_t;
typedef unsigned int H5Z_filter_t;
typedef struct {
    int version;
    H5Z_filter_t id;
    unsigned encoder_present;
    unsigned decoder_present;
    const char *name;
    void *can_apply;
    void *set_local;
    size_t (*filter)(unsigned flags, size_t cd_nelmts, const unsigned cd_values[],
                     size_t nbytes, size_t *buf_size, void **buf);
} H5Z_class2_t;
#endif

static size_t ax07_dtype_bytes(uint8_t dt) {
    static const uint8_t sz[10] = { 8, 4, 8, 8, 4, 4, 2, 2, 1, 1 };
    return (dt <= AX07_DTYPE_U8) ? (size_t)sz[dt] : 0;
}

#ifndef AX07_HDF5_STANDALONE
static herr_t ax07_h5z_set_local(hid_t dcpl_id, hid_t type_id, hid_t space_id) {
    (void)space_id;
    unsigned flags = 0;
    size_t cd_nelmts = 16;
    unsigned cd_values[16] = {0};

    if (H5Pget_filter_by_id(dcpl_id, H5Z_FILTER_AX07, &flags, &cd_nelmts,
                            cd_values, 0, NULL, NULL) < 0) {
        return -1;
    }

    unsigned mode = (cd_nelmts >= 1 && cd_values[0] <= 2U) ? cd_values[0] : AX07_MODE_BALANCED;
    unsigned threads = (cd_nelmts >= 2 && cd_values[1] >= 1U) ? cd_values[1] : 1U;

    /* Map HDF5 datatype to AX07_DTYPE_* (little-endian only) */
    if (H5Tget_order(type_id) != H5T_ORDER_LE) return -1;
    H5T_class_t cls = H5Tget_class(type_id);
    size_t tsz = H5Tget_size(type_id);
    uint8_t dt = 255;

    if (cls == H5T_FLOAT) {
        if (tsz == 8) dt = AX07_DTYPE_F64;
        else if (tsz == 4) dt = AX07_DTYPE_F32;
    } else if (cls == H5T_INTEGER) {
        H5T_sign_t sgn = H5Tget_sign(type_id);
        int is_signed = (sgn == H5T_SGN_2);
        if (tsz == 8) dt = is_signed ? AX07_DTYPE_I64 : AX07_DTYPE_U64;
        else if (tsz == 4) dt = is_signed ? AX07_DTYPE_I32 : AX07_DTYPE_U32;
        else if (tsz == 2) dt = is_signed ? AX07_DTYPE_I16 : AX07_DTYPE_U16;
        else if (tsz == 1) dt = is_signed ? AX07_DTYPE_I8  : AX07_DTYPE_U8;
    }
    if (dt == 255) return -1;

    hsize_t chunk_dims[AX07_MAX_NDIM];
    int ndim = H5Pget_chunk(dcpl_id, AX07_MAX_NDIM, chunk_dims);
    if (ndim < 1 || ndim > AX07_MAX_NDIM) return -1;

    cd_values[0] = mode;
    cd_values[1] = threads;
    cd_values[2] = (unsigned)dt;
    cd_values[3] = (unsigned)ndim;
    for (int i = 0; i < ndim; i++) {
        if (chunk_dims[i] == 0 || chunk_dims[i] > 0xFFFFFFFFULL) return -1;
        cd_values[4 + i] = (unsigned)chunk_dims[i];
    }

    return H5Pmodify_filter(dcpl_id, H5Z_FILTER_AX07, flags,
                            (size_t)(4 + ndim), cd_values);
}
#endif

/* Core HDF5 H5Z filter callback (forward compress & reverse decompress) */
size_t ax07_h5z_filter(unsigned flags, size_t cd_nelmts, const unsigned cd_values[],
                       size_t nbytes, size_t *buf_size, void **buf) {
    if (!buf || !*buf || !buf_size || nbytes == 0) return 0;

    if (flags & H5Z_FLAG_REVERSE) {
        /* Decompress: AX07 header is self-describing (exact shape + dtype)! */
        const uint8_t *src = (const uint8_t *)(*buf);
        uint8_t dt = 0, ndim = 0;
        uint32_t dims[AX07_MAX_NDIM];
        int pipe = -1;
        if (ax07_peek_nd(src, nbytes, &dt, &ndim, dims, &pipe) != 0) return 0;

        size_t esz = ax07_dtype_bytes(dt);
        if (esz == 0) return 0;
        size_t total = 1;
        for (uint8_t k = 0; k < ndim; k++) total *= (size_t)dims[k];
        size_t out_bytes = total * esz;

        int threads = (cd_nelmts >= 2 && cd_values && cd_values[1] >= 1U) ? (int)cd_values[1] : 1;
        void *dst = malloc(out_bytes);
        if (!dst) return 0;

        if (ax07_decode_nd_into(src, nbytes, dst, out_bytes, threads, &pipe) != 0) {
            free(dst);
            return 0;
        }
        free(*buf);
        *buf = dst;
        *buf_size = out_bytes;
        return out_bytes;
    } else {
        /* Compress */
        if (cd_nelmts < 5 || !cd_values) return 0;
        int mode = (int)cd_values[0];
        int threads = (cd_values[1] >= 1U) ? (int)cd_values[1] : 1;
        uint8_t dt = (uint8_t)cd_values[2];
        uint8_t ndim = (uint8_t)cd_values[3];
        if (ndim < 1 || ndim > AX07_MAX_NDIM || cd_nelmts < (size_t)(4 + ndim)) return 0;

        uint32_t dims[AX07_MAX_NDIM];
        size_t expected = ax07_dtype_bytes(dt);
        if (expected == 0) return 0;
        for (uint8_t k = 0; k < ndim; k++) {
            dims[k] = (uint32_t)cd_values[4 + k];
            expected *= (size_t)dims[k];
        }
        if (expected != nbytes) return 0;

        uint8_t *out_ptr = NULL;
        size_t out_len = 0;
        int out_pipe = -1;
        if (ax07_encode_nd(*buf, dt, ndim, dims, mode, threads,
                           &out_ptr, &out_len, &out_pipe) != 0 || !out_ptr) {
            return 0;
        }
        free(*buf);
        *buf = out_ptr;
        *buf_size = out_len;
        return out_len;
    }
}

const H5Z_class2_t H5Z_AX07[1] = {{
    H5Z_CLASS_T_VERS,
    (H5Z_filter_t)H5Z_FILTER_AX07,
    1, /* encoder_present */
    1, /* decoder_present */
    "AX07 lossless N-D numerical compressor",
    NULL,
#ifndef AX07_HDF5_STANDALONE
    (H5Z_set_local_func_t)ax07_h5z_set_local,
#else
    NULL,
#endif
    ax07_h5z_filter
}};

H5PL_type_t H5PLget_plugin_type(void) { return H5PL_TYPE_FILTER; }
const void *H5PLget_plugin_info(void) { return H5Z_AX07; }
