/*
 * axiom_api.h -- Stable Public C11 ABI for libaxiom.
 *
 * Guarantees bit-exact lossless IEEE-754 (float64/float32, including -0.0,
 * subnormals, +/-Inf, and arbitrary NaN payloads) and integer (int8..uint64)
 * compression across 1-D through 8-D C-contiguous arrays.
 */
#ifndef AXIOM_API_H
#define AXIOM_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AXIOM_ABI_VERSION 1
#define AXIOM_MAX_NDIM    8

/* Speed / quality modes */
#define AXIOM_MODE_FAST     0
#define AXIOM_MODE_BALANCED 1
#define AXIOM_MODE_MAX      2
#define AXIOM_MODE_ULTRA    3

/* Little-endian numeric dtype IDs */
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

/* Universal N-D / multi-dtype / NaN-Inf API */
int axiom_encode_nd(const void *data, uint8_t dtype, uint8_t ndim, const uint32_t *dims,
                   int mode, int nthreads,
                   uint8_t **out_buf, size_t *out_len, int *out_pipe);

int axiom_peek_nd(const uint8_t *blob, size_t blob_len,
                 uint8_t *out_dtype, uint8_t *out_ndim, uint32_t *out_dims, int *out_pipe);

int axiom_decode_nd_into(const uint8_t *blob, size_t blob_len,
                        void *dst, size_t dst_bytes, int nthreads, int *out_pipe);

/* Legacy / specialized 2-D finite float64 API + O(slice) random-access row decode */
int axiom_encode(const double *x, uint32_t rows, uint32_t cols, int mode,
                uint8_t **out_buf, size_t *out_len, int *out_pipe);

int axiom_encode_mt(const double *x, uint32_t rows, uint32_t cols, int mode, int nthreads,
                   uint8_t **out_buf, size_t *out_len, int *out_pipe);

int axiom_peek_header(const uint8_t *blob, size_t blob_len,
                     uint32_t *out_rows, uint32_t *out_cols, int *out_pipe);

int axiom_decode(const uint8_t *blob, size_t blob_len,
                double **out_x, uint32_t *out_rows, uint32_t *out_cols,
                int *out_pipe);

int axiom_decode_into_mt(const uint8_t *blob, size_t blob_len,
                        double *dst, size_t dst_elems, int nthreads, int *out_pipe);

int axiom_decode_rows(const uint8_t *blob, size_t blob_len,
                     uint32_t r0, uint32_t r1, double *dst);

/* Free buffer allocated by axiom_encode* or axiom_decode */
void axiom_free(void *p);

#ifdef __cplusplus
}
#endif

#endif /* AXIOM_API_H */
