#ifndef LINFA_RATTLE_H
#define LINFA_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Proved scalar baseline Gaussian RBF row kernel:
 *   out[i] = exp64_spec(dist[i] * inv_neg_eps) for 0 <= i < dist_len.
 *
 * Preconditions:
 *   - dist_ptr and out_ptr are non-NULL and non-aliasing (for len > 0).
 *   - dist_len == out_len.
 */
void linfa_rattle_gaussian_rbf_row_base(
    const double *dist_ptr,
    size_t dist_len,
    double inv_neg_eps,
    double *out_ptr,
    size_t out_len
);

/*
 * Proved AVX2+FMA f64x4 Gaussian RBF row kernel (0-ULP identical to *_base):
 *   out[i] = exp64_spec(dist[i] * inv_neg_eps) for 0 <= i < dist_len.
 *
 * Preconditions:
 *   - dist_ptr and out_ptr are non-NULL and non-aliasing (for len > 0).
 *   - dist_len == out_len.
 */
void linfa_rattle_gaussian_rbf_row_opt(
    const double *dist_ptr,
    size_t dist_len,
    double inv_neg_eps,
    double *out_ptr,
    size_t out_len
);

/*
 * Proved scalar batch exp(x) delegating to @rattle_dsp_proofs//math_f64::exp_f64_batch_scalar.
 *
 * Preconditions:
 *   - x_ptr and out_ptr are non-NULL and non-aliasing (for len > 0).
 *   - x_len == out_len.
 */
void linfa_rattle_gaussian_exp_batch_base(
    const double *x_ptr,
    size_t x_len,
    double *out_ptr,
    size_t out_len
);

/*
 * Proved AVX2+FMA f64x4 batch exp(x) delegating to @rattle_dsp_proofs//math_f64::exp_f64_batch_floor.
 *
 * Preconditions:
 *   - x_ptr and out_ptr are non-NULL and non-aliasing (for len > 0).
 *   - x_len == out_len.
 */
void linfa_rattle_gaussian_exp_batch_opt(
    const double *x_ptr,
    size_t x_len,
    double *out_ptr,
    size_t out_len
);

#ifdef __cplusplus
}
#endif

#endif /* LINFA_RATTLE_H */
