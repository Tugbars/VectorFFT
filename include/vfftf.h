/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/**
 * @file vfftf.h
 * @brief The FP32 (single precision) VectorFFT API: the plan functions of
 *        vfft.h for float data.
 *
 *   vfftf_create        commit a configuration to one FP32 plan
 *   vfftf_execute       run it
 *   vfftf_destroy       free it
 *   vfftf_info          its facts
 *
 * vfft_malloc, vfft_free and vfft_error (vfft.h) serve both precisions.
 *
 * What is served at FP32: VFFT_C2C, INTERLEAVED, in place or out of place,
 * natural order, any nthreads, with these sizes:
 *
 *   rank 1       every N from 2 to 16777216, primes too, such as 1000, 1009 or
 *                44100
 *   rank 2 to 7  every extent up to 16777216, such as 1920 x 1080
 *
 * One transform, or a batch of either geometry.
 *
 * Every other configuration is refused: vfftf_create() returns NULL and
 * vfft_error() says why. The configuration struct, the flags and the directions
 * are vfft.h's; the data is complex float pairs (re, im).
 *
 * The size of the values: the magnitudes of one transform's input may add up to
 * 1e29. Beyond that a result can become inf or NaN although a float could hold
 * it.
 *
 * vfftf_create() plans by measuring, with or without VFFT_FLAG_PATIENT. With
 * VFFT_FLAG_ESTIMATE it plans one transform of rank 1 by formulas, from its
 * length, nthreads and this machine's caches: nothing is measured, and no wisdom
 * is read or written. nthreads is then the most that the plan uses. Every other
 * request with that flag is refused.
 *
 * FP32 has its own wisdom in the same store directory as the FP64 shards:
 * wisdom2f_oop.txt for rank 1, wisdom2f_2d.txt for rank 2, wisdom2f_3d.txt for
 * rank 3 to 7. Neither precision reads the other's files.
 *
 * The library carries FP32 only when it was built with VFFT_ENABLE_FLOAT
 * (CMake option, OFF by default).
 */
#ifndef VFFTF_H
#define VFFTF_H

#include "vfft.h"

#ifdef __cplusplus
extern "C"
{
#endif

  typedef struct vfftf_plan_s *vfftf_plan; /**< opaque, execute-ready */

  /**
   * @brief Commit a configuration to one FP32 plan (vfft_create's contract,
   *        for float data). @return The plan, or NULL: vfft_error() says why.
   */
  VFFT_API vfftf_plan vfftf_create(const vfft_config_t *config);

  /**
   * @brief Run an FP32 plan: in and out are complex float pairs; in place,
   *        out == in. Safe to call concurrently on different plans.
   * @return 0 when the plan ran; -1 when the call was refused: nothing was
   *         computed or written, and vfft_error() says why.
   */
  VFFT_API int vfftf_execute(vfftf_plan p, vfft_dir_t dir, void *in, void *out);

  /** @brief Free an FP32 plan and everything it allocated. NULL is accepted. */
  VFFT_API void vfftf_destroy(vfftf_plan p);

  /**
   * @brief Fill an FP32 plan's facts; with p == NULL, the library's facts.
   *        The in_doubles and out_doubles fields count FLOATS for an FP32 plan.
   * @return 0, or -1 when out is NULL.
   */
  VFFT_API int vfftf_info(vfftf_plan p, vfft_info_t *out);

#ifdef __cplusplus
}
#endif
#endif /* VFFTF_H */
