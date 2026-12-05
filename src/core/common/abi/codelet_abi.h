/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file codelet_abi.h
 * @brief The signature of a kernel: eleven arguments, the same in both layouts.
 * @verbatim
 *   fn(in_re or zin, in_im, out_re or zout, out_im, tw_re, tw_im, Ls, Gs, OLs, OGs, count)
 * @endverbatim
 * The out-of-place kernels of the split layout and the kernels of the interleaved layout
 * have the same type. The interleaved engines name it vfft_il2p_fn (il/rank1/il2p.h), the
 * split ones vfft_oop11_fn, and the interleaved plans keep their kernels in fields of the
 * type vfft_oop11_fn. So the type is defined once, here, in a folder that belongs to neither
 * layout.
 */
#ifndef VFFT_CODELET_ABI_H
#define VFFT_CODELET_ABI_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include <stddef.h>

//! A kernel. The file header names its arguments.
typedef void (*vfft_oop11_fn)(const vfft_real *, const vfft_real *,
                              vfft_real *, vfft_real *,
                              const vfft_real *, const vfft_real *,
                              size_t, size_t, size_t, size_t, size_t);

#endif // VFFT_CODELET_ABI_H
