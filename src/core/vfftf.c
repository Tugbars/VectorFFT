/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfftf.c
 * @brief The float library: vfft.c compiled a second time, for float data.
 *
 * It is built only when VFFT_ENABLE_FLOAT is on. Its public functions are vfftf_create,
 * vfftf_execute, vfftf_destroy and vfftf_info (include/vfftf.h). vfft_malloc, vfft_free and
 * vfft_error belong to the double library and serve both. common/vfft_prec.h says what
 * changes with the element type.
 */
#define VFFT_FLOAT 1
#include "vfftf_names.h"
#include "vfft.c"
