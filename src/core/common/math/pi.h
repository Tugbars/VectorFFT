/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file pi.h
 * @brief The value of pi, defined once.
 * @verbatim
 *   VFFT_PI     the double, 0x1.921fb54442d18p+1: every twiddle, chirp and table that is
 *               built in double
 *   VFFT_PI_L   the long double (80 bits on x87: 0xc.90fdaa22168c235p-2): the evaluations in
 *               long double (common/math/tw_exact.h, the reference of the planner)
 * @endverbatim
 * M_PI is not ISO C, and <math.h> may leave it undefined. The library writes VFFT_PI. The
 * definition of M_PI below is for code outside src/core that writes M_PI, such as the
 * benchmarks. It must stay this bare literal: the <math.h> of glibc defines M_PI without a
 * guard and with exactly these tokens, so a later <math.h> repeats the definition and does
 * not warn.
 */
#ifndef VFFT_COMMON_PI_H
#define VFFT_COMMON_PI_H

#define VFFT_PI   3.14159265358979323846
#define VFFT_PI_L 3.141592653589793238462643383279502884L

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#endif // VFFT_COMMON_PI_H
