/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file build_isa.h
 * @brief The vector instruction set of the build, decided in one place.
 *
 * The user picks it when building (CMake -DVFFT_ISA=avx2|avx512). The build turns the choice
 * into compiler options (-mavx512f -mavx512dq for avx512; -mavx2 and -mno-avx512f for avx2),
 * and this file reads those options back. It is the only such test in the library. The
 * public vfft_isa() (VFFT_ISA_NAME, common/support/env.h), the kernel lists of the
 * interleaved layout (il/isa/il_isa.h) and every choice of the split layout between AVX-512
 * code and AVX2 code take their answer from here, so what the library reports and what it
 * runs cannot disagree. A guard that only asks whether AVX2 intrinsics exist
 * (__AVX2__ || __AVX512F__) is not such a choice, and tests the compiler macros itself.
 *
 * The choice is made when the library is built. The library does not detect the instruction
 * set of the CPU at run time, and never falls back from one set to another.
 */
#ifndef VFFT_BUILD_ISA_H
#define VFFT_BUILD_ISA_H

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#define VFFT_BUILD_ISA_AVX512 1
#define VFFT_ISA_NAME "avx512"
#elif defined(__AVX2__)
#define VFFT_BUILD_ISA_AVX2 1
#define VFFT_ISA_NAME "avx2"
#else
#define VFFT_ISA_NAME "scalar"
#endif

#endif // VFFT_BUILD_ISA_H
