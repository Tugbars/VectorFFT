/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il_isa.h
 * @brief The kernels of the interleaved layout for the instruction set of the build.
 *
 * Every file that names an interleaved kernel includes this one, and no list of one
 * instruction set. The instruction set is that of common/support/build_isa.h, the same
 * test that vfft_isa() reports, so an AVX-512 build binds the AVX-512 kernels and nothing
 * else: AVX2 is never a fall-back for a kernel that AVX-512 lacks. Such a kernel is absent,
 * and its lookup returns 0, as for any radix that has no kernel.
 *
 * What it provides:
 * @verbatim
 *   the generated list        the extern declarations, and the lists of the radices of each
 *                             kind (il_registry_<isa>.h)
 *   VFFT_IL_SYM(stem)         the stem with the suffix of this instruction set:
 *                             VFFT_IL_SYM(radix8_z_n1t_fwd) is radix8_z_n1t_fwd_avx512
 *   VFFT_IL_VW                the values in a vector (double: 4 at AVX2, 8 at AVX-512), for
 *                             arithmetic: the width of a record, the step of a loop
 *   VFFT_IL_TWREC,            the size of a twiddle record in values (2 x VW), and the
 *   VFFT_IL_TWPER             complex columns that a record of the pair serves (VW / 2), for
 *                             code that reads a table. The tables are built for each
 *                             instruction set: the AVX2 builders where they are used, the
 *                             AVX-512 builders in il/isa/avx512/vtw_avx512.h.
 *   VFFT_IL_T2CREC,           the record of the t2c kinds, the same for both instruction
 *   vfft_il_t2c_fill          sets (below)
 *   VFFT_ZTT_REGISTRY_H       the list of ZTURN-T to include (il/rank1/ztt.h)
 *   VFFT_ZCP_REGISTRY_H       the list of ZCP to include (il/rank1/zcp.h): defined only where the
 *                             kernels exist, AVX2, and AVX-512 in double precision
 *   VFFT_FCP_REGISTRY_H       the list of FCP to include (il/rank1/il_flatcp.h): the float library
 *                             has the kernels. Those of a 1D transform are in registers of 256 bits
 *                             for both instruction sets, those over columns in full registers
 *   VFFT_IL_AVX2_ONLY(stem)   a kernel that exists for AVX2 only: its name there, and 0 at
 *                             AVX-512, so that its lookup reports it absent. Not in use: the
 *                             kernels outside the generated lists exist for both.
 * @endverbatim
 */
#ifndef VFFT_IL_ISA_H
#define VFFT_IL_ISA_H

#include "build_isa.h"
#include "vfft_prec.h"

#if defined(VFFT_FLOAT)
/* The float library (vfftf.c): its lists. VFFT_IL_VW counts the floats in a vector (8 at
 * AVX2, 16 at AVX-512), so every record width and loop step below keeps its meaning. */
#if defined(VFFT_BUILD_ISA_AVX512)
#include "il_registry_avx512_f32.h"
#define VFFT_ZTT_REGISTRY_H "ztt_registry_avx512_f32.h"
#define VFFT_FCP_REGISTRY_H "fcp_registry_avx512_f32.h"
#define VFFT_IL_AVX2_ONLY(stem) 0
#if VFFT_IL_VW != 16
#error "il_registry_avx512_f32.h must define VFFT_IL_VW 16"
#endif
#else
#include "il_registry_avx2_f32.h"
#define VFFT_ZTT_REGISTRY_H "ztt_registry_avx2_f32.h"
#define VFFT_ZCP_REGISTRY_H "zcp_registry_avx2_f32.h"
#define VFFT_FCP_REGISTRY_H "fcp_registry_avx2_f32.h"
#define VFFT_IL_AVX2_ONLY(stem) stem##_avx2_f32
#if VFFT_IL_VW != 8
#error "il_registry_avx2_f32.h must define VFFT_IL_VW 8"
#endif
#endif
#elif defined(VFFT_BUILD_ISA_AVX512)
#include "il_registry_avx512.h"
#define VFFT_ZTT_REGISTRY_H "ztt_registry_avx512.h"
#define VFFT_ZCP_REGISTRY_H "zcp_registry_avx512.h"
#define VFFT_IL_AVX2_ONLY(stem) 0
#if VFFT_IL_VW != 8
#error "il_registry_avx512.h must define VFFT_IL_VW 8"
#endif
#else
#include "il_registry_avx2.h"
#define VFFT_ZTT_REGISTRY_H "ztt_registry_avx2.h"
#define VFFT_ZCP_REGISTRY_H "zcp_registry_avx2.h"
#define VFFT_IL_AVX2_ONLY(stem) stem##_avx2
#if VFFT_IL_VW != 4
#error "il_registry_avx2.h must define VFFT_IL_VW 4"
#endif
#endif

#define VFFT_IL_TWREC (2 * VFFT_IL_VW) //!< values in a twiddle record
#define VFFT_IL_TWPER (VFFT_IL_VW / 2) //!< complex columns for one record of the pair

/* The instruction set, apart from the number of lanes: 1 when the vectors of the build are
 * 512 bits. In double it equals VFFT_IL_VW == 8; in float the AVX2 build has 8 lanes too.
 * So a test about the registers or the instructions reads this, and a test about lanes (the
 * width of a record, the cut of columns, the conditions on a chain) reads VFFT_IL_VW. */
#if defined(VFFT_BUILD_ISA_AVX512)
#define VFFT_IL_ZMM 1
#else
#define VFFT_IL_ZMM 0
#endif

/* The record of the t2c kinds (t2c, t2cp, their blocked forms, and their backward kernels;
 * both instruction sets). Every lane of a t2c call shares the twiddle of its block and leg,
 * so the record is that twiddle once: [Re w, Im w], and the kernel broadcasts each half
 * where it uses it. A table holds R - 1 records for each block, block after block. The
 * record of block b and leg l is at (b (R - 1) + l - 1) x VFFT_IL_T2CREC, and holds
 * w = exp(-2 pi i (l Q mod L) / L), where Q = q(ctx, b) is the natural index of the block,
 * or b itself when q is NULL. conj = 1 gives the conjugate, for the backward tables. The
 * values come from vfft_cs2pi_exact. */
#include <stddef.h>
#include "tw_exact.h"

#define VFFT_IL_T2CREC 2 //!< values in a t2c record

//! Gives the natural index of block b.
typedef size_t (*vfft_il_t2c_q_fn)(const void *ctx, size_t b);

//! Returns the number of values of a t2c table.
static inline size_t vfft_il_t2c_doubles(size_t nb, int R)
{
    return nb * (size_t)(R - 1) * VFFT_IL_T2CREC;
}
//! Fills a t2c table: the note above describes the record.
static inline void vfft_il_t2c_fill(vfft_real *tw, size_t nb, int R, size_t L,
                                    vfft_il_t2c_q_fn q, const void *ctx, int conj)
{
    size_t b;
    int l;
    for (b = 0; b < nb; b++) {
        const size_t Q = q ? q(ctx, b) : b;
        for (l = 1; l < R; l++) {
            vfft_real *rec = tw + (b * (size_t)(R - 1) + (size_t)(l - 1)) * VFFT_IL_T2CREC;
            double c, s;
            vfft_cs2pi_exact((long long)((size_t)l * Q % L), (long long)L, &c, &s);
            rec[0] = c;
            rec[1] = conj ? s : -s;
        }
    }
}

/* The lanes of ZTURN-T: the columns that one vector of its plane holds, which its
 * conditions, its column cuts and its stage records follow. For every instruction set it
 * is VFFT_IL_VW. */
#ifndef VFFT_ZTT_VW
#define VFFT_ZTT_VW VFFT_IL_VW
#endif
#if VFFT_IL_VW >= 8            // the wide records: 4 complex values in a record at 8 lanes, 8 at 16 lanes
#include "avx512/vtw_avx512.h" // the builders of the wide twiddle tables
#endif

#endif // VFFT_IL_ISA_H
