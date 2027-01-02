/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file route_ids.h
 * @brief The numbers of the engines of a single 1D transform, for both layouts, and the
 *        kinds of the out-of-place rows of the split layout.
 *
 * These numbers are written into the stored rows. A row of kind 3, the row of a single 1D
 * transform, carries an engine of the split layout (VFFT_K1_SP_*) and an engine of the
 * interleaved layout (VFFT_K1_IL_*). The numbers are a file format: never renumber them.
 * They stand in a file of their own, so that a layout can name its engines without the plan
 * type of the split out-of-place transform.
 */
#ifndef VFFT_ROUTE_IDS_H
#define VFFT_ROUTE_IDS_H

/*!
 * @brief The engines of the split layout for a single 1D transform, as a row of kind 3
 *        stores them.
 *
 * They run out of place, in natural order. The backward transform is the forward one with
 * the real and the imaginary pointers exchanged.
 * @verbatim
 *   3P       0   first pass, a transpose pass, second pass
 *   2PA      1   first pass, then the second pass with the transpose in its loads
 *   2PB      2   first pass with the transpose in its stores, then the second pass
 *   TWL      3   2PA with its twiddles as one stream
 *   MONO     4   the whole transform in one generated kernel
 *   2PA_L3   5   2PA whose second pass loads the twiddles of the legs that are powers of
 *                two, and derives the others from them
 *   3P_L3    6   3P with that second pass
 *   CCOL     7   a column pass built from the column plan of the batch engine, then a tiled
 *                transpose that also undoes the digit reversal of that plan, then the
 *                second pass. The row carries the column chain. The only engine from
 *                N = 16384 on.
 * @endverbatim
 */
enum
{
    VFFT_K1_SP_3P = 0,
    VFFT_K1_SP_2PA = 1,
    VFFT_K1_SP_2PB = 2,
    VFFT_K1_SP_TWL = 3,
    VFFT_K1_SP_MONO = 4,
    VFFT_K1_SP_2PA_L3 = 5,
    VFFT_K1_SP_3P_L3 = 6,
    VFFT_K1_SP_CCOL = 7
};
/*!
 * @brief The engines of the interleaved layout for a single 1D transform, as a row of kind 3
 *        stores them. Each serves both directions.
 * @verbatim
 *   NONE      0    no interleaved engine for this length
 *   3P, 2P    1, 2 retired. The numbers stay reserved, because an old row may still carry
 *                  them: a create then tries the pair on the same two radices, and takes it
 *                  (2P_PURE) or has no engine (NONE). No execute runs them.
 *   MONO      3    the one-kernel transform
 *             4    retired; the table of names keeps a placeholder, so that the numbers
 *                  after it stand
 *   2P_PURE   5    the pair (il/rank1/il2p.h): two passes, interleaved from end to end
 *   CHAIN3    6    the three-stage chain (il/rank1/il2p.h): N = R2 x A x B, with odd factors
 *                  as kernel radices; natural order. The chain comes from the row.
 *   PRIME     7    the prime engine (il/rank1/il_prime.h): Rader or Bluestein, with an
 *                  interleaved inner plan; natural order
 *   FLAT      8    the flat chain (il/rank1/il_flatdit.h), for lengths with odd factors;
 *                  natural order, in place by construction. The chain and the forms of its
 *                  stages come from the row, and there is no default.
 *   ZTT       9    ZTURN-T (il/rank1/ztt.h): 16 to 262144 points; natural order, or
 *                  scrambled order with the plain schedule. The chain comes from the row,
 *                  and there is no default.
 *   FS        10   the four-step (il/rank1/k1_fourstep.h): the long transforms, as a 2D
 *                  transform with a twiddle between its two passes; both orders and both
 *                  placements. The split comes from the row.
 *   ZCP       11   ZTURN-T with conjugate-pair twiddles (il/rank1/zcp_plan.h): powers of two
 *                  from 8 to 16777216 points; natural order. The form, a function of its own,
 *                  a chain or two passes, comes from the row, and there is no default.
 *   FCP       12   the flat chain of the float library (il/rank1/il_flatcp.h): the lengths
 *                  from 3 to 16777216 points that have a chain (vfft_fcp_serves); natural
 *                  order. Powers of two are not among them, but in the build for AVX-512, which
 *                  has no ZCP, the estimate takes this engine for them. The chain comes from
 *                  the row, and there is no default.
 * @endverbatim
 */
enum
{
    VFFT_K1_IL_NONE = 0,
    VFFT_K1_IL_3P = 1,
    VFFT_K1_IL_2P = 2,
    VFFT_K1_IL_MONO = 3,
    VFFT_K1_IL_2P_PURE = 5,
    VFFT_K1_IL_CHAIN3 = 6,
    VFFT_K1_IL_PRIME = 7,
    VFFT_K1_IL_FLAT = 8,
    VFFT_K1_IL_ZTT = 9,
    VFFT_K1_IL_FS = 10,
    VFFT_K1_IL_ZCP = 11,
    VFFT_K1_IL_FCP = 12
};

/*!
 * @brief The kinds of the out-of-place rows of the split layout.
 * @verbatim
 *   LEAF, BAILEY2, MODEB   0, 1, 2   plan kinds of the batch transform; MODEB is the one
 *                          whose output is not in natural order (vfft_oop_kind_natural)
 *   BAILEY2V   3   a single transform in two passes. The first pass is one kernel call with
 *                  count = R1: column c is lane c, so the pass is vectorized. Then a
 *                  transpose in the registers, and the second pass. Natural order.
 *   ZSPLIT     4   exists in stored rows only: the row of a retired engine. An old store
 *                  may hold such rows, and a reader skips them.
 *   ZR2C       5   exists in stored rows only: the row of a real transform of the
 *                  interleaved layout. N is the real length, so the row never collides with
 *                  a complex row of the same N. It carries zr_kv, the measured choice of the
 *                  child plan, two bits for each transform and placement: 0 not measured (a
 *                  default applies), 1 the out-of-place interleaved child, 2 the in-place
 *                  child in natural order. zr_kv stands first after the kind in the line,
 *                  where a program that does not know kind 5 expects the time: such a
 *                  program writes it back as a number, and the choice survives.
 * @endverbatim
 */
typedef enum
{
    VFFT_OOP_KIND_LEAF = 0,
    VFFT_OOP_KIND_BAILEY2 = 1,
    VFFT_OOP_KIND_MODEB = 2,
    VFFT_OOP_KIND_BAILEY2V = 3,
    VFFT_OOP_KIND_ZSPLIT = 4,
    VFFT_OOP_KIND_ZR2C = 5
} vfft_oop_kind_t;

#endif // VFFT_ROUTE_IDS_H
