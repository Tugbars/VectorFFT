/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file zttr.h
 * @brief The real ZTURN-T: the real transform of an even N on the stages of ZTURN-T at
 *        M = N/2, with the fold of a real transform inside its last forward stage and its
 *        first backward stage.
 *
 * Why. zr2c runs a complex transform of M, and then a fold pass over all of its output
 * (il/real/zr2c.h). Here there is no fold pass, and no scratch plane out of place. R2C runs
 * in the half spectrum of the caller, as ZTURN-T runs in its destination. The middle stages
 * work on split blocks, without a shuffle. The fold, which is sums and products on split
 * lanes, is a part of the last stage. C2R is the mirror: the fold is a part of the first
 * stage, at its loads.
 *
 * The fold. x[N] is read as z[M] = x[2n] + i x[2n+1], and Z is the DFT of z. With
 * m = M - f:
 * @verbatim
 *   t1 = Zr[f] - Zr[m]      t2 = Zi[f] + Zi[m]
 *   xr = S t1 + C t2        xi = S t2 - C t1        S = 1/2 - 1/2 sin(2 pi f / N)
 *   X[f] = (Zr[m] + xr, xi - Zi[m])                 C = 1/2 cos(2 pi f / N)
 *   X[m] = (Zr[f] - xr, xi - Zi[f])
 * @endverbatim
 * It is the fold of il/real/zr2c.h. Its pair at f = 0 is Z[0] with itself: X[0] and X[M]
 * come out of the same lines, with imaginary parts that are exactly zero.
 *
 * The last forward stage. The last stage of ZTURN-T combines R runs of length L (M = R L):
 * for column b, the butterfly of radix R over the R legs, with the twiddles w_M^(r b),
 * gives Z[b + r L]. The mirror of f = r L + b is (R - 1 - r) L + (L - b): leg r pairs with
 * leg R - 1 - r, and column b with column L - b. One step k of the stage takes:
 * @verbatim
 *   the step columns    k .. k + VW - 1 of every leg: one whole block of each run
 *   the mirror columns  L - k .. L - k - VW + 1 of every leg. They lie across two blocks:
 *                       VW - 1 lanes of the block below, and one lane of the block of
 *                       the step before, which the kernel carries
 * @endverbatim
 * Each set goes through the butterfly, with twiddle records of its own. The fold then pairs
 * leg r of the step columns with leg R - 1 - r of the mirror columns, on split lanes. X[f]
 * is stored interleaved at its aligned place, and X[m] at the place of the mirror columns,
 * which is one column away from the blocks of the plane.
 * @verbatim
 *   column 0    its mirror is column 0 of the leg (R - r) mod R. The butterfly of a
 *               "column L", on column 0 of every input run with the twiddles w_M^(r L),
 *               gives exactly those values
 *   column L/2  the centre column is its own mirror, in leg R - 1 - r. It is computed
 *               before the loop, and stored after it: in place, the loop overwrites
 *               the block that holds its input, and reads the block where it goes
 * @endverbatim
 * In place (the stages in X), every other step reads the columns that it overwrites, and
 * lanes of blocks that it does not use. L is a multiple of 2 VW.
 *
 * Three forms of the stage exist. tlfhc is the one that plans use: the butterfly in two
 * passes, with the lanes in order. tlfh (one piece) and tlfhb (two passes, the lanes of
 * the step columns reversed) are the earlier forms, for 4 lanes only.
 *
 * The first backward stage (t0h) is described at its kernels, below.
 *
 * At 8 lanes (the AVX-512 build; the kernels are in il/real/zttr_avx512.h) the same method
 * runs on the blocks of 128 bytes of ZTURN-T, eight real parts and eight imaginary parts:
 * eight columns in a step, so L is a multiple of 16, and the first radix is 8, as ZTURN-T
 * requires there.
 *
 * The plan is given the chain and the tile width. The sweep of the create
 * (il/real/zrp_build.h) tries them, and the stack state of the kernels with them. The
 * threaded run is in il/real/zttr_mt.h.
 */
#ifndef VFFT_ZTTR_H
#define VFFT_ZTTR_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include "common/math/tw_exact.h" // cos and sin of 2 pi f / N, rounded once, for the tables of the fold

#include "ztt.h" // ZTURN-T: its plan, its stages and their tables
#include "common/math/pi.h"

/* The lanes of the kernels with the fold: the doubles of a vector of the build, 4 (AVX2) or
 * 8 (AVX-512). The count is read from the instruction set, and never from VFFT_IL_VW: the
 * float library compiles this file too, and there VFFT_IL_VW counts floats. The real engines
 * exist in double only: in the float library, vfft_zttr_create and vfft_zttr_chains give
 * no plan and no chain. */
#if defined(VFFT_BUILD_ISA_AVX512)
#define VFFT_ZTTR_VW 8
#else
#define VFFT_ZTTR_VW 4
#endif
#define VFFT_ZTTR_REC (2 * VFFT_ZTTR_VW) //!< the doubles of one twiddle record

//! The plan of the real ZTURN-T.
typedef struct {
    int N, M, R;           //!< N reals; M = N/2; R is the last radix
    long L;                //!< the run length of the last stage, M / R
    vfft_ztt_plan_t *zt;   //!< the plan of ZTURN-T at M: its stages and their tables
    double *twr;           //!< tlfh, tlfhb: the records of the step columns, lanes reversed
    double *twp;           //!< tlfh, tlfhb: the records of the mirror columns
    double *affS, *affC;   //!< tlfh, tlfhb: S and C of the fold, lanes reversed; M each
    double *twr3, *twp3;   //!< tlfhc: the records of the step and of the mirror columns
    double *affS3, *affC3; //!< tlfhc: S(f) and C(f) of the fold, by f; M each
    double *bS, *bC;       //!< t0h: sin and -cos of 2 pi n / N, each twice; 2M each
    /*! The form of the last forward stage. 2 is tlfhc, which the create sets. 1 (tlfhb) and
     *  0 (tlfh) are the earlier forms, for 4 lanes only; nothing in the library sets them. */
    int blocked;
    int stk;               //!< the stack state of the kernels, 0 to 3 (_zttr_call_aligned)
    //! The threaded form (il/real/zttr_mt.h): 0 serial, 1 blocks, 2 tiles; set for mt_t threads.
    int mt, mt_t;
    /*! N + 2 doubles, for a plan in place only (vfft_zttr_set_inplace): the stages run here,
     *  and the last one writes the array of the caller. */
    double *scratch;
} vfft_zttr_plan_t;

//! Frees the plan.
static inline void vfft_zttr_destroy(vfft_zttr_plan_t *p)
{
    if (!p) return;
    vfft_ztt_destroy(p->zt);
    vfft_aligned_free(p->twr);
    vfft_aligned_free(p->twp);
    vfft_aligned_free(p->affS);  //! affC is its second half
    vfft_aligned_free(p->twr3);
    vfft_aligned_free(p->twp3);
    vfft_aligned_free(p->affS3); //! affC3 is its second half
    vfft_aligned_free(p->bS);    //! bC is its second half
    vfft_aligned_free(p->scratch);
    free(p);
}

/*! For a plan in place: allocates the plane that the stages need beside the array of the
 *  caller. Returns 0 when memory runs out. */
static inline int vfft_zttr_set_inplace(vfft_zttr_plan_t *p)
{
    if (p->scratch) return 1;
    p->scratch = (double *)vfft_aligned_alloc((size_t)(p->N + 2) * sizeof(double));
    return p->scratch != NULL;
}

#define VFFT_ZTTR_MAX_CHAINS 256 //!< the most chains that vfft_zttr_chains lists
//! Lists the chains of what is left, rem, from stage pos on: middle radices, then 4 or 8.
static inline void _zttr_chains_rec(int rem, int pos, int ch[8], int out[][8], int *nfs, int cap, int *n)
{
    static const int mids[7] = { 4, 8, 3, 5, 7, 9, 15 };
    if (*n >= cap) return;
    //! What is left is a last radix: the chain is complete.
    if (rem == 4 || rem == 8)
    {
        ch[pos] = rem;
        memcpy(out[*n], ch, sizeof(int) * (size_t)(pos + 1));
        nfs[*n] = pos + 1;
        (*n)++;
    }
    if (pos >= 6) return;
    for (int i = 0; i < 7 && *n < cap; i++)
        if (rem % mids[i] == 0 && rem / mids[i] >= 4)
        {
            ch[pos] = mids[i];
            _zttr_chains_rec(rem / mids[i], pos + 1, ch, out, nfs, cap, n);
        }
}
/*! Lists every chain of the real ZTURN-T for m = N/2, and returns the count. The first and
 *  the last radix are 4 or 8: the two kernels with the fold exist for those. The middle
 *  radices are those of ZTURN-T: 4, 8, 3, 5, 7, 9 and 15. A chain has 2 to 7 stages, and a
 *  first stage whose columns come in whole vectors. These are the candidates of the sweep
 *  of the create (il/real/zrp_build.h). What can be built is decided by the create of
 *  ZTURN-T (a run that is not whole blocks, a power of two without its generated function)
 *  and, for the run length of the last stage, by vfft_zttr_create. */
static inline int vfft_zttr_chains(int m, int out[][8], int *nfs, int cap)
{
    int n = 0, ch[8];
    if (sizeof(vfft_real) != sizeof(double)) return 0; //! the float library: no real ZTURN-T
    //! As in ZTURN-T: at 8 lanes the first radix is 8, and the columns come in whole vectors.
    for (int r0 = 4; r0 <= 8 && n < cap; r0 += 4)
    {
        if (m % r0 || r0 % VFFT_ZTTR_VW || (m / r0) % VFFT_ZTTR_VW) continue;
        ch[0] = r0;
        _zttr_chains_rec(m / r0, 1, ch, out, nfs, cap, &n);
    }
    return n;
}

/*! Fills one set of twiddle records of the last stage, for the columns b[0 .. VW) and the legs
 *  1 .. R - 1: for each lane, the cosine and then minus the sine of w_M^(r b). It is the
 *  layout of the stages of ZTURN-T (_ztt_fill_stage in il/rank1/ztt.h). */
static inline void _zttr_records(double *rec, int R, long M, const long b[VFFT_ZTTR_VW])
{
    for (int r = 1; r < R; r++)
        for (int lane = 0; lane < VFFT_ZTTR_VW; lane++)
        {
            long pw = ((long)r * b[lane]) % M;
            double c, sn;
            if (2 * pw > M) pw -= M;
            vfft_cs2pi_exact((long long)pw, (long long)M, &c, &sn);
            rec[(r - 1) * VFFT_ZTTR_REC + lane] = c;
            rec[(r - 1) * VFFT_ZTTR_REC + VFFT_ZTTR_VW + lane] = -sn;
        }
}

/*! Creates the plan for a chain and a tile width (0: no tiles). Returns NULL when N is odd or
 *  below 64, when ZTURN-T has no plan for the chain or the tile, when the last radix is not
 *  4 or 8, when the run of the last stage is not a multiple of two vectors, and when the
 *  allocation of a table fails. */
static inline vfft_zttr_plan_t *vfft_zttr_create(int N, const int *chain, int nf, size_t tile)
{
    /* The lanes. The kernels with the fold are written by hand for the lane count of the
     * build: 4 lanes on blocks of 64 bytes (four real parts and four imaginary parts; this
     * file), and 8 lanes on blocks of 128 bytes (il/real/zttr_avx512.h). A step of the last
     * stage takes VW columns of half a run, so L is a multiple of 2 VW. The conditions on
     * the first stage are those of ZTURN-T, whose create is called below: at 8 lanes the
     * first radix is 8. The kernels of 8 lanes are tlfhc and t0h. The tables with reversed
     * lanes, of the two earlier forms of the last stage, exist for 4 lanes only. */
    if (sizeof(vfft_real) != sizeof(double)) return NULL; //! not in the float library
    if (N < 64 || (N & 1)) return NULL;
    const int M = N / 2;
    vfft_ztt_plan_t *zt = vfft_ztt_create_chain(M, chain, nf);
    if (!zt) return NULL;
    if (tile && !vfft_ztt_set_tile(zt, tile)) { vfft_ztt_destroy(zt); return NULL; }
    const int R = chain[nf - 1];
    const long L = zt->L[nf - 1];
    if ((R != 4 && R != 8) || L < 2 * VFFT_ZTTR_VW || (L % (2 * VFFT_ZTTR_VW))) { vfft_ztt_destroy(zt); return NULL; }
    vfft_zttr_plan_t *p = (vfft_zttr_plan_t *)calloc(1, sizeof *p);
    if (!p) { vfft_ztt_destroy(zt); return NULL; }
    p->N = N; p->M = M; p->R = R; p->L = L; p->zt = zt;
    p->blocked = 2;                             //! tlfhc, at the stack state 3
    p->stk = 3;
    const long nq = L / (2 * VFFT_ZTTR_VW) + 1; //! the steps k = 0, VW, .., L/2
    const size_t recs = (size_t)nq * (size_t)(R - 1) * (size_t)VFFT_ZTTR_REC;
#if VFFT_ZTTR_VW == 4
    p->twr = (double *)vfft_aligned_alloc(recs * sizeof(double));
    p->twp = (double *)vfft_aligned_alloc(recs * sizeof(double));
    p->affS = (double *)vfft_aligned_alloc(2u * (size_t)M * sizeof(double));
    if (!p->twr || !p->twp || !p->affS) { vfft_zttr_destroy(p); return NULL; }
    p->affC = p->affS + M;
#endif
    p->twr3 = (double *)vfft_aligned_alloc(recs * sizeof(double));
    p->twp3 = (double *)vfft_aligned_alloc(recs * sizeof(double));
    p->affS3 = (double *)vfft_aligned_alloc(2u * (size_t)M * sizeof(double));
    if (!p->twr3 || !p->twp3 || !p->affS3) { vfft_zttr_destroy(p); return NULL; }
    p->affC3 = p->affS3 + M;
    p->bS = (double *)vfft_aligned_alloc(4u * (size_t)M * sizeof(double));
    if (!p->bS) { vfft_zttr_destroy(p); return NULL; }
    p->bC = p->bS + 2 * (size_t)M;
    /* cos and sin of 2 pi f / N, computed once for the three tables below and rounded once
     * (common/math/tw_exact.h). The last table reads up to f0 + 3, so the values run to
     * the next multiple of four. */
    const long Mc = (M + 3) / 4 * 4;
    double *tc = (double *)malloc(2 * (size_t)Mc * sizeof(double)), *ts = tc ? tc + Mc : NULL;
    if (!tc) { vfft_zttr_destroy(p); return NULL; }
    vfft_cs2pi_table(N, Mc, tc, ts);
    for (long n = 0; n < M; n++)
    {
        p->bS[2 * n] = p->bS[2 * n + 1] = ts[n];
        p->bC[2 * n] = p->bC[2 * n + 1] = -tc[n];
    }
    for (long q = 0; q < nq; q++)
    {
        const size_t at = (size_t)q * (size_t)(R - 1) * (size_t)VFFT_ZTTR_REC;
        const long k = VFFT_ZTTR_VW * q;
        long b[VFFT_ZTTR_VW];
#if VFFT_ZTTR_VW == 4
        for (int i = 0; i < 4; i++) b[i] = k + 3 - i;           //! the step columns, reversed
        _zttr_records(p->twr + at, R, M, b);
        for (int i = 0; i < 4; i++) b[i] = (L - k - 3 + i) % M; //! the mirror columns
        _zttr_records(p->twp + at, R, M, b);
#endif
        for (int i = 0; i < VFFT_ZTTR_VW; i++) b[i] = k + i;    //! tlfhc: the step columns in order
        _zttr_records(p->twr3 + at, R, M, b);
        //! tlfhc: the mirror columns, from L - k down. Column L keeps the twiddle w_M^(r L).
        for (int i = 0; i < VFFT_ZTTR_VW; i++) b[i] = L - k - i;
        _zttr_records(p->twp3 + at, R, M, b);
    }
    for (long f = 0; f < M; f++)
    {
        p->affS3[f] = 0.5 - 0.5 * ts[f];
        p->affC3[f] = 0.5 * tc[f];
    }
#if VFFT_ZTTR_VW == 4
    //! The earlier forms: lane i holds S and C at f = f0 + 3 - i, four reversed values.
    for (long f0 = 0; f0 < M; f0 += 4)
        for (int i = 0; i < 4; i++)
        {
            const long f = f0 + 3 - i;
            p->affS[f0 + i] = 0.5 - 0.5 * ts[f];
            p->affC[f0 + i] = 0.5 * tc[f];
        }
#endif
    free(tc);
    return p;
}

/* The butterflies of radix R on split vectors, copied from the generated bodies of the tlf
 * kernels (codelets/zil/avx2/ztt). The legs 1 .. R - 1 are multiplied by the twiddles of the
 * record set tw (for each leg: four cosines, and then four sines), and then the butterfly
 * runs. The outputs are in (orr, oi), by leg. */
#define ZTTR_UNROLL _Pragma("GCC unroll 8") //!< unrolls a loop over the legs whole
#if defined(__AVX2__)
#if VFFT_ZTTR_VW == 4 // 4 lanes: the butterflies, and the two earlier forms of the last stage
//! The butterfly of radix 4.
static inline __attribute__((always_inline)) void _zttr_comb4(
    const __m256d *lr, const __m256d *li, const double *tw, __m256d *orr, __m256d *oi)
{
    const __m256d t1 = _mm256_loadu_pd(tw + 16), t3 = _mm256_loadu_pd(tw + 20);
    const __m256d t4 = _mm256_fnmadd_pd(li[3], t3, _mm256_mul_pd(lr[3], t1));
    const __m256d t5 = _mm256_fmadd_pd(lr[3], t3, _mm256_mul_pd(li[3], t1));
    const __m256d t10 = _mm256_loadu_pd(tw + 0), t12 = _mm256_loadu_pd(tw + 4);
    const __m256d t13 = _mm256_fnmadd_pd(li[1], t12, _mm256_mul_pd(lr[1], t10));
    const __m256d t14 = _mm256_fmadd_pd(lr[1], t12, _mm256_mul_pd(li[1], t10));
    const __m256d t16 = _mm256_sub_pd(t14, t5);
    const __m256d t18 = _mm256_sub_pd(t13, t4);
    const __m256d t35 = _mm256_add_pd(t5, t14);
    const __m256d t36 = _mm256_add_pd(t4, t13);
    const __m256d t22 = _mm256_loadu_pd(tw + 8), t24 = _mm256_loadu_pd(tw + 12);
    const __m256d t25 = _mm256_fnmadd_pd(li[2], t24, _mm256_mul_pd(lr[2], t22));
    const __m256d t26 = _mm256_fmadd_pd(lr[2], t24, _mm256_mul_pd(li[2], t22));
    const __m256d t32 = _mm256_sub_pd(lr[0], t25);
    const __m256d t39 = _mm256_add_pd(t25, lr[0]);
    const __m256d t30 = _mm256_sub_pd(li[0], t26);
    const __m256d t38 = _mm256_add_pd(t26, li[0]);
    orr[0] = _mm256_add_pd(t36, t39); oi[0] = _mm256_add_pd(t35, t38);
    orr[1] = _mm256_add_pd(t16, t32); oi[1] = _mm256_sub_pd(t30, t18);
    orr[2] = _mm256_sub_pd(t39, t36); oi[2] = _mm256_sub_pd(t38, t35);
    orr[3] = _mm256_sub_pd(t32, t16); oi[3] = _mm256_add_pd(t18, t30);
}

//! The butterfly of radix 8.
static inline __attribute__((always_inline)) void _zttr_comb8(
    const __m256d *lr, const __m256d *li, const double *tw, __m256d *orr, __m256d *oi)
{
    const __m256d t40 = _mm256_set1_pd(0.70710678118654757);
    const __m256d t1 = _mm256_loadu_pd(tw + 48), t3 = _mm256_loadu_pd(tw + 52);
    const __m256d t4 = _mm256_fnmadd_pd(li[7], t3, _mm256_mul_pd(lr[7], t1));
    const __m256d t5 = _mm256_fmadd_pd(lr[7], t3, _mm256_mul_pd(li[7], t1));
    const __m256d t10 = _mm256_loadu_pd(tw + 16), t12 = _mm256_loadu_pd(tw + 20);
    const __m256d t13 = _mm256_fnmadd_pd(li[3], t12, _mm256_mul_pd(lr[3], t10));
    const __m256d t14 = _mm256_fmadd_pd(lr[3], t12, _mm256_mul_pd(li[3], t10));
    const __m256d t16 = _mm256_sub_pd(t14, t5);
    const __m256d t18 = _mm256_sub_pd(t13, t4);
    const __m256d t81 = _mm256_add_pd(t5, t14);
    const __m256d t82 = _mm256_add_pd(t4, t13);
    const __m256d t22 = _mm256_loadu_pd(tw + 32), t24 = _mm256_loadu_pd(tw + 36);
    const __m256d t25 = _mm256_fnmadd_pd(li[5], t24, _mm256_mul_pd(lr[5], t22));
    const __m256d t26 = _mm256_fmadd_pd(lr[5], t24, _mm256_mul_pd(li[5], t22));
    const __m256d t29 = _mm256_loadu_pd(tw + 0), t31 = _mm256_loadu_pd(tw + 4);
    const __m256d t32 = _mm256_fnmadd_pd(li[1], t31, _mm256_mul_pd(lr[1], t29));
    const __m256d t33 = _mm256_fmadd_pd(lr[1], t31, _mm256_mul_pd(li[1], t29));
    const __m256d t34 = _mm256_sub_pd(t33, t26);
    const __m256d t36 = _mm256_sub_pd(t32, t25);
    const __m256d t84 = _mm256_add_pd(t26, t33);
    const __m256d t85 = _mm256_add_pd(t25, t32);
    const __m256d t37 = _mm256_add_pd(t18, t34);
    const __m256d t38 = _mm256_sub_pd(t36, t16);
    const __m256d t101 = _mm256_sub_pd(t34, t18);
    const __m256d t103 = _mm256_add_pd(t16, t36);
    const __m256d t86 = _mm256_sub_pd(t84, t81);
    const __m256d t88 = _mm256_sub_pd(t85, t82);
    const __m256d t115 = _mm256_add_pd(t81, t84);
    const __m256d t116 = _mm256_add_pd(t82, t85);
    const __m256d t39 = _mm256_sub_pd(t38, t37);
    const __m256d t44 = _mm256_add_pd(t37, t38);
    const __m256d t104 = _mm256_add_pd(t101, t103);
    const __m256d t107 = _mm256_sub_pd(t101, t103);
    const __m256d t48 = _mm256_loadu_pd(tw + 40), t50 = _mm256_loadu_pd(tw + 44);
    const __m256d t51 = _mm256_fnmadd_pd(li[6], t50, _mm256_mul_pd(lr[6], t48));
    const __m256d t52 = _mm256_fmadd_pd(lr[6], t50, _mm256_mul_pd(li[6], t48));
    const __m256d t55 = _mm256_loadu_pd(tw + 8), t57 = _mm256_loadu_pd(tw + 12);
    const __m256d t58 = _mm256_fnmadd_pd(li[2], t57, _mm256_mul_pd(lr[2], t55));
    const __m256d t59 = _mm256_fmadd_pd(lr[2], t57, _mm256_mul_pd(li[2], t55));
    const __m256d t60 = _mm256_sub_pd(t59, t52);
    const __m256d t62 = _mm256_sub_pd(t58, t51);
    const __m256d t91 = _mm256_add_pd(t52, t59);
    const __m256d t92 = _mm256_add_pd(t51, t58);
    const __m256d t66 = _mm256_loadu_pd(tw + 24), t68 = _mm256_loadu_pd(tw + 28);
    const __m256d t69 = _mm256_fnmadd_pd(li[4], t68, _mm256_mul_pd(lr[4], t66));
    const __m256d t70 = _mm256_fmadd_pd(lr[4], t68, _mm256_mul_pd(li[4], t66));
    const __m256d t76 = _mm256_sub_pd(lr[0], t69);
    const __m256d t95 = _mm256_add_pd(t69, lr[0]);
    const __m256d t78 = _mm256_sub_pd(t76, t60);
    const __m256d t131 = _mm256_fmadd_pd(t39, t40, t78);
    const __m256d t135 = _mm256_fnmadd_pd(t39, t40, t78);
    const __m256d t98 = _mm256_sub_pd(t95, t92);
    const __m256d t99 = _mm256_sub_pd(t98, t86);
    const __m256d t125 = _mm256_add_pd(t86, t98);
    const __m256d t111 = _mm256_add_pd(t60, t76);
    const __m256d t133 = _mm256_fnmadd_pd(t40, t104, t111);
    const __m256d t137 = _mm256_fmadd_pd(t40, t104, t111);
    const __m256d t119 = _mm256_add_pd(t92, t95);
    const __m256d t120 = _mm256_sub_pd(t119, t116);
    const __m256d t129 = _mm256_add_pd(t116, t119);
    const __m256d t74 = _mm256_sub_pd(li[0], t70);
    const __m256d t94 = _mm256_add_pd(t70, li[0]);
    const __m256d t77 = _mm256_add_pd(t62, t74);
    const __m256d t132 = _mm256_fmadd_pd(t40, t44, t77);
    const __m256d t136 = _mm256_fnmadd_pd(t40, t44, t77);
    const __m256d t96 = _mm256_sub_pd(t94, t91);
    const __m256d t100 = _mm256_add_pd(t88, t96);
    const __m256d t126 = _mm256_sub_pd(t96, t88);
    const __m256d t110 = _mm256_sub_pd(t74, t62);
    const __m256d t134 = _mm256_fnmadd_pd(t40, t107, t110);
    const __m256d t138 = _mm256_fmadd_pd(t40, t107, t110);
    const __m256d t118 = _mm256_add_pd(t91, t94);
    const __m256d t122 = _mm256_sub_pd(t118, t115);
    const __m256d t130 = _mm256_add_pd(t115, t118);
    orr[0] = t129; oi[0] = t130;
    orr[1] = t137; oi[1] = t138;
    orr[2] = t125; oi[2] = t126;
    orr[3] = t135; oi[3] = t136;
    orr[4] = t120; oi[4] = t122;
    orr[5] = t133; oi[5] = t134;
    orr[6] = t99;  oi[6] = t100;
    orr[7] = t131; oi[7] = t132;
}

/* The last forward stage in one piece (tlfh; form 0, 4 lanes). It goes from the plane W (the
 * R runs of L complex values of the last stage, in split blocks of 64 bytes) to the half
 * spectrum X[0 .. M]. W may be X itself, when the stages run in the destination. There is
 * one body for each radix: R is a constant inside the macro, so every loop over the legs
 * unrolls, and the vectors stay in registers. The butterfly of the mirror columns is kept
 * on the stack (PW, which stays in the L1 cache), and the fold reads it leg by leg, against
 * the butterfly of the step columns, which is in registers.
 *
 * A step k takes the columns k .. k + 3 with their lanes reversed (lane i is column
 * k + 3 - i), and the mirror columns L - k - 3 .. L - k in order: three lanes of the block
 * at L - k - 4, and one lane of the block of the step before. Column 0 pairs with column 0
 * of the leg (R - r) mod R: at k = 0, lane 3 of every mirror leg is taken from the
 * butterfly of the step columns. The centre column is lane 3 of the step k = L/2. */
#define ZTTR_TLFH_BODY(RR, COMB)                                                                       \
static inline void _zttr_tlfh##RR(const vfft_zttr_plan_t *p, const double *W, double *X)                 \
{                                                                                                         \
    enum { R = RR };                                                                                      \
    const long L = p->L;                                                                                  \
    const double *affS = p->affS, *affC = p->affC;                                                        \
    double cen[2 * R];                                                                                    \
    double PW[4 * R * 4] __attribute__((aligned(64))); /* for each mirror leg: four real parts, four imaginary parts */ \
    __m256d cr[R], ci[R];                                                                                 \
    { /* the centre column first (lane 3 of the step k = L/2); it is stored last */                       \
        const double *twr = p->twr + (size_t)(L / 8) * (size_t)(R - 1) * 8u;                              \
        __m256d pr[R], pi[R], Pr[R], Pi[R];                                                               \
        ZTTR_UNROLL for (int r = 0; r < R; r++)                                                           \
        {                                                                                                 \
            const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)(L / 2));                          \
            pr[r] = _mm256_permute4x64_pd(_mm256_loadu_pd(a), 0x1B);                                      \
            pi[r] = _mm256_permute4x64_pd(_mm256_loadu_pd(a + 4), 0x1B);                                  \
        }                                                                                                 \
        COMB(pr, pi, twr, Pr, Pi);                                                                        \
        ZTTR_UNROLL for (int r = 0; r < R; r++)                                                           \
        {                                                                                                 \
            const int rp = R - 1 - r;                                                                     \
            const size_t f0 = (size_t)r * (size_t)L + (size_t)(L / 2);                                    \
            const double S = affS[f0 + 3], C = affC[f0 + 3];                                              \
            const __m128d ah = _mm256_extractf128_pd(Pr[r], 1), aih = _mm256_extractf128_pd(Pi[r], 1);    \
            const __m128d bh = _mm256_extractf128_pd(Pr[rp], 1), bih = _mm256_extractf128_pd(Pi[rp], 1);  \
            const double Ar = _mm_cvtsd_f64(_mm_unpackhi_pd(ah, ah)), Ai = _mm_cvtsd_f64(_mm_unpackhi_pd(aih, aih)); \
            const double Br = _mm_cvtsd_f64(_mm_unpackhi_pd(bh, bh)), Bi = _mm_cvtsd_f64(_mm_unpackhi_pd(bih, bih)); \
            const double t1 = Ar - Br, t2 = Ai + Bi;                                                      \
            const double xr = S * t1 + C * t2, xi = S * t2 - C * t1;                                      \
            cen[2 * r] = Br + xr;                                                                         \
            cen[2 * r + 1] = xi - Bi;                                                                     \
        }                                                                                                 \
    }                                                                                                     \
    for (long k = 0; k < L / 2; k += 4)                                                                   \
    {                                                                                                     \
        const long q = k / 4;                                                                             \
        const double *twr = p->twr + (size_t)q * (size_t)(R - 1) * 8u;                                    \
        const double *twp = p->twp + (size_t)q * (size_t)(R - 1) * 8u;                                    \
        { /* the mirror columns L-k-3 .. L-k: the lanes 1 to 3 of block A, and lane 0 of the              \
           * carried block; their butterfly is kept on the stack */                                       \
            __m256d wr[R], wi[R], Wr[R], Wi[R];                                                           \
            ZTTR_UNROLL for (int r = 0; r < R; r++)                                                       \
            {                                                                                             \
                const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)(L - k - 4));                  \
                const __m256d ar = _mm256_loadu_pd(a), ai = _mm256_loadu_pd(a + 4);                       \
                const __m256d br = k ? cr[r] : _mm256_setzero_pd(), bi = k ? ci[r] : _mm256_setzero_pd(); \
                const __m256d ur = _mm256_permute2f128_pd(ar, br, 0x21), ui = _mm256_permute2f128_pd(ai, bi, 0x21); \
                wr[r] = _mm256_shuffle_pd(ar, ur, 0x5);                                                   \
                wi[r] = _mm256_shuffle_pd(ai, ui, 0x5);                                                   \
                cr[r] = ar; ci[r] = ai;                                                                   \
            }                                                                                             \
            COMB(wr, wi, twp, Wr, Wi);                                                                    \
            ZTTR_UNROLL for (int r = 0; r < R; r++)                                                       \
            {                                                                                             \
                _mm256_store_pd(PW + 8 * r, Wr[r]);                                                       \
                _mm256_store_pd(PW + 8 * r + 4, Wi[r]);                                                   \
            }                                                                                             \
        }                                                                                                 \
        { /* the step columns, lanes reversed (lane i is column k+3-i), in registers */                   \
            __m256d pr[R], pi[R], Pr[R], Pi[R];                                                           \
            ZTTR_UNROLL for (int r = 0; r < R; r++)                                                       \
            {                                                                                             \
                const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)k);                            \
                pr[r] = _mm256_permute4x64_pd(_mm256_loadu_pd(a), 0x1B);                                  \
                pi[r] = _mm256_permute4x64_pd(_mm256_loadu_pd(a + 4), 0x1B);                              \
            }                                                                                             \
            COMB(pr, pi, twr, Pr, Pi);                                                                    \
            if (k == 0)                                                                                   \
                /* column 0 pairs with column 0 of leg R-r: lane 3 of this butterfly, at that leg */      \
                ZTTR_UNROLL for (int r = 0; r < R; r++)                                                   \
                {                                                                                         \
                    const int src = (R - r) % R, rp = R - 1 - r;                                          \
                    _mm256_store_pd(PW + 8 * rp, _mm256_blend_pd(_mm256_load_pd(PW + 8 * rp), Pr[src], 0x8));       \
                    _mm256_store_pd(PW + 8 * rp + 4, _mm256_blend_pd(_mm256_load_pd(PW + 8 * rp + 4), Pi[src], 0x8)); \
                }                                                                                         \
            ZTTR_UNROLL for (int r = 0; r < R; r++)                                                       \
            {                                                                                             \
                const int rp = R - 1 - r;                                                                 \
                const size_t f0 = (size_t)r * (size_t)L + (size_t)k;                                      \
                const __m256d S = _mm256_loadu_pd(affS + f0), C = _mm256_loadu_pd(affC + f0);             \
                const __m256d Ar = Pr[r], Ai = Pi[r];                                                     \
                const __m256d Br = _mm256_load_pd(PW + 8 * rp), Bi = _mm256_load_pd(PW + 8 * rp + 4);     \
                const __m256d t1 = _mm256_sub_pd(Ar, Br), t2 = _mm256_add_pd(Ai, Bi);                     \
                const __m256d xr = _mm256_fmadd_pd(S, t1, _mm256_mul_pd(C, t2));                          \
                const __m256d xi = _mm256_fmsub_pd(S, t2, _mm256_mul_pd(C, t1));                          \
                const __m256d Xfr = _mm256_add_pd(Br, xr), Xfi = _mm256_sub_pd(xi, Bi);                   \
                const __m256d Xmr = _mm256_sub_pd(Ar, xr), Xmi = _mm256_sub_pd(xi, Ai);                   \
                double *of = X + 2 * f0;                                                                  \
                double *om = X + 2 * ((size_t)rp * (size_t)L + (size_t)(L - k - 3));                      \
                const __m256d fr = _mm256_permute4x64_pd(Xfr, 0x27), fi = _mm256_permute4x64_pd(Xfi, 0x27); \
                _mm256_storeu_pd(of, _mm256_unpacklo_pd(fr, fi));                                         \
                _mm256_storeu_pd(of + 4, _mm256_unpackhi_pd(fr, fi));                                     \
                const __m256d mr = _mm256_permute4x64_pd(Xmr, 0xD8), mi = _mm256_permute4x64_pd(Xmi, 0xD8); \
                _mm256_storeu_pd(om, _mm256_unpacklo_pd(mr, mi));                                         \
                _mm256_storeu_pd(om + 4, _mm256_unpackhi_pd(mr, mi));                                     \
            }                                                                                             \
        }                                                                                                 \
    }                                                                                                     \
    ZTTR_UNROLL for (int r = 0; r < R; r++)                                                               \
    {                                                                                                     \
        double *o = X + 2 * ((size_t)r * (size_t)L + (size_t)(L / 2));                                    \
        o[0] = cen[2 * r];                                                                                \
        o[1] = cen[2 * r + 1];                                                                            \
    }                                                                                                     \
}
ZTTR_TLFH_BODY(4, _zttr_comb4)
ZTTR_TLFH_BODY(8, _zttr_comb8)
#undef ZTTR_TLFH_BODY

/* The last forward stage in two passes (tlfhb; form 1, 4 lanes), as the generated kernels of
 * a large radix are written:
 *
 *   pass 1  the legs of the step columns and of the mirror columns are multiplied by their
 *           twiddles. The half transforms of the even legs and of the odd legs (of 2
 *           points at R = 4, of 4 points at R = 8) are kept on the stack as E[m] and O[m],
 *           for each set of columns (SP and SW, which stay in the L1 cache)
 *   pass 2  for m = 0 .. R/2 - 1: P[m] = E[m] + W_R^m O[m] and P[m + R/2] = E[m] - W_R^m O[m]
 *           of the step columns, and the same of the pair mp = R/2 - 1 - m of the mirror
 *           columns. The two mirror legs (mp, mp + R/2) are (R - 1 - (m + R/2), R - 1 - m):
 *           the mirrors of the two legs of the step. Then the two folds, and their
 *           stores. About twelve vectors are live
 *   k = 0   lane 3 of the mirror leg R - 1 - r has to be lane 3 of the leg (R - r) mod R
 *           of the step columns: column 0 pairs across the legs. Those R values come
 *           from a pass over the pairs of the step columns before pass 2 (z0), and are
 *           blended in
 */

//! Multiplies a split vector by the twiddles of one record: for each lane, cos and then -sin.
static inline __attribute__((always_inline)) void _zttr_twl(
    const __m256d xr, const __m256d xi, const double *rec, __m256d *yr, __m256d *yi)
{
    const __m256d c = _mm256_loadu_pd(rec), sn = _mm256_loadu_pd(rec + 4);
    *yr = _mm256_fnmadd_pd(xi, sn, _mm256_mul_pd(xr, c));
    *yi = _mm256_fmadd_pd(xr, sn, _mm256_mul_pd(xi, c));
}
/*! The DFT of four points (a0, a1, a2, a3) on split vectors: X0 = (a0 + a2) + (a1 + a3),
 *  X2 = (a0 + a2) - (a1 + a3), X1 = (a0 - a2) - i (a1 - a3), X3 = (a0 - a2) + i (a1 - a3). */
static inline __attribute__((always_inline)) void _zttr_dft4(
    const __m256d *ar, const __m256d *ai, __m256d *xr, __m256d *xi)
{
    const __m256d s02r = _mm256_add_pd(ar[0], ar[2]), s02i = _mm256_add_pd(ai[0], ai[2]);
    const __m256d d02r = _mm256_sub_pd(ar[0], ar[2]), d02i = _mm256_sub_pd(ai[0], ai[2]);
    const __m256d s13r = _mm256_add_pd(ar[1], ar[3]), s13i = _mm256_add_pd(ai[1], ai[3]);
    const __m256d d13r = _mm256_sub_pd(ar[1], ar[3]), d13i = _mm256_sub_pd(ai[1], ai[3]);
    xr[0] = _mm256_add_pd(s02r, s13r); xi[0] = _mm256_add_pd(s02i, s13i);
    xr[2] = _mm256_sub_pd(s02r, s13r); xi[2] = _mm256_sub_pd(s02i, s13i);
    xr[1] = _mm256_add_pd(d02r, d13i); xi[1] = _mm256_sub_pd(d02i, d13r);
    xr[3] = _mm256_sub_pd(d02r, d13i); xi[3] = _mm256_add_pd(d02i, d13r);
}
//! Multiplies (orr + i oi) by W_R^m, for R = 4 or 8 and m < R/2, on split vectors.
static inline __attribute__((always_inline)) void _zttr_wm(
    const int R, const int m, const __m256d orr, const __m256d oi, __m256d *tr, __m256d *ti)
{
    const __m256d h = _mm256_set1_pd(0.70710678118654757);
    if (m == 0) { *tr = orr; *ti = oi; return; }
    //! m = R/4: times -i.
    if (R == 4 || m == 2) { *tr = oi; *ti = _mm256_sub_pd(_mm256_setzero_pd(), orr); return; }
    if (m == 1) { *tr = _mm256_mul_pd(_mm256_add_pd(orr, oi), h); *ti = _mm256_mul_pd(_mm256_sub_pd(oi, orr), h); return; }
    //! m = 3: times (-1 - i) / sqrt 2.
    *tr = _mm256_mul_pd(_mm256_sub_pd(oi, orr), h);
    *ti = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), _mm256_add_pd(orr, oi)), h);
}
#define ZTTR_TLFHB_BODY(RR)                                                                               \
static __attribute__((noinline)) void _zttr_tlfhb##RR(const vfft_zttr_plan_t *p, const double *W, double *X) \
{                                                                                                         \
    enum { R = RR, H = RR / 2 };                                                                          \
    const long L = p->L;                                                                                  \
    const double *affS = p->affS, *affC = p->affC;                                                        \
    double cen[2 * R];                                                                                    \
    /* what is kept on the stack (for each set of columns: E[m] and then O[m], real and       \
     * imaginary parts, 8 doubles each) and the carried blocks (block A of every leg, in      \
     * split form) are in a region that is aligned by hand. GCC on Windows never realigns     \
     * a frame, so a local that asks for 64 bytes stands on a slot of 16, and half of its     \
     * loads and stores would split cache lines, by the stack pointer of the caller */        \
    double raw[40 * R + 8];                                                                               \
    double *const SP = (double *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);                              \
    double *const SW = SP + 16 * R;                                                                       \
    double *const CR = SW + 16 * R;                                                                       \
    double z0[2 * R];                                                                                     \
    { /* the centre column: the butterfly in one piece of the step k = L/2, lane 3 */                     \
        const double *twr = p->twr + (size_t)(L / 8) * (size_t)(R - 1) * 8u;                              \
        __m256d pr[R], pi[R], Pr[R], Pi[R];                                                               \
        ZTTR_UNROLL for (int r = 0; r < R; r++)                                                           \
        {                                                                                                 \
            const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)(L / 2));                          \
            pr[r] = _mm256_permute4x64_pd(_mm256_loadu_pd(a), 0x1B);                                      \
            pi[r] = _mm256_permute4x64_pd(_mm256_loadu_pd(a + 4), 0x1B);                                  \
        }                                                                                                 \
        if (R == 4) _zttr_comb4(pr, pi, twr, Pr, Pi); else _zttr_comb8(pr, pi, twr, Pr, Pi);              \
        ZTTR_UNROLL for (int r = 0; r < R; r++)                                                           \
        {                                                                                                 \
            const int rp = R - 1 - r;                                                                     \
            const size_t f0 = (size_t)r * (size_t)L + (size_t)(L / 2);                                    \
            const double S = affS[f0 + 3], C = affC[f0 + 3];                                              \
            double A[4], Ai[4], B[4], Bi[4];                                                              \
            _mm256_storeu_pd(A, Pr[r]); _mm256_storeu_pd(Ai, Pi[r]);                                      \
            _mm256_storeu_pd(B, Pr[rp]); _mm256_storeu_pd(Bi, Pi[rp]);                                    \
            const double t1 = A[3] - B[3], t2 = Ai[3] + Bi[3];                                            \
            const double xr = S * t1 + C * t2, xi = S * t2 - C * t1;                                      \
            cen[2 * r] = B[3] + xr;                                                                       \
            cen[2 * r + 1] = xi - Bi[3];                                                                  \
        }                                                                                                 \
    }                                                                                                     \
    ZTTR_UNROLL for (int r = 0; r < R; r++)                                                               \
    {                                                                                                     \
        _mm256_storeu_pd(CR + 8 * r, _mm256_setzero_pd());                                                \
        _mm256_storeu_pd(CR + 8 * r + 4, _mm256_setzero_pd());                                            \
    }                                                                                                     \
    for (long k = 0; k < L / 2; k += 4)                                                                   \
    {                                                                                                     \
        const long q = k / 4;                                                                             \
        const double *twr = p->twr + (size_t)q * (size_t)(R - 1) * 8u;                                    \
        const double *twp = p->twp + (size_t)q * (size_t)(R - 1) * 8u;                                    \
        /* pass 1, the mirror columns: put together, times their twiddles; the half                                    \
         * transform of the even legs is kept, and then that of the odd legs */                                        \
        ZTTR_UNROLL for (int par = 0; par < 2; par++)                                                    \
        {                                                                                                \
            __m256d xr[H], xi[H], Yr[H], Yi[H];                                                          \
            ZTTR_UNROLL for (int j = 0; j < H; j++)                                                      \
            {                                                                                            \
                const int r = 2 * j + par;                                                               \
                const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)(L - k - 4));                 \
                const __m256d ar = _mm256_loadu_pd(a), ai = _mm256_loadu_pd(a + 4);                      \
                const __m256d br = _mm256_loadu_pd(CR + 8 * r), bi = _mm256_loadu_pd(CR + 8 * r + 4);    \
                const __m256d ur = _mm256_permute2f128_pd(ar, br, 0x21), ui = _mm256_permute2f128_pd(ai, bi, 0x21);\
                __m256d wr = _mm256_shuffle_pd(ar, ur, 0x5), wi = _mm256_shuffle_pd(ai, ui, 0x5);        \
                _mm256_storeu_pd(CR + 8 * r, ar); _mm256_storeu_pd(CR + 8 * r + 4, ai);                  \
                if (r) _zttr_twl(wr, wi, twp + (r - 1) * 8, &wr, &wi);                                   \
                xr[j] = wr; xi[j] = wi;                                                                  \
            }                                                                                            \
            if (R == 4)                                                                                  \
            {                                                                                            \
                Yr[0] = _mm256_add_pd(xr[0], xr[1]); Yi[0] = _mm256_add_pd(xi[0], xi[1]);                \
                Yr[1] = _mm256_sub_pd(xr[0], xr[1]); Yi[1] = _mm256_sub_pd(xi[0], xi[1]);                \
            }                                                                                            \
            else _zttr_dft4(xr, xi, Yr, Yi);                                                             \
            ZTTR_UNROLL for (int m = 0; m < H; m++)                                                      \
            {                                                                                            \
                _mm256_storeu_pd(SW + 16 * m + 8 * par, Yr[m]);                                          \
                _mm256_storeu_pd(SW + 16 * m + 8 * par + 4, Yi[m]);                                      \
            }                                                                                            \
        }                                                                                                \
        /* pass 1, the step columns (lanes reversed): the half transform of the even legs is                     \
         * kept, and then that of the odd legs */                                                                \
        ZTTR_UNROLL for (int par = 0; par < 2; par++)                                                    \
        {                                                                                                \
            __m256d xr[H], xi[H], Yr[H], Yi[H];                                                          \
            ZTTR_UNROLL for (int j = 0; j < H; j++)                                                      \
            {                                                                                            \
                const int r = 2 * j + par;                                                               \
                const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)k);                           \
                __m256d wr = _mm256_permute4x64_pd(_mm256_loadu_pd(a), 0x1B);                            \
                __m256d wi = _mm256_permute4x64_pd(_mm256_loadu_pd(a + 4), 0x1B);                        \
                if (r) _zttr_twl(wr, wi, twr + (r - 1) * 8, &wr, &wi);                                   \
                xr[j] = wr; xi[j] = wi;                                                                  \
            }                                                                                            \
            if (R == 4)                                                                                  \
            {                                                                                            \
                Yr[0] = _mm256_add_pd(xr[0], xr[1]); Yi[0] = _mm256_add_pd(xi[0], xi[1]);                \
                Yr[1] = _mm256_sub_pd(xr[0], xr[1]); Yi[1] = _mm256_sub_pd(xi[0], xi[1]);                \
            }                                                                                            \
            else _zttr_dft4(xr, xi, Yr, Yi);                                                             \
            ZTTR_UNROLL for (int m = 0; m < H; m++)                                                      \
            {                                                                                            \
                _mm256_storeu_pd(SP + 16 * m + 8 * par, Yr[m]);                                          \
                _mm256_storeu_pd(SP + 16 * m + 8 * par + 4, Yi[m]);                                      \
            }                                                                                            \
        }                                                                                                \
        /* k = 0: lane 3 (column 0) of the legs of the step columns, from a pass over the pairs */        \
        if (k == 0)                                                                                       \
            ZTTR_UNROLL for (int m = 0; m < H; m++)                                                       \
            {                                                                                             \
                __m256d tr, ti;                                                                           \
                _zttr_wm(R, m, _mm256_loadu_pd(SP + 16 * m + 8), _mm256_loadu_pd(SP + 16 * m + 12), &tr, &ti); \
                const __m256d Er = _mm256_loadu_pd(SP + 16 * m), Ei = _mm256_loadu_pd(SP + 16 * m + 4);   \
                double a[4], b[4], c[4], d[4];                                                            \
                _mm256_storeu_pd(a, _mm256_add_pd(Er, tr)); _mm256_storeu_pd(b, _mm256_add_pd(Ei, ti));   \
                _mm256_storeu_pd(c, _mm256_sub_pd(Er, tr)); _mm256_storeu_pd(d, _mm256_sub_pd(Ei, ti));   \
                z0[2 * m] = a[3]; z0[2 * m + 1] = b[3];                                                   \
                z0[2 * (m + H)] = c[3]; z0[2 * (m + H) + 1] = d[3];                                       \
            }                                                                                             \
        /* pass 2: the pair m of the step columns with the pair R/2-1-m of the mirror columns */          \
        ZTTR_UNROLL for (int m = 0; m < H; m++)                                                           \
        {                                                                                                 \
            const int mp = H - 1 - m;                                                                     \
            __m256d tr, ti, ur, ui;                                                                       \
            _zttr_wm(R, m, _mm256_loadu_pd(SP + 16 * m + 8), _mm256_loadu_pd(SP + 16 * m + 12), &tr, &ti); \
            _zttr_wm(R, mp, _mm256_loadu_pd(SW + 16 * mp + 8), _mm256_loadu_pd(SW + 16 * mp + 12), &ur, &ui); \
            const __m256d EPr = _mm256_loadu_pd(SP + 16 * m), EPi = _mm256_loadu_pd(SP + 16 * m + 4);     \
            const __m256d EWr = _mm256_loadu_pd(SW + 16 * mp), EWi = _mm256_loadu_pd(SW + 16 * mp + 4);   \
            const __m256d P0r = _mm256_add_pd(EPr, tr), P0i = _mm256_add_pd(EPi, ti);   /* leg m       */ \
            const __m256d P1r = _mm256_sub_pd(EPr, tr), P1i = _mm256_sub_pd(EPi, ti);   /* leg m + R/2 */ \
            __m256d W0r = _mm256_add_pd(EWr, ur), W0i = _mm256_add_pd(EWi, ui);         /* leg mp      */ \
            __m256d W1r = _mm256_sub_pd(EWr, ur), W1i = _mm256_sub_pd(EWi, ui);         /* leg mp+R/2  */ \
            if (k == 0)                                                                                   \
            { /* column 0 of leg r pairs with column 0 of leg (R - r) mod R */                            \
                const int s1 = (R - m) % R; /* for leg m of the step: the mirror leg mp + R/2 */          \
                const int s0 = (R - (m + H)) % R; /* for leg m + R/2 of the step: the mirror leg mp */    \
                W1r = _mm256_blend_pd(W1r, _mm256_set1_pd(z0[2 * s1]), 0x8);                              \
                W1i = _mm256_blend_pd(W1i, _mm256_set1_pd(z0[2 * s1 + 1]), 0x8);                          \
                W0r = _mm256_blend_pd(W0r, _mm256_set1_pd(z0[2 * s0]), 0x8);                              \
                W0i = _mm256_blend_pd(W0i, _mm256_set1_pd(z0[2 * s0 + 1]), 0x8);                          \
            }                                                                                             \
            ZTTR_UNROLL for (int half = 0; half < 2; half++)                                              \
            {                                                                                             \
                const int r = half ? m + H : m, rp = R - 1 - r;                                           \
                const __m256d Ar = half ? P1r : P0r, Ai = half ? P1i : P0i;                               \
                const __m256d Br = half ? W0r : W1r, Bi = half ? W0i : W1i;                               \
                const size_t f0 = (size_t)r * (size_t)L + (size_t)k;                                      \
                const __m256d S = _mm256_loadu_pd(affS + f0), C = _mm256_loadu_pd(affC + f0);             \
                const __m256d t1 = _mm256_sub_pd(Ar, Br), t2 = _mm256_add_pd(Ai, Bi);                     \
                const __m256d xr = _mm256_fmadd_pd(S, t1, _mm256_mul_pd(C, t2));                          \
                const __m256d xi = _mm256_fmsub_pd(S, t2, _mm256_mul_pd(C, t1));                          \
                const __m256d Xfr = _mm256_add_pd(Br, xr), Xfi = _mm256_sub_pd(xi, Bi);                   \
                const __m256d Xmr = _mm256_sub_pd(Ar, xr), Xmi = _mm256_sub_pd(xi, Ai);                   \
                double *of = X + 2 * f0;                                                                  \
                double *om = X + 2 * ((size_t)rp * (size_t)L + (size_t)(L - k - 3));                      \
                const __m256d fr = _mm256_permute4x64_pd(Xfr, 0x27), fi = _mm256_permute4x64_pd(Xfi, 0x27); \
                _mm256_storeu_pd(of, _mm256_unpacklo_pd(fr, fi));                                         \
                _mm256_storeu_pd(of + 4, _mm256_unpackhi_pd(fr, fi));                                     \
                const __m256d mr = _mm256_permute4x64_pd(Xmr, 0xD8), mi = _mm256_permute4x64_pd(Xmi, 0xD8); \
                _mm256_storeu_pd(om, _mm256_unpacklo_pd(mr, mi));                                         \
                _mm256_storeu_pd(om + 4, _mm256_unpackhi_pd(mr, mi));                                     \
            }                                                                                             \
        }                                                                                                 \
    }                                                                                                     \
    ZTTR_UNROLL for (int r = 0; r < R; r++)                                                               \
    {                                                                                                     \
        double *o = X + 2 * ((size_t)r * (size_t)L + (size_t)(L / 2));                                    \
        o[0] = cen[2 * r];                                                                                \
        o[1] = cen[2 * r + 1];                                                                            \
    }                                                                                                     \
}
ZTTR_TLFHB_BODY(4)
ZTTR_TLFHB_BODY(8)
#undef ZTTR_TLFHB_BODY
#endif // VFFT_ZTTR_VW == 4

/*! The work of one call of a kernel with the fold (tlfhc, t0h): the plan and a range of
 *  steps. The serial run is one call over all the steps; the threaded run
 *  (il/real/zttr_mt.h) gives every worker a range of its own. */
typedef struct
{
    const vfft_zttr_plan_t *p;
    long lo, hi; //!< the steps k of the range: [lo, hi)
    /*! Bit 0: tlfhc computes the centre column into cen. Bit 1: tlfhc stores it, and t0h
     *  runs its centre column. */
    int mode;
    double *cen; //!< tlfhc: 2R doubles of the caller
    /*! tlfhc, a range of a threaded run: the block at its first mirror column, as it was
     *  before the workers started; one block (VFFT_ZTTR_REC doubles) for each leg. NULL:
     *  the kernel reads the plane. */
    const double *carry;
    /*! tlfhc, a range of a threaded run: the block that its last load of mirror columns
     *  reads, one block for each leg. The run stays in the destination plane, where the
     *  input of the stage is split blocks and its output is interleaved pairs: the first
     *  store of the next range overwrites two values of this block, and the last store of
     *  this range overwrites the rest. So both read a copy that is taken before the
     *  workers start (il/real/zttr_mt.h). NULL: the kernel reads the plane. */
    const double *edge;
} _zttr_job_t;
//! A kernel with the fold: the job, its source and its destination.
typedef void (*_zttr_job_fn)(const _zttr_job_t *, const double *, double *);

#if VFFT_ZTTR_VW == 8
#include "zttr_avx512.h" // the kernels of 8 lanes: _zttr_tlfhc4, _zttr_tlfhc8 and _zttr_t0h8
#else

/* The last forward stage in two passes with the lanes in order (tlfhc; form 2, the form of
 * every plan). The step columns keep their order: lane i is column k + i. The mirror
 * columns are reversed as they are put together: the lanes 0 .. 3 are the columns L - k,
 * L - k - 1, L - k - 2 and L - k - 3, which is [B0 A3 A2 A1] from block A (the columns
 * L - k - 4 .. L - k - 1) and the carried block B. That is one permute and one blend for
 * each of the two planes; tlfhb pays two shuffles there, and the reversal of the step
 * columns.
 *
 * Column 0 pairs with "column L" of the same input run. A run has the period L, so that is
 * its column 0: the carry starts as the block (r, 0), the record of the mirror columns
 * holds w_M^(r L) for column L, and the step k = 0 needs no pass before it and no blend of
 * its output.
 *
 * The stores: X[f] through the plain store that interleaves, and X[m] with the reversal as
 * a part of its permute, at the address of the mirror columns, which is not aligned. In
 * every other respect the two passes are those of tlfhb. */
#define ZTTR_TLFHC_BODY(RR)                                                                               \
static __attribute__((noinline)) void _zttr_tlfhc##RR(const _zttr_job_t *jb, const double *W, double *X)     \
{                                                                                                         \
    enum { R = RR, H = RR / 2 };                                                                          \
    const vfft_zttr_plan_t *const p = jb->p;                                                              \
    const long L = p->L;                                                                                  \
    const long c0 = jb->lo ? L - jb->lo : 0; /* the first mirror column of the range (column L is column 0) */      \
    const double *const ein = jb->edge; /* the last block of mirror columns of a range, from the copy */           \
    const size_t M = (size_t)p->M;                                                                        \
    const double *affS = p->affS3, *affC = p->affC3;                                                      \
    double *const cen = jb->cen;                                                                            \
    double raw[40 * R + 8]; /* what is kept on the stack and the carried blocks, aligned by hand */       \
    double *const SP = (double *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);                              \
    double *const SW = SP + 16 * R;                                                                       \
    double *const CR = SW + 16 * R;                                                                       \
    const int pf = (W != X); /* W is a plane apart: X has left the cache, and its lines are prefetched */ \
    if (jb->mode & 1) { /* the centre column L/2: lane 0 of the step k = L/2, with lane 0 of leg R-1-r */                \
        const double *twr = p->twr3 + (size_t)(L / 8) * (size_t)(R - 1) * 8u;                             \
        __m256d pr[R], pi[R], Pr[R], Pi[R];                                                               \
        ZTTR_UNROLL for (int r = 0; r < R; r++)                                                           \
        {                                                                                                 \
            const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)(L / 2));                          \
            pr[r] = _mm256_loadu_pd(a);                                                                   \
            pi[r] = _mm256_loadu_pd(a + 4);                                                               \
        }                                                                                                 \
        if (R == 4) _zttr_comb4(pr, pi, twr, Pr, Pi); else _zttr_comb8(pr, pi, twr, Pr, Pi);              \
        ZTTR_UNROLL for (int r = 0; r < R; r++)                                                           \
        {                                                                                                 \
            const int rp = R - 1 - r;                                                                     \
            const size_t f = (size_t)r * (size_t)L + (size_t)(L / 2);                                     \
            const double S = affS[f], C = affC[f];                                                        \
            const double Ar = _mm256_cvtsd_f64(Pr[r]), Ai = _mm256_cvtsd_f64(Pi[r]);                      \
            const double Br = _mm256_cvtsd_f64(Pr[rp]), Bi = _mm256_cvtsd_f64(Pi[rp]);                    \
            const double t1 = Ar - Br, t2 = Ai + Bi;                                                      \
            const double xr = S * t1 + C * t2, xi = S * t2 - C * t1;                                      \
            cen[2 * r] = Br + xr;                                                                         \
            cen[2 * r + 1] = xi - Bi;                                                                     \
        }                                                                                                 \
    }                                                                                                     \
    ZTTR_UNROLL for (int r = 0; r < R; r++)                                                               \
    { /* the carry starts as lane 0 of the block at the first mirror column */                                  \
        _mm256_storeu_pd(CR + 8 * r, jb->carry ? _mm256_loadu_pd(jb->carry + 8 * r) : _mm256_castpd128_pd256(_mm_load_sd(W + 2 * ((size_t)r * (size_t)L + (size_t)c0)))); \
        _mm256_storeu_pd(CR + 8 * r + 4, jb->carry ? _mm256_loadu_pd(jb->carry + 8 * r + 4) : _mm256_castpd128_pd256(_mm_load_sd(W + 2 * ((size_t)r * (size_t)L + (size_t)c0) + 4))); \
    }                                                                                                     \
    for (long k = jb->lo; k < jb->hi; k += 4)                                                             \
    {                                                                                                     \
        const long q = k / 4;                                                                             \
        const int edge = (k + 4 == jb->hi) && ein;                                                        \
        const double *twr = p->twr3 + (size_t)q * (size_t)(R - 1) * 8u;                                   \
        const double *twp = p->twp3 + (size_t)q * (size_t)(R - 1) * 8u;                                   \
        if (pf)                                                                                           \
            ZTTR_UNROLL for (int r = 0; r < R; r++)                                                       \
            { /* four steps ahead, as tlfi of ZTURN-T: the line of the step columns, and the              \
               * next block of mirror columns */                                                          \
                _mm_prefetch((const char *)(X + 2 * ((size_t)r * (size_t)L + (size_t)(k + 16))), _MM_HINT_T0); \
                _mm_prefetch((const char *)(X + 2 * ((size_t)r * (size_t)L + (size_t)(L - k - 20))), _MM_HINT_T0); \
            }                                                                                             \
        /* pass 1, the mirror columns reversed [B0 A3 A2 A1]: the half transform of the                            \
         * even legs is kept, and then that of the odd legs */                                                     \
        ZTTR_UNROLL for (int par = 0; par < 2; par++)                                                    \
        {                                                                                                \
            __m256d xr[H], xi[H], Yr[H], Yi[H];                                                          \
            ZTTR_UNROLL for (int j = 0; j < H; j++)                                                      \
            {                                                                                            \
                const int r = 2 * j + par;                                                               \
                const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)(L - k - 4));                 \
                const double *as = edge ? ein + 8 * r : a; const __m256d ar = _mm256_loadu_pd(as);               \
                const __m256d ai = _mm256_loadu_pd(as + 4);                                              \
                __m256d wr = _mm256_blend_pd(_mm256_permute4x64_pd(ar, 0x6C), _mm256_loadu_pd(CR + 8 * r), 0x1);\
                __m256d wi = _mm256_blend_pd(_mm256_permute4x64_pd(ai, 0x6C), _mm256_loadu_pd(CR + 8 * r + 4), 0x1);\
                _mm256_storeu_pd(CR + 8 * r, ar); _mm256_storeu_pd(CR + 8 * r + 4, ai);                  \
                if (r) _zttr_twl(wr, wi, twp + (r - 1) * 8, &wr, &wi);                                   \
                xr[j] = wr; xi[j] = wi;                                                                  \
            }                                                                                            \
            if (R == 4)                                                                                  \
            {                                                                                            \
                Yr[0] = _mm256_add_pd(xr[0], xr[1]); Yi[0] = _mm256_add_pd(xi[0], xi[1]);                \
                Yr[1] = _mm256_sub_pd(xr[0], xr[1]); Yi[1] = _mm256_sub_pd(xi[0], xi[1]);                \
            }                                                                                            \
            else _zttr_dft4(xr, xi, Yr, Yi);                                                             \
            ZTTR_UNROLL for (int m = 0; m < H; m++)                                                      \
            {                                                                                            \
                _mm256_storeu_pd(SW + 16 * m + 8 * par, Yr[m]);                                          \
                _mm256_storeu_pd(SW + 16 * m + 8 * par + 4, Yi[m]);                                      \
            }                                                                                            \
        }                                                                                                \
        /* pass 1, the step columns, lanes in order: the half transform of the even legs is              \
         * kept, and then that of the odd legs */                                                        \
        ZTTR_UNROLL for (int par = 0; par < 2; par++)                                                    \
        {                                                                                                \
            __m256d xr[H], xi[H], Yr[H], Yi[H];                                                          \
            ZTTR_UNROLL for (int j = 0; j < H; j++)                                                      \
            {                                                                                            \
                const int r = 2 * j + par;                                                               \
                const double *a = W + 2 * ((size_t)r * (size_t)L + (size_t)k);                           \
                __m256d wr = _mm256_loadu_pd(a), wi = _mm256_loadu_pd(a + 4);                            \
                if (r) _zttr_twl(wr, wi, twr + (r - 1) * 8, &wr, &wi);                                   \
                xr[j] = wr; xi[j] = wi;                                                                  \
            }                                                                                            \
            if (R == 4)                                                                                  \
            {                                                                                            \
                Yr[0] = _mm256_add_pd(xr[0], xr[1]); Yi[0] = _mm256_add_pd(xi[0], xi[1]);                \
                Yr[1] = _mm256_sub_pd(xr[0], xr[1]); Yi[1] = _mm256_sub_pd(xi[0], xi[1]);                \
            }                                                                                            \
            else _zttr_dft4(xr, xi, Yr, Yi);                                                             \
            ZTTR_UNROLL for (int m = 0; m < H; m++)                                                      \
            {                                                                                            \
                _mm256_storeu_pd(SP + 16 * m + 8 * par, Yr[m]);                                          \
                _mm256_storeu_pd(SP + 16 * m + 8 * par + 4, Yi[m]);                                      \
            }                                                                                            \
        }                                                                                                \
        /* pass 2: the pair m of the step columns with the pair R/2-1-m of the mirror columns */          \
        ZTTR_UNROLL for (int m = 0; m < H; m++)                                                           \
        {                                                                                                 \
            const int mp = H - 1 - m;                                                                     \
            __m256d tr, ti, ur, ui;                                                                       \
            _zttr_wm(R, m, _mm256_loadu_pd(SP + 16 * m + 8), _mm256_loadu_pd(SP + 16 * m + 12), &tr, &ti); \
            _zttr_wm(R, mp, _mm256_loadu_pd(SW + 16 * mp + 8), _mm256_loadu_pd(SW + 16 * mp + 12), &ur, &ui); \
            const __m256d EPr = _mm256_loadu_pd(SP + 16 * m), EPi = _mm256_loadu_pd(SP + 16 * m + 4);     \
            const __m256d EWr = _mm256_loadu_pd(SW + 16 * mp), EWi = _mm256_loadu_pd(SW + 16 * mp + 4);   \
            const __m256d P0r = _mm256_add_pd(EPr, tr), P0i = _mm256_add_pd(EPi, ti);   /* leg m       */ \
            const __m256d P1r = _mm256_sub_pd(EPr, tr), P1i = _mm256_sub_pd(EPi, ti);   /* leg m + R/2 */ \
            const __m256d W0r = _mm256_add_pd(EWr, ur), W0i = _mm256_add_pd(EWi, ui);   /* leg mp      */ \
            const __m256d W1r = _mm256_sub_pd(EWr, ur), W1i = _mm256_sub_pd(EWi, ui);   /* leg mp+R/2  */ \
            ZTTR_UNROLL for (int half = 0; half < 2; half++)                                              \
            {                                                                                             \
                const int r = half ? m + H : m;                                                           \
                const __m256d Ar = half ? P1r : P0r, Ai = half ? P1i : P0i;                               \
                const __m256d Br = half ? W0r : W1r, Bi = half ? W0i : W1i;                               \
                const size_t f0 = (size_t)r * (size_t)L + (size_t)k;                                      \
                const __m256d S = _mm256_loadu_pd(affS + f0), C = _mm256_loadu_pd(affC + f0);             \
                const __m256d t1 = _mm256_sub_pd(Ar, Br), t2 = _mm256_add_pd(Ai, Bi);                     \
                const __m256d xr = _mm256_fmadd_pd(S, t1, _mm256_mul_pd(C, t2));                          \
                const __m256d xi = _mm256_fmsub_pd(S, t2, _mm256_mul_pd(C, t1));                          \
                const __m256d Xfr = _mm256_add_pd(Br, xr), Xfi = _mm256_sub_pd(xi, Bi);                   \
                const __m256d Xmr = _mm256_sub_pd(Ar, xr), Xmi = _mm256_sub_pd(xi, Ai);                   \
                double *of = X + 2 * f0;                                                                  \
                double *om = X + 2 * (M - f0 - 3);                                                        \
                const __m256d fr = _mm256_permute4x64_pd(Xfr, 0xD8), fi = _mm256_permute4x64_pd(Xfi, 0xD8); \
                _mm256_storeu_pd(of, _mm256_unpacklo_pd(fr, fi));                                         \
                _mm256_storeu_pd(of + 4, _mm256_unpackhi_pd(fr, fi));                                     \
                const __m256d mr = _mm256_permute4x64_pd(Xmr, 0x27), mi = _mm256_permute4x64_pd(Xmi, 0x27); \
                _mm256_storeu_pd(om, _mm256_unpacklo_pd(mr, mi));                                         \
                _mm256_storeu_pd(om + 4, _mm256_unpackhi_pd(mr, mi));                                     \
            }                                                                                             \
        }                                                                                                 \
    }                                                                                                     \
    if (jb->mode & 2)                                                                                   \
    ZTTR_UNROLL for (int r = 0; r < R; r++)                                                               \
    {                                                                                                     \
        double *o = X + 2 * ((size_t)r * (size_t)L + (size_t)(L / 2));                                    \
        o[0] = cen[2 * r];                                                                                \
        o[1] = cen[2 * r + 1];                                                                            \
    }                                                                                                     \
}
ZTTR_TLFHC_BODY(4)
ZTTR_TLFHC_BODY(8)
#undef ZTTR_TLFHC_BODY
#endif // tlfhc of the lane count

/* The entry that sets the alignment of the stack. Win64 gives a function a stack that is
 * aligned to 16 bytes, and GCC there never realigns a frame. So the slots where a kernel
 * spills its vectors split cache lines, or do not, by the stack pointer of the caller: one
 * kernel is much faster from one call site than from another. The kernels with the fold are
 * called through this entry. It sets the stack pointer to a chosen remainder mod 64 before
 * the call, so the frame of the kernel is at one position whatever the caller does. The
 * position (stk, 0 to 3) is a part of the plan, and the create races it.
 *
 * The Win64 call: the arguments in rcx, rdx and r8; 32 bytes of shadow space below the
 * return address; the callee may change rcx, rdx, r8 to r11, rax and every vector register
 * (the upper halves of ymm6 to ymm15 are not kept either; with AVX-512, zmm16 to zmm31 and
 * k0 to k7 too); the callee keeps r12.
 *
 * The entry exists for the Win64 ABI with inline assembly of the GCC kind (GCC, Clang, ICX).
 * Elsewhere the kernel is called directly, and stk has no effect: the System V ABI passes
 * rdi, rsi and rdx, and keeps a red zone below the stack pointer, and the call of the
 * entry would overwrite that zone. */

//! A last forward stage of the earlier forms: the plan, the plane and the half spectrum.
typedef void (*_zttr_term_fn)(const vfft_zttr_plan_t *, const double *, double *);
#if defined(_WIN64) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// The registers that AVX-512 adds, which a call may change too: zmm16 to zmm31, and the masks.
#if defined(__AVX512F__)
#define ZTTR_CLOBBER_512 "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", \
                         "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31", "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7",
#else
#define ZTTR_CLOBBER_512
#endif
//! Calls a last forward stage of the earlier forms, with the stack at the state of the plan.
static inline void _zttr_call_aligned(_zttr_term_fn fn, const vfft_zttr_plan_t *p, const double *W, double *X)
{
    register const vfft_zttr_plan_t *a0 __asm__("rcx") = p;
    register const double *a1 __asm__("rdx") = W;
    register double *a2 __asm__("r8") = X;
    register _zttr_term_fn f __asm__("r10") = fn;
    register long ad __asm__("r11") = 32 + 16 * (long)(p->stk & 3);
    __asm__ volatile(
        "movq %%rsp, %%r12\n\t"
        "andq $-64, %%rsp\n\t"
        "subq %%r11, %%rsp\n\t"
        "call *%%r10\n\t"
        "movq %%r12, %%rsp\n\t"
        : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(f), "+r"(ad)
        :
        : "rax", "r9", "r12", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
          "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", ZTTR_CLOBBER_512 "memory", "cc");
}

//! The same entry for a kernel that takes a job (tlfhc, t0h); the stack state is that of its plan.
static inline void _zttr_call_job(_zttr_job_fn fn, const _zttr_job_t *jb, const double *W, double *X)
{
    register const _zttr_job_t *a0 __asm__("rcx") = jb;
    register const double *a1 __asm__("rdx") = W;
    register double *a2 __asm__("r8") = X;
    register _zttr_job_fn f __asm__("r10") = fn;
    register long ad __asm__("r11") = 32 + 16 * (long)(jb->p->stk & 3);
    __asm__ volatile(
        "movq %%rsp, %%r12\n\t"
        "andq $-64, %%rsp\n\t"
        "subq %%r11, %%rsp\n\t"
        "call *%%r10\n\t"
        "movq %%r12, %%rsp\n\t"
        : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(f), "+r"(ad)
        :
        : "rax", "r9", "r12", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
          "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", ZTTR_CLOBBER_512 "memory", "cc");
}
#else
//! No entry on this platform: the kernel is called directly.
static inline void _zttr_call_aligned(_zttr_term_fn fn, const vfft_zttr_plan_t *p, const double *W, double *X)
{
    fn(p, W, X);
}

//! The same for a kernel that takes a job.
static inline void _zttr_call_job(_zttr_job_fn fn, const _zttr_job_t *jb, const double *W, double *X)
{
    fn(jb, W, X);
}
#endif

//! The last forward stage, in the form of the plan: from the plane W to the half spectrum X.
static inline void _zttr_tlfh(const vfft_zttr_plan_t *p, const double *W, double *X)
{
    //! tlfhc, as one job over the whole run: every step, and the centre column.
    if (p->blocked == 2)
    {
        double cen[16];
        const _zttr_job_t jb = { p, 0, p->L / 2, 3, cen };
        _zttr_call_job(p->R == 4 ? _zttr_tlfhc4 : _zttr_tlfhc8, &jb, W, X);
        return;
    }
#if VFFT_ZTTR_VW == 4
    if (p->blocked) { _zttr_call_aligned(p->R == 4 ? _zttr_tlfhb4 : _zttr_tlfhb8, p, W, X); return; }
    if (p->R == 4) _zttr_tlfh4(p, W, X); else _zttr_tlfh8(p, W, X);
#endif
}
#endif // __AVX2__

/*! R2C: x[N] to the half spectrum X[0 .. M] (N + 2 doubles). The stages run in the plane W:
 *  the first stage reads x as z[M] and writes the first 2M doubles of W, the middle stages
 *  run there, and the last stage folds W into X. W is X out of place, and the scratch of
 *  the plan in place, where x is X. x must not be W. */
static inline void _zttr_run_fwd(const vfft_zttr_plan_t *p, const double *x, double *W, double *X)
{
    const vfft_ztt_plan_t *zt = p->zt;
    const int nf = zt->nf;
    const size_t M = (size_t)p->M, tile = zt->tile;
    const double *tw = zt->tw;
    zt->st_fwd[0](x, 0, W, 0, 0, (const double *)zt->rb, (size_t)zt->ncol, 0, 0, 0, (size_t)zt->ncol);
    //! The middle stages whose groups fit a tile, tile by tile.
    if (tile)
        for (size_t t = 0; t < M / tile; t++)
        {
            double *B = W + t * tile * 2;
            for (int s = 1; s < nf - 1; s++)
            {
                const size_t RL = (size_t)zt->L[s] * (size_t)zt->chain[s];
                if (tile % RL == 0)
                    zt->st_fwd[s](B, 0, B, 0, tw + zt->twoff[s], 0, (size_t)zt->L[s], tile / RL, 0, 0, (size_t)zt->L[s]);
            }
        }
    //! The other middle stages, over the whole plane.
    for (int s = 1; s < nf - 1; s++)
    {
        const size_t RL = (size_t)zt->L[s] * (size_t)zt->chain[s];
        if (!tile || tile % RL)
            zt->st_fwd[s](W, 0, W, 0, tw + zt->twoff[s], 0, (size_t)zt->L[s], (size_t)zt->Gs[s], 0, 0, (size_t)zt->L[s]);
    }
#if defined(__AVX2__)
    _zttr_tlfh(p, W, X);
#else
    (void)W; (void)X;
#endif
}
//! R2C out of place: the stages run in X.
static inline void vfft_zttr_execute_fwd(const vfft_zttr_plan_t *p, const double *x, double *X)
{
    _zttr_run_fwd(p, x, X, X);
}
//! R2C in place: the stages run in the scratch of the plan.
static inline void vfft_zttr_execute_fwd_ip(const vfft_zttr_plan_t *p, double *xX)
{
    _zttr_run_fwd(p, xX, p->scratch, xX);
}

/* C2R: the backward fold inside the first backward stage (t0h).
 *
 * The C2R is Zh = fold_bwd(X), and then the backward complex transform of M. The fold
 * (il/real/zr2c.h), for each pair n and M - n:
 *
 *   t  = X[n] - conj(X[M-n])        e = X[n] + conj(X[M-n])
 *   cy = t (sin, -cos)(2 pi n / N)
 *   Zh[n] = e - cy                  Zh[M-n] = conj(e + cy)
 *
 * The first backward stage of ZTURN-T (t0tp) reads Zh[j Ls + c] for the legs j = 0 ..
 * R0 - 1 (Ls = M / R0), two columns in a vector, and writes the run of R0 values of each
 * column to the plane, at rb[c]. With the fold inside, the stage reads X. The fold works on
 * one pair at a time, so it stands at the loads, before any butterfly. Nothing has to be
 * kept at R0 = 4; at R0 = 8, the eight legs of the mirror columns are.
 *
 * The mirror of (leg j, column c) is (leg R0 - 1 - j, column Ls - c). A step takes the
 * columns (k, k + 1) of every leg, and the columns (Ls - k, Ls - k - 1) of the mirror leg:
 * one load of 32 bytes for each, and one swap of the lanes of the mirror. It folds them
 * into Zh for both, and runs four butterflies: the columns k and k + 1, and the mirror
 * columns Ls - k and Ls - k - 1, whose legs are in reversed order.
 *
 * Column 0 pairs with column 0 of the other legs (and with X[M], for leg 0). That is what
 * the load of the mirror holds: [X[j' Ls + Ls - 1] | X[(j' + 1) Ls]]. The mirror "column
 * Ls" that the step then produces does not exist, and is not stored. Column Ls/2 pairs with
 * itself across the legs, and is done apart. X[0] and X[M] are taken as real (their
 * imaginary parts are set to zero), as the fold takes them. */
#if VFFT_ZTTR_VW == 4
/*! The backward fold of two pairs. F holds X[n] and Mv holds X[M-n]; wr and wi are sin and
 *  -cos of 2 pi n / N. It gives Zh[n] in zf, and Zh[M-n] in zm. */
static inline __attribute__((always_inline)) void _zttr_unt_bwd(
    const __m256d F, const __m256d Mv, const __m256d wr, const __m256d wi, __m256d *zf, __m256d *zm)
{
    const __m256d CONJ = _mm256_setr_pd(0.0, -0.0, 0.0, -0.0);
    const __m256d cm = _mm256_xor_pd(Mv, CONJ);
    const __m256d t = _mm256_sub_pd(F, cm), e = _mm256_add_pd(F, cm);
    const __m256d ts = _mm256_permute_pd(t, 0x5);
    const __m256d cy = _mm256_fmaddsub_pd(wr, t, _mm256_mul_pd(wi, ts));
    *zf = _mm256_sub_pd(e, cy);
    *zm = _mm256_xor_pd(_mm256_add_pd(e, cy), CONJ);
}
/*! The backward butterfly of radix 4 on interleaved vectors of two columns, [c | c+1],
 *  copied from the generated body of the backward t0tp. The roots are conjugated: the
 *  rotation is by +i. The outputs are in natural order. */
static inline __attribute__((always_inline)) void _zttr_bf4b(const __m256d *a, __m256d *Y)
{
    const __m256d pim = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
    const __m256d t0 = _mm256_add_pd(a[0], a[2]), t1 = _mm256_sub_pd(a[0], a[2]);
    const __m256d t2 = _mm256_add_pd(a[1], a[3]), t3 = _mm256_sub_pd(a[1], a[3]);
    const __m256d r = _mm256_xor_pd(_mm256_permute_pd(t3, 0x5), pim);
    Y[0] = _mm256_add_pd(t0, t2); Y[2] = _mm256_sub_pd(t0, t2);
    Y[1] = _mm256_add_pd(t1, r);  Y[3] = _mm256_sub_pd(t1, r);
}
//! The same, of radix 8.
static inline __attribute__((always_inline)) void _zttr_bf8b(const __m256d *a, __m256d *Y)
{
    const __m256d pim = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
    const __m256d rh = _mm256_set1_pd(0.70710678118654752440);
    const __m256d b0 = _mm256_add_pd(a[0], a[4]), d0 = _mm256_sub_pd(a[0], a[4]);
    const __m256d b1 = _mm256_add_pd(a[1], a[5]), d1 = _mm256_sub_pd(a[1], a[5]);
    const __m256d b2 = _mm256_add_pd(a[2], a[6]), d2 = _mm256_sub_pd(a[2], a[6]);
    const __m256d b3 = _mm256_add_pd(a[3], a[7]), d3 = _mm256_sub_pd(a[3], a[7]);
    const __m256d c0 = d0;
    const __m256d d1i = _mm256_xor_pd(_mm256_permute_pd(d1, 0x5), pim);
    const __m256d c1 = _mm256_mul_pd(_mm256_add_pd(d1, d1i), rh);
    const __m256d c2 = _mm256_xor_pd(_mm256_permute_pd(d2, 0x5), pim);
    const __m256d d3i = _mm256_xor_pd(_mm256_permute_pd(d3, 0x5), pim);
    const __m256d c3 = _mm256_mul_pd(_mm256_sub_pd(d3i, d3), rh);
    const __m256d e0 = _mm256_add_pd(b0, b2), e1 = _mm256_sub_pd(b0, b2);
    const __m256d e2 = _mm256_add_pd(b1, b3), e3 = _mm256_sub_pd(b1, b3);
    const __m256d er = _mm256_xor_pd(_mm256_permute_pd(e3, 0x5), pim);
    const __m256d o0 = _mm256_add_pd(c0, c2), o1 = _mm256_sub_pd(c0, c2);
    const __m256d o2 = _mm256_add_pd(c1, c3), o3 = _mm256_sub_pd(c1, c3);
    const __m256d orr = _mm256_xor_pd(_mm256_permute_pd(o3, 0x5), pim);
    Y[0] = _mm256_add_pd(e0, e2); Y[4] = _mm256_sub_pd(e0, e2);
    Y[2] = _mm256_add_pd(e1, er); Y[6] = _mm256_sub_pd(e1, er);
    Y[1] = _mm256_add_pd(o0, o2); Y[5] = _mm256_sub_pd(o0, o2);
    Y[3] = _mm256_add_pd(o1, orr); Y[7] = _mm256_sub_pd(o1, orr);
}
/*! Stores four outputs of two columns, Y[q .. q+3] in natural order, as one split block for
 *  each column: pl for the column of the low lanes, ph for that of the high lanes. A
 *  pointer that is NULL skips its column. */
static inline __attribute__((always_inline)) void _zttr_blk_store(
    const __m256d *Y, double *pl, double *ph)
{
    const __m256d u0 = _mm256_unpacklo_pd(Y[0], Y[1]), u1 = _mm256_unpackhi_pd(Y[0], Y[1]);
    const __m256d u2 = _mm256_unpacklo_pd(Y[2], Y[3]), u3 = _mm256_unpackhi_pd(Y[2], Y[3]);
    if (pl)
    {
        _mm256_storeu_pd(pl, _mm256_permute2f128_pd(u0, u2, 0x20));
        _mm256_storeu_pd(pl + 4, _mm256_permute2f128_pd(u1, u3, 0x20));
    }
    if (ph)
    {
        _mm256_storeu_pd(ph, _mm256_permute2f128_pd(u0, u2, 0x31));
        _mm256_storeu_pd(ph + 4, _mm256_permute2f128_pd(u1, u3, 0x31));
    }
}
/* The first backward stage with the fold (t0h): the steps [lo, hi) of a job, from the half
 * spectrum X to the plane W. One body for each first radix. */
#define ZTTR_T0H_BODY(RR)                                                                                 \
static __attribute__((noinline)) void _zttr_t0h##RR(const _zttr_job_t *jb, const double *X, double *W)     \
{                                                                                                         \
    enum { R = RR, BLK = 2 * RR }; /* BLK: the doubles of the run of one column */                        \
    const vfft_zttr_plan_t *const p = jb->p;                                                              \
    const size_t Ls = (size_t)p->zt->ncol;                                                                \
    const size_t *rb = p->zt->rb;                                                                         \
    const double *SB = p->bS, *CB = p->bC;                                                                \
    const __m256d ZLO = _mm256_setzero_pd();                                                              \
    for (size_t k = (size_t)jb->lo; k < (size_t)jb->hi; k += 2)                                         \
    {                                                                                                     \
        __m256d z[R], m[R], Y[R];                                                                         \
        ZTTR_UNROLL for (int j = 0; j < R; j++)                                                           \
        {                                                                                                 \
            const size_t n = (size_t)j * Ls + k, jp = (size_t)(R - 1 - j);                                \
            __m256d F = _mm256_loadu_pd(X + 2 * n);                                                       \
            __m256d Mv = _mm256_loadu_pd(X + 2 * (jp * Ls + Ls - k - 1));                                 \
            Mv = _mm256_permute2f128_pd(Mv, Mv, 0x01);           /* [X[M-n] | X[M-n-1]] */                 \
            if (k == 0 && j == 0) { F = _mm256_blend_pd(F, ZLO, 0x2); Mv = _mm256_blend_pd(Mv, ZLO, 0x2); } \
            _zttr_unt_bwd(F, Mv, _mm256_loadu_pd(SB + 2 * n), _mm256_loadu_pd(CB + 2 * n), &z[j], &m[R - 1 - j]); \
        }                                                                                                 \
        if (R == 4) _zttr_bf4b(z, Y); else _zttr_bf8b(z, Y);                                              \
        _zttr_blk_store(Y, W + BLK * rb[k], W + BLK * rb[k + 1]);                                         \
        if (R == 8) _zttr_blk_store(Y + 4, W + BLK * rb[k] + 8, W + BLK * rb[k + 1] + 8);                  \
        if (R == 4) _zttr_bf4b(m, Y); else _zttr_bf8b(m, Y);                                              \
        _zttr_blk_store(Y, k ? W + BLK * rb[Ls - k] : NULL, W + BLK * rb[Ls - k - 1]);                    \
        if (R == 8) _zttr_blk_store(Y + 4, k ? W + BLK * rb[Ls - k] + 8 : NULL, W + BLK * rb[Ls - k - 1] + 8); \
    }                                                                                                     \
    if (jb->mode & 2) { /* the centre column Ls/2: it pairs with column Ls/2 of the mirror                              \
                         * leg. The high lane (column Ls/2 + 1) was stored by the loop as a                             \
                         * mirror, and is left alone */                                                                 \
        __m256d z[R], m[R], Y[R];                                                                         \
        const size_t k = Ls / 2;                                                                          \
        ZTTR_UNROLL for (int j = 0; j < R; j++)                                                           \
        {                                                                                                 \
            const size_t n = (size_t)j * Ls + k, jp = (size_t)(R - 1 - j);                                \
            const __m256d F = _mm256_loadu_pd(X + 2 * n);                                                 \
            __m256d Mv = _mm256_loadu_pd(X + 2 * (jp * Ls + Ls - k - 1));                                 \
            Mv = _mm256_permute2f128_pd(Mv, Mv, 0x01);                                                    \
            _zttr_unt_bwd(F, Mv, _mm256_loadu_pd(SB + 2 * n), _mm256_loadu_pd(CB + 2 * n), &z[j], &m[R - 1 - j]); \
        }                                                                                                 \
        if (R == 4) _zttr_bf4b(z, Y); else _zttr_bf8b(z, Y);                                              \
        _zttr_blk_store(Y, W + BLK * rb[k], NULL);                                                        \
        if (R == 8) _zttr_blk_store(Y + 4, W + BLK * rb[k] + 8, NULL);                                    \
    }                                                                                                     \
}
ZTTR_T0H_BODY(4)
ZTTR_T0H_BODY(8)
#undef ZTTR_T0H_BODY
#endif // VFFT_ZTTR_VW == 4

/*! Returns the first backward stage with the fold for a first radix, or 0 when the lane count
 *  has none: at 8 lanes the first radix is 8 only, as in ZTURN-T. */
static inline _zttr_job_fn _zttr_t0h_fn(int R0)
{
#if VFFT_ZTTR_VW == 4
    if (R0 == 4) return _zttr_t0h4;
#endif
    return R0 == 8 ? _zttr_t0h8 : 0;
}

/*! C2R: the half spectrum X[0 .. M] (N + 2 doubles) to x[N]. The first stage folds X into the
 *  plane W, the backward middle stages run there, and the last stage writes x. W is x out
 *  of place, and the scratch of the plan in place, where X is x. Without normalization, as
 *  every C2R of the library. */
static inline void _zttr_run_bwd(const vfft_zttr_plan_t *p, const double *X, double *W, double *x)
{
    const vfft_ztt_plan_t *zt = p->zt;
    const int nf = zt->nf;
    const size_t M = (size_t)p->M, tile = zt->tile;
    const double *tw = zt->twb;
    //! The first stage with the fold, as one job: every pair of columns, then the centre column.
    {
        const _zttr_job_t jb = { p, 0, (long)(zt->ncol / 2), 2, NULL };
        _zttr_call_job(_zttr_t0h_fn(zt->chain[0]), &jb, X, W);
    }
    //! The middle stages whose groups fit a tile, tile by tile.
    if (tile)
        for (size_t t = 0; t < M / tile; t++)
        {
            double *B = W + t * tile * 2;
            for (int s = 1; s < nf - 1; s++)
            {
                const size_t RL = (size_t)zt->L[s] * (size_t)zt->chain[s];
                if (tile % RL == 0)
                    zt->st_bwd[s](B, 0, B, 0, tw + zt->twoff[s], 0, (size_t)zt->L[s], tile / RL, 0, 0, (size_t)zt->L[s]);
            }
        }
    //! The other middle stages, over the whole plane.
    for (int s = 1; s < nf - 1; s++)
    {
        const size_t RL = (size_t)zt->L[s] * (size_t)zt->chain[s];
        if (!tile || tile % RL)
            zt->st_bwd[s](W, 0, W, 0, tw + zt->twoff[s], 0, (size_t)zt->L[s], (size_t)zt->Gs[s], 0, 0, (size_t)zt->L[s]);
    }
    /* The last stage. With a plane apart (W != x), x has left the cache: the last stage of
     * ZTURN-T that prefetches its destination is used. It gives the bits of tlf. */
    {
        const size_t L = (size_t)zt->L[nf - 1];
        const vfft_ztt_kfn last = (W != x && zt->tl_bwd_plane) ? zt->tl_bwd_plane : zt->st_bwd[nf - 1];
        last(W, 0, x, 0, tw + zt->twoff[nf - 1], 0, L, 1, L, 0, L);
    }
}
//! C2R out of place: the stages run in x.
static inline void vfft_zttr_execute_bwd(const vfft_zttr_plan_t *p, const double *X, double *x)
{
    _zttr_run_bwd(p, X, x, x);
}
//! C2R in place: the stages run in the scratch of the plan.
static inline void vfft_zttr_execute_bwd_ip(const vfft_zttr_plan_t *p, double *Xx)
{
    _zttr_run_bwd(p, Xx, p->scratch, Xx);
}

#endif // VFFT_ZTTR_H
