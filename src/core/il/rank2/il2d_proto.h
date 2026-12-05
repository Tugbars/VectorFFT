/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file il2d_proto.h
 * @brief A scalar model of the stages of the 2D complex plan: the algebra of the column pass,
 *        in plain loops.
 *
 * Why it exists. The strides of a stage are derived by the algebra below, and then checked
 * by a model that runs, before any vector code uses them: a stride that was guessed does not
 * hold. This file is that model, to be compared with a plain separable DFT element by
 * element, and for each direction: a round trip proves nothing for a transform whose output
 * is permuted. Nothing in the tree includes this file at present.
 *
 * The algebra of the column pass: decimation in frequency along the first axis, in place,
 * with each value stored in a slot that its legs came from. Take one column of length
 * L = R D, where R is the radix of the stage and D the length that remains. With the output
 * index split as k = R u + r:
 * @verbatim
 *   X[R u + r] = sum_{d=0}^{D-1} [ ( sum_{t=0}^{R-1} x[d + t D] W_R^(r t) ) W_L^(d r) ] W_D^(d u)
 * @endverbatim
 * So the work of the stage for the slots (d, r) is:
 * @verbatim
 *   legs        x[d + t D], t in [0, R)       the stride between legs is D
 *   butterfly   y_r = sum_t x[d + t D] W_R^(r t)
 *   twiddle     y_r = y_r W_L^(d r)           W_L = e^(sign 2 pi i / L)
 *   store       slot d + r D                  the same slots that the legs came from
 * @endverbatim
 * and then the same on each block of length D. The output lands digit-reversed. Writing k
 * with its least significant digit first along the chain (r0 = k mod R0, u = k / R0,
 * r1 = u mod R1, ...), the digit of the first stage is the most significant digit of the
 * position:
 * @verbatim
 *   pos(k) = r0 (N1 / R0) + r1 (N1 / (R0 R1)) + ... + r_(m-1)
 * @endverbatim
 * On the 2D plane z[2 (i N2 + j)], every unit of i is N2 complex values: the legs are D N2
 * apart, the blocks L N2 apart, the groups of a digit N2 apart, and the column index j is
 * the axis that the vectors and the count of a kernel run along.
 *
 * The two facts that the model is there to hold:
 * @verbatim
 *   1. The twiddle W_L^(d r) depends on (r, d) only: never on the column j, and never on
 *      the base of the block. The column kernels with twiddles are built on that: one
 *      record for each (d, leg), the same for the whole loop over the columns.
 *   2. The last stage has D = 1, so W_L^(d r) = 1: it is the kernel without twiddles. A
 *      chain of one stage is served by those kernels, with the input stride N2.
 * @endverbatim
 * The row pass of the model is a plain DFT of N2 points for each row, with natural output: it
 * keeps the algebra of the column pass apart.
 *
 * Backward: the conjugate twiddles (sign +1), not scaled, with a map of its own, to be
 * compared with the plain inverse on its own.
 *
 * The chain radices are those of the column kernels, N1 is the product of the chain, and N2
 * is any length from 1.
 */
#ifndef VFFT_IL2D_PROTO_H
#define VFFT_IL2D_PROTO_H
#include "common/math/pi.h"

#include <math.h>
#include <stddef.h>

//! The most stages of a chain in the model.
#define IL2D_MAX_STAGES 8

/*! Runs one stage in place over every block of length L of every column. z is the
 *  interleaved plane of N1 x N2 complex values; L is the length of a block and R the radix of
 *  the stage; sgn is -1.0 forward and +1.0 backward. Scalar on purpose. */
static void il2d_sim_col_stage(double *z, int N1, int N2,
                               int L, int R, double sgn)
{
    const int D = L / R;
    const double pi = VFFT_PI;
    //! The room for the R legs of one butterfly; R is at most 64.
    double yr[64], yi[64];
    int b, d, j, t, r;
    for (b = 0; b < N1; b += L) {      //! the base of a block, in units of i
        for (d = 0; d < D; d++) {      //! the digit that the twiddle depends on
            for (j = 0; j < N2; j++) { //! the column: the count axis
                //! The butterfly: y_r = sum_t x[d + t D] W_R^(r t).
                for (r = 0; r < R; r++) {
                    double sr = 0.0, si = 0.0;
                    for (t = 0; t < R; t++) {
                        const size_t idx =
                            2 * ((size_t)(b + d + t * D) * N2 + j);
                        const double a = sgn * 2.0 * pi * (double)(r * t)
                                         / (double)R;
                        const double c = cos(a), s = sin(a);
                        sr += z[idx] * c - z[idx + 1] * s;
                        si += z[idx] * s + z[idx + 1] * c;
                    }
                    //! The twiddle of the stage, W_L^(d r): it depends on (d, r) only.
                    {
                        const double a = sgn * 2.0 * pi * (double)(d * r)
                                         / (double)L;
                        const double c = cos(a), s = sin(a);
                        yr[r] = sr * c - si * s;
                        yi[r] = sr * s + si * c;
                    }
                }
                //! The stores, to the slots d + r D of this block: where the legs came from.
                for (r = 0; r < R; r++) {
                    const size_t idx =
                        2 * ((size_t)(b + d + r * D) * N2 + j);
                    z[idx] = yr[r];
                    z[idx + 1] = yi[r];
                }
            }
        }
    }
}

/*! Runs the whole column pass: the chain[0..nf), at a length L that shrinks. Returns 0, or -1
 *  when the product of the chain is not N1. */
static int il2d_sim_col_pass(double *z, int N1, int N2,
                             const int *chain, int nf, double sgn)
{
    int L = N1, s;
    long prod = 1;
    for (s = 0; s < nf; s++) prod *= chain[s];
    if (prod != N1 || nf < 1 || nf > IL2D_MAX_STAGES) return -1;
    for (s = 0; s < nf; s++) {
        il2d_sim_col_stage(z, N1, N2, L, chain[s], sgn);
        L /= chain[s];
    }
    return 0;
}

/*! Returns the row of the plane that holds the natural frequency k: its position in the
 *  scrambled order. The digit of the first stage is the most significant digit of the
 *  position, as derived in the file header. */
static int il2d_sim_row_pos(int k, int N1, const int *chain, int nf)
{
    int pos = 0, w = N1, s;
    for (s = 0; s < nf; s++) {
        const int r = k % chain[s];
        w /= chain[s];
        pos += r * w;
        k /= chain[s];
    }
    return pos;
}

//! Runs a plain DFT of N2 points on each row, with natural output, through a row buffer.
static void il2d_sim_row_pass(double *z, int N1, int N2, double sgn)
{
    const double pi = VFFT_PI;
    double tmp[2 * 4096];
    int i, k, j;
    for (i = 0; i < N1; i++) {
        double *row = z + 2 * (size_t)i * N2;
        for (k = 0; k < N2; k++) {
            double sr = 0.0, si = 0.0;
            for (j = 0; j < N2; j++) {
                const double a = sgn * 2.0 * pi * (double)(k * j)
                                 / (double)N2;
                const double c = cos(a), s = sin(a);
                sr += row[2 * j] * c - row[2 * j + 1] * s;
                si += row[2 * j] * s + row[2 * j + 1] * c;
            }
            tmp[2 * k] = sr;
            tmp[2 * k + 1] = si;
        }
        for (k = 0; k < 2 * N2; k++) row[k] = tmp[k];
    }
}

/*! Runs the model of the 2D transform: the column pass, which leaves the first axis in
 *  scrambled order, and plain rows, in natural order. The element (ki, kj) of the DFT is at
 *  the position (il2d_sim_row_pos(ki), kj) of the plane. sgn is -1 forward and +1
 *  backward; the result is not scaled. */
static int il2d_sim_2d(double *z, int N1, int N2,
                       const int *chain, int nf, double sgn)
{
    if (N2 > 4096) return -1; //! the room of the row buffer
    if (il2d_sim_col_pass(z, N1, N2, chain, nf, sgn)) return -1;
    il2d_sim_row_pass(z, N1, N2, sgn);
    return 0;
}

#endif // VFFT_IL2D_PROTO_H
