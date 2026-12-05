/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_fingerprint.h
 * @brief The fingerprint of a plan: a text that names every choice that a create made.
 *
 * Why. A change of the library can leave every result correct and still make a create
 * choose another plan. The public interface cannot show that: it reports the planes, the
 * stride, the workers and the counters of threaded passes, but no engine, chain or kernel
 * form. The fingerprint is what a test compares to see that a plan is still the same plan.
 *
 * What is in it. A field is in the fingerprint when a create chose it, from a stored row, a
 * race, an environment variable or a rule, or when it decides the bits of the output.
 * Pointers, addresses, byte sizes and the identity of buffers are left out: they differ
 * from run to run, and a fingerprint with them could not be compared. So a child plan
 * appears as present or absent, never as an address. A create nests: a real transform has a
 * complex child, a batch has an inner plan, a 2D plan has a row plan. The children are
 * written as lines with their depth in front, and the whole reads as a tree.
 *
 * Why text and not a hash. The text is name=value fields, in the shape of the stored rows,
 * so that one reader reads both. A hash says only that something changed, which is no help
 * across hundreds of plans. With named fields, a new field is added at the end and moves no
 * other.
 *
 * No times. The writer of the fingerprint handles only int, long and text. No conversion of
 * a floating-point number appears in it, and a test can check that by scanning the writer
 * in vfft.c, under the VFFT_FINGERPRINT guard. A time in the fingerprint would differ from
 * run to run, and every comparison built on it would fail for no reason.
 *
 * How it is built. Only with -DVFFT_FINGERPRINT. It adds the internal functions declared
 * below, named with a double underscore, which are not in include/vfft.h: the public
 * interface is the same with and without it. A test includes this file and links the
 * library.
 *
 * What it cannot see. It describes the create only. What an execute decides, the branch on
 * the transform or on the layout, or whether a threaded form runs, is not in it: a deleted
 * case that falls to a correct default leaves the fingerprint as it was. A fingerprint that
 * matches does not show that a path is tested; the tests that compare output bits do that.
 */
#ifndef VFFT_FINGERPRINT_H
#define VFFT_FINGERPRINT_H

#ifdef VFFT_FINGERPRINT

#include <stddef.h>

/*! Writes the fingerprint of the plan h into out. Returns the number of bytes that the whole
 *  text needs, as snprintf does, so that a buffer that was too small can be told. */
size_t vfft__fingerprint(void *h, char *out, size_t cap);

//! The number of counters that vfft__fp_counters gives.
#define VFFT__FP_NCOUNTERS 6
/*! Gives every counter of threaded passes through one function, so that a new counter adds
 *  no public function. The order is fixed, and a caller reads by index:
 *  @verbatim
 *    0 tc_mt_dispatches   1 il2d_col_mt_passes   2 zt_mt_passes
 *    3 pq_mt_passes       4 trig_mt_passes       5 create_races
 *  @endverbatim
 *  Index 5 counts the races of the creates. In a replay it must stay 0: a race in a replay
 *  means that a clock decided a plan, and the fingerprint could not be reproduced. */
void vfft__fp_counters(long *out6);

#endif // VFFT_FINGERPRINT
#endif // VFFT_FINGERPRINT_H
