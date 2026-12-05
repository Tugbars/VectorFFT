/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file wisdom2_oop.h
 * @brief One include for the out-of-place rows of both layouts.
 *
 * It includes the two files that hold them:
 * @verbatim
 *   common/wisdom/wisdom2_oop_legacy.h   the old oop_wisdom.txt format, which no longer
 *                                        changes: its entry, its table, its loader and its
 *                                        lookups
 *   il/wisdom/wisdom2_oop_il.h           the row of the interleaved layout, and how it is
 *                                        read and written
 * @endverbatim
 * vfft.c, common/plan/vfft_internal.h and the creates include this file. The code of a
 * layout includes only the file of its own rows.
 */
#ifndef VFFT_OOP_WISDOM_H
#define VFFT_OOP_WISDOM_H

#include "wisdom2_oop_legacy.h"
#include "wisdom2_oop_il.h"

#endif // VFFT_OOP_WISDOM_H
