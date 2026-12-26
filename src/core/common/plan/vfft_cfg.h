/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/*!
 * @file vfft_cfg.h
 * @brief The internal request: what a create is asked for, as the code below the public API reads it.
 *
 * Why the library has a request of its own. The public configuration (vfft_config_t,
 * include/vfft.h) is made for a caller: its zero value is the common case, an interleaved,
 * out-of-place transform in natural order on one thread. This struct is made for the code. It
 * carries the wisdom store to plan with and the permissions that a nested create inherits,
 * and its values are the ones that the engines test. Its zero value means something else
 * (split, in place, the layout's own order, the pool's thread setting), which is why the two
 * never share a struct. vfft_api.h translates the one into the other, once. A plan that needs
 * a child plan fills one of these itself and calls _vfft_create_cfg (vfft.c); nothing below
 * the public API calls vfft_create.
 *
 * This file holds types and constants only, so a tool that tests the planning policy can
 * include it alone.
 */
#ifndef VFFT_CFG_H
#define VFFT_CFG_H
#include "vfft_prec.h" // vfft_real: double, or float in the float library

#include <stddef.h>
#include "vfft.h" // the transform, direction and batch values, which both structs share

typedef struct vfft_wisdom_s vfft_wisdom; //!< a wisdom bundle (common/plan/vfft_internal.h)

//! The placement.
enum
{
    VFFT_INPLACE = 0,
    VFFT_OUTOFPLACE = 1
};
//! How thoroughly a create measures when it finds no stored choice.
typedef enum
{
    VFFT_MEASURE = 0,
    VFFT_PATIENT,
    VFFT_EXHAUSTIVE
} vfft_rigor_t;
//! The layout of complex data.
enum
{
    VFI_LAYOUT_SPLIT = 0,
    VFI_LAYOUT_IL = 1
};
/*! The order of the output. The default is the layout's own order: natural for an interleaved
 *  plan at every rank and for a split plan at rank 1, scrambled for a split plan of rank 2
 *  and above. */
enum
{
    VFI_ORDER_DEFAULT = 0,
    VFI_ORDER_NATURAL = 1,
    VFI_ORDER_SCRAMBLED = 2
};

/*! What a 1D complex transform is for. A larger plan runs the transforms inside it in ways of its
 *  own, which some engines have and others do not, so the planner's list of engines depends on it
 *  (vfft_policy_pool, il/planning/policy_il.h). */
enum
{
    VFFT_FOR_ITSELF = 0, //!< a request of its own, or a part of a larger plan that runs as one
    VFFT_FOR_REAL,       //!< the complex child of R2C and C2R (il/real/zr2c.h)
    VFFT_FOR_ROWS        //!< the rows of a plane, where they may also run as the two passes of a pair
};

//! The request of one create.
typedef struct
{
    vfft_transform_t transform;
    int placement;       //!< VFFT_INPLACE or VFFT_OUTOFPLACE
    int rigor;           //!< a vfft_rigor_t
    int dims;            //!< the rank, 1 to 7; 0 means 1
    //! The extents, n[0] first.
    int n[7];
    //! The batch count; at least 1.
    size_t howmany;
    int owned_buffers;   //!< 1: the plan chooses its own row pitch (VFFT_FLAG_OWN_PITCH)
    int nthreads;        //!< 0: the pool's setting
    int order;           //!< a VFI_ORDER_ value
    int layout;          //!< a VFI_LAYOUT_ value
    int batch_geom;      //!< a VFFT_BATCH_ value
    vfft_wisdom *wisdom; //!< the store to plan with; NULL: the library's own
    //! 1: measure again, even where a choice is stored.
    int recalibrate;
    int wisdom_write;    //!< set by _vfft_create_cfg: 1 when winners may be saved to the store's files
    //! 1: an out-of-place plan may overwrite its input.
    int destroy_input;
    //! What a 1D complex transform is for, a VFFT_FOR_ value; the create of a larger plan sets it.
    int use;
} vfft_cfg_t;

#endif // VFFT_CFG_H
