/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix256_z_mono16x16yi_fwd_avx512_f32 - the whole 256-point forward DFT in one call, as 16 x
 * 16.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 256 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used.
 *   The transform is two loops with a work plane between them, an array on the stack of the
 *   kernel. Loop 1, over the groups of 4 columns: the DFT of 16 points, the twiddles from a table
 *   of the file, the transpose, and the rows stored to the plane. Loop 2: the DFT of 16 points
 *   across the rows of the plane, stored to zout. Loop 1 has read all of zin before loop 2
 *   stores, so zout may be zin: this is the in-place kernel of the size.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4, DFT_8 radix 4, DFT_16 radix
 *   4.
 *   This is the 256-bit kernel under the name of the 512-bit build: the same body, with 32
 *   registers to hold its values.
 *   --cil-port 50: that share, in percent, of the plain additions and subtractions of the data is
 *   written as fused multiply-adds by 1, which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, the whole transform, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             174: 48 add/sub, 15 mul, 111 fused multiply-add, 0 sign flips
 *   shuffles               99
 *   loads / stores         62 / 48
 *   values alive at once   17 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 256 --cil-k1 --cil-chain 16:16 --cil-plane --cil-ymm --cil-port 50 --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f };
static const __m256 _ZW1_s = { 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f };
static const __m256 _ZW10_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m256 _ZW10_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW2_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m256 _ZW2_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 _ZW3_c = { -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f };
static const __m256 _ZW3_s = { 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f };
static const __m256 _ZW4_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m256 _ZW4_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m256 _ZW5_c = { 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f };
static const __m256 _ZW5_s = { -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f };
static const __m256 _ZW6_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m256 _ZW6_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m256 _ZW7_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m256 _ZW7_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m256 _ZW8_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW8_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW9_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m256 _ZW9_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };
/* W_256^(m k1) for m = 4q .. 4q+3 (the lanes), times the leg DFT's pending factor of output k1:
 * record (q, k1 >= 1) at float (q * 15 + k1 - 1) * 16 = WR [c c] per lane, then WI [s s] per lane */
static const float TW_radix256_z_mono16x16yi_fwd_avx512_f32[960] __attribute__((aligned(64))) = {
    1.0f, 1.0f, 0.999698818f, 0.999698818f, 0.99879545f, 0.99879545f, 0.997290432f, 0.997290432f,
    0.0f, 0.0f, -0.024541229f, -0.024541229f, -0.0490676761f, -0.0490676761f, -0.0735645667f, -0.0735645667f,
    1.0f, 1.0f, 0.99879545f, 0.99879545f, 0.99518472f, 0.99518472f, 0.989176512f, 0.989176512f,
    0.0f, 0.0f, -0.0490676761f, -0.0490676761f, -0.0980171412f, -0.0980171412f, -0.146730468f, -0.146730468f,
    1.0f, 1.0f, 0.997290432f, 0.997290432f, 0.989176512f, 0.989176512f, 0.975702107f, 0.975702107f,
    0.0f, 0.0f, -0.0735645667f, -0.0735645667f, -0.146730468f, -0.146730468f, -0.219101235f, -0.219101235f,
    1.0f, 1.0f, 0.99518472f, 0.99518472f, 0.980785251f, 0.980785251f, 0.956940353f, 0.956940353f,
    0.0f, 0.0f, -0.0980171412f, -0.0980171412f, -0.195090324f, -0.195090324f, -0.290284663f, -0.290284663f,
    1.0f, 1.0f, 0.992479563f, 0.992479563f, 0.970031261f, 0.970031261f, 0.932992816f, 0.932992816f,
    0.0f, 0.0f, -0.122410677f, -0.122410677f, -0.242980182f, -0.242980182f, -0.359895051f, -0.359895051f,
    1.0f, 1.0f, 0.989176512f, 0.989176512f, 0.956940353f, 0.956940353f, 0.903989315f, 0.903989315f,
    0.0f, 0.0f, -0.146730468f, -0.146730468f, -0.290284663f, -0.290284663f, -0.427555084f, -0.427555084f,
    1.0f, 1.0f, 0.985277653f, 0.985277653f, 0.941544056f, 0.941544056f, 0.870086968f, 0.870086968f,
    0.0f, 0.0f, -0.170961887f, -0.170961887f, -0.336889863f, -0.336889863f, -0.492898196f, -0.492898196f,
    1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f,
    0.0f, 0.0f, -0.195090324f, -0.195090324f, -0.382683426f, -0.382683426f, -0.555570245f, -0.555570245f,
    1.0f, 1.0f, 0.975702107f, 0.975702107f, 0.903989315f, 0.903989315f, 0.78834641f, 0.78834641f,
    0.0f, 0.0f, -0.219101235f, -0.219101235f, -0.427555084f, -0.427555084f, -0.615231574f, -0.615231574f,
    1.0f, 1.0f, 0.970031261f, 0.970031261f, 0.881921291f, 0.881921291f, 0.740951121f, 0.740951121f,
    0.0f, 0.0f, -0.242980182f, -0.242980182f, -0.471396744f, -0.471396744f, -0.671558976f, -0.671558976f,
    1.0f, 1.0f, 0.963776052f, 0.963776052f, 0.857728601f, 0.857728601f, 0.689540565f, 0.689540565f,
    0.0f, 0.0f, -0.266712755f, -0.266712755f, -0.514102757f, -0.514102757f, -0.724247098f, -0.724247098f,
    1.0f, 1.0f, 0.956940353f, 0.956940353f, 0.831469595f, 0.831469595f, 0.634393275f, 0.634393275f,
    0.0f, 0.0f, -0.290284663f, -0.290284663f, -0.555570245f, -0.555570245f, -0.773010433f, -0.773010433f,
    1.0f, 1.0f, 0.949528158f, 0.949528158f, 0.803207517f, 0.803207517f, 0.575808167f, 0.575808167f,
    0.0f, 0.0f, -0.313681751f, -0.313681751f, -0.59569931f, -0.59569931f, -0.817584813f, -0.817584813f,
    1.0f, 1.0f, 0.941544056f, 0.941544056f, 0.773010433f, 0.773010433f, 0.514102757f, 0.514102757f,
    0.0f, 0.0f, -0.336889863f, -0.336889863f, -0.634393275f, -0.634393275f, -0.857728601f, -0.857728601f,
    1.0f, 1.0f, 0.932992816f, 0.932992816f, 0.740951121f, 0.740951121f, 0.449611336f, 0.449611336f,
    0.0f, 0.0f, -0.359895051f, -0.359895051f, -0.671558976f, -0.671558976f, -0.893224299f, -0.893224299f,
    0.99518472f, 0.99518472f, 0.992479563f, 0.992479563f, 0.989176512f, 0.989176512f, 0.985277653f, 0.985277653f,
    -0.0980171412f, -0.0980171412f, -0.122410677f, -0.122410677f, -0.146730468f, -0.146730468f, -0.170961887f, -0.170961887f,
    0.980785251f, 0.980785251f, 0.970031261f, 0.970031261f, 0.956940353f, 0.956940353f, 0.941544056f, 0.941544056f,
    -0.195090324f, -0.195090324f, -0.242980182f, -0.242980182f, -0.290284663f, -0.290284663f, -0.336889863f, -0.336889863f,
    0.956940353f, 0.956940353f, 0.932992816f, 0.932992816f, 0.903989315f, 0.903989315f, 0.870086968f, 0.870086968f,
    -0.290284663f, -0.290284663f, -0.359895051f, -0.359895051f, -0.427555084f, -0.427555084f, -0.492898196f, -0.492898196f,
    0.923879504f, 0.923879504f, 0.881921291f, 0.881921291f, 0.831469595f, 0.831469595f, 0.773010433f, 0.773010433f,
    -0.382683426f, -0.382683426f, -0.471396744f, -0.471396744f, -0.555570245f, -0.555570245f, -0.634393275f, -0.634393275f,
    0.881921291f, 0.881921291f, 0.817584813f, 0.817584813f, 0.740951121f, 0.740951121f, 0.653172851f, 0.653172851f,
    -0.471396744f, -0.471396744f, -0.575808167f, -0.575808167f, -0.671558976f, -0.671558976f, -0.757208824f, -0.757208824f,
    0.831469595f, 0.831469595f, 0.740951121f, 0.740951121f, 0.634393275f, 0.634393275f, 0.514102757f, 0.514102757f,
    -0.555570245f, -0.555570245f, -0.671558976f, -0.671558976f, -0.773010433f, -0.773010433f, -0.857728601f, -0.857728601f,
    0.773010433f, 0.773010433f, 0.653172851f, 0.653172851f, 0.514102757f, 0.514102757f, 0.359895051f, 0.359895051f,
    -0.634393275f, -0.634393275f, -0.757208824f, -0.757208824f, -0.857728601f, -0.857728601f, -0.932992816f, -0.932992816f,
    0.707106769f, 0.707106769f, 0.555570245f, 0.555570245f, 0.382683426f, 0.382683426f, 0.195090324f, 0.195090324f,
    -0.707106769f, -0.707106769f, -0.831469595f, -0.831469595f, -0.923879504f, -0.923879504f, -0.980785251f, -0.980785251f,
    0.634393275f, 0.634393275f, 0.449611336f, 0.449611336f, 0.242980182f, 0.242980182f, 0.024541229f, 0.024541229f,
    -0.773010433f, -0.773010433f, -0.893224299f, -0.893224299f, -0.970031261f, -0.970031261f, -0.999698818f, -0.999698818f,
    0.555570245f, 0.555570245f, 0.336889863f, 0.336889863f, 0.0980171412f, 0.0980171412f, -0.146730468f, -0.146730468f,
    -0.831469595f, -0.831469595f, -0.941544056f, -0.941544056f, -0.99518472f, -0.99518472f, -0.989176512f, -0.989176512f,
    0.471396744f, 0.471396744f, 0.219101235f, 0.219101235f, -0.0490676761f, -0.0490676761f, -0.313681751f, -0.313681751f,
    -0.881921291f, -0.881921291f, -0.975702107f, -0.975702107f, -0.99879545f, -0.99879545f, -0.949528158f, -0.949528158f,
    0.382683426f, 0.382683426f, 0.0980171412f, 0.0980171412f, -0.195090324f, -0.195090324f, -0.471396744f, -0.471396744f,
    -0.923879504f, -0.923879504f, -0.99518472f, -0.99518472f, -0.980785251f, -0.980785251f, -0.881921291f, -0.881921291f,
    0.290284663f, 0.290284663f, -0.024541229f, -0.024541229f, -0.336889863f, -0.336889863f, -0.615231574f, -0.615231574f,
    -0.956940353f, -0.956940353f, -0.999698818f, -0.999698818f, -0.941544056f, -0.941544056f, -0.78834641f, -0.78834641f,
    0.195090324f, 0.195090324f, -0.146730468f, -0.146730468f, -0.471396744f, -0.471396744f, -0.740951121f, -0.740951121f,
    -0.980785251f, -0.980785251f, -0.989176512f, -0.989176512f, -0.881921291f, -0.881921291f, -0.671558976f, -0.671558976f,
    0.0980171412f, 0.0980171412f, -0.266712755f, -0.266712755f, -0.59569931f, -0.59569931f, -0.84485358f, -0.84485358f,
    -0.99518472f, -0.99518472f, -0.963776052f, -0.963776052f, -0.803207517f, -0.803207517f, -0.534997642f, -0.534997642f,
    0.980785251f, 0.980785251f, 0.975702107f, 0.975702107f, 0.970031261f, 0.970031261f, 0.963776052f, 0.963776052f,
    -0.195090324f, -0.195090324f, -0.219101235f, -0.219101235f, -0.242980182f, -0.242980182f, -0.266712755f, -0.266712755f,
    0.923879504f, 0.923879504f, 0.903989315f, 0.903989315f, 0.881921291f, 0.881921291f, 0.857728601f, 0.857728601f,
    -0.382683426f, -0.382683426f, -0.427555084f, -0.427555084f, -0.471396744f, -0.471396744f, -0.514102757f, -0.514102757f,
    0.831469595f, 0.831469595f, 0.78834641f, 0.78834641f, 0.740951121f, 0.740951121f, 0.689540565f, 0.689540565f,
    -0.555570245f, -0.555570245f, -0.615231574f, -0.615231574f, -0.671558976f, -0.671558976f, -0.724247098f, -0.724247098f,
    0.707106769f, 0.707106769f, 0.634393275f, 0.634393275f, 0.555570245f, 0.555570245f, 0.471396744f, 0.471396744f,
    -0.707106769f, -0.707106769f, -0.773010433f, -0.773010433f, -0.831469595f, -0.831469595f, -0.881921291f, -0.881921291f,
    0.555570245f, 0.555570245f, 0.449611336f, 0.449611336f, 0.336889863f, 0.336889863f, 0.219101235f, 0.219101235f,
    -0.831469595f, -0.831469595f, -0.893224299f, -0.893224299f, -0.941544056f, -0.941544056f, -0.975702107f, -0.975702107f,
    0.382683426f, 0.382683426f, 0.242980182f, 0.242980182f, 0.0980171412f, 0.0980171412f, -0.0490676761f, -0.0490676761f,
    -0.923879504f, -0.923879504f, -0.970031261f, -0.970031261f, -0.99518472f, -0.99518472f, -0.99879545f, -0.99879545f,
    0.195090324f, 0.195090324f, 0.024541229f, 0.024541229f, -0.146730468f, -0.146730468f, -0.313681751f, -0.313681751f,
    -0.980785251f, -0.980785251f, -0.999698818f, -0.999698818f, -0.989176512f, -0.989176512f, -0.949528158f, -0.949528158f,
    0.0f, 0.0f, -0.195090324f, -0.195090324f, -0.382683426f, -0.382683426f, -0.555570245f, -0.555570245f,
    -1.0f, -1.0f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, -0.831469595f, -0.831469595f,
    -0.195090324f, -0.195090324f, -0.405241311f, -0.405241311f, -0.59569931f, -0.59569931f, -0.757208824f, -0.757208824f,
    -0.980785251f, -0.980785251f, -0.914209783f, -0.914209783f, -0.803207517f, -0.803207517f, -0.653172851f, -0.653172851f,
    -0.382683426f, -0.382683426f, -0.59569931f, -0.59569931f, -0.773010433f, -0.773010433f, -0.903989315f, -0.903989315f,
    -0.923879504f, -0.923879504f, -0.803207517f, -0.803207517f, -0.634393275f, -0.634393275f, -0.427555084f, -0.427555084f,
    -0.555570245f, -0.555570245f, -0.757208824f, -0.757208824f, -0.903989315f, -0.903989315f, -0.985277653f, -0.985277653f,
    -0.831469595f, -0.831469595f, -0.653172851f, -0.653172851f, -0.427555084f, -0.427555084f, -0.170961887f, -0.170961887f,
    -0.707106769f, -0.707106769f, -0.881921291f, -0.881921291f, -0.980785251f, -0.980785251f, -0.99518472f, -0.99518472f,
    -0.707106769f, -0.707106769f, -0.471396744f, -0.471396744f, -0.195090324f, -0.195090324f, 0.0980171412f, 0.0980171412f,
    -0.831469595f, -0.831469595f, -0.963776052f, -0.963776052f, -0.99879545f, -0.99879545f, -0.932992816f, -0.932992816f,
    -0.555570245f, -0.555570245f, -0.266712755f, -0.266712755f, 0.0490676761f, 0.0490676761f, 0.359895051f, 0.359895051f,
    -0.923879504f, -0.923879504f, -0.99879545f, -0.99879545f, -0.956940353f, -0.956940353f, -0.803207517f, -0.803207517f,
    -0.382683426f, -0.382683426f, -0.0490676761f, -0.0490676761f, 0.290284663f, 0.290284663f, 0.59569931f, 0.59569931f,
    -0.980785251f, -0.980785251f, -0.985277653f, -0.985277653f, -0.857728601f, -0.857728601f, -0.615231574f, -0.615231574f,
    -0.195090324f, -0.195090324f, 0.170961887f, 0.170961887f, 0.514102757f, 0.514102757f, 0.78834641f, 0.78834641f,
    0.956940353f, 0.956940353f, 0.949528158f, 0.949528158f, 0.941544056f, 0.941544056f, 0.932992816f, 0.932992816f,
    -0.290284663f, -0.290284663f, -0.313681751f, -0.313681751f, -0.336889863f, -0.336889863f, -0.359895051f, -0.359895051f,
    0.831469595f, 0.831469595f, 0.803207517f, 0.803207517f, 0.773010433f, 0.773010433f, 0.740951121f, 0.740951121f,
    -0.555570245f, -0.555570245f, -0.59569931f, -0.59569931f, -0.634393275f, -0.634393275f, -0.671558976f, -0.671558976f,
    0.634393275f, 0.634393275f, 0.575808167f, 0.575808167f, 0.514102757f, 0.514102757f, 0.449611336f, 0.449611336f,
    -0.773010433f, -0.773010433f, -0.817584813f, -0.817584813f, -0.857728601f, -0.857728601f, -0.893224299f, -0.893224299f,
    0.382683426f, 0.382683426f, 0.290284663f, 0.290284663f, 0.195090324f, 0.195090324f, 0.0980171412f, 0.0980171412f,
    -0.923879504f, -0.923879504f, -0.956940353f, -0.956940353f, -0.980785251f, -0.980785251f, -0.99518472f, -0.99518472f,
    0.0980171412f, 0.0980171412f, -0.024541229f, -0.024541229f, -0.146730468f, -0.146730468f, -0.266712755f, -0.266712755f,
    -0.99518472f, -0.99518472f, -0.999698818f, -0.999698818f, -0.989176512f, -0.989176512f, -0.963776052f, -0.963776052f,
    -0.195090324f, -0.195090324f, -0.336889863f, -0.336889863f, -0.471396744f, -0.471396744f, -0.59569931f, -0.59569931f,
    -0.980785251f, -0.980785251f, -0.941544056f, -0.941544056f, -0.881921291f, -0.881921291f, -0.803207517f, -0.803207517f,
    -0.471396744f, -0.471396744f, -0.615231574f, -0.615231574f, -0.740951121f, -0.740951121f, -0.84485358f, -0.84485358f,
    -0.881921291f, -0.881921291f, -0.78834641f, -0.78834641f, -0.671558976f, -0.671558976f, -0.534997642f, -0.534997642f,
    -0.707106769f, -0.707106769f, -0.831469595f, -0.831469595f, -0.923879504f, -0.923879504f, -0.980785251f, -0.980785251f,
    -0.707106769f, -0.707106769f, -0.555570245f, -0.555570245f, -0.382683426f, -0.382683426f, -0.195090324f, -0.195090324f,
    -0.881921291f, -0.881921291f, -0.963776052f, -0.963776052f, -0.99879545f, -0.99879545f, -0.985277653f, -0.985277653f,
    -0.471396744f, -0.471396744f, -0.266712755f, -0.266712755f, -0.0490676761f, -0.0490676761f, 0.170961887f, 0.170961887f,
    -0.980785251f, -0.980785251f, -0.99879545f, -0.99879545f, -0.956940353f, -0.956940353f, -0.857728601f, -0.857728601f,
    -0.195090324f, -0.195090324f, 0.0490676761f, 0.0490676761f, 0.290284663f, 0.290284663f, 0.514102757f, 0.514102757f,
    -0.99518472f, -0.99518472f, -0.932992816f, -0.932992816f, -0.803207517f, -0.803207517f, -0.615231574f, -0.615231574f,
    0.0980171412f, 0.0980171412f, 0.359895051f, 0.359895051f, 0.59569931f, 0.59569931f, 0.78834641f, 0.78834641f,
    -0.923879504f, -0.923879504f, -0.773010433f, -0.773010433f, -0.555570245f, -0.555570245f, -0.290284663f, -0.290284663f,
    0.382683426f, 0.382683426f, 0.634393275f, 0.634393275f, 0.831469595f, 0.831469595f, 0.956940353f, 0.956940353f,
    -0.773010433f, -0.773010433f, -0.534997642f, -0.534997642f, -0.242980182f, -0.242980182f, 0.0735645667f, 0.0735645667f,
    0.634393275f, 0.634393275f, 0.84485358f, 0.84485358f, 0.970031261f, 0.970031261f, 0.997290432f, 0.997290432f,
    -0.555570245f, -0.555570245f, -0.242980182f, -0.242980182f, 0.0980171412f, 0.0980171412f, 0.427555084f, 0.427555084f,
    0.831469595f, 0.831469595f, 0.970031261f, 0.970031261f, 0.99518472f, 0.99518472f, 0.903989315f, 0.903989315f,
    -0.290284663f, -0.290284663f, 0.0735645667f, 0.0735645667f, 0.427555084f, 0.427555084f, 0.724247098f, 0.724247098f,
    0.956940353f, 0.956940353f, 0.997290432f, 0.997290432f, 0.903989315f, 0.903989315f, 0.689540565f, 0.689540565f,
};

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix256_z_mono16x16yi_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;
    float P[512] __attribute__((aligned(64)));   /* the plane between the two loops: N complex */
    for (size_t q = 0; q < 4; ++q) {
        const float *pi = zin + 8 * q;
        const float *pt = TW_radix256_z_mono16x16yi_fwd_avx512_f32 + q * 240;
        float *po = P + q * 128;
        { /* level 1: columns 4q .. 4q+3: DFT_16 of the legs, the table twiddles, rows 4q .. 4q+3 into the plane */
        const __m256 z0 = _mm256_loadu_ps(&pi[0]);
        const __m256 z8 = _mm256_loadu_ps(&pi[256]);
        const __m256 z16 = _mm256_fnmadd_ps(z8, _ZW0_c, z0);
        const __m256 z17 = _mm256_add_ps(z0, z8);
        const __m256 z4 = _mm256_loadu_ps(&pi[128]);
        const __m256 z12 = _mm256_loadu_ps(&pi[384]);
        const __m256 z18 = _mm256_fnmadd_ps(z12, _ZW0_c, z4);
        const __m256 z19 = _mm256_add_ps(z4, z12);
        const __m256 z20 = _mm256_fnmadd_ps(z19, _ZW0_c, z17);
        const __m256 z21 = _mm256_add_ps(z17, z19);
        const __m256 z22 = _mm256_addsub_ps(z16, _mm256_permute_ps(z18, 0xB1));
        const __m256 z23 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z18, 0xB1), z16);
        const __m256 z1 = _mm256_loadu_ps(&pi[32]);
        const __m256 z9 = _mm256_loadu_ps(&pi[288]);
        const __m256 z24 = _mm256_fnmadd_ps(z9, _ZW0_c, z1);
        const __m256 z25 = _mm256_add_ps(z1, z9);
        const __m256 z5 = _mm256_loadu_ps(&pi[160]);
        const __m256 z13 = _mm256_loadu_ps(&pi[416]);
        const __m256 z26 = _mm256_fnmadd_ps(z13, _ZW0_c, z5);
        const __m256 z27 = _mm256_add_ps(z5, z13);
        const __m256 z28 = _mm256_fnmadd_ps(z27, _ZW0_c, z25);
        const __m256 z29 = _mm256_add_ps(z25, z27);
        const __m256 z30 = _mm256_addsub_ps(z24, _mm256_permute_ps(z26, 0xB1));
        const __m256 z31 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z2 = _mm256_loadu_ps(&pi[64]);
        const __m256 z10 = _mm256_loadu_ps(&pi[320]);
        const __m256 z32 = _mm256_fnmadd_ps(z10, _ZW0_c, z2);
        const __m256 z33 = _mm256_add_ps(z2, z10);
        const __m256 z6 = _mm256_loadu_ps(&pi[192]);
        const __m256 z14 = _mm256_loadu_ps(&pi[448]);
        const __m256 z34 = _mm256_fnmadd_ps(z14, _ZW0_c, z6);
        const __m256 z35 = _mm256_add_ps(z6, z14);
        const __m256 z36 = _mm256_fnmadd_ps(z35, _ZW0_c, z33);
        const __m256 z37 = _mm256_add_ps(z33, z35);
        const __m256 z38 = _mm256_addsub_ps(z32, _mm256_permute_ps(z34, 0xB1));
        const __m256 z39 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z34, 0xB1), z32);
        const __m256 z3 = _mm256_loadu_ps(&pi[96]);
        const __m256 z11 = _mm256_loadu_ps(&pi[352]);
        const __m256 z40 = _mm256_fnmadd_ps(z11, _ZW0_c, z3);
        const __m256 z41 = _mm256_add_ps(z3, z11);
        const __m256 z7 = _mm256_loadu_ps(&pi[224]);
        const __m256 z15 = _mm256_loadu_ps(&pi[480]);
        const __m256 z42 = _mm256_fnmadd_ps(z15, _ZW0_c, z7);
        const __m256 z43 = _mm256_add_ps(z7, z15);
        const __m256 z44 = _mm256_fnmadd_ps(z43, _ZW0_c, z41);
        const __m256 z45 = _mm256_add_ps(z41, z43);
        const __m256 z46 = _mm256_addsub_ps(z40, _mm256_permute_ps(z42, 0xB1));
        const __m256 z47 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z42, 0xB1), z40);
        const __m256 z48 = _mm256_fnmadd_ps(z37, _ZW0_c, z21);
        const __m256 z49 = _mm256_add_ps(z21, z37);
        const __m256 z50 = _mm256_fnmadd_ps(z45, _ZW0_c, z29);
        const __m256 z51 = _mm256_add_ps(z29, z45);
        const __m256 z52 = _mm256_fnmadd_ps(z51, _ZW0_c, z49);
        const __m256 z53 = _mm256_add_ps(z49, z51);
        const __m256 z54 = _mm256_fmaddsub_ps(z52, _mm256_loadu_ps(&pt[112]), _mm256_mul_ps(_mm256_loadu_ps(&pt[120]), _mm256_permute_ps(z52, 0xB1)));
        const __m256 z55 = _mm256_addsub_ps(z48, _mm256_permute_ps(z50, 0xB1));
        const __m256 z56 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z50, 0xB1), z48);
        const __m256 z57 = _mm256_fmaddsub_ps(z56, _mm256_loadu_ps(&pt[48]), _mm256_mul_ps(_mm256_loadu_ps(&pt[56]), _mm256_permute_ps(z56, 0xB1)));
        const __m256 z58 = _mm256_fmaddsub_ps(z55, _mm256_loadu_ps(&pt[176]), _mm256_mul_ps(_mm256_loadu_ps(&pt[184]), _mm256_permute_ps(z55, 0xB1)));
        const __m256 z59 = _mm256_fmaddsub_ps(z31, _ZW1_c, _mm256_permute_ps(z31, 0xB1));
        const __m256 z60 = _mm256_fmaddsub_ps(z39, _ZW2_c, _mm256_permute_ps(z39, 0xB1));
        const __m256 z61 = _mm256_fmaddsub_ps(z47, _ZW3_c, _mm256_permute_ps(z47, 0xB1));
        const __m256 z62 = _mm256_fnmadd_ps(_ZW4_c, z60, z23);
        const __m256 z63 = _mm256_fmadd_ps(_ZW4_c, z60, z23);
        const __m256 z64 = _mm256_fnmadd_ps(_ZW5_c, z61, z59);
        const __m256 z65 = _mm256_fmadd_ps(_ZW5_c, z61, z59);
        const __m256 z66 = _mm256_fnmadd_ps(_ZW6_c, z65, z63);
        const __m256 z67 = _mm256_fmadd_ps(_ZW6_c, z65, z63);
        const __m256 z68 = _mm256_fmaddsub_ps(z67, _mm256_loadu_ps(&pt[0]), _mm256_mul_ps(_mm256_loadu_ps(&pt[8]), _mm256_permute_ps(z67, 0xB1)));
        const __m256 z69 = _mm256_fmaddsub_ps(z66, _mm256_loadu_ps(&pt[128]), _mm256_mul_ps(_mm256_loadu_ps(&pt[136]), _mm256_permute_ps(z66, 0xB1)));
        const __m256 z70 = _mm256_fnmadd_ps(_ZW7_s, _mm256_permute_ps(z64, 0xB1), z62);
        const __m256 z71 = _mm256_fmadd_ps(_ZW7_s, _mm256_permute_ps(z64, 0xB1), z62);
        const __m256 z72 = _mm256_fmaddsub_ps(z71, _mm256_loadu_ps(&pt[64]), _mm256_mul_ps(_mm256_loadu_ps(&pt[72]), _mm256_permute_ps(z71, 0xB1)));
        const __m256 z73 = _mm256_fmaddsub_ps(z70, _mm256_loadu_ps(&pt[192]), _mm256_mul_ps(_mm256_loadu_ps(&pt[200]), _mm256_permute_ps(z70, 0xB1)));
        const __m256 z74 = _mm256_fmaddsub_ps(z28, _ZW2_c, _mm256_permute_ps(z28, 0xB1));
        const __m256 z75 = _mm256_addsub_ps(z44, _mm256_permute_ps(z44, 0xB1));
        const __m256 z76 = _mm256_addsub_ps(z20, _mm256_permute_ps(z36, 0xB1));
        const __m256 z77 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z36, 0xB1), z20);
        const __m256 z78 = _mm256_fnmadd_ps(z75, _ZW0_c, z74);
        const __m256 z79 = _mm256_add_ps(z74, z75);
        const __m256 z80 = _mm256_fnmadd_ps(_ZW4_c, z79, z77);
        const __m256 z81 = _mm256_fmadd_ps(_ZW4_c, z79, z77);
        const __m256 z82 = _mm256_fmaddsub_ps(z81, _mm256_loadu_ps(&pt[16]), _mm256_mul_ps(_mm256_loadu_ps(&pt[24]), _mm256_permute_ps(z81, 0xB1)));
        const __m256 z83 = _mm256_fmaddsub_ps(z80, _mm256_loadu_ps(&pt[144]), _mm256_mul_ps(_mm256_loadu_ps(&pt[152]), _mm256_permute_ps(z80, 0xB1)));
        const __m256 z84 = _mm256_fnmadd_ps(_ZW8_s, _mm256_permute_ps(z78, 0xB1), z76);
        const __m256 z85 = _mm256_fmadd_ps(_ZW8_s, _mm256_permute_ps(z78, 0xB1), z76);
        const __m256 z86 = _mm256_fmaddsub_ps(z85, _mm256_loadu_ps(&pt[80]), _mm256_mul_ps(_mm256_loadu_ps(&pt[88]), _mm256_permute_ps(z85, 0xB1)));
        const __m256 z87 = _mm256_fmaddsub_ps(z84, _mm256_loadu_ps(&pt[208]), _mm256_mul_ps(_mm256_loadu_ps(&pt[216]), _mm256_permute_ps(z84, 0xB1)));
        const __m256 z88 = _mm256_fmaddsub_ps(z30, _ZW3_c, _mm256_permute_ps(z30, 0xB1));
        const __m256 z89 = _mm256_addsub_ps(z38, _mm256_permute_ps(z38, 0xB1));
        const __m256 z90 = _mm256_fmaddsub_ps(z46, _ZW1_c, _mm256_permute_ps(z46, 0xB1));
        const __m256 z91 = _mm256_fnmadd_ps(_ZW4_c, z89, z22);
        const __m256 z92 = _mm256_fmadd_ps(_ZW4_c, z89, z22);
        const __m256 z93 = _mm256_fnmadd_ps(_ZW3_c, z90, z88);
        const __m256 z94 = _mm256_fmadd_ps(_ZW3_c, z90, z88);
        const __m256 z95 = _mm256_fnmadd_ps(_ZW9_c, z94, z92);
        const __m256 z96 = _mm256_fmadd_ps(_ZW9_c, z94, z92);
        const __m256 z97 = _mm256_fmaddsub_ps(z96, _mm256_loadu_ps(&pt[32]), _mm256_mul_ps(_mm256_loadu_ps(&pt[40]), _mm256_permute_ps(z96, 0xB1)));
        const __m256 z98 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z53), _mm256_castps_pd(z68)));
        _mm_storeu_ps(&po[0], _mm256_castps256_ps128(z98));
        _mm_storeu_ps(&po[64], _mm256_extractf128_ps(z98, 1));
        const __m256 z99 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z53), _mm256_castps_pd(z68)));
        _mm_storeu_ps(&po[32], _mm256_castps256_ps128(z99));
        _mm_storeu_ps(&po[96], _mm256_extractf128_ps(z99, 1));
        const __m256 z100 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z82), _mm256_castps_pd(z97)));
        _mm_storeu_ps(&po[4], _mm256_castps256_ps128(z100));
        _mm_storeu_ps(&po[68], _mm256_extractf128_ps(z100, 1));
        const __m256 z101 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z82), _mm256_castps_pd(z97)));
        _mm_storeu_ps(&po[36], _mm256_castps256_ps128(z101));
        _mm_storeu_ps(&po[100], _mm256_extractf128_ps(z101, 1));
        const __m256 z102 = _mm256_fmaddsub_ps(z95, _mm256_loadu_ps(&pt[160]), _mm256_mul_ps(_mm256_loadu_ps(&pt[168]), _mm256_permute_ps(z95, 0xB1)));
        const __m256 z103 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z54), _mm256_castps_pd(z69)));
        _mm_storeu_ps(&po[16], _mm256_castps256_ps128(z103));
        _mm_storeu_ps(&po[80], _mm256_extractf128_ps(z103, 1));
        const __m256 z104 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z54), _mm256_castps_pd(z69)));
        _mm_storeu_ps(&po[48], _mm256_castps256_ps128(z104));
        _mm_storeu_ps(&po[112], _mm256_extractf128_ps(z104, 1));
        const __m256 z105 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z83), _mm256_castps_pd(z102)));
        _mm_storeu_ps(&po[20], _mm256_castps256_ps128(z105));
        _mm_storeu_ps(&po[84], _mm256_extractf128_ps(z105, 1));
        const __m256 z106 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z83), _mm256_castps_pd(z102)));
        _mm_storeu_ps(&po[52], _mm256_castps256_ps128(z106));
        _mm_storeu_ps(&po[116], _mm256_extractf128_ps(z106, 1));
        const __m256 z107 = _mm256_fnmadd_ps(_ZW10_s, _mm256_permute_ps(z93, 0xB1), z91);
        const __m256 z108 = _mm256_fmadd_ps(_ZW10_s, _mm256_permute_ps(z93, 0xB1), z91);
        const __m256 z109 = _mm256_fmaddsub_ps(z108, _mm256_loadu_ps(&pt[96]), _mm256_mul_ps(_mm256_loadu_ps(&pt[104]), _mm256_permute_ps(z108, 0xB1)));
        const __m256 z110 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z57), _mm256_castps_pd(z72)));
        _mm_storeu_ps(&po[8], _mm256_castps256_ps128(z110));
        _mm_storeu_ps(&po[72], _mm256_extractf128_ps(z110, 1));
        const __m256 z111 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z57), _mm256_castps_pd(z72)));
        _mm_storeu_ps(&po[40], _mm256_castps256_ps128(z111));
        _mm_storeu_ps(&po[104], _mm256_extractf128_ps(z111, 1));
        const __m256 z112 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z86), _mm256_castps_pd(z109)));
        _mm_storeu_ps(&po[12], _mm256_castps256_ps128(z112));
        _mm_storeu_ps(&po[76], _mm256_extractf128_ps(z112, 1));
        const __m256 z113 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z86), _mm256_castps_pd(z109)));
        _mm_storeu_ps(&po[44], _mm256_castps256_ps128(z113));
        _mm_storeu_ps(&po[108], _mm256_extractf128_ps(z113, 1));
        const __m256 z114 = _mm256_fmaddsub_ps(z107, _mm256_loadu_ps(&pt[224]), _mm256_mul_ps(_mm256_loadu_ps(&pt[232]), _mm256_permute_ps(z107, 0xB1)));
        const __m256 z115 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z58), _mm256_castps_pd(z73)));
        _mm_storeu_ps(&po[24], _mm256_castps256_ps128(z115));
        _mm_storeu_ps(&po[88], _mm256_extractf128_ps(z115, 1));
        const __m256 z116 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z58), _mm256_castps_pd(z73)));
        _mm_storeu_ps(&po[56], _mm256_castps256_ps128(z116));
        _mm_storeu_ps(&po[120], _mm256_extractf128_ps(z116, 1));
        const __m256 z117 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z87), _mm256_castps_pd(z114)));
        _mm_storeu_ps(&po[28], _mm256_castps256_ps128(z117));
        _mm_storeu_ps(&po[92], _mm256_extractf128_ps(z117, 1));
        const __m256 z118 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z87), _mm256_castps_pd(z114)));
        _mm_storeu_ps(&po[60], _mm256_castps256_ps128(z118));
        _mm_storeu_ps(&po[124], _mm256_extractf128_ps(z118, 1));
        }
    }
    for (size_t t = 0; t < 4; ++t) {
        const float *pr = P + 8 * t;
        float *pw = zout + 8 * t;
        { /* level 2: lanes k1 = 4t .. 4t+3: DFT_16 of the rows, from the plane into zout */
        const __m256 z0 = _mm256_loadu_ps(&pr[0]);
        const __m256 z8 = _mm256_loadu_ps(&pr[256]);
        const __m256 z16 = _mm256_fnmadd_ps(z8, _ZW0_c, z0);
        const __m256 z17 = _mm256_add_ps(z0, z8);
        const __m256 z4 = _mm256_loadu_ps(&pr[128]);
        const __m256 z12 = _mm256_loadu_ps(&pr[384]);
        const __m256 z18 = _mm256_fnmadd_ps(z12, _ZW0_c, z4);
        const __m256 z19 = _mm256_add_ps(z4, z12);
        const __m256 z20 = _mm256_fnmadd_ps(z19, _ZW0_c, z17);
        const __m256 z21 = _mm256_add_ps(z17, z19);
        const __m256 z22 = _mm256_addsub_ps(z16, _mm256_permute_ps(z18, 0xB1));
        const __m256 z23 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z18, 0xB1), z16);
        const __m256 z1 = _mm256_loadu_ps(&pr[32]);
        const __m256 z9 = _mm256_loadu_ps(&pr[288]);
        const __m256 z24 = _mm256_fnmadd_ps(z9, _ZW0_c, z1);
        const __m256 z25 = _mm256_add_ps(z1, z9);
        const __m256 z5 = _mm256_loadu_ps(&pr[160]);
        const __m256 z13 = _mm256_loadu_ps(&pr[416]);
        const __m256 z26 = _mm256_fnmadd_ps(z13, _ZW0_c, z5);
        const __m256 z27 = _mm256_add_ps(z5, z13);
        const __m256 z28 = _mm256_fnmadd_ps(z27, _ZW0_c, z25);
        const __m256 z29 = _mm256_add_ps(z25, z27);
        const __m256 z30 = _mm256_addsub_ps(z24, _mm256_permute_ps(z26, 0xB1));
        const __m256 z31 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z26, 0xB1), z24);
        const __m256 z2 = _mm256_loadu_ps(&pr[64]);
        const __m256 z10 = _mm256_loadu_ps(&pr[320]);
        const __m256 z32 = _mm256_fnmadd_ps(z10, _ZW0_c, z2);
        const __m256 z33 = _mm256_add_ps(z2, z10);
        const __m256 z6 = _mm256_loadu_ps(&pr[192]);
        const __m256 z14 = _mm256_loadu_ps(&pr[448]);
        const __m256 z34 = _mm256_fnmadd_ps(z14, _ZW0_c, z6);
        const __m256 z35 = _mm256_add_ps(z6, z14);
        const __m256 z36 = _mm256_fnmadd_ps(z35, _ZW0_c, z33);
        const __m256 z37 = _mm256_add_ps(z33, z35);
        const __m256 z38 = _mm256_addsub_ps(z32, _mm256_permute_ps(z34, 0xB1));
        const __m256 z39 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z34, 0xB1), z32);
        const __m256 z3 = _mm256_loadu_ps(&pr[96]);
        const __m256 z11 = _mm256_loadu_ps(&pr[352]);
        const __m256 z40 = _mm256_fnmadd_ps(z11, _ZW0_c, z3);
        const __m256 z41 = _mm256_add_ps(z3, z11);
        const __m256 z7 = _mm256_loadu_ps(&pr[224]);
        const __m256 z15 = _mm256_loadu_ps(&pr[480]);
        const __m256 z42 = _mm256_fnmadd_ps(z15, _ZW0_c, z7);
        const __m256 z43 = _mm256_add_ps(z7, z15);
        const __m256 z44 = _mm256_fnmadd_ps(z43, _ZW0_c, z41);
        const __m256 z45 = _mm256_add_ps(z41, z43);
        const __m256 z46 = _mm256_addsub_ps(z40, _mm256_permute_ps(z42, 0xB1));
        const __m256 z47 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z42, 0xB1), z40);
        const __m256 z48 = _mm256_fnmadd_ps(z37, _ZW0_c, z21);
        const __m256 z49 = _mm256_add_ps(z21, z37);
        const __m256 z50 = _mm256_fnmadd_ps(z45, _ZW0_c, z29);
        const __m256 z51 = _mm256_add_ps(z29, z45);
        const __m256 z52 = _mm256_fnmadd_ps(z51, _ZW0_c, z49);
        _mm256_storeu_ps(&pw[256], z52);
        const __m256 z53 = _mm256_add_ps(z49, z51);
        _mm256_storeu_ps(&pw[0], z53);
        const __m256 z54 = _mm256_addsub_ps(z48, _mm256_permute_ps(z50, 0xB1));
        _mm256_storeu_ps(&pw[384], z54);
        const __m256 z55 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z50, 0xB1), z48);
        _mm256_storeu_ps(&pw[128], z55);
        const __m256 z56 = _mm256_fmaddsub_ps(z31, _ZW1_c, _mm256_permute_ps(z31, 0xB1));
        const __m256 z57 = _mm256_fmaddsub_ps(z39, _ZW2_c, _mm256_permute_ps(z39, 0xB1));
        const __m256 z58 = _mm256_fmaddsub_ps(z47, _ZW3_c, _mm256_permute_ps(z47, 0xB1));
        const __m256 z59 = _mm256_fnmadd_ps(_ZW4_c, z57, z23);
        const __m256 z60 = _mm256_fmadd_ps(_ZW4_c, z57, z23);
        const __m256 z61 = _mm256_fnmadd_ps(_ZW5_c, z58, z56);
        const __m256 z62 = _mm256_fmadd_ps(_ZW5_c, z58, z56);
        const __m256 z63 = _mm256_fnmadd_ps(_ZW6_c, z62, z60);
        _mm256_storeu_ps(&pw[288], z63);
        const __m256 z64 = _mm256_fmadd_ps(_ZW6_c, z62, z60);
        _mm256_storeu_ps(&pw[32], z64);
        const __m256 z65 = _mm256_fnmadd_ps(_ZW7_s, _mm256_permute_ps(z61, 0xB1), z59);
        _mm256_storeu_ps(&pw[416], z65);
        const __m256 z66 = _mm256_fmadd_ps(_ZW7_s, _mm256_permute_ps(z61, 0xB1), z59);
        _mm256_storeu_ps(&pw[160], z66);
        const __m256 z67 = _mm256_fmaddsub_ps(z28, _ZW2_c, _mm256_permute_ps(z28, 0xB1));
        const __m256 z68 = _mm256_addsub_ps(z44, _mm256_permute_ps(z44, 0xB1));
        const __m256 z69 = _mm256_addsub_ps(z20, _mm256_permute_ps(z36, 0xB1));
        const __m256 z70 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z36, 0xB1), z20);
        const __m256 z71 = _mm256_fnmadd_ps(z68, _ZW0_c, z67);
        const __m256 z72 = _mm256_add_ps(z67, z68);
        const __m256 z73 = _mm256_fnmadd_ps(_ZW4_c, z72, z70);
        _mm256_storeu_ps(&pw[320], z73);
        const __m256 z74 = _mm256_fmadd_ps(_ZW4_c, z72, z70);
        _mm256_storeu_ps(&pw[64], z74);
        const __m256 z75 = _mm256_fnmadd_ps(_ZW8_s, _mm256_permute_ps(z71, 0xB1), z69);
        _mm256_storeu_ps(&pw[448], z75);
        const __m256 z76 = _mm256_fmadd_ps(_ZW8_s, _mm256_permute_ps(z71, 0xB1), z69);
        _mm256_storeu_ps(&pw[192], z76);
        const __m256 z77 = _mm256_fmaddsub_ps(z30, _ZW3_c, _mm256_permute_ps(z30, 0xB1));
        const __m256 z78 = _mm256_addsub_ps(z38, _mm256_permute_ps(z38, 0xB1));
        const __m256 z79 = _mm256_fmaddsub_ps(z46, _ZW1_c, _mm256_permute_ps(z46, 0xB1));
        const __m256 z80 = _mm256_fnmadd_ps(_ZW4_c, z78, z22);
        const __m256 z81 = _mm256_fmadd_ps(_ZW4_c, z78, z22);
        const __m256 z82 = _mm256_fnmadd_ps(_ZW3_c, z79, z77);
        const __m256 z83 = _mm256_fmadd_ps(_ZW3_c, z79, z77);
        const __m256 z84 = _mm256_fnmadd_ps(_ZW9_c, z83, z81);
        _mm256_storeu_ps(&pw[352], z84);
        const __m256 z85 = _mm256_fmadd_ps(_ZW9_c, z83, z81);
        _mm256_storeu_ps(&pw[96], z85);
        const __m256 z86 = _mm256_fnmadd_ps(_ZW10_s, _mm256_permute_ps(z82, 0xB1), z80);
        _mm256_storeu_ps(&pw[480], z86);
        const __m256 z87 = _mm256_fmadd_ps(_ZW10_s, _mm256_permute_ps(z82, 0xB1), z80);
        _mm256_storeu_ps(&pw[224], z87);
        }
    }
}
