/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix256_z_mono32x8yi_bwd_avx512_f32 - the whole 256-point backward DFT in one call, as 32 x 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 256 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used. The backward DFT is not normalized.
 *   The transform is two loops with a work plane between them, an array on the stack of the
 *   kernel. Loop 1, over the groups of 4 columns: the DFT of 32 points, the twiddles from a table
 *   of the file, the transpose, and the rows stored to the plane. Loop 2: the DFT of 8 points
 *   across the rows of the plane, stored to zout. Loop 1 has read all of zin before loop 2
 *   stores, so zout may be zin: this is the in-place kernel of the size.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4, DFT_8 radix 4, DFT_16 radix
 *   4, DFT_32 split radix.
 *   This is the 256-bit kernel under the name of the 512-bit build: the same body, with 32
 *   registers to hold its values.
 *   --cil-port 50: that share, in percent, of the plain additions and subtractions of the data is
 *   written as fused multiply-adds by 1, which gives the same bits and runs on the multiplier
 *   ports.
 *
 * Figures, the whole transform, each statement once
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             274: 62 add/sub, 31 mul, 181 fused multiply-add, 0 sign flips
 *   shuffles               175
 *   loads / stores         102 / 72
 *   values alive at once   33 at most, in the order written
 *   stack, GCC 16.2 -O3    11 stores, 11 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 256 --cil-k1 --cil-chain 32:8 --cil-plane --cil-ymm --cil-port 50 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m256 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m256 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 _ZW1_c = { 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f };
static const __m256 _ZW1_s = { -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f };
static const __m256 _ZW10_c = { 2.84775901f, 2.84775901f, 2.84775901f, 2.84775901f, 2.84775901f, 2.84775901f, 2.84775901f, 2.84775901f };
static const __m256 _ZW10_s = { -2.84775901f, 2.84775901f, -2.84775901f, 2.84775901f, -2.84775901f, 2.84775901f, -2.84775901f, 2.84775901f };
static const __m256 _ZW11_c = { 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f, 0.195090324f };
static const __m256 _ZW11_s = { -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f, -0.195090324f, 0.195090324f };
static const __m256 _ZW12_c = { -0.198912367f, -0.198912367f, -0.198912367f, -0.198912367f, -0.198912367f, -0.198912367f, -0.198912367f, -0.198912367f };
static const __m256 _ZW12_s = { 0.198912367f, -0.198912367f, 0.198912367f, -0.198912367f, 0.198912367f, -0.198912367f, 0.198912367f, -0.198912367f };
static const __m256 _ZW13_c = { 1.76536691f, 1.76536691f, 1.76536691f, 1.76536691f, 1.76536691f, 1.76536691f, 1.76536691f, 1.76536691f };
static const __m256 _ZW13_s = { -1.76536691f, 1.76536691f, -1.76536691f, 1.76536691f, -1.76536691f, 1.76536691f, -1.76536691f, 1.76536691f };
static const __m256 _ZW14_c = { 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f, 0.555570245f };
static const __m256 _ZW14_s = { -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f, -0.555570245f, 0.555570245f };
static const __m256 _ZW15_c = { 0.668178618f, 0.668178618f, 0.668178618f, 0.668178618f, 0.668178618f, 0.668178618f, 0.668178618f, 0.668178618f };
static const __m256 _ZW15_s = { -0.668178618f, 0.668178618f, -0.668178618f, 0.668178618f, -0.668178618f, 0.668178618f, -0.668178618f, 0.668178618f };
static const __m256 _ZW16_c = { -5.02733946f, -5.02733946f, -5.02733946f, -5.02733946f, -5.02733946f, -5.02733946f, -5.02733946f, -5.02733946f };
static const __m256 _ZW16_s = { 5.02733946f, -5.02733946f, 5.02733946f, -5.02733946f, 5.02733946f, -5.02733946f, 5.02733946f, -5.02733946f };
static const __m256 _ZW17_c = { 0.234633133f, 0.234633133f, 0.234633133f, 0.234633133f, 0.234633133f, 0.234633133f, 0.234633133f, 0.234633133f };
static const __m256 _ZW17_s = { -0.234633133f, 0.234633133f, -0.234633133f, 0.234633133f, -0.234633133f, 0.234633133f, -0.234633133f, 0.234633133f };
static const __m256 _ZW18_c = { 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f, 0.831469595f };
static const __m256 _ZW18_s = { -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f, -0.831469595f, 0.831469595f };
static const __m256 _ZW19_c = { 0.198912367f, 0.198912367f, 0.198912367f, 0.198912367f, 0.198912367f, 0.198912367f, 0.198912367f, 0.198912367f };
static const __m256 _ZW19_s = { -0.198912367f, 0.198912367f, -0.198912367f, 0.198912367f, -0.198912367f, 0.198912367f, -0.198912367f, 0.198912367f };
static const __m256 _ZW2_c = { 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f };
static const __m256 _ZW2_s = { -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f };
static const __m256 _ZW20_c = { -0.847759068f, -0.847759068f, -0.847759068f, -0.847759068f, -0.847759068f, -0.847759068f, -0.847759068f, -0.847759068f };
static const __m256 _ZW20_s = { 0.847759068f, -0.847759068f, 0.847759068f, -0.847759068f, 0.847759068f, -0.847759068f, 0.847759068f, -0.847759068f };
static const __m256 _ZW21_c = { 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f, 0.980785251f };
static const __m256 _ZW21_s = { -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f, -0.980785251f, 0.980785251f };
static const __m256 _ZW3_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m256 _ZW3_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m256 _ZW4_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m256 _ZW4_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m256 _ZW5_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m256 _ZW5_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m256 _ZW6_c = { -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f };
static const __m256 _ZW6_s = { 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f };
static const __m256 _ZW7_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m256 _ZW7_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m256 _ZW8_c = { 5.02733946f, 5.02733946f, 5.02733946f, 5.02733946f, 5.02733946f, 5.02733946f, 5.02733946f, 5.02733946f };
static const __m256 _ZW8_s = { -5.02733946f, 5.02733946f, -5.02733946f, 5.02733946f, -5.02733946f, 5.02733946f, -5.02733946f, 5.02733946f };
static const __m256 _ZW9_c = { 1.49660575f, 1.49660575f, 1.49660575f, 1.49660575f, 1.49660575f, 1.49660575f, 1.49660575f, 1.49660575f };
static const __m256 _ZW9_s = { -1.49660575f, 1.49660575f, -1.49660575f, 1.49660575f, -1.49660575f, 1.49660575f, -1.49660575f, 1.49660575f };
/* W_256^(m k1) for m = 4q .. 4q+3 (the lanes), times the leg DFT's pending factor of output k1:
 * record (q, k1 >= 1) at float (q * 31 + k1 - 1) * 16 = WR [c c] per lane, then WI [s s] per lane */
static const float TW_radix256_z_mono32x8yi_bwd_avx512_f32[992] __attribute__((aligned(64))) = {
    1.0f, 1.0f, 0.999698818f, 0.999698818f, 0.99879545f, 0.99879545f, 0.997290432f, 0.997290432f,
    0.0f, 0.0f, 0.024541229f, 0.024541229f, 0.0490676761f, 0.0490676761f, 0.0735645667f, 0.0735645667f,
    1.0f, 1.0f, 0.99879545f, 0.99879545f, 0.99518472f, 0.99518472f, 0.989176512f, 0.989176512f,
    0.0f, 0.0f, 0.0490676761f, 0.0490676761f, 0.0980171412f, 0.0980171412f, 0.146730468f, 0.146730468f,
    1.0f, 1.0f, 0.997290432f, 0.997290432f, 0.989176512f, 0.989176512f, 0.975702107f, 0.975702107f,
    0.0f, 0.0f, 0.0735645667f, 0.0735645667f, 0.146730468f, 0.146730468f, 0.219101235f, 0.219101235f,
    1.0f, 1.0f, 0.99518472f, 0.99518472f, 0.980785251f, 0.980785251f, 0.956940353f, 0.956940353f,
    0.0f, 0.0f, 0.0980171412f, 0.0980171412f, 0.195090324f, 0.195090324f, 0.290284663f, 0.290284663f,
    1.0f, 1.0f, 0.992479563f, 0.992479563f, 0.970031261f, 0.970031261f, 0.932992816f, 0.932992816f,
    0.0f, 0.0f, 0.122410677f, 0.122410677f, 0.242980182f, 0.242980182f, 0.359895051f, 0.359895051f,
    1.0f, 1.0f, 0.989176512f, 0.989176512f, 0.956940353f, 0.956940353f, 0.903989315f, 0.903989315f,
    0.0f, 0.0f, 0.146730468f, 0.146730468f, 0.290284663f, 0.290284663f, 0.427555084f, 0.427555084f,
    1.0f, 1.0f, 0.985277653f, 0.985277653f, 0.941544056f, 0.941544056f, 0.870086968f, 0.870086968f,
    0.0f, 0.0f, 0.170961887f, 0.170961887f, 0.336889863f, 0.336889863f, 0.492898196f, 0.492898196f,
    1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f,
    0.0f, 0.0f, 0.195090324f, 0.195090324f, 0.382683426f, 0.382683426f, 0.555570245f, 0.555570245f,
    1.0f, 1.0f, 0.975702107f, 0.975702107f, 0.903989315f, 0.903989315f, 0.78834641f, 0.78834641f,
    0.0f, 0.0f, 0.219101235f, 0.219101235f, 0.427555084f, 0.427555084f, 0.615231574f, 0.615231574f,
    1.0f, 1.0f, 0.970031261f, 0.970031261f, 0.881921291f, 0.881921291f, 0.740951121f, 0.740951121f,
    0.0f, 0.0f, 0.242980182f, 0.242980182f, 0.471396744f, 0.471396744f, 0.671558976f, 0.671558976f,
    1.0f, 1.0f, 0.963776052f, 0.963776052f, 0.857728601f, 0.857728601f, 0.689540565f, 0.689540565f,
    0.0f, 0.0f, 0.266712755f, 0.266712755f, 0.514102757f, 0.514102757f, 0.724247098f, 0.724247098f,
    1.0f, 1.0f, 0.956940353f, 0.956940353f, 0.831469595f, 0.831469595f, 0.634393275f, 0.634393275f,
    0.0f, 0.0f, 0.290284663f, 0.290284663f, 0.555570245f, 0.555570245f, 0.773010433f, 0.773010433f,
    1.0f, 1.0f, 0.949528158f, 0.949528158f, 0.803207517f, 0.803207517f, 0.575808167f, 0.575808167f,
    0.0f, 0.0f, 0.313681751f, 0.313681751f, 0.59569931f, 0.59569931f, 0.817584813f, 0.817584813f,
    1.0f, 1.0f, 0.941544056f, 0.941544056f, 0.773010433f, 0.773010433f, 0.514102757f, 0.514102757f,
    0.0f, 0.0f, 0.336889863f, 0.336889863f, 0.634393275f, 0.634393275f, 0.857728601f, 0.857728601f,
    1.0f, 1.0f, 0.932992816f, 0.932992816f, 0.740951121f, 0.740951121f, 0.449611336f, 0.449611336f,
    0.0f, 0.0f, 0.359895051f, 0.359895051f, 0.671558976f, 0.671558976f, 0.893224299f, 0.893224299f,
    1.0f, 1.0f, 0.923879504f, 0.923879504f, 0.707106769f, 0.707106769f, 0.382683426f, 0.382683426f,
    0.0f, 0.0f, 0.382683426f, 0.382683426f, 0.707106769f, 0.707106769f, 0.923879504f, 0.923879504f,
    1.0f, 1.0f, 0.914209783f, 0.914209783f, 0.671558976f, 0.671558976f, 0.313681751f, 0.313681751f,
    0.0f, 0.0f, 0.405241311f, 0.405241311f, 0.740951121f, 0.740951121f, 0.949528158f, 0.949528158f,
    1.0f, 1.0f, 0.903989315f, 0.903989315f, 0.634393275f, 0.634393275f, 0.242980182f, 0.242980182f,
    0.0f, 0.0f, 0.427555084f, 0.427555084f, 0.773010433f, 0.773010433f, 0.970031261f, 0.970031261f,
    1.0f, 1.0f, 0.893224299f, 0.893224299f, 0.59569931f, 0.59569931f, 0.170961887f, 0.170961887f,
    0.0f, 0.0f, 0.449611336f, 0.449611336f, 0.803207517f, 0.803207517f, 0.985277653f, 0.985277653f,
    1.0f, 1.0f, 0.881921291f, 0.881921291f, 0.555570245f, 0.555570245f, 0.0980171412f, 0.0980171412f,
    0.0f, 0.0f, 0.471396744f, 0.471396744f, 0.831469595f, 0.831469595f, 0.99518472f, 0.99518472f,
    1.0f, 1.0f, 0.870086968f, 0.870086968f, 0.514102757f, 0.514102757f, 0.024541229f, 0.024541229f,
    0.0f, 0.0f, 0.492898196f, 0.492898196f, 0.857728601f, 0.857728601f, 0.999698818f, 0.999698818f,
    1.0f, 1.0f, 0.857728601f, 0.857728601f, 0.471396744f, 0.471396744f, -0.0490676761f, -0.0490676761f,
    0.0f, 0.0f, 0.514102757f, 0.514102757f, 0.881921291f, 0.881921291f, 0.99879545f, 0.99879545f,
    1.0f, 1.0f, 0.84485358f, 0.84485358f, 0.427555084f, 0.427555084f, -0.122410677f, -0.122410677f,
    0.0f, 0.0f, 0.534997642f, 0.534997642f, 0.903989315f, 0.903989315f, 0.992479563f, 0.992479563f,
    1.0f, 1.0f, 0.831469595f, 0.831469595f, 0.382683426f, 0.382683426f, -0.195090324f, -0.195090324f,
    0.0f, 0.0f, 0.555570245f, 0.555570245f, 0.923879504f, 0.923879504f, 0.980785251f, 0.980785251f,
    1.0f, 1.0f, 0.817584813f, 0.817584813f, 0.336889863f, 0.336889863f, -0.266712755f, -0.266712755f,
    0.0f, 0.0f, 0.575808167f, 0.575808167f, 0.941544056f, 0.941544056f, 0.963776052f, 0.963776052f,
    1.0f, 1.0f, 0.803207517f, 0.803207517f, 0.290284663f, 0.290284663f, -0.336889863f, -0.336889863f,
    0.0f, 0.0f, 0.59569931f, 0.59569931f, 0.956940353f, 0.956940353f, 0.941544056f, 0.941544056f,
    1.0f, 1.0f, 0.78834641f, 0.78834641f, 0.242980182f, 0.242980182f, -0.405241311f, -0.405241311f,
    0.0f, 0.0f, 0.615231574f, 0.615231574f, 0.970031261f, 0.970031261f, 0.914209783f, 0.914209783f,
    1.0f, 1.0f, 0.773010433f, 0.773010433f, 0.195090324f, 0.195090324f, -0.471396744f, -0.471396744f,
    0.0f, 0.0f, 0.634393275f, 0.634393275f, 0.980785251f, 0.980785251f, 0.881921291f, 0.881921291f,
    1.0f, 1.0f, 0.757208824f, 0.757208824f, 0.146730468f, 0.146730468f, -0.534997642f, -0.534997642f,
    0.0f, 0.0f, 0.653172851f, 0.653172851f, 0.989176512f, 0.989176512f, 0.84485358f, 0.84485358f,
    1.0f, 1.0f, 0.740951121f, 0.740951121f, 0.0980171412f, 0.0980171412f, -0.59569931f, -0.59569931f,
    0.0f, 0.0f, 0.671558976f, 0.671558976f, 0.99518472f, 0.99518472f, 0.803207517f, 0.803207517f,
    1.0f, 1.0f, 0.724247098f, 0.724247098f, 0.0490676761f, 0.0490676761f, -0.653172851f, -0.653172851f,
    0.0f, 0.0f, 0.689540565f, 0.689540565f, 0.99879545f, 0.99879545f, 0.757208824f, 0.757208824f,
    0.99518472f, 0.99518472f, 0.992479563f, 0.992479563f, 0.989176512f, 0.989176512f, 0.985277653f, 0.985277653f,
    0.0980171412f, 0.0980171412f, 0.122410677f, 0.122410677f, 0.146730468f, 0.146730468f, 0.170961887f, 0.170961887f,
    0.980785251f, 0.980785251f, 0.970031261f, 0.970031261f, 0.956940353f, 0.956940353f, 0.941544056f, 0.941544056f,
    0.195090324f, 0.195090324f, 0.242980182f, 0.242980182f, 0.290284663f, 0.290284663f, 0.336889863f, 0.336889863f,
    0.956940353f, 0.956940353f, 0.932992816f, 0.932992816f, 0.903989315f, 0.903989315f, 0.870086968f, 0.870086968f,
    0.290284663f, 0.290284663f, 0.359895051f, 0.359895051f, 0.427555084f, 0.427555084f, 0.492898196f, 0.492898196f,
    0.923879504f, 0.923879504f, 0.881921291f, 0.881921291f, 0.831469595f, 0.831469595f, 0.773010433f, 0.773010433f,
    0.382683426f, 0.382683426f, 0.471396744f, 0.471396744f, 0.555570245f, 0.555570245f, 0.634393275f, 0.634393275f,
    0.881921291f, 0.881921291f, 0.817584813f, 0.817584813f, 0.740951121f, 0.740951121f, 0.653172851f, 0.653172851f,
    0.471396744f, 0.471396744f, 0.575808167f, 0.575808167f, 0.671558976f, 0.671558976f, 0.757208824f, 0.757208824f,
    0.831469595f, 0.831469595f, 0.740951121f, 0.740951121f, 0.634393275f, 0.634393275f, 0.514102757f, 0.514102757f,
    0.555570245f, 0.555570245f, 0.671558976f, 0.671558976f, 0.773010433f, 0.773010433f, 0.857728601f, 0.857728601f,
    0.773010433f, 0.773010433f, 0.653172851f, 0.653172851f, 0.514102757f, 0.514102757f, 0.359895051f, 0.359895051f,
    0.634393275f, 0.634393275f, 0.757208824f, 0.757208824f, 0.857728601f, 0.857728601f, 0.932992816f, 0.932992816f,
    0.707106769f, 0.707106769f, 0.555570245f, 0.555570245f, 0.382683426f, 0.382683426f, 0.195090324f, 0.195090324f,
    0.707106769f, 0.707106769f, 0.831469595f, 0.831469595f, 0.923879504f, 0.923879504f, 0.980785251f, 0.980785251f,
    0.634393275f, 0.634393275f, 0.449611336f, 0.449611336f, 0.242980182f, 0.242980182f, 0.024541229f, 0.024541229f,
    0.773010433f, 0.773010433f, 0.893224299f, 0.893224299f, 0.970031261f, 0.970031261f, 0.999698818f, 0.999698818f,
    0.555570245f, 0.555570245f, 0.336889863f, 0.336889863f, 0.0980171412f, 0.0980171412f, -0.146730468f, -0.146730468f,
    0.831469595f, 0.831469595f, 0.941544056f, 0.941544056f, 0.99518472f, 0.99518472f, 0.989176512f, 0.989176512f,
    0.471396744f, 0.471396744f, 0.219101235f, 0.219101235f, -0.0490676761f, -0.0490676761f, -0.313681751f, -0.313681751f,
    0.881921291f, 0.881921291f, 0.975702107f, 0.975702107f, 0.99879545f, 0.99879545f, 0.949528158f, 0.949528158f,
    0.382683426f, 0.382683426f, 0.0980171412f, 0.0980171412f, -0.195090324f, -0.195090324f, -0.471396744f, -0.471396744f,
    0.923879504f, 0.923879504f, 0.99518472f, 0.99518472f, 0.980785251f, 0.980785251f, 0.881921291f, 0.881921291f,
    0.290284663f, 0.290284663f, -0.024541229f, -0.024541229f, -0.336889863f, -0.336889863f, -0.615231574f, -0.615231574f,
    0.956940353f, 0.956940353f, 0.999698818f, 0.999698818f, 0.941544056f, 0.941544056f, 0.78834641f, 0.78834641f,
    0.195090324f, 0.195090324f, -0.146730468f, -0.146730468f, -0.471396744f, -0.471396744f, -0.740951121f, -0.740951121f,
    0.980785251f, 0.980785251f, 0.989176512f, 0.989176512f, 0.881921291f, 0.881921291f, 0.671558976f, 0.671558976f,
    0.0980171412f, 0.0980171412f, -0.266712755f, -0.266712755f, -0.59569931f, -0.59569931f, -0.84485358f, -0.84485358f,
    0.99518472f, 0.99518472f, 0.963776052f, 0.963776052f, 0.803207517f, 0.803207517f, 0.534997642f, 0.534997642f,
    0.0f, 0.0f, -0.382683426f, -0.382683426f, -0.707106769f, -0.707106769f, -0.923879504f, -0.923879504f,
    1.0f, 1.0f, 0.923879504f, 0.923879504f, 0.707106769f, 0.707106769f, 0.382683426f, 0.382683426f,
    -0.0980171412f, -0.0980171412f, -0.492898196f, -0.492898196f, -0.803207517f, -0.803207517f, -0.975702107f, -0.975702107f,
    0.99518472f, 0.99518472f, 0.870086968f, 0.870086968f, 0.59569931f, 0.59569931f, 0.219101235f, 0.219101235f,
    -0.195090324f, -0.195090324f, -0.59569931f, -0.59569931f, -0.881921291f, -0.881921291f, -0.99879545f, -0.99879545f,
    0.980785251f, 0.980785251f, 0.803207517f, 0.803207517f, 0.471396744f, 0.471396744f, 0.0490676761f, 0.0490676761f,
    -0.290284663f, -0.290284663f, -0.689540565f, -0.689540565f, -0.941544056f, -0.941544056f, -0.992479563f, -0.992479563f,
    0.956940353f, 0.956940353f, 0.724247098f, 0.724247098f, 0.336889863f, 0.336889863f, -0.122410677f, -0.122410677f,
    -0.382683426f, -0.382683426f, -0.773010433f, -0.773010433f, -0.980785251f, -0.980785251f, -0.956940353f, -0.956940353f,
    0.923879504f, 0.923879504f, 0.634393275f, 0.634393275f, 0.195090324f, 0.195090324f, -0.290284663f, -0.290284663f,
    -0.471396744f, -0.471396744f, -0.84485358f, -0.84485358f, -0.99879545f, -0.99879545f, -0.893224299f, -0.893224299f,
    0.881921291f, 0.881921291f, 0.534997642f, 0.534997642f, 0.0490676761f, 0.0490676761f, -0.449611336f, -0.449611336f,
    -0.555570245f, -0.555570245f, -0.903989315f, -0.903989315f, -0.99518472f, -0.99518472f, -0.803207517f, -0.803207517f,
    0.831469595f, 0.831469595f, 0.427555084f, 0.427555084f, -0.0980171412f, -0.0980171412f, -0.59569931f, -0.59569931f,
    -0.634393275f, -0.634393275f, -0.949528158f, -0.949528158f, -0.970031261f, -0.970031261f, -0.689540565f, -0.689540565f,
    0.773010433f, 0.773010433f, 0.313681751f, 0.313681751f, -0.242980182f, -0.242980182f, -0.724247098f, -0.724247098f,
    -0.707106769f, -0.707106769f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, -0.555570245f, -0.555570245f,
    0.707106769f, 0.707106769f, 0.195090324f, 0.195090324f, -0.382683426f, -0.382683426f, -0.831469595f, -0.831469595f,
    -0.773010433f, -0.773010433f, -0.997290432f, -0.997290432f, -0.857728601f, -0.857728601f, -0.405241311f, -0.405241311f,
    0.634393275f, 0.634393275f, 0.0735645667f, 0.0735645667f, -0.514102757f, -0.514102757f, -0.914209783f, -0.914209783f,
    -0.831469595f, -0.831469595f, -0.99879545f, -0.99879545f, -0.773010433f, -0.773010433f, -0.242980182f, -0.242980182f,
    0.555570245f, 0.555570245f, -0.0490676761f, -0.0490676761f, -0.634393275f, -0.634393275f, -0.970031261f, -0.970031261f,
    -0.881921291f, -0.881921291f, -0.985277653f, -0.985277653f, -0.671558976f, -0.671558976f, -0.0735645667f, -0.0735645667f,
    0.471396744f, 0.471396744f, -0.170961887f, -0.170961887f, -0.740951121f, -0.740951121f, -0.997290432f, -0.997290432f,
    -0.923879504f, -0.923879504f, -0.956940353f, -0.956940353f, -0.555570245f, -0.555570245f, 0.0980171412f, 0.0980171412f,
    0.382683426f, 0.382683426f, -0.290284663f, -0.290284663f, -0.831469595f, -0.831469595f, -0.99518472f, -0.99518472f,
    -0.956940353f, -0.956940353f, -0.914209783f, -0.914209783f, -0.427555084f, -0.427555084f, 0.266712755f, 0.266712755f,
    0.290284663f, 0.290284663f, -0.405241311f, -0.405241311f, -0.903989315f, -0.903989315f, -0.963776052f, -0.963776052f,
    -0.980785251f, -0.980785251f, -0.857728601f, -0.857728601f, -0.290284663f, -0.290284663f, 0.427555084f, 0.427555084f,
    0.195090324f, 0.195090324f, -0.514102757f, -0.514102757f, -0.956940353f, -0.956940353f, -0.903989315f, -0.903989315f,
    -0.99518472f, -0.99518472f, -0.78834641f, -0.78834641f, -0.146730468f, -0.146730468f, 0.575808167f, 0.575808167f,
    0.0980171412f, 0.0980171412f, -0.615231574f, -0.615231574f, -0.989176512f, -0.989176512f, -0.817584813f, -0.817584813f,
};

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix256_z_mono32x8yi_bwd_avx512_f32(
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
    for (size_t q = 0; q < 2; ++q) {
        const float *pi = zin + 8 * q;
        const float *pt = TW_radix256_z_mono32x8yi_bwd_avx512_f32 + q * 496;
        float *po = P + q * 256;
        { /* level 1: columns 4q .. 4q+3: DFT_32 of the legs, the table twiddles, rows 4q .. 4q+3 into the plane */
        const __m256 z0 = _mm256_loadu_ps(&pi[0]);
        const __m256 z16 = _mm256_loadu_ps(&pi[256]);
        const __m256 z32 = _mm256_fnmadd_ps(z16, _ZW0_c, z0);
        const __m256 z33 = _mm256_add_ps(z0, z16);
        const __m256 z8 = _mm256_loadu_ps(&pi[128]);
        const __m256 z24 = _mm256_loadu_ps(&pi[384]);
        const __m256 z34 = _mm256_fnmadd_ps(z24, _ZW0_c, z8);
        const __m256 z35 = _mm256_add_ps(z8, z24);
        const __m256 z36 = _mm256_fnmadd_ps(z35, _ZW0_c, z33);
        const __m256 z37 = _mm256_add_ps(z33, z35);
        const __m256 z38 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z34, 0xB1), z32);
        const __m256 z39 = _mm256_addsub_ps(z32, _mm256_permute_ps(z34, 0xB1));
        const __m256 z2 = _mm256_loadu_ps(&pi[32]);
        const __m256 z18 = _mm256_loadu_ps(&pi[288]);
        const __m256 z40 = _mm256_fnmadd_ps(z18, _ZW0_c, z2);
        const __m256 z41 = _mm256_add_ps(z2, z18);
        const __m256 z10 = _mm256_loadu_ps(&pi[160]);
        const __m256 z26 = _mm256_loadu_ps(&pi[416]);
        const __m256 z42 = _mm256_fnmadd_ps(z26, _ZW0_c, z10);
        const __m256 z43 = _mm256_add_ps(z10, z26);
        const __m256 z44 = _mm256_fnmadd_ps(z43, _ZW0_c, z41);
        const __m256 z45 = _mm256_add_ps(z41, z43);
        const __m256 z46 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z42, 0xB1), z40);
        const __m256 z47 = _mm256_addsub_ps(z40, _mm256_permute_ps(z42, 0xB1));
        const __m256 z4 = _mm256_loadu_ps(&pi[64]);
        const __m256 z20 = _mm256_loadu_ps(&pi[320]);
        const __m256 z48 = _mm256_fnmadd_ps(z20, _ZW0_c, z4);
        const __m256 z49 = _mm256_add_ps(z4, z20);
        const __m256 z12 = _mm256_loadu_ps(&pi[192]);
        const __m256 z28 = _mm256_loadu_ps(&pi[448]);
        const __m256 z50 = _mm256_fnmadd_ps(z28, _ZW0_c, z12);
        const __m256 z51 = _mm256_add_ps(z12, z28);
        const __m256 z52 = _mm256_fnmadd_ps(z51, _ZW0_c, z49);
        const __m256 z53 = _mm256_add_ps(z49, z51);
        const __m256 z54 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z50, 0xB1), z48);
        const __m256 z55 = _mm256_addsub_ps(z48, _mm256_permute_ps(z50, 0xB1));
        const __m256 z6 = _mm256_loadu_ps(&pi[96]);
        const __m256 z22 = _mm256_loadu_ps(&pi[352]);
        const __m256 z56 = _mm256_fnmadd_ps(z22, _ZW0_c, z6);
        const __m256 z57 = _mm256_add_ps(z6, z22);
        const __m256 z14 = _mm256_loadu_ps(&pi[224]);
        const __m256 z30 = _mm256_loadu_ps(&pi[480]);
        const __m256 z58 = _mm256_fnmadd_ps(z30, _ZW0_c, z14);
        const __m256 z59 = _mm256_add_ps(z14, z30);
        const __m256 z60 = _mm256_fnmadd_ps(z59, _ZW0_c, z57);
        const __m256 z61 = _mm256_add_ps(z57, z59);
        const __m256 z62 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z58, 0xB1), z56);
        const __m256 z63 = _mm256_addsub_ps(z56, _mm256_permute_ps(z58, 0xB1));
        const __m256 z64 = _mm256_fnmadd_ps(z53, _ZW0_c, z37);
        const __m256 z65 = _mm256_add_ps(z37, z53);
        const __m256 z66 = _mm256_fnmadd_ps(z61, _ZW0_c, z45);
        const __m256 z67 = _mm256_add_ps(z45, z61);
        const __m256 z68 = _mm256_fnmadd_ps(z67, _ZW0_c, z65);
        const __m256 z69 = _mm256_add_ps(z65, z67);
        const __m256 z70 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z66, 0xB1), z64);
        const __m256 z71 = _mm256_addsub_ps(z64, _mm256_permute_ps(z66, 0xB1));
        const __m256 z72 = _mm256_fmaddsub_ps(z47, _ZW1_c, _mm256_permute_ps(z47, 0xB1));
        const __m256 z73 = _mm256_addsub_ps(z55, _mm256_permute_ps(z55, 0xB1));
        const __m256 z74 = _mm256_fmaddsub_ps(z63, _ZW2_c, _mm256_permute_ps(z63, 0xB1));
        const __m256 z75 = _mm256_fnmadd_ps(_ZW3_c, z73, z39);
        const __m256 z76 = _mm256_fmadd_ps(_ZW3_c, z73, z39);
        const __m256 z77 = _mm256_fnmadd_ps(_ZW1_c, z74, z72);
        const __m256 z78 = _mm256_fmadd_ps(_ZW1_c, z74, z72);
        const __m256 z79 = _mm256_fnmadd_ps(_ZW4_c, z78, z76);
        const __m256 z80 = _mm256_fmadd_ps(_ZW4_c, z78, z76);
        const __m256 z81 = _mm256_fnmadd_ps(_ZW4_s, _mm256_permute_ps(z77, 0xB1), z75);
        const __m256 z82 = _mm256_fmadd_ps(_ZW4_s, _mm256_permute_ps(z77, 0xB1), z75);
        const __m256 z83 = _mm256_addsub_ps(z44, _mm256_permute_ps(z44, 0xB1));
        const __m256 z84 = _mm256_fmaddsub_ps(z60, _ZW5_c, _mm256_permute_ps(z60, 0xB1));
        const __m256 z85 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z52, 0xB1), z36);
        const __m256 z86 = _mm256_addsub_ps(z36, _mm256_permute_ps(z52, 0xB1));
        const __m256 z87 = _mm256_fnmadd_ps(z84, _ZW0_c, z83);
        const __m256 z88 = _mm256_add_ps(z83, z84);
        const __m256 z89 = _mm256_fnmadd_ps(_ZW3_c, z88, z86);
        const __m256 z90 = _mm256_fmadd_ps(_ZW3_c, z88, z86);
        const __m256 z91 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z87, 0xB1), z85);
        const __m256 z92 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z87, 0xB1), z85);
        const __m256 z93 = _mm256_fmaddsub_ps(z46, _ZW2_c, _mm256_permute_ps(z46, 0xB1));
        const __m256 z94 = _mm256_fmaddsub_ps(z54, _ZW5_c, _mm256_permute_ps(z54, 0xB1));
        const __m256 z95 = _mm256_fmaddsub_ps(z62, _ZW1_c, _mm256_permute_ps(z62, 0xB1));
        const __m256 z96 = _mm256_fnmadd_ps(_ZW3_c, z94, z38);
        const __m256 z97 = _mm256_fmadd_ps(_ZW3_c, z94, z38);
        const __m256 z98 = _mm256_fnmadd_ps(_ZW6_c, z95, z93);
        const __m256 z99 = _mm256_fmadd_ps(_ZW6_c, z95, z93);
        const __m256 z100 = _mm256_fnmadd_ps(_ZW7_c, z99, z97);
        const __m256 z101 = _mm256_fmadd_ps(_ZW7_c, z99, z97);
        const __m256 z102 = _mm256_fnmadd_ps(_ZW7_s, _mm256_permute_ps(z98, 0xB1), z96);
        const __m256 z103 = _mm256_fmadd_ps(_ZW7_s, _mm256_permute_ps(z98, 0xB1), z96);
        const __m256 z1 = _mm256_loadu_ps(&pi[16]);
        const __m256 z17 = _mm256_loadu_ps(&pi[272]);
        const __m256 z104 = _mm256_fnmadd_ps(z17, _ZW0_c, z1);
        const __m256 z105 = _mm256_add_ps(z1, z17);
        const __m256 z5 = _mm256_loadu_ps(&pi[80]);
        const __m256 z21 = _mm256_loadu_ps(&pi[336]);
        const __m256 z106 = _mm256_fnmadd_ps(z21, _ZW0_c, z5);
        const __m256 z107 = _mm256_add_ps(z5, z21);
        const __m256 z9 = _mm256_loadu_ps(&pi[144]);
        const __m256 z25 = _mm256_loadu_ps(&pi[400]);
        const __m256 z108 = _mm256_fnmadd_ps(z25, _ZW0_c, z9);
        const __m256 z109 = _mm256_add_ps(z9, z25);
        const __m256 z13 = _mm256_loadu_ps(&pi[208]);
        const __m256 z29 = _mm256_loadu_ps(&pi[464]);
        const __m256 z110 = _mm256_fnmadd_ps(z29, _ZW0_c, z13);
        const __m256 z111 = _mm256_add_ps(z13, z29);
        const __m256 z112 = _mm256_fnmadd_ps(z109, _ZW0_c, z105);
        const __m256 z113 = _mm256_add_ps(z105, z109);
        const __m256 z114 = _mm256_fnmadd_ps(z111, _ZW0_c, z107);
        const __m256 z115 = _mm256_add_ps(z107, z111);
        const __m256 z116 = _mm256_fnmadd_ps(z115, _ZW0_c, z113);
        const __m256 z117 = _mm256_add_ps(z113, z115);
        const __m256 z118 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z114, 0xB1), z112);
        const __m256 z119 = _mm256_addsub_ps(z112, _mm256_permute_ps(z114, 0xB1));
        const __m256 z120 = _mm256_addsub_ps(z106, _mm256_permute_ps(z106, 0xB1));
        const __m256 z121 = _mm256_fmaddsub_ps(z110, _ZW5_c, _mm256_permute_ps(z110, 0xB1));
        const __m256 z122 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z108, 0xB1), z104);
        const __m256 z123 = _mm256_addsub_ps(z104, _mm256_permute_ps(z108, 0xB1));
        const __m256 z124 = _mm256_fnmadd_ps(z121, _ZW0_c, z120);
        const __m256 z125 = _mm256_add_ps(z120, z121);
        const __m256 z126 = _mm256_fnmadd_ps(_ZW3_c, z125, z123);
        const __m256 z127 = _mm256_fmadd_ps(_ZW3_c, z125, z123);
        const __m256 z128 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z124, 0xB1), z122);
        const __m256 z129 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z124, 0xB1), z122);
        const __m256 z3 = _mm256_loadu_ps(&pi[48]);
        const __m256 z19 = _mm256_loadu_ps(&pi[304]);
        const __m256 z130 = _mm256_fnmadd_ps(z19, _ZW0_c, z3);
        const __m256 z131 = _mm256_add_ps(z3, z19);
        const __m256 z7 = _mm256_loadu_ps(&pi[112]);
        const __m256 z23 = _mm256_loadu_ps(&pi[368]);
        const __m256 z132 = _mm256_fnmadd_ps(z23, _ZW0_c, z7);
        const __m256 z133 = _mm256_add_ps(z7, z23);
        const __m256 z11 = _mm256_loadu_ps(&pi[176]);
        const __m256 z27 = _mm256_loadu_ps(&pi[432]);
        const __m256 z134 = _mm256_fnmadd_ps(z27, _ZW0_c, z11);
        const __m256 z135 = _mm256_add_ps(z11, z27);
        const __m256 z15 = _mm256_loadu_ps(&pi[240]);
        const __m256 z31 = _mm256_loadu_ps(&pi[496]);
        const __m256 z136 = _mm256_fnmadd_ps(z31, _ZW0_c, z15);
        const __m256 z137 = _mm256_add_ps(z15, z31);
        const __m256 z138 = _mm256_fnmadd_ps(z135, _ZW0_c, z131);
        const __m256 z139 = _mm256_add_ps(z131, z135);
        const __m256 z140 = _mm256_fnmadd_ps(z137, _ZW0_c, z133);
        const __m256 z141 = _mm256_add_ps(z133, z137);
        const __m256 z142 = _mm256_fnmadd_ps(z141, _ZW0_c, z139);
        const __m256 z143 = _mm256_add_ps(z139, z141);
        const __m256 z144 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z140, 0xB1), z138);
        const __m256 z145 = _mm256_addsub_ps(z138, _mm256_permute_ps(z140, 0xB1));
        const __m256 z146 = _mm256_addsub_ps(z132, _mm256_permute_ps(z132, 0xB1));
        const __m256 z147 = _mm256_fmaddsub_ps(z136, _ZW5_c, _mm256_permute_ps(z136, 0xB1));
        const __m256 z148 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z134, 0xB1), z130);
        const __m256 z149 = _mm256_addsub_ps(z130, _mm256_permute_ps(z134, 0xB1));
        const __m256 z150 = _mm256_fnmadd_ps(z147, _ZW0_c, z146);
        const __m256 z151 = _mm256_add_ps(z146, z147);
        const __m256 z152 = _mm256_fnmadd_ps(_ZW3_c, z151, z149);
        const __m256 z153 = _mm256_fmadd_ps(_ZW3_c, z151, z149);
        const __m256 z154 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z150, 0xB1), z148);
        const __m256 z155 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z150, 0xB1), z148);
        const __m256 z156 = _mm256_fnmadd_ps(z143, _ZW0_c, z117);
        const __m256 z157 = _mm256_add_ps(z117, z143);
        const __m256 z158 = _mm256_fnmadd_ps(z157, _ZW0_c, z69);
        const __m256 z159 = _mm256_add_ps(z69, z157);
        const __m256 z160 = _mm256_fmaddsub_ps(z158, _mm256_loadu_ps(&pt[240]), _mm256_mul_ps(_mm256_loadu_ps(&pt[248]), _mm256_permute_ps(z158, 0xB1)));
        const __m256 z161 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z156, 0xB1), z68);
        const __m256 z162 = _mm256_addsub_ps(z68, _mm256_permute_ps(z156, 0xB1));
        const __m256 z163 = _mm256_fmaddsub_ps(z162, _mm256_loadu_ps(&pt[112]), _mm256_mul_ps(_mm256_loadu_ps(&pt[120]), _mm256_permute_ps(z162, 0xB1)));
        const __m256 z164 = _mm256_fmaddsub_ps(z161, _mm256_loadu_ps(&pt[368]), _mm256_mul_ps(_mm256_loadu_ps(&pt[376]), _mm256_permute_ps(z161, 0xB1)));
        const __m256 z165 = _mm256_fmaddsub_ps(z127, _ZW8_c, _mm256_permute_ps(z127, 0xB1));
        const __m256 z166 = _mm256_fmaddsub_ps(z153, _ZW9_c, _mm256_permute_ps(z153, 0xB1));
        const __m256 z167 = _mm256_fnmadd_ps(_ZW10_c, z166, z165);
        const __m256 z168 = _mm256_fmadd_ps(_ZW10_c, z166, z165);
        const __m256 z169 = _mm256_fnmadd_ps(_ZW11_c, z168, z80);
        const __m256 z170 = _mm256_fmadd_ps(_ZW11_c, z168, z80);
        const __m256 z171 = _mm256_fmaddsub_ps(z170, _mm256_loadu_ps(&pt[0]), _mm256_mul_ps(_mm256_loadu_ps(&pt[8]), _mm256_permute_ps(z170, 0xB1)));
        const __m256 z172 = _mm256_fmaddsub_ps(z169, _mm256_loadu_ps(&pt[256]), _mm256_mul_ps(_mm256_loadu_ps(&pt[264]), _mm256_permute_ps(z169, 0xB1)));
        const __m256 z173 = _mm256_fnmadd_ps(_ZW11_s, _mm256_permute_ps(z167, 0xB1), z79);
        const __m256 z174 = _mm256_fmadd_ps(_ZW11_s, _mm256_permute_ps(z167, 0xB1), z79);
        const __m256 z175 = _mm256_fmaddsub_ps(z174, _mm256_loadu_ps(&pt[128]), _mm256_mul_ps(_mm256_loadu_ps(&pt[136]), _mm256_permute_ps(z174, 0xB1)));
        const __m256 z176 = _mm256_fmaddsub_ps(z173, _mm256_loadu_ps(&pt[384]), _mm256_mul_ps(_mm256_loadu_ps(&pt[392]), _mm256_permute_ps(z173, 0xB1)));
        const __m256 z177 = _mm256_fmaddsub_ps(z119, _ZW1_c, _mm256_permute_ps(z119, 0xB1));
        const __m256 z178 = _mm256_fmaddsub_ps(z145, _ZW2_c, _mm256_permute_ps(z145, 0xB1));
        const __m256 z179 = _mm256_fnmadd_ps(_ZW1_c, z178, z177);
        const __m256 z180 = _mm256_fmadd_ps(_ZW1_c, z178, z177);
        const __m256 z181 = _mm256_fnmadd_ps(_ZW4_c, z180, z90);
        const __m256 z182 = _mm256_fmadd_ps(_ZW4_c, z180, z90);
        const __m256 z183 = _mm256_fmaddsub_ps(z182, _mm256_loadu_ps(&pt[16]), _mm256_mul_ps(_mm256_loadu_ps(&pt[24]), _mm256_permute_ps(z182, 0xB1)));
        const __m256 z184 = _mm256_fmaddsub_ps(z181, _mm256_loadu_ps(&pt[272]), _mm256_mul_ps(_mm256_loadu_ps(&pt[280]), _mm256_permute_ps(z181, 0xB1)));
        const __m256 z185 = _mm256_fnmadd_ps(_ZW4_s, _mm256_permute_ps(z179, 0xB1), z89);
        const __m256 z186 = _mm256_fmadd_ps(_ZW4_s, _mm256_permute_ps(z179, 0xB1), z89);
        const __m256 z187 = _mm256_fmaddsub_ps(z186, _mm256_loadu_ps(&pt[144]), _mm256_mul_ps(_mm256_loadu_ps(&pt[152]), _mm256_permute_ps(z186, 0xB1)));
        const __m256 z188 = _mm256_fmaddsub_ps(z185, _mm256_loadu_ps(&pt[400]), _mm256_mul_ps(_mm256_loadu_ps(&pt[408]), _mm256_permute_ps(z185, 0xB1)));
        const __m256 z189 = _mm256_fmaddsub_ps(z129, _ZW9_c, _mm256_permute_ps(z129, 0xB1));
        const __m256 z190 = _mm256_fmaddsub_ps(z155, _ZW12_c, _mm256_permute_ps(z155, 0xB1));
        const __m256 z191 = _mm256_fnmadd_ps(_ZW13_c, z190, z189);
        const __m256 z192 = _mm256_fmadd_ps(_ZW13_c, z190, z189);
        const __m256 z193 = _mm256_fnmadd_ps(_ZW14_c, z192, z101);
        const __m256 z194 = _mm256_fmadd_ps(_ZW14_c, z192, z101);
        const __m256 z195 = _mm256_fmaddsub_ps(z194, _mm256_loadu_ps(&pt[32]), _mm256_mul_ps(_mm256_loadu_ps(&pt[40]), _mm256_permute_ps(z194, 0xB1)));
        const __m256 z196 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z159), _mm256_castps_pd(z171)));
        _mm_storeu_ps(&po[0], _mm256_castps256_ps128(z196));
        _mm_storeu_ps(&po[128], _mm256_extractf128_ps(z196, 1));
        const __m256 z197 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z159), _mm256_castps_pd(z171)));
        _mm_storeu_ps(&po[64], _mm256_castps256_ps128(z197));
        _mm_storeu_ps(&po[192], _mm256_extractf128_ps(z197, 1));
        const __m256 z198 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z183), _mm256_castps_pd(z195)));
        _mm_storeu_ps(&po[4], _mm256_castps256_ps128(z198));
        _mm_storeu_ps(&po[132], _mm256_extractf128_ps(z198, 1));
        const __m256 z199 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z183), _mm256_castps_pd(z195)));
        _mm_storeu_ps(&po[68], _mm256_castps256_ps128(z199));
        _mm_storeu_ps(&po[196], _mm256_extractf128_ps(z199, 1));
        const __m256 z200 = _mm256_fmaddsub_ps(z193, _mm256_loadu_ps(&pt[288]), _mm256_mul_ps(_mm256_loadu_ps(&pt[296]), _mm256_permute_ps(z193, 0xB1)));
        const __m256 z201 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z160), _mm256_castps_pd(z172)));
        _mm_storeu_ps(&po[32], _mm256_castps256_ps128(z201));
        _mm_storeu_ps(&po[160], _mm256_extractf128_ps(z201, 1));
        const __m256 z202 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z160), _mm256_castps_pd(z172)));
        _mm_storeu_ps(&po[96], _mm256_castps256_ps128(z202));
        _mm_storeu_ps(&po[224], _mm256_extractf128_ps(z202, 1));
        const __m256 z203 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z184), _mm256_castps_pd(z200)));
        _mm_storeu_ps(&po[36], _mm256_castps256_ps128(z203));
        _mm_storeu_ps(&po[164], _mm256_extractf128_ps(z203, 1));
        const __m256 z204 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z184), _mm256_castps_pd(z200)));
        _mm_storeu_ps(&po[100], _mm256_castps256_ps128(z204));
        _mm_storeu_ps(&po[228], _mm256_extractf128_ps(z204, 1));
        const __m256 z205 = _mm256_fnmadd_ps(_ZW14_s, _mm256_permute_ps(z191, 0xB1), z100);
        const __m256 z206 = _mm256_fmadd_ps(_ZW14_s, _mm256_permute_ps(z191, 0xB1), z100);
        const __m256 z207 = _mm256_fmaddsub_ps(z206, _mm256_loadu_ps(&pt[160]), _mm256_mul_ps(_mm256_loadu_ps(&pt[168]), _mm256_permute_ps(z206, 0xB1)));
        const __m256 z208 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z163), _mm256_castps_pd(z175)));
        _mm_storeu_ps(&po[16], _mm256_castps256_ps128(z208));
        _mm_storeu_ps(&po[144], _mm256_extractf128_ps(z208, 1));
        const __m256 z209 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z163), _mm256_castps_pd(z175)));
        _mm_storeu_ps(&po[80], _mm256_castps256_ps128(z209));
        _mm_storeu_ps(&po[208], _mm256_extractf128_ps(z209, 1));
        const __m256 z210 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z187), _mm256_castps_pd(z207)));
        _mm_storeu_ps(&po[20], _mm256_castps256_ps128(z210));
        _mm_storeu_ps(&po[148], _mm256_extractf128_ps(z210, 1));
        const __m256 z211 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z187), _mm256_castps_pd(z207)));
        _mm_storeu_ps(&po[84], _mm256_castps256_ps128(z211));
        _mm_storeu_ps(&po[212], _mm256_extractf128_ps(z211, 1));
        const __m256 z212 = _mm256_fmaddsub_ps(z205, _mm256_loadu_ps(&pt[416]), _mm256_mul_ps(_mm256_loadu_ps(&pt[424]), _mm256_permute_ps(z205, 0xB1)));
        const __m256 z213 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z164), _mm256_castps_pd(z176)));
        _mm_storeu_ps(&po[48], _mm256_castps256_ps128(z213));
        _mm_storeu_ps(&po[176], _mm256_extractf128_ps(z213, 1));
        const __m256 z214 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z164), _mm256_castps_pd(z176)));
        _mm_storeu_ps(&po[112], _mm256_castps256_ps128(z214));
        _mm_storeu_ps(&po[240], _mm256_extractf128_ps(z214, 1));
        const __m256 z215 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z188), _mm256_castps_pd(z212)));
        _mm_storeu_ps(&po[52], _mm256_castps256_ps128(z215));
        _mm_storeu_ps(&po[180], _mm256_extractf128_ps(z215, 1));
        const __m256 z216 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z188), _mm256_castps_pd(z212)));
        _mm_storeu_ps(&po[116], _mm256_castps256_ps128(z216));
        _mm_storeu_ps(&po[244], _mm256_extractf128_ps(z216, 1));
        const __m256 z217 = _mm256_addsub_ps(z116, _mm256_permute_ps(z116, 0xB1));
        const __m256 z218 = _mm256_fmaddsub_ps(z142, _ZW5_c, _mm256_permute_ps(z142, 0xB1));
        const __m256 z219 = _mm256_fnmadd_ps(z218, _ZW0_c, z217);
        const __m256 z220 = _mm256_add_ps(z217, z218);
        const __m256 z221 = _mm256_fnmadd_ps(_ZW3_c, z220, z71);
        const __m256 z222 = _mm256_fmadd_ps(_ZW3_c, z220, z71);
        const __m256 z223 = _mm256_fmaddsub_ps(z222, _mm256_loadu_ps(&pt[48]), _mm256_mul_ps(_mm256_loadu_ps(&pt[56]), _mm256_permute_ps(z222, 0xB1)));
        const __m256 z224 = _mm256_fmaddsub_ps(z221, _mm256_loadu_ps(&pt[304]), _mm256_mul_ps(_mm256_loadu_ps(&pt[312]), _mm256_permute_ps(z221, 0xB1)));
        const __m256 z225 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z219, 0xB1), z70);
        const __m256 z226 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z219, 0xB1), z70);
        const __m256 z227 = _mm256_fmaddsub_ps(z226, _mm256_loadu_ps(&pt[176]), _mm256_mul_ps(_mm256_loadu_ps(&pt[184]), _mm256_permute_ps(z226, 0xB1)));
        const __m256 z228 = _mm256_fmaddsub_ps(z225, _mm256_loadu_ps(&pt[432]), _mm256_mul_ps(_mm256_loadu_ps(&pt[440]), _mm256_permute_ps(z225, 0xB1)));
        const __m256 z229 = _mm256_fmaddsub_ps(z126, _ZW15_c, _mm256_permute_ps(z126, 0xB1));
        const __m256 z230 = _mm256_fmaddsub_ps(z152, _ZW16_c, _mm256_permute_ps(z152, 0xB1));
        const __m256 z231 = _mm256_fnmadd_ps(_ZW17_c, z230, z229);
        const __m256 z232 = _mm256_fmadd_ps(_ZW17_c, z230, z229);
        const __m256 z233 = _mm256_fnmadd_ps(_ZW18_c, z232, z82);
        const __m256 z234 = _mm256_fmadd_ps(_ZW18_c, z232, z82);
        const __m256 z235 = _mm256_fmaddsub_ps(z234, _mm256_loadu_ps(&pt[64]), _mm256_mul_ps(_mm256_loadu_ps(&pt[72]), _mm256_permute_ps(z234, 0xB1)));
        const __m256 z236 = _mm256_fmaddsub_ps(z233, _mm256_loadu_ps(&pt[320]), _mm256_mul_ps(_mm256_loadu_ps(&pt[328]), _mm256_permute_ps(z233, 0xB1)));
        const __m256 z237 = _mm256_fnmadd_ps(_ZW18_s, _mm256_permute_ps(z231, 0xB1), z81);
        const __m256 z238 = _mm256_fmadd_ps(_ZW18_s, _mm256_permute_ps(z231, 0xB1), z81);
        const __m256 z239 = _mm256_fmaddsub_ps(z238, _mm256_loadu_ps(&pt[192]), _mm256_mul_ps(_mm256_loadu_ps(&pt[200]), _mm256_permute_ps(z238, 0xB1)));
        const __m256 z240 = _mm256_fmaddsub_ps(z237, _mm256_loadu_ps(&pt[448]), _mm256_mul_ps(_mm256_loadu_ps(&pt[456]), _mm256_permute_ps(z237, 0xB1)));
        const __m256 z241 = _mm256_fmaddsub_ps(z118, _ZW2_c, _mm256_permute_ps(z118, 0xB1));
        const __m256 z242 = _mm256_fmaddsub_ps(z144, _ZW1_c, _mm256_permute_ps(z144, 0xB1));
        const __m256 z243 = _mm256_fnmadd_ps(_ZW6_c, z242, z241);
        const __m256 z244 = _mm256_fmadd_ps(_ZW6_c, z242, z241);
        const __m256 z245 = _mm256_fnmadd_ps(_ZW7_c, z244, z92);
        const __m256 z246 = _mm256_fmadd_ps(_ZW7_c, z244, z92);
        const __m256 z247 = _mm256_fmaddsub_ps(z246, _mm256_loadu_ps(&pt[80]), _mm256_mul_ps(_mm256_loadu_ps(&pt[88]), _mm256_permute_ps(z246, 0xB1)));
        const __m256 z248 = _mm256_fmaddsub_ps(z245, _mm256_loadu_ps(&pt[336]), _mm256_mul_ps(_mm256_loadu_ps(&pt[344]), _mm256_permute_ps(z245, 0xB1)));
        const __m256 z249 = _mm256_fnmadd_ps(_ZW7_s, _mm256_permute_ps(z243, 0xB1), z91);
        const __m256 z250 = _mm256_fmadd_ps(_ZW7_s, _mm256_permute_ps(z243, 0xB1), z91);
        const __m256 z251 = _mm256_fmaddsub_ps(z250, _mm256_loadu_ps(&pt[208]), _mm256_mul_ps(_mm256_loadu_ps(&pt[216]), _mm256_permute_ps(z250, 0xB1)));
        const __m256 z252 = _mm256_fmaddsub_ps(z249, _mm256_loadu_ps(&pt[464]), _mm256_mul_ps(_mm256_loadu_ps(&pt[472]), _mm256_permute_ps(z249, 0xB1)));
        const __m256 z253 = _mm256_fmaddsub_ps(z128, _ZW19_c, _mm256_permute_ps(z128, 0xB1));
        const __m256 z254 = _mm256_fmaddsub_ps(z154, _ZW15_c, _mm256_permute_ps(z154, 0xB1));
        const __m256 z255 = _mm256_fnmadd_ps(_ZW20_c, z254, z253);
        const __m256 z256 = _mm256_fmadd_ps(_ZW20_c, z254, z253);
        const __m256 z257 = _mm256_fnmadd_ps(_ZW21_c, z256, z103);
        const __m256 z258 = _mm256_fmadd_ps(_ZW21_c, z256, z103);
        const __m256 z259 = _mm256_fmaddsub_ps(z258, _mm256_loadu_ps(&pt[96]), _mm256_mul_ps(_mm256_loadu_ps(&pt[104]), _mm256_permute_ps(z258, 0xB1)));
        const __m256 z260 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z223), _mm256_castps_pd(z235)));
        _mm_storeu_ps(&po[8], _mm256_castps256_ps128(z260));
        _mm_storeu_ps(&po[136], _mm256_extractf128_ps(z260, 1));
        const __m256 z261 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z223), _mm256_castps_pd(z235)));
        _mm_storeu_ps(&po[72], _mm256_castps256_ps128(z261));
        _mm_storeu_ps(&po[200], _mm256_extractf128_ps(z261, 1));
        const __m256 z262 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z247), _mm256_castps_pd(z259)));
        _mm_storeu_ps(&po[12], _mm256_castps256_ps128(z262));
        _mm_storeu_ps(&po[140], _mm256_extractf128_ps(z262, 1));
        const __m256 z263 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z247), _mm256_castps_pd(z259)));
        _mm_storeu_ps(&po[76], _mm256_castps256_ps128(z263));
        _mm_storeu_ps(&po[204], _mm256_extractf128_ps(z263, 1));
        const __m256 z264 = _mm256_fmaddsub_ps(z257, _mm256_loadu_ps(&pt[352]), _mm256_mul_ps(_mm256_loadu_ps(&pt[360]), _mm256_permute_ps(z257, 0xB1)));
        const __m256 z265 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z224), _mm256_castps_pd(z236)));
        _mm_storeu_ps(&po[40], _mm256_castps256_ps128(z265));
        _mm_storeu_ps(&po[168], _mm256_extractf128_ps(z265, 1));
        const __m256 z266 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z224), _mm256_castps_pd(z236)));
        _mm_storeu_ps(&po[104], _mm256_castps256_ps128(z266));
        _mm_storeu_ps(&po[232], _mm256_extractf128_ps(z266, 1));
        const __m256 z267 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z248), _mm256_castps_pd(z264)));
        _mm_storeu_ps(&po[44], _mm256_castps256_ps128(z267));
        _mm_storeu_ps(&po[172], _mm256_extractf128_ps(z267, 1));
        const __m256 z268 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z248), _mm256_castps_pd(z264)));
        _mm_storeu_ps(&po[108], _mm256_castps256_ps128(z268));
        _mm_storeu_ps(&po[236], _mm256_extractf128_ps(z268, 1));
        const __m256 z269 = _mm256_fnmadd_ps(_ZW21_s, _mm256_permute_ps(z255, 0xB1), z102);
        const __m256 z270 = _mm256_fmadd_ps(_ZW21_s, _mm256_permute_ps(z255, 0xB1), z102);
        const __m256 z271 = _mm256_fmaddsub_ps(z270, _mm256_loadu_ps(&pt[224]), _mm256_mul_ps(_mm256_loadu_ps(&pt[232]), _mm256_permute_ps(z270, 0xB1)));
        const __m256 z272 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z227), _mm256_castps_pd(z239)));
        _mm_storeu_ps(&po[24], _mm256_castps256_ps128(z272));
        _mm_storeu_ps(&po[152], _mm256_extractf128_ps(z272, 1));
        const __m256 z273 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z227), _mm256_castps_pd(z239)));
        _mm_storeu_ps(&po[88], _mm256_castps256_ps128(z273));
        _mm_storeu_ps(&po[216], _mm256_extractf128_ps(z273, 1));
        const __m256 z274 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z251), _mm256_castps_pd(z271)));
        _mm_storeu_ps(&po[28], _mm256_castps256_ps128(z274));
        _mm_storeu_ps(&po[156], _mm256_extractf128_ps(z274, 1));
        const __m256 z275 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z251), _mm256_castps_pd(z271)));
        _mm_storeu_ps(&po[92], _mm256_castps256_ps128(z275));
        _mm_storeu_ps(&po[220], _mm256_extractf128_ps(z275, 1));
        const __m256 z276 = _mm256_fmaddsub_ps(z269, _mm256_loadu_ps(&pt[480]), _mm256_mul_ps(_mm256_loadu_ps(&pt[488]), _mm256_permute_ps(z269, 0xB1)));
        const __m256 z277 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z228), _mm256_castps_pd(z240)));
        _mm_storeu_ps(&po[56], _mm256_castps256_ps128(z277));
        _mm_storeu_ps(&po[184], _mm256_extractf128_ps(z277, 1));
        const __m256 z278 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z228), _mm256_castps_pd(z240)));
        _mm_storeu_ps(&po[120], _mm256_castps256_ps128(z278));
        _mm_storeu_ps(&po[248], _mm256_extractf128_ps(z278, 1));
        const __m256 z279 = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(z252), _mm256_castps_pd(z276)));
        _mm_storeu_ps(&po[60], _mm256_castps256_ps128(z279));
        _mm_storeu_ps(&po[188], _mm256_extractf128_ps(z279, 1));
        const __m256 z280 = _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(z252), _mm256_castps_pd(z276)));
        _mm_storeu_ps(&po[124], _mm256_castps256_ps128(z280));
        _mm_storeu_ps(&po[252], _mm256_extractf128_ps(z280, 1));
        }
    }
    for (size_t t = 0; t < 8; ++t) {
        const float *pr = P + 8 * t;
        float *pw = zout + 8 * t;
        { /* level 2: lanes k1 = 4t .. 4t+3: DFT_8 of the rows, from the plane into zout */
        const __m256 z0 = _mm256_loadu_ps(&pr[0]);
        const __m256 z4 = _mm256_loadu_ps(&pr[256]);
        const __m256 z8 = _mm256_fnmadd_ps(z4, _ZW0_c, z0);
        const __m256 z9 = _mm256_add_ps(z0, z4);
        const __m256 z1 = _mm256_loadu_ps(&pr[64]);
        const __m256 z5 = _mm256_loadu_ps(&pr[320]);
        const __m256 z10 = _mm256_fnmadd_ps(z5, _ZW0_c, z1);
        const __m256 z11 = _mm256_add_ps(z1, z5);
        const __m256 z2 = _mm256_loadu_ps(&pr[128]);
        const __m256 z6 = _mm256_loadu_ps(&pr[384]);
        const __m256 z12 = _mm256_fnmadd_ps(z6, _ZW0_c, z2);
        const __m256 z13 = _mm256_add_ps(z2, z6);
        const __m256 z3 = _mm256_loadu_ps(&pr[192]);
        const __m256 z7 = _mm256_loadu_ps(&pr[448]);
        const __m256 z14 = _mm256_fnmadd_ps(z7, _ZW0_c, z3);
        const __m256 z15 = _mm256_add_ps(z3, z7);
        const __m256 z16 = _mm256_fnmadd_ps(z13, _ZW0_c, z9);
        const __m256 z17 = _mm256_add_ps(z9, z13);
        const __m256 z18 = _mm256_fnmadd_ps(z15, _ZW0_c, z11);
        const __m256 z19 = _mm256_add_ps(z11, z15);
        const __m256 z20 = _mm256_fnmadd_ps(z19, _ZW0_c, z17);
        _mm256_storeu_ps(&pw[256], z20);
        const __m256 z21 = _mm256_add_ps(z17, z19);
        _mm256_storeu_ps(&pw[0], z21);
        const __m256 z22 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z18, 0xB1), z16);
        _mm256_storeu_ps(&pw[384], z22);
        const __m256 z23 = _mm256_addsub_ps(z16, _mm256_permute_ps(z18, 0xB1));
        _mm256_storeu_ps(&pw[128], z23);
        const __m256 z24 = _mm256_addsub_ps(z10, _mm256_permute_ps(z10, 0xB1));
        const __m256 z25 = _mm256_fmaddsub_ps(z14, _ZW5_c, _mm256_permute_ps(z14, 0xB1));
        const __m256 z26 = _mm256_fnmadd_ps(_ZW0_s, _mm256_permute_ps(z12, 0xB1), z8);
        const __m256 z27 = _mm256_addsub_ps(z8, _mm256_permute_ps(z12, 0xB1));
        const __m256 z28 = _mm256_fnmadd_ps(z25, _ZW0_c, z24);
        const __m256 z29 = _mm256_add_ps(z24, z25);
        const __m256 z30 = _mm256_fnmadd_ps(_ZW3_c, z29, z27);
        _mm256_storeu_ps(&pw[320], z30);
        const __m256 z31 = _mm256_fmadd_ps(_ZW3_c, z29, z27);
        _mm256_storeu_ps(&pw[64], z31);
        const __m256 z32 = _mm256_fnmadd_ps(_ZW3_s, _mm256_permute_ps(z28, 0xB1), z26);
        _mm256_storeu_ps(&pw[448], z32);
        const __m256 z33 = _mm256_fmadd_ps(_ZW3_s, _mm256_permute_ps(z28, 0xB1), z26);
        _mm256_storeu_ps(&pw[192], z33);
        }
    }
}
