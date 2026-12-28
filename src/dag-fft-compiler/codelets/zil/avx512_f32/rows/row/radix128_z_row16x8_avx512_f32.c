/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix128_z_row16x8_fwd_avx512_f32 - the 128-point forward DFT of every row of a plane, as 16 x
 * 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call transforms count rows of 128 single-precision complex points, each in natural order:
 *   row k is read from zin + 2 k Gs and stored to zout + 2 k OGs, so Gs and OGs are the pitches
 *   of the two planes in complex values. No other argument is used.
 *   Both passes are one straight-line body. Pass 1 takes, for each group of 8 columns, the DFT of
 *   16 points across the registers, multiplies each output by its twiddle, and transposes the
 *   registers. Pass 2 takes the DFT of 8 points across the rows, and stores. Every twiddle is a
 *   constant of the file. Every output depends on every input, so all the loads of a row come
 *   before the first store: zout may be zin, with the same pitch.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4, DFT_8 radix 4, DFT_16 radix
 *   4.
 *
 * Figures, one row, each statement once
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             150: 32 add/sub, 11 mul, 107 fused multiply-add, 0 sign flips
 *   shuffles               105
 *   loads / stores         16 / 16
 *   values alive at once   17 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   gen_radix.exe 128 --cil-k1 --cil-chain 16:8 --cil-rowloop --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f, -2.41421366f };
static const __m512 _ZW1_s = { 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f };
static const __m512 _ZW10_c = { 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW10_s = { -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW11_c = { 0.0f, 0.0f, -0.0491268486f, -0.0491268486f, -0.0984914005f, -0.0984914005f, -0.148335993f, -0.148335993f, -0.198912367f, -0.198912367f, -0.25048697f, -0.25048697f, -0.303346694f, -0.303346694f, -0.357805729f, -0.357805729f };
static const __m512 _ZW11_s = { -0.0f, 0.0f, 0.0491268486f, -0.0491268486f, 0.0984914005f, -0.0984914005f, 0.148335993f, -0.148335993f, 0.198912367f, -0.198912367f, 0.25048697f, -0.25048697f, 0.303346694f, -0.303346694f, 0.357805729f, -0.357805729f };
static const __m512 _ZW12_c = { 0.0f, 0.0f, -0.0984914005f, -0.0984914005f, -0.198912367f, -0.198912367f, -0.303346694f, -0.303346694f, -0.414213568f, -0.414213568f, -0.534511149f, -0.534511149f, -0.668178618f, -0.668178618f, -0.820678771f, -0.820678771f };
static const __m512 _ZW12_s = { -0.0f, 0.0f, 0.0984914005f, -0.0984914005f, 0.198912367f, -0.198912367f, 0.303346694f, -0.303346694f, 0.414213568f, -0.414213568f, 0.534511149f, -0.534511149f, 0.668178618f, -0.668178618f, 0.820678771f, -0.820678771f };
static const __m512 _ZW13_c = { 0.0f, 0.0f, -0.148335993f, -0.148335993f, -0.303346694f, -0.303346694f, -0.472964764f, -0.472964764f, -0.668178618f, -0.668178618f, -0.906347156f, -0.906347156f, -1.21850348f, -1.21850348f, -1.66839921f, -1.66839921f };
static const __m512 _ZW13_s = { -0.0f, 0.0f, 0.148335993f, -0.148335993f, 0.303346694f, -0.303346694f, 0.472964764f, -0.472964764f, 0.668178618f, -0.668178618f, 0.906347156f, -0.906347156f, 1.21850348f, -1.21850348f, 1.66839921f, -1.66839921f };
static const __m512 _ZW14_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f, 0.707106769f, 0.707106769f, 0.555570245f, 0.555570245f, 0.382683426f, 0.382683426f, 0.195090324f, 0.195090324f };
static const __m512 _ZW14_s = { -0.0f, 0.0f, 0.195090324f, -0.195090324f, 0.382683426f, -0.382683426f, 0.555570245f, -0.555570245f, 0.707106769f, -0.707106769f, 0.831469595f, -0.831469595f, 0.923879504f, -0.923879504f, 0.980785251f, -0.980785251f };
static const __m512 _ZW15_c = { 1.0f, 1.0f, 0.970031261f, 0.970031261f, 0.881921291f, 0.881921291f, 0.740951121f, 0.740951121f, 0.555570245f, 0.555570245f, 0.336889863f, 0.336889863f, 0.0980171412f, 0.0980171412f, -0.146730468f, -0.146730468f };
static const __m512 _ZW15_s = { -0.0f, 0.0f, 0.242980182f, -0.242980182f, 0.471396744f, -0.471396744f, 0.671558976f, -0.671558976f, 0.831469595f, -0.831469595f, 0.941544056f, -0.941544056f, 0.99518472f, -0.99518472f, 0.989176512f, -0.989176512f };
static const __m512 _ZW16_c = { 1.0f, 1.0f, 0.956940353f, 0.956940353f, 0.831469595f, 0.831469595f, 0.634393275f, 0.634393275f, 0.382683426f, 0.382683426f, 0.0980171412f, 0.0980171412f, -0.195090324f, -0.195090324f, -0.471396744f, -0.471396744f };
static const __m512 _ZW16_s = { -0.0f, 0.0f, 0.290284663f, -0.290284663f, 0.555570245f, -0.555570245f, 0.773010433f, -0.773010433f, 0.923879504f, -0.923879504f, 0.99518472f, -0.99518472f, 0.980785251f, -0.980785251f, 0.881921291f, -0.881921291f };
static const __m512 _ZW17_c = { 1.0f, 1.0f, 0.941544056f, 0.941544056f, 0.773010433f, 0.773010433f, 0.514102757f, 0.514102757f, 0.195090324f, 0.195090324f, -0.146730468f, -0.146730468f, -0.471396744f, -0.471396744f, -0.740951121f, -0.740951121f };
static const __m512 _ZW17_s = { -0.0f, 0.0f, 0.336889863f, -0.336889863f, 0.634393275f, -0.634393275f, 0.857728601f, -0.857728601f, 0.980785251f, -0.980785251f, 0.989176512f, -0.989176512f, 0.881921291f, -0.881921291f, 0.671558976f, -0.671558976f };
static const __m512 _ZW18_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW18_s = { -1.0f, 1.0f, -0.980785251f, 0.980785251f, -0.923879504f, 0.923879504f, -0.831469595f, 0.831469595f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW19_c = { 1.0f, 1.0f, 0.971201122f, 0.971201122f, 0.886188507f, 0.886188507f, 0.749058545f, 0.749058545f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW19_s = { -1.0f, 1.0f, -0.971201122f, 0.971201122f, -0.886188507f, 0.886188507f, -0.749058545f, 0.749058545f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW2_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW2_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW20_c = { 1.0f, 1.0f, 0.961570561f, 0.961570561f, 0.847759068f, 0.847759068f, 0.66293925f, 0.66293925f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW20_s = { -1.0f, 1.0f, -0.961570561f, 0.961570561f, -0.847759068f, 0.847759068f, -0.66293925f, 0.66293925f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW21_c = { 1.0f, 1.0f, 0.951846361f, 0.951846361f, 0.807793796f, 0.807793796f, 0.568704486f, 0.568704486f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW21_s = { -1.0f, 1.0f, -0.951846361f, 0.951846361f, -0.807793796f, 0.807793796f, -0.568704486f, 0.568704486f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW22_c = { 1.0f, 1.0f, 0.99518472f, 0.99518472f, 0.980785251f, 0.980785251f, 0.956940353f, 0.956940353f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW22_s = { -1.0f, 1.0f, -0.99518472f, 0.99518472f, -0.980785251f, 0.980785251f, -0.956940353f, 0.956940353f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW23_c = { 1.0f, 1.0f, 0.990369439f, 0.990369439f, 0.961570561f, 0.961570561f, 0.913880646f, 0.913880646f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW23_s = { -1.0f, 1.0f, -0.990369439f, 0.990369439f, -0.961570561f, 0.961570561f, -0.913880646f, 0.913880646f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW24_c = { 1.0f, 1.0f, 0.99879545f, 0.99879545f, 0.99518472f, 0.99518472f, 0.989176512f, 0.989176512f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW24_s = { -1.0f, 1.0f, -0.99879545f, 0.99879545f, -0.99518472f, 0.99518472f, -0.989176512f, 0.989176512f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW25_c = { -1.0f, -1.0f, -0.99879545f, -0.99879545f, -0.99518472f, -0.99518472f, -0.989176512f, -0.989176512f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW25_s = { 1.0f, -1.0f, 0.99879545f, -0.99879545f, 0.99518472f, -0.99518472f, 0.989176512f, -0.989176512f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW26_c = { -1.0f, -1.0f, -0.99518472f, -0.99518472f, -0.980785251f, -0.980785251f, -0.956940353f, -0.956940353f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW26_s = { 1.0f, -1.0f, 0.99518472f, -0.99518472f, 0.980785251f, -0.980785251f, 0.956940353f, -0.956940353f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW27_c = { 1.0f, 1.0f, 0.990369439f, 0.990369439f, 0.961570561f, 0.961570561f, 0.913880646f, 0.913880646f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW27_s = { -1.0f, 1.0f, -0.990369439f, 0.990369439f, -0.961570561f, 0.961570561f, -0.913880646f, 0.913880646f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW28_c = { -0.707106769f, -0.707106769f, -0.706255019f, -0.706255019f, -0.703701854f, -0.703701854f, -0.699453413f, -0.699453413f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW28_s = { 0.707106769f, -0.707106769f, 0.706255019f, -0.706255019f, 0.703701854f, -0.703701854f, 0.699453413f, -0.699453413f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW29_c = { 0.707106769f, 0.707106769f, 0.706255019f, 0.706255019f, 0.703701854f, 0.703701854f, 0.699453413f, 0.699453413f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW29_s = { -0.707106769f, 0.707106769f, -0.706255019f, 0.706255019f, -0.703701854f, 0.703701854f, -0.699453413f, 0.699453413f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW3_c = { -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f };
static const __m512 _ZW3_s = { 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f };
static const __m512 _ZW30_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, 0.707106769f, 0.707106769f, 0.382683426f, 0.382683426f, 0.0f, 0.0f, -0.382683426f, -0.382683426f, -0.707106769f, -0.707106769f, -0.923879504f, -0.923879504f };
static const __m512 _ZW30_s = { -0.0f, 0.0f, 0.382683426f, -0.382683426f, 0.707106769f, -0.707106769f, 0.923879504f, -0.923879504f, 1.0f, -1.0f, 0.923879504f, -0.923879504f, 0.707106769f, -0.707106769f, 0.382683426f, -0.382683426f };
static const __m512 _ZW31_c = { 1.0f, 1.0f, 0.903989315f, 0.903989315f, 0.634393275f, 0.634393275f, 0.242980182f, 0.242980182f, -0.195090324f, -0.195090324f, -0.59569931f, -0.59569931f, -0.881921291f, -0.881921291f, -0.99879545f, -0.99879545f };
static const __m512 _ZW31_s = { -0.0f, 0.0f, 0.427555084f, -0.427555084f, 0.773010433f, -0.773010433f, 0.970031261f, -0.970031261f, 0.980785251f, -0.980785251f, 0.803207517f, -0.803207517f, 0.471396744f, -0.471396744f, 0.0490676761f, -0.0490676761f };
static const __m512 _ZW32_c = { 1.0f, 1.0f, 0.881921291f, 0.881921291f, 0.555570245f, 0.555570245f, 0.0980171412f, 0.0980171412f, -0.382683426f, -0.382683426f, -0.773010433f, -0.773010433f, -0.980785251f, -0.980785251f, -0.956940353f, -0.956940353f };
static const __m512 _ZW32_s = { -0.0f, 0.0f, 0.471396744f, -0.471396744f, 0.831469595f, -0.831469595f, 0.99518472f, -0.99518472f, 0.923879504f, -0.923879504f, 0.634393275f, -0.634393275f, 0.195090324f, -0.195090324f, -0.290284663f, 0.290284663f };
static const __m512 _ZW33_c = { 1.0f, 1.0f, 0.857728601f, 0.857728601f, 0.471396744f, 0.471396744f, -0.0490676761f, -0.0490676761f, -0.555570245f, -0.555570245f, -0.903989315f, -0.903989315f, -0.99518472f, -0.99518472f, -0.803207517f, -0.803207517f };
static const __m512 _ZW33_s = { -0.0f, 0.0f, 0.514102757f, -0.514102757f, 0.881921291f, -0.881921291f, 0.99879545f, -0.99879545f, 0.831469595f, -0.831469595f, 0.427555084f, -0.427555084f, -0.0980171412f, 0.0980171412f, -0.59569931f, 0.59569931f };
static const __m512 _ZW34_c = { 1.0f, 1.0f, 0.831469595f, 0.831469595f, 0.382683426f, 0.382683426f, -0.195090324f, -0.195090324f, -0.707106769f, -0.707106769f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, -0.555570245f, -0.555570245f };
static const __m512 _ZW34_s = { -0.0f, 0.0f, 0.555570245f, -0.555570245f, 0.923879504f, -0.923879504f, 0.980785251f, -0.980785251f, 0.707106769f, -0.707106769f, 0.195090324f, -0.195090324f, -0.382683426f, 0.382683426f, -0.831469595f, 0.831469595f };
static const __m512 _ZW35_c = { 0.0f, 0.0f, -0.741650522f, -0.741650522f, -3.29655814f, -3.29655814f, 2.79481268f, 2.79481268f, 0.668178618f, 0.668178618f, -0.0491268486f, -0.0491268486f, -0.820678771f, -0.820678771f, -3.99222374f, -3.99222374f };
static const __m512 _ZW35_s = { -0.0f, 0.0f, 0.741650522f, -0.741650522f, 3.29655814f, -3.29655814f, -2.79481268f, 2.79481268f, -0.668178618f, 0.668178618f, 0.0491268486f, -0.0491268486f, 0.820678771f, -0.820678771f, 3.99222374f, -3.99222374f };
static const __m512 _ZW36_c = { 1.0f, 1.0f, 0.773010433f, 0.773010433f, 0.195090324f, 0.195090324f, -0.471396744f, -0.471396744f, -0.923879504f, -0.923879504f, -0.956940353f, -0.956940353f, -0.555570245f, -0.555570245f, 0.0980171412f, 0.0980171412f };
static const __m512 _ZW36_s = { -0.0f, 0.0f, 0.634393275f, -0.634393275f, 0.980785251f, -0.980785251f, 0.881921291f, -0.881921291f, 0.382683426f, -0.382683426f, -0.290284663f, 0.290284663f, -0.831469595f, 0.831469595f, -0.99518472f, 0.99518472f };
static const __m512 _ZW37_c = { 1.0f, 1.0f, 0.740951121f, 0.740951121f, 0.0980171412f, 0.0980171412f, -0.59569931f, -0.59569931f, -0.980785251f, -0.980785251f, -0.857728601f, -0.857728601f, -0.290284663f, -0.290284663f, 0.427555084f, 0.427555084f };
static const __m512 _ZW37_s = { -0.0f, 0.0f, 0.671558976f, -0.671558976f, 0.99518472f, -0.99518472f, 0.803207517f, -0.803207517f, 0.195090324f, -0.195090324f, -0.514102757f, 0.514102757f, -0.956940353f, 0.956940353f, -0.903989315f, 0.903989315f };
static const __m512 _ZW38_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -0.831469595f, -0.831469595f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW38_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 0.831469595f, -0.831469595f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW39_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.24350858f, -1.24350858f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW39_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.24350858f, -1.24350858f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW4_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW4_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW40_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -2.66293931f, -2.66293931f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW40_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 2.66293931f, -2.66293931f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW41_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.72124517f, 0.72124517f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW41_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -0.72124517f, 0.72124517f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW42_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.290284663f, 0.290284663f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW42_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -0.290284663f, 0.290284663f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW43_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -0.419430643f, -0.419430643f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW43_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 0.419430643f, -0.419430643f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW44_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.803207517f, 0.803207517f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW44_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -0.803207517f, 0.803207517f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW45_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -0.803207517f, -0.803207517f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW45_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 0.803207517f, -0.803207517f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW46_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -0.290284663f, -0.290284663f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW46_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 0.290284663f, -0.290284663f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW47_c = { -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f, -0.567953467f, -0.567953467f, -0.707106769f, -0.707106769f, -0.707106769f, -0.707106769f };
static const __m512 _ZW47_s = { 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.567953467f, -0.567953467f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f };
static const __m512 _ZW48_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.567953467f, 0.567953467f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW48_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.567953467f, 0.567953467f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW5_c = { 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f };
static const __m512 _ZW5_s = { -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f };
static const __m512 _ZW6_c = { -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f, -0.382683426f };
static const __m512 _ZW6_s = { 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f };
static const __m512 _ZW7_c = { 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW7_s = { -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW8_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW8_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW9_c = { -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f, -0.923879504f };
static const __m512 _ZW9_s = { 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix128_z_row16x8_fwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)OLs;
    for (size_t k = 0; k < count; ++k, zin += 2 * Gs, zout += 2 * OGs) {
    { /* N = 128 = 16 x 8, fused */
    const __m512 z0 = _mm512_loadu_ps(&zin[0]);
    const __m512 z8 = _mm512_loadu_ps(&zin[128]);
    const __m512 z16 = _mm512_sub_ps(z0, z8);
    const __m512 z17 = _mm512_add_ps(z0, z8);
    const __m512 z4 = _mm512_loadu_ps(&zin[64]);
    const __m512 z12 = _mm512_loadu_ps(&zin[192]);
    const __m512 z18 = _mm512_sub_ps(z4, z12);
    const __m512 z19 = _mm512_add_ps(z4, z12);
    const __m512 z20 = _mm512_sub_ps(z17, z19);
    const __m512 z21 = _mm512_add_ps(z17, z19);
    const __m512 z22 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
    const __m512 z23 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
    const __m512 z1 = _mm512_loadu_ps(&zin[16]);
    const __m512 z9 = _mm512_loadu_ps(&zin[144]);
    const __m512 z24 = _mm512_sub_ps(z1, z9);
    const __m512 z25 = _mm512_add_ps(z1, z9);
    const __m512 z5 = _mm512_loadu_ps(&zin[80]);
    const __m512 z13 = _mm512_loadu_ps(&zin[208]);
    const __m512 z26 = _mm512_sub_ps(z5, z13);
    const __m512 z27 = _mm512_add_ps(z5, z13);
    const __m512 z28 = _mm512_sub_ps(z25, z27);
    const __m512 z29 = _mm512_add_ps(z25, z27);
    const __m512 z30 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
    const __m512 z31 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z26, 0xB1), z24);
    const __m512 z2 = _mm512_loadu_ps(&zin[32]);
    const __m512 z10 = _mm512_loadu_ps(&zin[160]);
    const __m512 z32 = _mm512_sub_ps(z2, z10);
    const __m512 z33 = _mm512_add_ps(z2, z10);
    const __m512 z6 = _mm512_loadu_ps(&zin[96]);
    const __m512 z14 = _mm512_loadu_ps(&zin[224]);
    const __m512 z34 = _mm512_sub_ps(z6, z14);
    const __m512 z35 = _mm512_add_ps(z6, z14);
    const __m512 z36 = _mm512_sub_ps(z33, z35);
    const __m512 z37 = _mm512_add_ps(z33, z35);
    const __m512 z38 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z34, 0xB1), z32);
    const __m512 z39 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z34, 0xB1), z32);
    const __m512 z3 = _mm512_loadu_ps(&zin[48]);
    const __m512 z11 = _mm512_loadu_ps(&zin[176]);
    const __m512 z40 = _mm512_sub_ps(z3, z11);
    const __m512 z41 = _mm512_add_ps(z3, z11);
    const __m512 z7 = _mm512_loadu_ps(&zin[112]);
    const __m512 z15 = _mm512_loadu_ps(&zin[240]);
    const __m512 z42 = _mm512_sub_ps(z7, z15);
    const __m512 z43 = _mm512_add_ps(z7, z15);
    const __m512 z44 = _mm512_sub_ps(z41, z43);
    const __m512 z45 = _mm512_add_ps(z41, z43);
    const __m512 z46 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z42, 0xB1), z40);
    const __m512 z47 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z42, 0xB1), z40);
    const __m512 z48 = _mm512_sub_ps(z21, z37);
    const __m512 z49 = _mm512_add_ps(z21, z37);
    const __m512 z50 = _mm512_sub_ps(z29, z45);
    const __m512 z51 = _mm512_add_ps(z29, z45);
    const __m512 z52 = _mm512_sub_ps(z49, z51);
    const __m512 z53 = _mm512_add_ps(z49, z51);
    const __m512 z54 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z50, 0xB1), z48);
    const __m512 z55 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z50, 0xB1), z48);
    const __m512 z56 = _mm512_fmaddsub_ps(z31, _ZW1_c, _mm512_permute_ps(z31, 0xB1));
    const __m512 z57 = _mm512_fmaddsub_ps(z39, _ZW2_c, _mm512_permute_ps(z39, 0xB1));
    const __m512 z58 = _mm512_fmaddsub_ps(z47, _ZW3_c, _mm512_permute_ps(z47, 0xB1));
    const __m512 z59 = _mm512_fnmadd_ps(_ZW4_c, z57, z23);
    const __m512 z60 = _mm512_fmadd_ps(_ZW4_c, z57, z23);
    const __m512 z61 = _mm512_fnmadd_ps(_ZW5_c, z58, z56);
    const __m512 z62 = _mm512_fmadd_ps(_ZW5_c, z58, z56);
    const __m512 z63 = _mm512_fnmadd_ps(_ZW6_c, z62, z60);
    const __m512 z64 = _mm512_fmadd_ps(_ZW6_c, z62, z60);
    const __m512 z65 = _mm512_fnmadd_ps(_ZW7_s, _mm512_permute_ps(z61, 0xB1), z59);
    const __m512 z66 = _mm512_fmadd_ps(_ZW7_s, _mm512_permute_ps(z61, 0xB1), z59);
    const __m512 z67 = _mm512_fmaddsub_ps(z28, _ZW2_c, _mm512_permute_ps(z28, 0xB1));
    const __m512 z68 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z44, 0xB1), z44);
    const __m512 z69 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z36, 0xB1), z20);
    const __m512 z70 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z36, 0xB1), z20);
    const __m512 z71 = _mm512_sub_ps(z67, z68);
    const __m512 z72 = _mm512_add_ps(z67, z68);
    const __m512 z73 = _mm512_fnmadd_ps(_ZW4_c, z72, z70);
    const __m512 z74 = _mm512_fmadd_ps(_ZW4_c, z72, z70);
    const __m512 z75 = _mm512_fnmadd_ps(_ZW8_s, _mm512_permute_ps(z71, 0xB1), z69);
    const __m512 z76 = _mm512_fmadd_ps(_ZW8_s, _mm512_permute_ps(z71, 0xB1), z69);
    const __m512 z77 = _mm512_fmaddsub_ps(z30, _ZW3_c, _mm512_permute_ps(z30, 0xB1));
    const __m512 z78 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z38, 0xB1), z38);
    const __m512 z79 = _mm512_fmaddsub_ps(z46, _ZW1_c, _mm512_permute_ps(z46, 0xB1));
    const __m512 z80 = _mm512_fnmadd_ps(_ZW4_c, z78, z22);
    const __m512 z81 = _mm512_fmadd_ps(_ZW4_c, z78, z22);
    const __m512 z82 = _mm512_fnmadd_ps(_ZW3_c, z79, z77);
    const __m512 z83 = _mm512_fmadd_ps(_ZW3_c, z79, z77);
    const __m512 z84 = _mm512_fnmadd_ps(_ZW9_c, z83, z81);
    const __m512 z85 = _mm512_fmadd_ps(_ZW9_c, z83, z81);
    const __m512 z86 = _mm512_fnmadd_ps(_ZW10_s, _mm512_permute_ps(z82, 0xB1), z80);
    const __m512 z87 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z82, 0xB1), z80);
    const __m512 z88 = _mm512_fmadd_ps(_ZW11_s, _mm512_permute_ps(z64, 0xB1), z64);
    const __m512 z89 = _mm512_fmadd_ps(_ZW12_s, _mm512_permute_ps(z74, 0xB1), z74);
    const __m512 z90 = _mm512_fmadd_ps(_ZW13_s, _mm512_permute_ps(z85, 0xB1), z85);
    const __m512 z91 = _mm512_fmadd_ps(_ZW14_c, z55, _mm512_mul_ps(_ZW14_s, _mm512_permute_ps(z55, 0xB1)));
    const __m512 z92 = _mm512_fmadd_ps(_ZW15_c, z66, _mm512_mul_ps(_ZW15_s, _mm512_permute_ps(z66, 0xB1)));
    const __m512 z93 = _mm512_fmadd_ps(_ZW16_c, z76, _mm512_mul_ps(_ZW16_s, _mm512_permute_ps(z76, 0xB1)));
    const __m512 z94 = _mm512_fmadd_ps(_ZW17_c, z87, _mm512_mul_ps(_ZW17_s, _mm512_permute_ps(z87, 0xB1)));
    const __m512 z95 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z53), _mm512_castps_pd(z88)));
    const __m512 z96 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z53), _mm512_castps_pd(z88)));
    const __m512 z97 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z89), _mm512_castps_pd(z90)));
    const __m512 z98 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z89), _mm512_castps_pd(z90)));
    const __m512 z99 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z91), _mm512_castps_pd(z92)));
    const __m512 z100 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z91), _mm512_castps_pd(z92)));
    const __m512 z101 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z93), _mm512_castps_pd(z94)));
    const __m512 z102 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z93), _mm512_castps_pd(z94)));
    const __m512 z103 = _mm512_shuffle_f32x4(z95, z97, 0x88);
    const __m512 z104 = _mm512_shuffle_f32x4(z95, z97, 0xDD);
    const __m512 z105 = _mm512_shuffle_f32x4(z96, z98, 0x88);
    const __m512 z106 = _mm512_shuffle_f32x4(z96, z98, 0xDD);
    const __m512 z107 = _mm512_shuffle_f32x4(z99, z101, 0x88);
    const __m512 z108 = _mm512_shuffle_f32x4(z99, z101, 0xDD);
    const __m512 z109 = _mm512_shuffle_f32x4(z100, z102, 0x88);
    const __m512 z110 = _mm512_shuffle_f32x4(z100, z102, 0xDD);
    const __m512 z111 = _mm512_shuffle_f32x4(z103, z107, 0x88);
    const __m512 z112 = _mm512_shuffle_f32x4(z103, z107, 0xDD);
    const __m512 z113 = _mm512_shuffle_f32x4(z104, z108, 0x88);
    const __m512 z114 = _mm512_shuffle_f32x4(z104, z108, 0xDD);
    const __m512 z115 = _mm512_shuffle_f32x4(z105, z109, 0x88);
    const __m512 z116 = _mm512_shuffle_f32x4(z105, z109, 0xDD);
    const __m512 z117 = _mm512_shuffle_f32x4(z106, z110, 0x88);
    const __m512 z118 = _mm512_shuffle_f32x4(z106, z110, 0xDD);
    const __m512 z119 = _mm512_fnmadd_ps(_ZW18_c, z112, z111);
    const __m512 z120 = _mm512_fmadd_ps(_ZW18_c, z112, z111);
    const __m512 z121 = _mm512_fnmadd_ps(_ZW19_c, z116, z115);
    const __m512 z122 = _mm512_fmadd_ps(_ZW19_c, z116, z115);
    const __m512 z123 = _mm512_fnmadd_ps(_ZW20_c, z114, z113);
    const __m512 z124 = _mm512_fmadd_ps(_ZW20_c, z114, z113);
    const __m512 z125 = _mm512_fnmadd_ps(_ZW21_c, z118, z117);
    const __m512 z126 = _mm512_fmadd_ps(_ZW21_c, z118, z117);
    const __m512 z127 = _mm512_fnmadd_ps(_ZW22_c, z124, z120);
    const __m512 z128 = _mm512_fmadd_ps(_ZW22_c, z124, z120);
    const __m512 z129 = _mm512_fnmadd_ps(_ZW23_c, z126, z122);
    const __m512 z130 = _mm512_fmadd_ps(_ZW23_c, z126, z122);
    const __m512 z131 = _mm512_fnmadd_ps(_ZW24_c, z130, z128);
    _mm512_storeu_ps(&zout[128], z131);
    const __m512 z132 = _mm512_fmadd_ps(_ZW24_c, z130, z128);
    _mm512_storeu_ps(&zout[0], z132);
    const __m512 z133 = _mm512_fnmadd_ps(_ZW25_s, _mm512_permute_ps(z129, 0xB1), z127);
    _mm512_storeu_ps(&zout[192], z133);
    const __m512 z134 = _mm512_fmadd_ps(_ZW25_s, _mm512_permute_ps(z129, 0xB1), z127);
    _mm512_storeu_ps(&zout[64], z134);
    const __m512 z135 = _mm512_fmaddsub_ps(z121, _ZW2_c, _mm512_permute_ps(z121, 0xB1));
    const __m512 z136 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z125, 0xB1), z125);
    const __m512 z137 = _mm512_fnmadd_ps(_ZW26_s, _mm512_permute_ps(z123, 0xB1), z119);
    const __m512 z138 = _mm512_fmadd_ps(_ZW26_s, _mm512_permute_ps(z123, 0xB1), z119);
    const __m512 z139 = _mm512_fnmadd_ps(_ZW27_c, z136, z135);
    const __m512 z140 = _mm512_fmadd_ps(_ZW27_c, z136, z135);
    const __m512 z141 = _mm512_fnmadd_ps(_ZW28_c, z140, z138);
    _mm512_storeu_ps(&zout[160], z141);
    const __m512 z142 = _mm512_fmadd_ps(_ZW28_c, z140, z138);
    _mm512_storeu_ps(&zout[32], z142);
    const __m512 z143 = _mm512_fnmadd_ps(_ZW29_s, _mm512_permute_ps(z139, 0xB1), z137);
    _mm512_storeu_ps(&zout[224], z143);
    const __m512 z144 = _mm512_fmadd_ps(_ZW29_s, _mm512_permute_ps(z139, 0xB1), z137);
    _mm512_storeu_ps(&zout[96], z144);
    const __m512 z145 = _mm512_fmadd_ps(_ZW30_c, z52, _mm512_mul_ps(_ZW30_s, _mm512_permute_ps(z52, 0xB1)));
    const __m512 z146 = _mm512_fmadd_ps(_ZW31_c, z63, _mm512_mul_ps(_ZW31_s, _mm512_permute_ps(z63, 0xB1)));
    const __m512 z147 = _mm512_fmadd_ps(_ZW32_c, z73, _mm512_mul_ps(_ZW32_s, _mm512_permute_ps(z73, 0xB1)));
    const __m512 z148 = _mm512_fmadd_ps(_ZW33_c, z84, _mm512_mul_ps(_ZW33_s, _mm512_permute_ps(z84, 0xB1)));
    const __m512 z149 = _mm512_fmadd_ps(_ZW34_c, z54, _mm512_mul_ps(_ZW34_s, _mm512_permute_ps(z54, 0xB1)));
    const __m512 z150 = _mm512_fmadd_ps(_ZW35_s, _mm512_permute_ps(z65, 0xB1), z65);
    const __m512 z151 = _mm512_fmadd_ps(_ZW36_c, z75, _mm512_mul_ps(_ZW36_s, _mm512_permute_ps(z75, 0xB1)));
    const __m512 z152 = _mm512_fmadd_ps(_ZW37_c, z86, _mm512_mul_ps(_ZW37_s, _mm512_permute_ps(z86, 0xB1)));
    const __m512 z153 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z145), _mm512_castps_pd(z146)));
    const __m512 z154 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z145), _mm512_castps_pd(z146)));
    const __m512 z155 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z147), _mm512_castps_pd(z148)));
    const __m512 z156 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z147), _mm512_castps_pd(z148)));
    const __m512 z157 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z149), _mm512_castps_pd(z150)));
    const __m512 z158 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z149), _mm512_castps_pd(z150)));
    const __m512 z159 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z151), _mm512_castps_pd(z152)));
    const __m512 z160 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z151), _mm512_castps_pd(z152)));
    const __m512 z161 = _mm512_shuffle_f32x4(z153, z155, 0x88);
    const __m512 z162 = _mm512_shuffle_f32x4(z153, z155, 0xDD);
    const __m512 z163 = _mm512_shuffle_f32x4(z154, z156, 0x88);
    const __m512 z164 = _mm512_shuffle_f32x4(z154, z156, 0xDD);
    const __m512 z165 = _mm512_shuffle_f32x4(z157, z159, 0x88);
    const __m512 z166 = _mm512_shuffle_f32x4(z157, z159, 0xDD);
    const __m512 z167 = _mm512_shuffle_f32x4(z158, z160, 0x88);
    const __m512 z168 = _mm512_shuffle_f32x4(z158, z160, 0xDD);
    const __m512 z169 = _mm512_shuffle_f32x4(z161, z165, 0x88);
    const __m512 z170 = _mm512_shuffle_f32x4(z161, z165, 0xDD);
    const __m512 z171 = _mm512_shuffle_f32x4(z162, z166, 0x88);
    const __m512 z172 = _mm512_shuffle_f32x4(z162, z166, 0xDD);
    const __m512 z173 = _mm512_shuffle_f32x4(z163, z167, 0x88);
    const __m512 z174 = _mm512_shuffle_f32x4(z163, z167, 0xDD);
    const __m512 z175 = _mm512_shuffle_f32x4(z164, z168, 0x88);
    const __m512 z176 = _mm512_shuffle_f32x4(z164, z168, 0xDD);
    const __m512 z177 = _mm512_fnmadd_ps(_ZW38_c, z170, z169);
    const __m512 z178 = _mm512_fmadd_ps(_ZW38_c, z170, z169);
    const __m512 z179 = _mm512_fnmadd_ps(_ZW39_c, z174, z173);
    const __m512 z180 = _mm512_fmadd_ps(_ZW39_c, z174, z173);
    const __m512 z181 = _mm512_fnmadd_ps(_ZW40_c, z172, z171);
    const __m512 z182 = _mm512_fmadd_ps(_ZW40_c, z172, z171);
    const __m512 z183 = _mm512_fnmadd_ps(_ZW41_c, z176, z175);
    const __m512 z184 = _mm512_fmadd_ps(_ZW41_c, z176, z175);
    const __m512 z185 = _mm512_fnmadd_ps(_ZW42_c, z182, z178);
    const __m512 z186 = _mm512_fmadd_ps(_ZW42_c, z182, z178);
    const __m512 z187 = _mm512_fnmadd_ps(_ZW43_c, z184, z180);
    const __m512 z188 = _mm512_fmadd_ps(_ZW43_c, z184, z180);
    const __m512 z189 = _mm512_fnmadd_ps(_ZW44_c, z188, z186);
    _mm512_storeu_ps(&zout[144], z189);
    const __m512 z190 = _mm512_fmadd_ps(_ZW44_c, z188, z186);
    _mm512_storeu_ps(&zout[16], z190);
    const __m512 z191 = _mm512_fnmadd_ps(_ZW45_s, _mm512_permute_ps(z187, 0xB1), z185);
    _mm512_storeu_ps(&zout[208], z191);
    const __m512 z192 = _mm512_fmadd_ps(_ZW45_s, _mm512_permute_ps(z187, 0xB1), z185);
    _mm512_storeu_ps(&zout[80], z192);
    const __m512 z193 = _mm512_fmaddsub_ps(z179, _ZW2_c, _mm512_permute_ps(z179, 0xB1));
    const __m512 z194 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z183, 0xB1), z183);
    const __m512 z195 = _mm512_fnmadd_ps(_ZW46_s, _mm512_permute_ps(z181, 0xB1), z177);
    const __m512 z196 = _mm512_fmadd_ps(_ZW46_s, _mm512_permute_ps(z181, 0xB1), z177);
    const __m512 z197 = _mm512_fnmadd_ps(_ZW43_c, z194, z193);
    const __m512 z198 = _mm512_fmadd_ps(_ZW43_c, z194, z193);
    const __m512 z199 = _mm512_fnmadd_ps(_ZW47_c, z198, z196);
    _mm512_storeu_ps(&zout[176], z199);
    const __m512 z200 = _mm512_fmadd_ps(_ZW47_c, z198, z196);
    _mm512_storeu_ps(&zout[48], z200);
    const __m512 z201 = _mm512_fnmadd_ps(_ZW48_s, _mm512_permute_ps(z197, 0xB1), z195);
    _mm512_storeu_ps(&zout[240], z201);
    const __m512 z202 = _mm512_fmadd_ps(_ZW48_s, _mm512_permute_ps(z197, 0xB1), z195);
    _mm512_storeu_ps(&zout[112], z202);
    }
    }
}
