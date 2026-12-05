/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix128_z_mono8x16_bwd_avx512_f32 - the whole 128-point backward DFT in one call, as 8 x 16.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One call is one transform of 128 single-precision complex points in natural order: zin is the
 *   input and zout the output, and no other argument is used. The backward DFT is not normalized.
 *   Both passes are one straight-line body. Pass 1 takes, for each group of 8 columns, the DFT of
 *   8 points across the registers, multiplies each output by its twiddle, and transposes the
 *   registers. Pass 2 takes the DFT of 16 points across the rows, and stores. Every twiddle is a
 *   constant of the file. Every output depends on every input, so all the loads come before the
 *   first store: zout may be zin.
 *   The transforms inside it are built on pending scales: a constant twiddle leaves a real scale
 *   on its value, and the fused multiply-add of the next butterfly takes it in. For each size the
 *   construction with the fewest operations is taken: DFT_4 radix 4, DFT_8 radix 4, DFT_16 radix
 *   4.
 *
 * Figures, the whole transform, each statement once
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             144: 32 add/sub, 6 mul, 106 fused multiply-add, 0 sign flips
 *   shuffles               104
 *   loads / stores         16 / 16
 *   values alive at once   17 at most, in the order written
 *   stack, GCC 16.2 -O3    0 stores, 0 reads (whole function, widest registers)
 *
 * Made by
 *   gen_radix.exe 128 --cil-k1 --cil-chain 8:16 --cil-bwd --isa avx512_f32 --uarch sapphire_rapids_avx512 --emit-c
 */
#include <immintrin.h>
#include <stddef.h>

static const __m512 _ZW0_c = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW0_s = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW1_c = { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f };
static const __m512 _ZW1_s = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
static const __m512 _ZW10_c = { 0.414213568f, 0.414213568f, 0.472964764f, 0.472964764f, 0.534511149f, 0.534511149f, 0.599376917f, 0.599376917f, 0.668178618f, 0.668178618f, 0.741650522f, 0.741650522f, 0.820678771f, 0.820678771f, 0.906347156f, 0.906347156f };
static const __m512 _ZW10_s = { -0.414213568f, 0.414213568f, -0.472964764f, 0.472964764f, -0.534511149f, 0.534511149f, -0.599376917f, 0.599376917f, -0.668178618f, 0.668178618f, -0.741650522f, 0.741650522f, -0.820678771f, 0.820678771f, -0.906347156f, 0.906347156f };
static const __m512 _ZW11_c = { 1.0f, 1.0f, 0.820678771f, 0.820678771f, 0.668178618f, 0.668178618f, 0.534511149f, 0.534511149f, 0.414213568f, 0.414213568f, 0.303346694f, 0.303346694f, 0.198912367f, 0.198912367f, 0.0984914005f, 0.0984914005f };
static const __m512 _ZW11_s = { -1.0f, 1.0f, -0.820678771f, 0.820678771f, -0.668178618f, 0.668178618f, -0.534511149f, 0.534511149f, -0.414213568f, 0.414213568f, -0.303346694f, 0.303346694f, -0.198912367f, 0.198912367f, -0.0984914005f, 0.0984914005f };
static const __m512 _ZW12_c = { 0.414213568f, 0.414213568f, 0.25048697f, 0.25048697f, 0.0984914005f, 0.0984914005f, -0.0491268486f, -0.0491268486f, -0.198912367f, -0.198912367f, -0.357805729f, -0.357805729f, -0.534511149f, -0.534511149f, -0.741650522f, -0.741650522f };
static const __m512 _ZW12_s = { -0.414213568f, 0.414213568f, -0.25048697f, 0.25048697f, -0.0984914005f, 0.0984914005f, 0.0491268486f, -0.0491268486f, 0.198912367f, -0.198912367f, 0.357805729f, -0.357805729f, 0.534511149f, -0.534511149f, 0.741650522f, -0.741650522f };
static const __m512 _ZW13_c = { 0.0f, 0.0f, -0.195090324f, -0.195090324f, -0.382683426f, -0.382683426f, -0.555570245f, -0.555570245f, -0.707106769f, -0.707106769f, -0.831469595f, -0.831469595f, -0.923879504f, -0.923879504f, -0.980785251f, -0.980785251f };
static const __m512 _ZW13_s = { -1.0f, 1.0f, -0.980785251f, 0.980785251f, -0.923879504f, 0.923879504f, -0.831469595f, 0.831469595f, -0.707106769f, 0.707106769f, -0.555570245f, 0.555570245f, -0.382683426f, 0.382683426f, -0.195090324f, 0.195090324f };
static const __m512 _ZW14_c = { -2.41421366f, -2.41421366f, -1.34834397f, -1.34834397f, -0.820678771f, -0.820678771f, -0.472964764f, -0.472964764f, -0.198912367f, -0.198912367f, 0.0491268486f, 0.0491268486f, 0.303346694f, 0.303346694f, 0.599376917f, 0.599376917f };
static const __m512 _ZW14_s = { 2.41421366f, -2.41421366f, 1.34834397f, -1.34834397f, 0.820678771f, -0.820678771f, 0.472964764f, -0.472964764f, 0.198912367f, -0.198912367f, -0.0491268486f, 0.0491268486f, -0.303346694f, 0.303346694f, -0.599376917f, 0.599376917f };
static const __m512 _ZW15_c = { -1.0f, -1.0f, -0.534511149f, -0.534511149f, -0.198912367f, -0.198912367f, 0.0984914005f, 0.0984914005f, 0.414213568f, 0.414213568f, 0.820678771f, 0.820678771f, 1.49660575f, 1.49660575f, 3.29655814f, 3.29655814f };
static const __m512 _ZW15_s = { 1.0f, -1.0f, 0.534511149f, -0.534511149f, 0.198912367f, -0.198912367f, -0.0984914005f, 0.0984914005f, -0.414213568f, 0.414213568f, -0.820678771f, 0.820678771f, -1.49660575f, 1.49660575f, -3.29655814f, 3.29655814f };
static const __m512 _ZW16_c = { -0.923879504f, -0.923879504f, -0.99879545f, -0.99879545f, -0.956940353f, -0.956940353f, -0.803207517f, -0.803207517f, -0.555570245f, -0.555570245f, -0.242980182f, -0.242980182f, 0.0980171412f, 0.0980171412f, 0.427555084f, 0.427555084f };
static const __m512 _ZW16_s = { -0.382683426f, 0.382683426f, -0.0490676761f, 0.0490676761f, 0.290284663f, -0.290284663f, 0.59569931f, -0.59569931f, 0.831469595f, -0.831469595f, 0.970031261f, -0.970031261f, 0.99518472f, -0.99518472f, 0.903989315f, -0.903989315f };
static const __m512 _ZW17_c = { 1.0f, 1.0f, 0.923879504f, 0.923879504f, 0.707106769f, 0.707106769f, 0.923879504f, 0.923879504f, 1.0f, 1.0f, -0.382683426f, -0.382683426f, -0.707106769f, -0.707106769f, 1.0f, 1.0f };
static const __m512 _ZW17_s = { -1.0f, 1.0f, -0.923879504f, 0.923879504f, -0.707106769f, 0.707106769f, -0.923879504f, 0.923879504f, -1.0f, 1.0f, 0.382683426f, -0.382683426f, 0.707106769f, -0.707106769f, -1.0f, 1.0f };
static const __m512 _ZW18_c = { 1.0f, 1.0f, 0.847759068f, 0.847759068f, 1.0f, 1.0f, 1.17958045f, 1.17958045f, 1.0f, 1.0f, -0.980785251f, -0.980785251f, -0.923879504f, -0.923879504f, 1.0f, 1.0f };
static const __m512 _ZW18_s = { -1.0f, 1.0f, -0.847759068f, 0.847759068f, -1.0f, 1.0f, -1.17958045f, 1.17958045f, -1.0f, 1.0f, 0.980785251f, -0.980785251f, 0.923879504f, -0.923879504f, -1.0f, 1.0f };
static const __m512 _ZW19_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW19_s = { -1.0f, 1.0f, -0.980785251f, 0.980785251f, -0.923879504f, 0.923879504f, -0.831469595f, 0.831469595f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW2_c = { 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW2_s = { -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW20_c = { 1.0f, 1.0f, 0.905079484f, 0.905079484f, 0.776750743f, 0.776750743f, 0.980645239f, 0.980645239f, 1.0f, 1.0f, -0.59569931f, -0.59569931f, -0.881921291f, -0.881921291f, 1.0f, 1.0f };
static const __m512 _ZW20_s = { -1.0f, 1.0f, -0.905079484f, 0.905079484f, -0.776750743f, 0.776750743f, -0.980645239f, 0.980645239f, -1.0f, 1.0f, 0.59569931f, -0.59569931f, 0.881921291f, -0.881921291f, -1.0f, 1.0f };
static const __m512 _ZW21_c = { 1.0f, 1.0f, 0.828022301f, 0.828022301f, 1.08506322f, 1.08506322f, 1.27072358f, 1.27072358f, 1.0f, 1.0f, -0.99879545f, -0.99879545f, -0.773010433f, -0.773010433f, 1.0f, 1.0f };
static const __m512 _ZW21_s = { -1.0f, 1.0f, -0.828022301f, 0.828022301f, -1.08506322f, 1.08506322f, -1.27072358f, 1.27072358f, -1.0f, 1.0f, 0.99879545f, -0.99879545f, 0.773010433f, -0.773010433f, -1.0f, 1.0f };
static const __m512 _ZW22_c = { 1.0f, 1.0f, 0.971201122f, 0.971201122f, 0.886188507f, 0.886188507f, 0.749058545f, 0.749058545f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW22_s = { -1.0f, 1.0f, -0.971201122f, 0.971201122f, -0.886188507f, 0.886188507f, -0.749058545f, 0.749058545f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW23_c = { 1.0f, 1.0f, 0.886188507f, 0.886188507f, 0.847759068f, 0.847759068f, 1.03996527f, 1.03996527f, 1.0f, 1.0f, -0.773010433f, -0.773010433f, -0.980785251f, -0.980785251f, 1.0f, 1.0f };
static const __m512 _ZW23_s = { -1.0f, 1.0f, -0.886188507f, 0.886188507f, -0.847759068f, 0.847759068f, -1.03996527f, 1.03996527f, -1.0f, 1.0f, 0.773010433f, -0.773010433f, 0.980785251f, -0.980785251f, -1.0f, 1.0f };
static const __m512 _ZW24_c = { 1.0f, 1.0f, 0.807793796f, 0.807793796f, 1.17958045f, 1.17958045f, 1.39018059f, 1.39018059f, 1.0f, 1.0f, -0.956940353f, -0.956940353f, -0.555570245f, -0.555570245f, 1.0f, 1.0f };
static const __m512 _ZW24_s = { -1.0f, 1.0f, -0.807793796f, 0.807793796f, -1.17958045f, 1.17958045f, -1.39018059f, 1.39018059f, -1.0f, 1.0f, 0.956940353f, -0.956940353f, 0.555570245f, -0.555570245f, -1.0f, 1.0f };
static const __m512 _ZW25_c = { 1.0f, 1.0f, 0.961570561f, 0.961570561f, 0.847759068f, 0.847759068f, 0.66293925f, 0.66293925f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW25_s = { -1.0f, 1.0f, -0.961570561f, 0.961570561f, -0.847759068f, 0.847759068f, -0.66293925f, 0.66293925f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW26_c = { 1.0f, 1.0f, 0.867113829f, 0.867113829f, 0.921605289f, 0.921605289f, 1.10487533f, 1.10487533f, 1.0f, 1.0f, -0.903989315f, -0.903989315f, -0.99518472f, -0.99518472f, 1.0f, 1.0f };
static const __m512 _ZW26_s = { -1.0f, 1.0f, -0.867113829f, 0.867113829f, -0.921605289f, 0.921605289f, -1.10487533f, 1.10487533f, -1.0f, 1.0f, 0.903989315f, -0.903989315f, 0.99518472f, -0.99518472f, -1.0f, 1.0f };
static const __m512 _ZW27_c = { 1.0f, 1.0f, 0.786953211f, 0.786953211f, 1.28741431f, 1.28741431f, 1.56234825f, 1.56234825f, 1.0f, 1.0f, -0.857728601f, -0.857728601f, -0.290284663f, -0.290284663f, 1.0f, 1.0f };
static const __m512 _ZW27_s = { -1.0f, 1.0f, -0.786953211f, 0.786953211f, -1.28741431f, 1.28741431f, -1.56234825f, 1.56234825f, -1.0f, 1.0f, 0.857728601f, -0.857728601f, 0.290284663f, -0.290284663f, -1.0f, 1.0f };
static const __m512 _ZW28_c = { 1.0f, 1.0f, 0.951846361f, 0.951846361f, 0.807793796f, 0.807793796f, 0.568704486f, 0.568704486f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW28_s = { -1.0f, 1.0f, -0.951846361f, 0.951846361f, -0.807793796f, 0.807793796f, -0.568704486f, 0.568704486f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW29_c = { 1.0f, 1.0f, 0.99518472f, 0.99518472f, 0.980785251f, 0.980785251f, 0.956940353f, 0.956940353f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW29_s = { -1.0f, 1.0f, -0.99518472f, 0.99518472f, -0.980785251f, 0.980785251f, -0.956940353f, 0.956940353f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW3_c = { 0.0f, 0.0f, 0.0491268486f, 0.0491268486f, 0.0984914005f, 0.0984914005f, 0.148335993f, 0.148335993f, 0.198912367f, 0.198912367f, 0.25048697f, 0.25048697f, 0.303346694f, 0.303346694f, 0.357805729f, 0.357805729f };
static const __m512 _ZW3_s = { -0.0f, 0.0f, -0.0491268486f, 0.0491268486f, -0.0984914005f, 0.0984914005f, -0.148335993f, 0.148335993f, -0.198912367f, 0.198912367f, -0.25048697f, 0.25048697f, -0.303346694f, 0.303346694f, -0.357805729f, 0.357805729f };
static const __m512 _ZW30_c = { 1.0f, 1.0f, 0.990369439f, 0.990369439f, 0.961570561f, 0.961570561f, 0.913880646f, 0.913880646f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW30_s = { -1.0f, 1.0f, -0.990369439f, 0.990369439f, -0.961570561f, 0.961570561f, -0.913880646f, 0.913880646f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW31_c = { 1.0f, 1.0f, 0.99879545f, 0.99879545f, 0.99518472f, 0.99518472f, 0.989176512f, 0.989176512f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW31_s = { -1.0f, 1.0f, -0.99879545f, 0.99879545f, -0.99518472f, 0.99518472f, -0.989176512f, 0.989176512f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW32_c = { 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f };
static const __m512 _ZW32_s = { -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f };
static const __m512 _ZW33_c = { 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f, 0.414213568f };
static const __m512 _ZW33_s = { -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f };
static const __m512 _ZW34_c = { 0.707106769f, 0.707106769f, 0.703701854f, 0.703701854f, 0.69351995f, 0.69351995f, 0.676658988f, 0.676658988f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW34_s = { -0.707106769f, 0.707106769f, -0.703701854f, 0.703701854f, -0.69351995f, 0.69351995f, -0.676658988f, 0.676658988f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW35_c = { 2.41421366f, 2.41421366f, 2.39096332f, 2.39096332f, 2.32143664f, 2.32143664f, 2.20630312f, 2.20630312f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f, 2.41421366f };
static const __m512 _ZW35_s = { -2.41421366f, 2.41421366f, -2.39096332f, 2.39096332f, -2.32143664f, 2.32143664f, -2.20630312f, 2.20630312f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f, -2.41421366f, 2.41421366f };
static const __m512 _ZW36_c = { 0.382683426f, 0.382683426f, 0.382222474f, 0.382222474f, 0.380840719f, 0.380840719f, 0.37854147f, 0.37854147f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f, 0.382683426f };
static const __m512 _ZW36_s = { -0.382683426f, 0.382683426f, -0.382222474f, 0.382222474f, -0.380840719f, 0.380840719f, -0.37854147f, 0.37854147f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f, -0.382683426f, 0.382683426f };
static const __m512 _ZW37_c = { 1.0f, 1.0f, 0.990369439f, 0.990369439f, 0.961570561f, 0.961570561f, 0.913880646f, 0.913880646f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
static const __m512 _ZW37_s = { -1.0f, 1.0f, -0.990369439f, 0.990369439f, -0.961570561f, 0.961570561f, -0.913880646f, 0.913880646f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m512 _ZW38_c = { 0.707106769f, 0.707106769f, 0.706255019f, 0.706255019f, 0.703701854f, 0.703701854f, 0.699453413f, 0.699453413f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f, 0.707106769f };
static const __m512 _ZW38_s = { -0.707106769f, 0.707106769f, -0.706255019f, 0.706255019f, -0.703701854f, 0.703701854f, -0.699453413f, 0.699453413f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f, -0.707106769f, 0.707106769f };
static const __m512 _ZW39_c = { -0.414213568f, -0.414213568f, -0.410224468f, -0.410224468f, -0.398295581f, -0.398295581f, -0.378541768f, -0.378541768f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f, -0.414213568f };
static const __m512 _ZW39_s = { 0.414213568f, -0.414213568f, 0.410224468f, -0.410224468f, 0.398295581f, -0.398295581f, 0.378541768f, -0.378541768f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f, 0.414213568f, -0.414213568f };
static const __m512 _ZW4_c = { 0.0f, 0.0f, 0.0984914005f, 0.0984914005f, 0.198912367f, 0.198912367f, 0.303346694f, 0.303346694f, 0.414213568f, 0.414213568f, 0.534511149f, 0.534511149f, 0.668178618f, 0.668178618f, 0.820678771f, 0.820678771f };
static const __m512 _ZW4_s = { -0.0f, 0.0f, -0.0984914005f, 0.0984914005f, -0.198912367f, 0.198912367f, -0.303346694f, 0.303346694f, -0.414213568f, 0.414213568f, -0.534511149f, 0.534511149f, -0.668178618f, 0.668178618f, -0.820678771f, 0.820678771f };
static const __m512 _ZW40_c = { 0.923879504f, 0.923879504f, 0.922766685f, 0.922766685f, 0.919430792f, 0.919430792f, 0.913879931f, 0.913879931f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f, 0.923879504f };
static const __m512 _ZW40_s = { -0.923879504f, 0.923879504f, -0.922766685f, 0.922766685f, -0.919430792f, 0.919430792f, -0.913879931f, 0.913879931f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f, -0.923879504f, 0.923879504f };
static const __m512 _ZW5_c = { 0.0f, 0.0f, 0.148335993f, 0.148335993f, 0.303346694f, 0.303346694f, 0.472964764f, 0.472964764f, 0.668178618f, 0.668178618f, 0.906347156f, 0.906347156f, 1.21850348f, 1.21850348f, 1.66839921f, 1.66839921f };
static const __m512 _ZW5_s = { -0.0f, 0.0f, -0.148335993f, 0.148335993f, -0.303346694f, 0.303346694f, -0.472964764f, 0.472964764f, -0.668178618f, 0.668178618f, -0.906347156f, 0.906347156f, -1.21850348f, 1.21850348f, -1.66839921f, 1.66839921f };
static const __m512 _ZW6_c = { 1.0f, 1.0f, 0.980785251f, 0.980785251f, 0.923879504f, 0.923879504f, 0.831469595f, 0.831469595f, 0.707106769f, 0.707106769f, 0.555570245f, 0.555570245f, 0.382683426f, 0.382683426f, 0.195090324f, 0.195090324f };
static const __m512 _ZW6_s = { -0.0f, 0.0f, -0.195090324f, 0.195090324f, -0.382683426f, 0.382683426f, -0.555570245f, 0.555570245f, -0.707106769f, 0.707106769f, -0.831469595f, 0.831469595f, -0.923879504f, 0.923879504f, -0.980785251f, 0.980785251f };
static const __m512 _ZW7_c = { 1.0f, 1.0f, 0.970031261f, 0.970031261f, 0.881921291f, 0.881921291f, 0.740951121f, 0.740951121f, 0.555570245f, 0.555570245f, 0.336889863f, 0.336889863f, 0.0980171412f, 0.0980171412f, -0.146730468f, -0.146730468f };
static const __m512 _ZW7_s = { -0.0f, 0.0f, -0.242980182f, 0.242980182f, -0.471396744f, 0.471396744f, -0.671558976f, 0.671558976f, -0.831469595f, 0.831469595f, -0.941544056f, 0.941544056f, -0.99518472f, 0.99518472f, -0.989176512f, 0.989176512f };
static const __m512 _ZW8_c = { 1.0f, 1.0f, 0.956940353f, 0.956940353f, 0.831469595f, 0.831469595f, 0.634393275f, 0.634393275f, 0.382683426f, 0.382683426f, 0.0980171412f, 0.0980171412f, -0.195090324f, -0.195090324f, -0.471396744f, -0.471396744f };
static const __m512 _ZW8_s = { -0.0f, 0.0f, -0.290284663f, 0.290284663f, -0.555570245f, 0.555570245f, -0.773010433f, 0.773010433f, -0.923879504f, 0.923879504f, -0.99518472f, 0.99518472f, -0.980785251f, 0.980785251f, -0.881921291f, 0.881921291f };
static const __m512 _ZW9_c = { 1.0f, 1.0f, 0.941544056f, 0.941544056f, 0.773010433f, 0.773010433f, 0.514102757f, 0.514102757f, 0.195090324f, 0.195090324f, -0.146730468f, -0.146730468f, -0.471396744f, -0.471396744f, -0.740951121f, -0.740951121f };
static const __m512 _ZW9_s = { -0.0f, 0.0f, -0.336889863f, 0.336889863f, -0.634393275f, 0.634393275f, -0.857728601f, 0.857728601f, -0.980785251f, 0.980785251f, -0.989176512f, 0.989176512f, -0.881921291f, 0.881921291f, -0.671558976f, 0.671558976f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix128_z_mono8x16_bwd_avx512_f32(
    const float *            zin,
    const float *            zin_unused,
    float       *            zout,
    float       *            zout_unused,
    const float * tw_re, const float * tw_im,
    size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    (void)zin_unused; (void)zout_unused; (void)tw_re; (void)tw_im;
    (void)Ls; (void)Gs; (void)OLs; (void)OGs; (void)count;
    { /* N = 128 = 8 x 16, fused */
    const __m512 z0 = _mm512_loadu_ps(&zin[0]);
    const __m512 z4 = _mm512_loadu_ps(&zin[128]);
    const __m512 z8 = _mm512_sub_ps(z0, z4);
    const __m512 z9 = _mm512_add_ps(z0, z4);
    const __m512 z1 = _mm512_loadu_ps(&zin[32]);
    const __m512 z5 = _mm512_loadu_ps(&zin[160]);
    const __m512 z10 = _mm512_sub_ps(z1, z5);
    const __m512 z11 = _mm512_add_ps(z1, z5);
    const __m512 z2 = _mm512_loadu_ps(&zin[64]);
    const __m512 z6 = _mm512_loadu_ps(&zin[192]);
    const __m512 z12 = _mm512_sub_ps(z2, z6);
    const __m512 z13 = _mm512_add_ps(z2, z6);
    const __m512 z3 = _mm512_loadu_ps(&zin[96]);
    const __m512 z7 = _mm512_loadu_ps(&zin[224]);
    const __m512 z14 = _mm512_sub_ps(z3, z7);
    const __m512 z15 = _mm512_add_ps(z3, z7);
    const __m512 z16 = _mm512_sub_ps(z9, z13);
    const __m512 z17 = _mm512_add_ps(z9, z13);
    const __m512 z18 = _mm512_sub_ps(z11, z15);
    const __m512 z19 = _mm512_add_ps(z11, z15);
    const __m512 z20 = _mm512_sub_ps(z17, z19);
    const __m512 z21 = _mm512_add_ps(z17, z19);
    const __m512 z22 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
    const __m512 z23 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z18, 0xB1), z16);
    const __m512 z24 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z10, 0xB1), z10);
    const __m512 z25 = _mm512_fmaddsub_ps(z14, _ZW1_c, _mm512_permute_ps(z14, 0xB1));
    const __m512 z26 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z12, 0xB1), z8);
    const __m512 z27 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z12, 0xB1), z8);
    const __m512 z28 = _mm512_sub_ps(z24, z25);
    const __m512 z29 = _mm512_add_ps(z24, z25);
    const __m512 z30 = _mm512_fnmadd_ps(_ZW2_c, z29, z27);
    const __m512 z31 = _mm512_fmadd_ps(_ZW2_c, z29, z27);
    const __m512 z32 = _mm512_fnmadd_ps(_ZW2_s, _mm512_permute_ps(z28, 0xB1), z26);
    const __m512 z33 = _mm512_fmadd_ps(_ZW2_s, _mm512_permute_ps(z28, 0xB1), z26);
    const __m512 z34 = _mm512_fmadd_ps(_ZW3_s, _mm512_permute_ps(z31, 0xB1), z31);
    const __m512 z35 = _mm512_fmadd_ps(_ZW4_s, _mm512_permute_ps(z23, 0xB1), z23);
    const __m512 z36 = _mm512_fmadd_ps(_ZW5_s, _mm512_permute_ps(z33, 0xB1), z33);
    const __m512 z37 = _mm512_fmadd_ps(_ZW6_c, z20, _mm512_mul_ps(_ZW6_s, _mm512_permute_ps(z20, 0xB1)));
    const __m512 z38 = _mm512_fmadd_ps(_ZW7_c, z30, _mm512_mul_ps(_ZW7_s, _mm512_permute_ps(z30, 0xB1)));
    const __m512 z39 = _mm512_fmadd_ps(_ZW8_c, z22, _mm512_mul_ps(_ZW8_s, _mm512_permute_ps(z22, 0xB1)));
    const __m512 z40 = _mm512_fmadd_ps(_ZW9_c, z32, _mm512_mul_ps(_ZW9_s, _mm512_permute_ps(z32, 0xB1)));
    const __m512 z41 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z21), _mm512_castps_pd(z34)));
    const __m512 z42 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z21), _mm512_castps_pd(z34)));
    const __m512 z43 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z35), _mm512_castps_pd(z36)));
    const __m512 z44 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z35), _mm512_castps_pd(z36)));
    const __m512 z45 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z37), _mm512_castps_pd(z38)));
    const __m512 z46 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z37), _mm512_castps_pd(z38)));
    const __m512 z47 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z39), _mm512_castps_pd(z40)));
    const __m512 z48 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z39), _mm512_castps_pd(z40)));
    const __m512 z49 = _mm512_shuffle_f32x4(z41, z43, 0x88);
    const __m512 z50 = _mm512_shuffle_f32x4(z41, z43, 0xDD);
    const __m512 z51 = _mm512_shuffle_f32x4(z42, z44, 0x88);
    const __m512 z52 = _mm512_shuffle_f32x4(z42, z44, 0xDD);
    const __m512 z53 = _mm512_shuffle_f32x4(z45, z47, 0x88);
    const __m512 z54 = _mm512_shuffle_f32x4(z45, z47, 0xDD);
    const __m512 z55 = _mm512_shuffle_f32x4(z46, z48, 0x88);
    const __m512 z56 = _mm512_shuffle_f32x4(z46, z48, 0xDD);
    const __m512 z57 = _mm512_shuffle_f32x4(z49, z53, 0x88);
    const __m512 z58 = _mm512_shuffle_f32x4(z49, z53, 0xDD);
    const __m512 z59 = _mm512_shuffle_f32x4(z50, z54, 0x88);
    const __m512 z60 = _mm512_shuffle_f32x4(z50, z54, 0xDD);
    const __m512 z61 = _mm512_shuffle_f32x4(z51, z55, 0x88);
    const __m512 z62 = _mm512_shuffle_f32x4(z51, z55, 0xDD);
    const __m512 z63 = _mm512_shuffle_f32x4(z52, z56, 0x88);
    const __m512 z64 = _mm512_shuffle_f32x4(z52, z56, 0xDD);
    const __m512 z65 = _mm512_loadu_ps(&zin[16]);
    const __m512 z69 = _mm512_loadu_ps(&zin[144]);
    const __m512 z73 = _mm512_sub_ps(z65, z69);
    const __m512 z74 = _mm512_add_ps(z65, z69);
    const __m512 z66 = _mm512_loadu_ps(&zin[48]);
    const __m512 z70 = _mm512_loadu_ps(&zin[176]);
    const __m512 z75 = _mm512_sub_ps(z66, z70);
    const __m512 z76 = _mm512_add_ps(z66, z70);
    const __m512 z67 = _mm512_loadu_ps(&zin[80]);
    const __m512 z71 = _mm512_loadu_ps(&zin[208]);
    const __m512 z77 = _mm512_sub_ps(z67, z71);
    const __m512 z78 = _mm512_add_ps(z67, z71);
    const __m512 z68 = _mm512_loadu_ps(&zin[112]);
    const __m512 z72 = _mm512_loadu_ps(&zin[240]);
    const __m512 z79 = _mm512_sub_ps(z68, z72);
    const __m512 z80 = _mm512_add_ps(z68, z72);
    const __m512 z81 = _mm512_sub_ps(z74, z78);
    const __m512 z82 = _mm512_add_ps(z74, z78);
    const __m512 z83 = _mm512_sub_ps(z76, z80);
    const __m512 z84 = _mm512_add_ps(z76, z80);
    const __m512 z85 = _mm512_sub_ps(z82, z84);
    const __m512 z86 = _mm512_add_ps(z82, z84);
    const __m512 z87 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z83, 0xB1), z81);
    const __m512 z88 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z83, 0xB1), z81);
    const __m512 z89 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z75, 0xB1), z75);
    const __m512 z90 = _mm512_fmaddsub_ps(z79, _ZW1_c, _mm512_permute_ps(z79, 0xB1));
    const __m512 z91 = _mm512_fnmadd_ps(_ZW0_s, _mm512_permute_ps(z77, 0xB1), z73);
    const __m512 z92 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z77, 0xB1), z73);
    const __m512 z93 = _mm512_sub_ps(z89, z90);
    const __m512 z94 = _mm512_add_ps(z89, z90);
    const __m512 z95 = _mm512_fnmadd_ps(_ZW2_c, z94, z92);
    const __m512 z96 = _mm512_fmadd_ps(_ZW2_c, z94, z92);
    const __m512 z97 = _mm512_fnmadd_ps(_ZW2_s, _mm512_permute_ps(z93, 0xB1), z91);
    const __m512 z98 = _mm512_fmadd_ps(_ZW2_s, _mm512_permute_ps(z93, 0xB1), z91);
    const __m512 z99 = _mm512_fmadd_ps(_ZW10_s, _mm512_permute_ps(z96, 0xB1), z96);
    const __m512 z100 = _mm512_fmaddsub_ps(z88, _ZW11_c, _mm512_permute_ps(z88, 0xB1));
    const __m512 z101 = _mm512_fmaddsub_ps(z98, _ZW12_c, _mm512_permute_ps(z98, 0xB1));
    const __m512 z102 = _mm512_fmadd_ps(_ZW13_c, z85, _mm512_mul_ps(_ZW13_s, _mm512_permute_ps(z85, 0xB1)));
    const __m512 z103 = _mm512_fmadd_ps(_ZW14_s, _mm512_permute_ps(z95, 0xB1), z95);
    const __m512 z104 = _mm512_fmadd_ps(_ZW15_s, _mm512_permute_ps(z87, 0xB1), z87);
    const __m512 z105 = _mm512_fmadd_ps(_ZW16_c, z97, _mm512_mul_ps(_ZW16_s, _mm512_permute_ps(z97, 0xB1)));
    const __m512 z106 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z86), _mm512_castps_pd(z99)));
    const __m512 z107 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z86), _mm512_castps_pd(z99)));
    const __m512 z108 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z100), _mm512_castps_pd(z101)));
    const __m512 z109 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z100), _mm512_castps_pd(z101)));
    const __m512 z110 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z102), _mm512_castps_pd(z103)));
    const __m512 z111 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z102), _mm512_castps_pd(z103)));
    const __m512 z112 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(z104), _mm512_castps_pd(z105)));
    const __m512 z113 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(z104), _mm512_castps_pd(z105)));
    const __m512 z114 = _mm512_shuffle_f32x4(z106, z108, 0x88);
    const __m512 z115 = _mm512_shuffle_f32x4(z106, z108, 0xDD);
    const __m512 z116 = _mm512_shuffle_f32x4(z107, z109, 0x88);
    const __m512 z117 = _mm512_shuffle_f32x4(z107, z109, 0xDD);
    const __m512 z118 = _mm512_shuffle_f32x4(z110, z112, 0x88);
    const __m512 z119 = _mm512_shuffle_f32x4(z110, z112, 0xDD);
    const __m512 z120 = _mm512_shuffle_f32x4(z111, z113, 0x88);
    const __m512 z121 = _mm512_shuffle_f32x4(z111, z113, 0xDD);
    const __m512 z122 = _mm512_shuffle_f32x4(z114, z118, 0x88);
    const __m512 z123 = _mm512_shuffle_f32x4(z114, z118, 0xDD);
    const __m512 z124 = _mm512_shuffle_f32x4(z115, z119, 0x88);
    const __m512 z125 = _mm512_shuffle_f32x4(z115, z119, 0xDD);
    const __m512 z126 = _mm512_shuffle_f32x4(z116, z120, 0x88);
    const __m512 z127 = _mm512_shuffle_f32x4(z116, z120, 0xDD);
    const __m512 z128 = _mm512_shuffle_f32x4(z117, z121, 0x88);
    const __m512 z129 = _mm512_shuffle_f32x4(z117, z121, 0xDD);
    const __m512 z130 = _mm512_fnmadd_ps(_ZW17_c, z122, z57);
    const __m512 z131 = _mm512_fmadd_ps(_ZW17_c, z122, z57);
    const __m512 z132 = _mm512_fnmadd_ps(_ZW18_c, z123, z58);
    const __m512 z133 = _mm512_fmadd_ps(_ZW18_c, z123, z58);
    const __m512 z134 = _mm512_fnmadd_ps(_ZW19_c, z133, z131);
    const __m512 z135 = _mm512_fmadd_ps(_ZW19_c, z133, z131);
    const __m512 z136 = _mm512_fnmadd_ps(_ZW19_s, _mm512_permute_ps(z132, 0xB1), z130);
    const __m512 z137 = _mm512_fmadd_ps(_ZW19_s, _mm512_permute_ps(z132, 0xB1), z130);
    const __m512 z138 = _mm512_fnmadd_ps(_ZW20_c, z126, z61);
    const __m512 z139 = _mm512_fmadd_ps(_ZW20_c, z126, z61);
    const __m512 z140 = _mm512_fnmadd_ps(_ZW21_c, z127, z62);
    const __m512 z141 = _mm512_fmadd_ps(_ZW21_c, z127, z62);
    const __m512 z142 = _mm512_fnmadd_ps(_ZW22_c, z141, z139);
    const __m512 z143 = _mm512_fmadd_ps(_ZW22_c, z141, z139);
    const __m512 z144 = _mm512_fnmadd_ps(_ZW22_s, _mm512_permute_ps(z140, 0xB1), z138);
    const __m512 z145 = _mm512_fmadd_ps(_ZW22_s, _mm512_permute_ps(z140, 0xB1), z138);
    const __m512 z146 = _mm512_fnmadd_ps(_ZW23_c, z124, z59);
    const __m512 z147 = _mm512_fmadd_ps(_ZW23_c, z124, z59);
    const __m512 z148 = _mm512_fnmadd_ps(_ZW24_c, z125, z60);
    const __m512 z149 = _mm512_fmadd_ps(_ZW24_c, z125, z60);
    const __m512 z150 = _mm512_fnmadd_ps(_ZW25_c, z149, z147);
    const __m512 z151 = _mm512_fmadd_ps(_ZW25_c, z149, z147);
    const __m512 z152 = _mm512_fnmadd_ps(_ZW25_s, _mm512_permute_ps(z148, 0xB1), z146);
    const __m512 z153 = _mm512_fmadd_ps(_ZW25_s, _mm512_permute_ps(z148, 0xB1), z146);
    const __m512 z154 = _mm512_fnmadd_ps(_ZW26_c, z128, z63);
    const __m512 z155 = _mm512_fmadd_ps(_ZW26_c, z128, z63);
    const __m512 z156 = _mm512_fnmadd_ps(_ZW27_c, z129, z64);
    const __m512 z157 = _mm512_fmadd_ps(_ZW27_c, z129, z64);
    const __m512 z158 = _mm512_fnmadd_ps(_ZW28_c, z157, z155);
    const __m512 z159 = _mm512_fmadd_ps(_ZW28_c, z157, z155);
    const __m512 z160 = _mm512_fnmadd_ps(_ZW28_s, _mm512_permute_ps(z156, 0xB1), z154);
    const __m512 z161 = _mm512_fmadd_ps(_ZW28_s, _mm512_permute_ps(z156, 0xB1), z154);
    const __m512 z162 = _mm512_fnmadd_ps(_ZW29_c, z151, z135);
    const __m512 z163 = _mm512_fmadd_ps(_ZW29_c, z151, z135);
    const __m512 z164 = _mm512_fnmadd_ps(_ZW30_c, z159, z143);
    const __m512 z165 = _mm512_fmadd_ps(_ZW30_c, z159, z143);
    const __m512 z166 = _mm512_fnmadd_ps(_ZW31_c, z165, z163);
    _mm512_storeu_ps(&zout[128], z166);
    const __m512 z167 = _mm512_fmadd_ps(_ZW31_c, z165, z163);
    _mm512_storeu_ps(&zout[0], z167);
    const __m512 z168 = _mm512_fnmadd_ps(_ZW31_s, _mm512_permute_ps(z164, 0xB1), z162);
    _mm512_storeu_ps(&zout[192], z168);
    const __m512 z169 = _mm512_fmadd_ps(_ZW31_s, _mm512_permute_ps(z164, 0xB1), z162);
    _mm512_storeu_ps(&zout[64], z169);
    const __m512 z170 = _mm512_fmaddsub_ps(z145, _ZW32_c, _mm512_permute_ps(z145, 0xB1));
    const __m512 z171 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z153, 0xB1), z153);
    const __m512 z172 = _mm512_fmaddsub_ps(z161, _ZW33_c, _mm512_permute_ps(z161, 0xB1));
    const __m512 z173 = _mm512_fnmadd_ps(_ZW34_c, z171, z137);
    const __m512 z174 = _mm512_fmadd_ps(_ZW34_c, z171, z137);
    const __m512 z175 = _mm512_fnmadd_ps(_ZW35_c, z172, z170);
    const __m512 z176 = _mm512_fmadd_ps(_ZW35_c, z172, z170);
    const __m512 z177 = _mm512_fnmadd_ps(_ZW36_c, z176, z174);
    _mm512_storeu_ps(&zout[144], z177);
    const __m512 z178 = _mm512_fmadd_ps(_ZW36_c, z176, z174);
    _mm512_storeu_ps(&zout[16], z178);
    const __m512 z179 = _mm512_fnmadd_ps(_ZW36_s, _mm512_permute_ps(z175, 0xB1), z173);
    _mm512_storeu_ps(&zout[208], z179);
    const __m512 z180 = _mm512_fmadd_ps(_ZW36_s, _mm512_permute_ps(z175, 0xB1), z173);
    _mm512_storeu_ps(&zout[80], z180);
    const __m512 z181 = _mm512_fmadd_ps(_ZW0_s, _mm512_permute_ps(z142, 0xB1), z142);
    const __m512 z182 = _mm512_fmaddsub_ps(z158, _ZW1_c, _mm512_permute_ps(z158, 0xB1));
    const __m512 z183 = _mm512_fnmadd_ps(_ZW29_s, _mm512_permute_ps(z150, 0xB1), z134);
    const __m512 z184 = _mm512_fmadd_ps(_ZW29_s, _mm512_permute_ps(z150, 0xB1), z134);
    const __m512 z185 = _mm512_fnmadd_ps(_ZW37_c, z182, z181);
    const __m512 z186 = _mm512_fmadd_ps(_ZW37_c, z182, z181);
    const __m512 z187 = _mm512_fnmadd_ps(_ZW38_c, z186, z184);
    _mm512_storeu_ps(&zout[160], z187);
    const __m512 z188 = _mm512_fmadd_ps(_ZW38_c, z186, z184);
    _mm512_storeu_ps(&zout[32], z188);
    const __m512 z189 = _mm512_fnmadd_ps(_ZW38_s, _mm512_permute_ps(z185, 0xB1), z183);
    _mm512_storeu_ps(&zout[224], z189);
    const __m512 z190 = _mm512_fmadd_ps(_ZW38_s, _mm512_permute_ps(z185, 0xB1), z183);
    _mm512_storeu_ps(&zout[96], z190);
    const __m512 z191 = _mm512_fmaddsub_ps(z144, _ZW33_c, _mm512_permute_ps(z144, 0xB1));
    const __m512 z192 = _mm512_fmaddsub_ps(z152, _ZW1_c, _mm512_permute_ps(z152, 0xB1));
    const __m512 z193 = _mm512_fmaddsub_ps(z160, _ZW32_c, _mm512_permute_ps(z160, 0xB1));
    const __m512 z194 = _mm512_fnmadd_ps(_ZW34_c, z192, z136);
    const __m512 z195 = _mm512_fmadd_ps(_ZW34_c, z192, z136);
    const __m512 z196 = _mm512_fnmadd_ps(_ZW39_c, z193, z191);
    const __m512 z197 = _mm512_fmadd_ps(_ZW39_c, z193, z191);
    const __m512 z198 = _mm512_fnmadd_ps(_ZW40_c, z197, z195);
    _mm512_storeu_ps(&zout[176], z198);
    const __m512 z199 = _mm512_fmadd_ps(_ZW40_c, z197, z195);
    _mm512_storeu_ps(&zout[48], z199);
    const __m512 z200 = _mm512_fnmadd_ps(_ZW40_s, _mm512_permute_ps(z196, 0xB1), z194);
    _mm512_storeu_ps(&zout[240], z200);
    const __m512 z201 = _mm512_fmadd_ps(_ZW40_s, _mm512_permute_ps(z196, 0xB1), z194);
    _mm512_storeu_ps(&zout[112], z201);
    }
}
