/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix17_fcp_column_later_bwd_avx512_f32 - a later stage of FCP over the columns of a plane, of
 * radix 17.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 17 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 16 constants for every digit, 8 bytes each, the cosine and the sine
 *   of the twiddle of each pair of legs: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 17 - k stands for the digit -k, and its twiddle is the conjugate
 *   of leg k's. The two are added and subtracted first, and then the sum and the difference are
 *   each multiplied by the cosine and by the sine of the twiddle. Every result is a sum over the
 *   pairs. The sums are split into smaller ones over sums and differences of the pairs, so that
 *   additions stand in the place of products.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             158: 53 add/sub, 18 mul, 87 fused multiply-add, 0 sign flips
 *   shuffles               8
 *   loads / stores         17 / 17, and 16 broadcasts of a scalar
 *   values alive at once   23 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix17_fcp_column_later_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* a shuffle within the 16-byte lanes */
#define SWAP(a) _mm512_permute_ps(a, 0xB1)
/* the value at p in all eight places of the vector */
static inline __attribute__((always_inline)) __m512 every_lane(const char *p)
{
    return _mm512_castsi512_ps(_mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
/* the first n values at p, n = 1 to 7; nothing behind them is read, and the others are 0 */
static inline __attribute__((always_inline)) __m512 load_first(const float *p, int n)
{
    return _mm512_maskz_loadu_ps((__mmask16)((1u << 2 * n) - 1), p);
}
/* the first n values of v to p, n = 1 to 7; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m512 v, int n)
{
    _mm512_mask_storeu_ps(p, (__mmask16)((1u << 2 * n) - 1), v);
}
static const __m512 J_22 = { -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f, -0.36124167f, 0.36124167f };
static const __m512 J_23 = { -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f, -0.8951633f, 0.8951633f };
static const __m512 J_24 = { -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f, -0.7980172f, 0.7980172f };
static const __m512 J_25 = { -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f, -0.5449912f, 0.5449912f };
static const __m512 J_26 = { -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f, -1.4215955f, 1.4215955f };
static const __m512 J_27 = { -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f, -0.312454f, 0.312454f };
static const __m512 J_28 = { -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f, -0.097146064f, 0.097146064f };
static const __m512 J_29 = { -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f, -1.7598429f, 1.7598429f };
static const __m512 J_30 = { -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f, -1.3569758f, 1.3569758f };
static const __m512 J_31 = { -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f, -0.06666235f, 0.06666235f };
static const __m512 J_32 = { -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f, -0.48994613f, 0.48994613f };
static const __m512 J_33 = { -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f, -0.271585064f, 0.271585064f };
static const __m512 J_34 = { -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f, -0.6344925f, 0.6344925f };
static const __m512 J_35 = { -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f, -1.8569889f, 1.8569889f };
static const __m512 J_36 = { -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f, -0.8574452f, 0.8574452f };
static const __m512 J_37 = { -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f, -1.3244494f, 1.3244494f };
static const __m512 K_0 = { 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f, 0.0625f };
static const __m512 K_1 = { 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f, 0.2576941f };
static const __m512 K_10 = { 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f, 3.393632f };
static const __m512 K_11 = { 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f, 2.9057035f };
static const __m512 K_12 = { 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f, 6.955185f };
static const __m512 K_13 = { 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f, 0.12379125f };
static const __m512 K_14 = { 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f, 0.143777634f };
static const __m512 K_15 = { 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f, 0.48792836f };
static const __m512 K_16 = { 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f, 0.41777518f };
static const __m512 K_17 = { 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f, 0.860991f };
static const __m512 K_18 = { 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f, 2.393632f };
static const __m512 K_19 = { 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f, 0.34415073f };
static const __m512 K_2 = { 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f, 1.2807764f };
static const __m512 K_20 = { 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f, 1.167921f };
static const __m512 K_21 = { -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f, -0.35970067f };
static const __m512 K_3 = { 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f, 0.3171762f };
static const __m512 K_4 = { 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f, 0.7807764f };
static const __m512 K_5 = { -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f, -0.4062318f };
static const __m512 K_6 = { 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f, 0.8562224f };
static const __m512 K_7 = { 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f, 2.0494812f };
static const __m512 K_8 = { 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f, 0.294669554f };
static const __m512 K_9 = { 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f, 0.42010193f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix17_fcp_column_later_bwd_avx512_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 8);
    (void)no_to; (void)no_table;
    (void)no_from;
    const char *tw = (const char *)table;
    const size_t next = 8 * Gs - 64 * (count / 8);
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    const char *z8 = z + 8 * L;
    const char *z12 = z + 12 * L;
    const char *z16 = z + 16 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    char *out12 = out + 12 * S;
    char *out16 = out + 16 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 8; i; i--) {
            const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
            const __m512 v2 = _mm512_loadu_ps((const float *)z16);
            const __m512 v5 = _mm512_add_ps(v1, v2);
            const __m512 v6 = _mm512_sub_ps(v1, v2);
            const __m512 v7 = SWAP(v6);
            const __m512 v3 = every_lane(tw);
            const __m512 v8 = _mm512_mul_ps(v3, v5);
            const __m512 v4 = every_lane(tw + 8);
            const __m512 v9 = _mm512_fnmadd_ps(v4, v7, v8);
            const __m512 v10 = _mm512_mul_ps(v3, v7);
            const __m512 v11 = _mm512_fmadd_ps(v4, v5, v10);
            const __m512 v12 = _mm512_loadu_ps((const float *)(z + L3));
            const __m512 v13 = _mm512_loadu_ps((const float *)(z12 + 2 * L));
            const __m512 v16 = _mm512_add_ps(v12, v13);
            const __m512 v17 = _mm512_sub_ps(v12, v13);
            const __m512 v18 = SWAP(v17);
            const __m512 v14 = every_lane(tw + 16);
            const __m512 v19 = _mm512_mul_ps(v14, v16);
            const __m512 v15 = every_lane(tw + 24);
            const __m512 v20 = _mm512_fnmadd_ps(v15, v18, v19);
            const __m512 v21 = _mm512_mul_ps(v14, v18);
            const __m512 v22 = _mm512_fmadd_ps(v15, v16, v21);
            const __m512 v23 = _mm512_loadu_ps((const float *)(z8 + L));
            const __m512 v24 = _mm512_loadu_ps((const float *)z8);
            const __m512 v27 = _mm512_add_ps(v23, v24);
            const __m512 v28 = _mm512_sub_ps(v23, v24);
            const __m512 v29 = SWAP(v28);
            const __m512 v25 = every_lane(tw + 32);
            const __m512 v30 = _mm512_mul_ps(v25, v27);
            const __m512 v26 = every_lane(tw + 40);
            const __m512 v31 = _mm512_fnmadd_ps(v26, v29, v30);
            const __m512 v32 = _mm512_mul_ps(v25, v29);
            const __m512 v33 = _mm512_fmadd_ps(v26, v27, v32);
            const __m512 v34 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
            const __m512 v35 = _mm512_loadu_ps((const float *)(z4 + L3));
            const __m512 v38 = _mm512_add_ps(v34, v35);
            const __m512 v39 = _mm512_sub_ps(v34, v35);
            const __m512 v40 = SWAP(v39);
            const __m512 v36 = every_lane(tw + 48);
            const __m512 v41 = _mm512_mul_ps(v36, v38);
            const __m512 v37 = every_lane(tw + 56);
            const __m512 v42 = _mm512_fnmadd_ps(v37, v40, v41);
            const __m512 v43 = _mm512_mul_ps(v36, v40);
            const __m512 v44 = _mm512_fmadd_ps(v37, v38, v43);
            const __m512 v45 = _mm512_loadu_ps((const float *)(z12 + L));
            const __m512 v46 = _mm512_loadu_ps((const float *)z4);
            const __m512 v49 = _mm512_add_ps(v45, v46);
            const __m512 v50 = _mm512_sub_ps(v45, v46);
            const __m512 v51 = SWAP(v50);
            const __m512 v47 = every_lane(tw + 64);
            const __m512 v52 = _mm512_mul_ps(v47, v49);
            const __m512 v48 = every_lane(tw + 72);
            const __m512 v53 = _mm512_fnmadd_ps(v48, v51, v52);
            const __m512 v54 = _mm512_mul_ps(v47, v51);
            const __m512 v55 = _mm512_fmadd_ps(v48, v49, v54);
            const __m512 v56 = _mm512_loadu_ps((const float *)(z4 + L));
            const __m512 v57 = _mm512_loadu_ps((const float *)z12);
            const __m512 v60 = _mm512_add_ps(v56, v57);
            const __m512 v61 = _mm512_sub_ps(v56, v57);
            const __m512 v62 = SWAP(v61);
            const __m512 v58 = every_lane(tw + 80);
            const __m512 v63 = _mm512_mul_ps(v58, v60);
            const __m512 v59 = every_lane(tw + 88);
            const __m512 v64 = _mm512_fnmadd_ps(v59, v62, v63);
            const __m512 v65 = _mm512_mul_ps(v58, v62);
            const __m512 v66 = _mm512_fmadd_ps(v59, v60, v65);
            const __m512 v67 = _mm512_loadu_ps((const float *)(z12 + L3));
            const __m512 v68 = _mm512_loadu_ps((const float *)(z + 2 * L));
            const __m512 v71 = _mm512_add_ps(v67, v68);
            const __m512 v72 = _mm512_sub_ps(v67, v68);
            const __m512 v73 = SWAP(v72);
            const __m512 v69 = every_lane(tw + 96);
            const __m512 v74 = _mm512_mul_ps(v69, v71);
            const __m512 v70 = every_lane(tw + 104);
            const __m512 v75 = _mm512_fnmadd_ps(v70, v73, v74);
            const __m512 v76 = _mm512_mul_ps(v69, v73);
            const __m512 v77 = _mm512_fmadd_ps(v70, v71, v76);
            const __m512 v78 = _mm512_loadu_ps((const float *)(z8 + L3));
            const __m512 v79 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
            const __m512 v82 = _mm512_add_ps(v78, v79);
            const __m512 v83 = _mm512_sub_ps(v78, v79);
            const __m512 v84 = SWAP(v83);
            const __m512 v80 = every_lane(tw + 112);
            const __m512 v85 = _mm512_mul_ps(v80, v82);
            const __m512 v81 = every_lane(tw + 120);
            const __m512 v86 = _mm512_fnmadd_ps(v81, v84, v85);
            const __m512 v87 = _mm512_mul_ps(v80, v84);
            const __m512 v88 = _mm512_fmadd_ps(v81, v82, v87);
            const __m512 v89 = _mm512_add_ps(v9, v53);
            const __m512 v90 = _mm512_add_ps(v20, v64);
            const __m512 v91 = _mm512_add_ps(v31, v75);
            const __m512 v92 = _mm512_add_ps(v42, v86);
            const __m512 v93 = _mm512_sub_ps(v9, v53);
            const __m512 v94 = _mm512_sub_ps(v20, v64);
            const __m512 v95 = _mm512_sub_ps(v31, v75);
            const __m512 v96 = _mm512_sub_ps(v42, v86);
            const __m512 v97 = _mm512_add_ps(v89, v91);
            const __m512 v98 = _mm512_add_ps(v90, v92);
            const __m512 v99 = _mm512_sub_ps(v89, v91);
            const __m512 v100 = _mm512_sub_ps(v90, v92);
            const __m512 v101 = _mm512_add_ps(v97, v98);
            const __m512 v102 = _mm512_sub_ps(v97, v98);
            const __m512 v0 = _mm512_loadu_ps((const float *)z);
            const __m512 v103 = _mm512_add_ps(v0, v101);
            _mm512_storeu_ps((float *)out, v103);
            const __m512 v104 = _mm512_fnmadd_ps(K_0, v101, v0);
            const __m512 v105 = _mm512_fnmadd_ps(K_1, v102, v104);
            const __m512 v106 = _mm512_fmadd_ps(K_1, v102, v104);
            const __m512 v107 = _mm512_fmadd_ps(K_2, v100, v99);
            const __m512 v108 = _mm512_fnmadd_ps(K_3, v107, v106);
            const __m512 v109 = _mm512_fmadd_ps(K_3, v107, v106);
            const __m512 v110 = _mm512_fnmadd_ps(K_4, v100, v99);
            const __m512 v111 = _mm512_fnmadd_ps(K_5, v110, v105);
            const __m512 v112 = _mm512_fmadd_ps(K_5, v110, v105);
            const __m512 v113 = _mm512_fmadd_ps(K_6, v94, v93);
            const __m512 v114 = _mm512_fnmadd_ps(K_7, v95, v113);
            const __m512 v115 = _mm512_fnmadd_ps(K_8, v96, v114);
            const __m512 v116 = _mm512_fnmadd_ps(K_9, v115, v109);
            const __m512 v117 = _mm512_fmadd_ps(K_9, v115, v109);
            const __m512 v118 = _mm512_fmadd_ps(K_10, v94, v93);
            const __m512 v119 = _mm512_fmadd_ps(K_11, v95, v118);
            const __m512 v120 = _mm512_fnmadd_ps(K_12, v96, v119);
            const __m512 v121 = _mm512_fnmadd_ps(K_13, v120, v112);
            const __m512 v122 = _mm512_fmadd_ps(K_13, v120, v112);
            const __m512 v123 = _mm512_fmadd_ps(K_14, v94, v93);
            const __m512 v124 = _mm512_fmadd_ps(K_15, v95, v123);
            const __m512 v125 = _mm512_fmadd_ps(K_16, v96, v124);
            const __m512 v126 = _mm512_fnmadd_ps(K_17, v125, v108);
            const __m512 v127 = _mm512_fmadd_ps(K_17, v125, v108);
            const __m512 v128 = _mm512_fnmadd_ps(K_18, v94, v93);
            const __m512 v129 = _mm512_fnmadd_ps(K_19, v95, v128);
            const __m512 v130 = _mm512_fnmadd_ps(K_20, v96, v129);
            const __m512 v131 = _mm512_fnmadd_ps(K_21, v130, v111);
            const __m512 v132 = _mm512_fmadd_ps(K_21, v130, v111);
            const __m512 v133 = _mm512_add_ps(v11, v55);
            const __m512 v134 = _mm512_add_ps(v22, v66);
            const __m512 v135 = _mm512_add_ps(v33, v77);
            const __m512 v136 = _mm512_add_ps(v44, v88);
            const __m512 v137 = _mm512_add_ps(v133, v135);
            const __m512 v138 = _mm512_add_ps(v134, v136);
            const __m512 v139 = _mm512_mul_ps(J_22, v137);
            const __m512 v140 = _mm512_fmadd_ps(J_23, v138, v139);
            const __m512 v141 = _mm512_mul_ps(J_24, v137);
            const __m512 v142 = _mm512_fmadd_ps(J_22, v138, v141);
            const __m512 v143 = _mm512_fnmadd_ps(J_25, v135, v140);
            const __m512 v144 = _mm512_fnmadd_ps(J_26, v136, v143);
            const __m512 v145 = _mm512_fmadd_ps(J_27, v133, v140);
            const __m512 v146 = _mm512_fnmadd_ps(J_28, v134, v145);
            const __m512 v147 = _mm512_fmadd_ps(J_28, v135, v142);
            const __m512 v148 = _mm512_fnmadd_ps(J_25, v136, v147);
            const __m512 v149 = _mm512_fnmadd_ps(J_29, v133, v142);
            const __m512 v150 = _mm512_fmadd_ps(J_27, v134, v149);
            const __m512 v151 = _mm512_fnmadd_ps(J_30, v55, v144);
            const __m512 v152 = _mm512_fmadd_ps(J_31, v66, v151);
            const __m512 v153 = _mm512_fnmadd_ps(J_32, v77, v152);
            const __m512 v154 = _mm512_fnmadd_ps(J_33, v88, v153);
            const __m512 v155 = _mm512_fmadd_ps(J_34, v11, v144);
            const __m512 v156 = _mm512_fnmadd_ps(J_35, v22, v155);
            const __m512 v157 = _mm512_fmadd_ps(J_36, v33, v156);
            const __m512 v158 = _mm512_fmadd_ps(J_37, v44, v157);
            const __m512 v159 = _mm512_fnmadd_ps(J_37, v55, v148);
            const __m512 v160 = _mm512_fnmadd_ps(J_30, v66, v159);
            const __m512 v161 = _mm512_fmadd_ps(J_31, v77, v160);
            const __m512 v162 = _mm512_fnmadd_ps(J_32, v88, v161);
            const __m512 v163 = _mm512_fnmadd_ps(J_33, v11, v148);
            const __m512 v164 = _mm512_fmadd_ps(J_34, v22, v163);
            const __m512 v165 = _mm512_fnmadd_ps(J_35, v33, v164);
            const __m512 v166 = _mm512_fmadd_ps(J_36, v44, v165);
            const __m512 v167 = _mm512_fnmadd_ps(J_36, v55, v146);
            const __m512 v168 = _mm512_fnmadd_ps(J_37, v66, v167);
            const __m512 v169 = _mm512_fnmadd_ps(J_30, v77, v168);
            const __m512 v170 = _mm512_fmadd_ps(J_31, v88, v169);
            const __m512 v171 = _mm512_fnmadd_ps(J_32, v11, v146);
            const __m512 v172 = _mm512_fnmadd_ps(J_33, v22, v171);
            const __m512 v173 = _mm512_fmadd_ps(J_34, v33, v172);
            const __m512 v174 = _mm512_fnmadd_ps(J_35, v44, v173);
            const __m512 v175 = _mm512_fmadd_ps(J_35, v55, v150);
            const __m512 v176 = _mm512_fnmadd_ps(J_36, v66, v175);
            const __m512 v177 = _mm512_fnmadd_ps(J_37, v77, v176);
            const __m512 v178 = _mm512_fnmadd_ps(J_30, v88, v177);
            const __m512 v179 = _mm512_fmadd_ps(J_31, v11, v150);
            const __m512 v180 = _mm512_fnmadd_ps(J_32, v22, v179);
            const __m512 v181 = _mm512_fnmadd_ps(J_33, v33, v180);
            const __m512 v182 = _mm512_fmadd_ps(J_34, v44, v181);
            const __m512 v183 = _mm512_add_ps(v117, v154);
            const __m512 v184 = _mm512_sub_ps(v117, v154);
            _mm512_storeu_ps((float *)(out + S), v183);
            _mm512_storeu_ps((float *)out16, v184);
            const __m512 v185 = _mm512_add_ps(v122, v162);
            const __m512 v186 = _mm512_sub_ps(v122, v162);
            _mm512_storeu_ps((float *)(out4 + 2 * S), v185);
            _mm512_storeu_ps((float *)(out8 + S3), v186);
            const __m512 v187 = _mm512_add_ps(v127, v170);
            const __m512 v188 = _mm512_sub_ps(v127, v170);
            _mm512_storeu_ps((float *)(out + 2 * S), v187);
            _mm512_storeu_ps((float *)(out12 + S3), v188);
            const __m512 v189 = _mm512_add_ps(v132, v178);
            const __m512 v190 = _mm512_sub_ps(v132, v178);
            _mm512_storeu_ps((float *)out12, v189);
            _mm512_storeu_ps((float *)(out4 + S), v190);
            const __m512 v191 = _mm512_add_ps(v116, v158);
            const __m512 v192 = _mm512_sub_ps(v116, v158);
            _mm512_storeu_ps((float *)out4, v191);
            _mm512_storeu_ps((float *)(out12 + S), v192);
            const __m512 v193 = _mm512_add_ps(v121, v166);
            const __m512 v194 = _mm512_sub_ps(v121, v166);
            _mm512_storeu_ps((float *)(out4 + S3), v193);
            _mm512_storeu_ps((float *)(out8 + 2 * S), v194);
            const __m512 v195 = _mm512_add_ps(v126, v174);
            const __m512 v196 = _mm512_sub_ps(v126, v174);
            _mm512_storeu_ps((float *)out8, v195);
            _mm512_storeu_ps((float *)(out8 + S), v196);
            const __m512 v197 = _mm512_add_ps(v131, v182);
            const __m512 v198 = _mm512_sub_ps(v131, v182);
            _mm512_storeu_ps((float *)(out12 + 2 * S), v197);
            _mm512_storeu_ps((float *)(out + S3), v198);
            z += 64; z4 += 64; z8 += 64; z12 += 64; z16 += 64; out += 64; out4 += 64; out8 += 64; out12 += 64; out16 += 64;
        }
        if (tail) {
            const __m512 v1 = load_first((const float *)(z + L), tail);
            const __m512 v2 = load_first((const float *)z16, tail);
            const __m512 v5 = _mm512_add_ps(v1, v2);
            const __m512 v6 = _mm512_sub_ps(v1, v2);
            const __m512 v7 = SWAP(v6);
            const __m512 v3 = every_lane(tw);
            const __m512 v8 = _mm512_mul_ps(v3, v5);
            const __m512 v4 = every_lane(tw + 8);
            const __m512 v9 = _mm512_fnmadd_ps(v4, v7, v8);
            const __m512 v10 = _mm512_mul_ps(v3, v7);
            const __m512 v11 = _mm512_fmadd_ps(v4, v5, v10);
            const __m512 v12 = load_first((const float *)(z + L3), tail);
            const __m512 v13 = load_first((const float *)(z12 + 2 * L), tail);
            const __m512 v16 = _mm512_add_ps(v12, v13);
            const __m512 v17 = _mm512_sub_ps(v12, v13);
            const __m512 v18 = SWAP(v17);
            const __m512 v14 = every_lane(tw + 16);
            const __m512 v19 = _mm512_mul_ps(v14, v16);
            const __m512 v15 = every_lane(tw + 24);
            const __m512 v20 = _mm512_fnmadd_ps(v15, v18, v19);
            const __m512 v21 = _mm512_mul_ps(v14, v18);
            const __m512 v22 = _mm512_fmadd_ps(v15, v16, v21);
            const __m512 v23 = load_first((const float *)(z8 + L), tail);
            const __m512 v24 = load_first((const float *)z8, tail);
            const __m512 v27 = _mm512_add_ps(v23, v24);
            const __m512 v28 = _mm512_sub_ps(v23, v24);
            const __m512 v29 = SWAP(v28);
            const __m512 v25 = every_lane(tw + 32);
            const __m512 v30 = _mm512_mul_ps(v25, v27);
            const __m512 v26 = every_lane(tw + 40);
            const __m512 v31 = _mm512_fnmadd_ps(v26, v29, v30);
            const __m512 v32 = _mm512_mul_ps(v25, v29);
            const __m512 v33 = _mm512_fmadd_ps(v26, v27, v32);
            const __m512 v34 = load_first((const float *)(z8 + 2 * L), tail);
            const __m512 v35 = load_first((const float *)(z4 + L3), tail);
            const __m512 v38 = _mm512_add_ps(v34, v35);
            const __m512 v39 = _mm512_sub_ps(v34, v35);
            const __m512 v40 = SWAP(v39);
            const __m512 v36 = every_lane(tw + 48);
            const __m512 v41 = _mm512_mul_ps(v36, v38);
            const __m512 v37 = every_lane(tw + 56);
            const __m512 v42 = _mm512_fnmadd_ps(v37, v40, v41);
            const __m512 v43 = _mm512_mul_ps(v36, v40);
            const __m512 v44 = _mm512_fmadd_ps(v37, v38, v43);
            const __m512 v45 = load_first((const float *)(z12 + L), tail);
            const __m512 v46 = load_first((const float *)z4, tail);
            const __m512 v49 = _mm512_add_ps(v45, v46);
            const __m512 v50 = _mm512_sub_ps(v45, v46);
            const __m512 v51 = SWAP(v50);
            const __m512 v47 = every_lane(tw + 64);
            const __m512 v52 = _mm512_mul_ps(v47, v49);
            const __m512 v48 = every_lane(tw + 72);
            const __m512 v53 = _mm512_fnmadd_ps(v48, v51, v52);
            const __m512 v54 = _mm512_mul_ps(v47, v51);
            const __m512 v55 = _mm512_fmadd_ps(v48, v49, v54);
            const __m512 v56 = load_first((const float *)(z4 + L), tail);
            const __m512 v57 = load_first((const float *)z12, tail);
            const __m512 v60 = _mm512_add_ps(v56, v57);
            const __m512 v61 = _mm512_sub_ps(v56, v57);
            const __m512 v62 = SWAP(v61);
            const __m512 v58 = every_lane(tw + 80);
            const __m512 v63 = _mm512_mul_ps(v58, v60);
            const __m512 v59 = every_lane(tw + 88);
            const __m512 v64 = _mm512_fnmadd_ps(v59, v62, v63);
            const __m512 v65 = _mm512_mul_ps(v58, v62);
            const __m512 v66 = _mm512_fmadd_ps(v59, v60, v65);
            const __m512 v67 = load_first((const float *)(z12 + L3), tail);
            const __m512 v68 = load_first((const float *)(z + 2 * L), tail);
            const __m512 v71 = _mm512_add_ps(v67, v68);
            const __m512 v72 = _mm512_sub_ps(v67, v68);
            const __m512 v73 = SWAP(v72);
            const __m512 v69 = every_lane(tw + 96);
            const __m512 v74 = _mm512_mul_ps(v69, v71);
            const __m512 v70 = every_lane(tw + 104);
            const __m512 v75 = _mm512_fnmadd_ps(v70, v73, v74);
            const __m512 v76 = _mm512_mul_ps(v69, v73);
            const __m512 v77 = _mm512_fmadd_ps(v70, v71, v76);
            const __m512 v78 = load_first((const float *)(z8 + L3), tail);
            const __m512 v79 = load_first((const float *)(z4 + 2 * L), tail);
            const __m512 v82 = _mm512_add_ps(v78, v79);
            const __m512 v83 = _mm512_sub_ps(v78, v79);
            const __m512 v84 = SWAP(v83);
            const __m512 v80 = every_lane(tw + 112);
            const __m512 v85 = _mm512_mul_ps(v80, v82);
            const __m512 v81 = every_lane(tw + 120);
            const __m512 v86 = _mm512_fnmadd_ps(v81, v84, v85);
            const __m512 v87 = _mm512_mul_ps(v80, v84);
            const __m512 v88 = _mm512_fmadd_ps(v81, v82, v87);
            const __m512 v89 = _mm512_add_ps(v9, v53);
            const __m512 v90 = _mm512_add_ps(v20, v64);
            const __m512 v91 = _mm512_add_ps(v31, v75);
            const __m512 v92 = _mm512_add_ps(v42, v86);
            const __m512 v93 = _mm512_sub_ps(v9, v53);
            const __m512 v94 = _mm512_sub_ps(v20, v64);
            const __m512 v95 = _mm512_sub_ps(v31, v75);
            const __m512 v96 = _mm512_sub_ps(v42, v86);
            const __m512 v97 = _mm512_add_ps(v89, v91);
            const __m512 v98 = _mm512_add_ps(v90, v92);
            const __m512 v99 = _mm512_sub_ps(v89, v91);
            const __m512 v100 = _mm512_sub_ps(v90, v92);
            const __m512 v101 = _mm512_add_ps(v97, v98);
            const __m512 v102 = _mm512_sub_ps(v97, v98);
            const __m512 v0 = load_first((const float *)z, tail);
            const __m512 v103 = _mm512_add_ps(v0, v101);
            store_first((float *)out, v103, tail);
            const __m512 v104 = _mm512_fnmadd_ps(K_0, v101, v0);
            const __m512 v105 = _mm512_fnmadd_ps(K_1, v102, v104);
            const __m512 v106 = _mm512_fmadd_ps(K_1, v102, v104);
            const __m512 v107 = _mm512_fmadd_ps(K_2, v100, v99);
            const __m512 v108 = _mm512_fnmadd_ps(K_3, v107, v106);
            const __m512 v109 = _mm512_fmadd_ps(K_3, v107, v106);
            const __m512 v110 = _mm512_fnmadd_ps(K_4, v100, v99);
            const __m512 v111 = _mm512_fnmadd_ps(K_5, v110, v105);
            const __m512 v112 = _mm512_fmadd_ps(K_5, v110, v105);
            const __m512 v113 = _mm512_fmadd_ps(K_6, v94, v93);
            const __m512 v114 = _mm512_fnmadd_ps(K_7, v95, v113);
            const __m512 v115 = _mm512_fnmadd_ps(K_8, v96, v114);
            const __m512 v116 = _mm512_fnmadd_ps(K_9, v115, v109);
            const __m512 v117 = _mm512_fmadd_ps(K_9, v115, v109);
            const __m512 v118 = _mm512_fmadd_ps(K_10, v94, v93);
            const __m512 v119 = _mm512_fmadd_ps(K_11, v95, v118);
            const __m512 v120 = _mm512_fnmadd_ps(K_12, v96, v119);
            const __m512 v121 = _mm512_fnmadd_ps(K_13, v120, v112);
            const __m512 v122 = _mm512_fmadd_ps(K_13, v120, v112);
            const __m512 v123 = _mm512_fmadd_ps(K_14, v94, v93);
            const __m512 v124 = _mm512_fmadd_ps(K_15, v95, v123);
            const __m512 v125 = _mm512_fmadd_ps(K_16, v96, v124);
            const __m512 v126 = _mm512_fnmadd_ps(K_17, v125, v108);
            const __m512 v127 = _mm512_fmadd_ps(K_17, v125, v108);
            const __m512 v128 = _mm512_fnmadd_ps(K_18, v94, v93);
            const __m512 v129 = _mm512_fnmadd_ps(K_19, v95, v128);
            const __m512 v130 = _mm512_fnmadd_ps(K_20, v96, v129);
            const __m512 v131 = _mm512_fnmadd_ps(K_21, v130, v111);
            const __m512 v132 = _mm512_fmadd_ps(K_21, v130, v111);
            const __m512 v133 = _mm512_add_ps(v11, v55);
            const __m512 v134 = _mm512_add_ps(v22, v66);
            const __m512 v135 = _mm512_add_ps(v33, v77);
            const __m512 v136 = _mm512_add_ps(v44, v88);
            const __m512 v137 = _mm512_add_ps(v133, v135);
            const __m512 v138 = _mm512_add_ps(v134, v136);
            const __m512 v139 = _mm512_mul_ps(J_22, v137);
            const __m512 v140 = _mm512_fmadd_ps(J_23, v138, v139);
            const __m512 v141 = _mm512_mul_ps(J_24, v137);
            const __m512 v142 = _mm512_fmadd_ps(J_22, v138, v141);
            const __m512 v143 = _mm512_fnmadd_ps(J_25, v135, v140);
            const __m512 v144 = _mm512_fnmadd_ps(J_26, v136, v143);
            const __m512 v145 = _mm512_fmadd_ps(J_27, v133, v140);
            const __m512 v146 = _mm512_fnmadd_ps(J_28, v134, v145);
            const __m512 v147 = _mm512_fmadd_ps(J_28, v135, v142);
            const __m512 v148 = _mm512_fnmadd_ps(J_25, v136, v147);
            const __m512 v149 = _mm512_fnmadd_ps(J_29, v133, v142);
            const __m512 v150 = _mm512_fmadd_ps(J_27, v134, v149);
            const __m512 v151 = _mm512_fnmadd_ps(J_30, v55, v144);
            const __m512 v152 = _mm512_fmadd_ps(J_31, v66, v151);
            const __m512 v153 = _mm512_fnmadd_ps(J_32, v77, v152);
            const __m512 v154 = _mm512_fnmadd_ps(J_33, v88, v153);
            const __m512 v155 = _mm512_fmadd_ps(J_34, v11, v144);
            const __m512 v156 = _mm512_fnmadd_ps(J_35, v22, v155);
            const __m512 v157 = _mm512_fmadd_ps(J_36, v33, v156);
            const __m512 v158 = _mm512_fmadd_ps(J_37, v44, v157);
            const __m512 v159 = _mm512_fnmadd_ps(J_37, v55, v148);
            const __m512 v160 = _mm512_fnmadd_ps(J_30, v66, v159);
            const __m512 v161 = _mm512_fmadd_ps(J_31, v77, v160);
            const __m512 v162 = _mm512_fnmadd_ps(J_32, v88, v161);
            const __m512 v163 = _mm512_fnmadd_ps(J_33, v11, v148);
            const __m512 v164 = _mm512_fmadd_ps(J_34, v22, v163);
            const __m512 v165 = _mm512_fnmadd_ps(J_35, v33, v164);
            const __m512 v166 = _mm512_fmadd_ps(J_36, v44, v165);
            const __m512 v167 = _mm512_fnmadd_ps(J_36, v55, v146);
            const __m512 v168 = _mm512_fnmadd_ps(J_37, v66, v167);
            const __m512 v169 = _mm512_fnmadd_ps(J_30, v77, v168);
            const __m512 v170 = _mm512_fmadd_ps(J_31, v88, v169);
            const __m512 v171 = _mm512_fnmadd_ps(J_32, v11, v146);
            const __m512 v172 = _mm512_fnmadd_ps(J_33, v22, v171);
            const __m512 v173 = _mm512_fmadd_ps(J_34, v33, v172);
            const __m512 v174 = _mm512_fnmadd_ps(J_35, v44, v173);
            const __m512 v175 = _mm512_fmadd_ps(J_35, v55, v150);
            const __m512 v176 = _mm512_fnmadd_ps(J_36, v66, v175);
            const __m512 v177 = _mm512_fnmadd_ps(J_37, v77, v176);
            const __m512 v178 = _mm512_fnmadd_ps(J_30, v88, v177);
            const __m512 v179 = _mm512_fmadd_ps(J_31, v11, v150);
            const __m512 v180 = _mm512_fnmadd_ps(J_32, v22, v179);
            const __m512 v181 = _mm512_fnmadd_ps(J_33, v33, v180);
            const __m512 v182 = _mm512_fmadd_ps(J_34, v44, v181);
            const __m512 v183 = _mm512_add_ps(v117, v154);
            const __m512 v184 = _mm512_sub_ps(v117, v154);
            store_first((float *)(out + S), v183, tail);
            store_first((float *)out16, v184, tail);
            const __m512 v185 = _mm512_add_ps(v122, v162);
            const __m512 v186 = _mm512_sub_ps(v122, v162);
            store_first((float *)(out4 + 2 * S), v185, tail);
            store_first((float *)(out8 + S3), v186, tail);
            const __m512 v187 = _mm512_add_ps(v127, v170);
            const __m512 v188 = _mm512_sub_ps(v127, v170);
            store_first((float *)(out + 2 * S), v187, tail);
            store_first((float *)(out12 + S3), v188, tail);
            const __m512 v189 = _mm512_add_ps(v132, v178);
            const __m512 v190 = _mm512_sub_ps(v132, v178);
            store_first((float *)out12, v189, tail);
            store_first((float *)(out4 + S), v190, tail);
            const __m512 v191 = _mm512_add_ps(v116, v158);
            const __m512 v192 = _mm512_sub_ps(v116, v158);
            store_first((float *)out4, v191, tail);
            store_first((float *)(out12 + S), v192, tail);
            const __m512 v193 = _mm512_add_ps(v121, v166);
            const __m512 v194 = _mm512_sub_ps(v121, v166);
            store_first((float *)(out4 + S3), v193, tail);
            store_first((float *)(out8 + 2 * S), v194, tail);
            const __m512 v195 = _mm512_add_ps(v126, v174);
            const __m512 v196 = _mm512_sub_ps(v126, v174);
            store_first((float *)out8, v195, tail);
            store_first((float *)(out8 + S), v196, tail);
            const __m512 v197 = _mm512_add_ps(v131, v182);
            const __m512 v198 = _mm512_sub_ps(v131, v182);
            store_first((float *)(out12 + 2 * S), v197, tail);
            store_first((float *)(out + S3), v198, tail);
        }
        z += next; z4 += next; z8 += next; z12 += next; z16 += next; out += next; out4 += next; out8 += next; out12 += next; out16 += next; tw += 128;
    }
}
