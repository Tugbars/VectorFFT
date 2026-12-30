/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix13_fcp_column_later_bwd_avx512_f32 - a later stage of FCP over the columns of a plane, of
 * radix 13.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 13 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 12 constants for every digit, 8 bytes each, the cosine and the sine
 *   of the twiddle of each pair of legs: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 13 - k stands for the digit -k, and its twiddle is the conjugate
 *   of leg k's. The two are added and subtracted first, and then the sum and the difference are
 *   each multiplied by the cosine and by the sine of the twiddle. Every result is a sum over the
 *   pairs. The sums are split into smaller ones over sums and differences of the pairs, so that
 *   additions stand in the place of products.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             108: 36 add/sub, 15 mul, 57 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         13 / 13, and 12 broadcasts of a scalar
 *   values alive at once   18 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix13_fcp_column_later_bwd_avx512_f32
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
static const __m512 J_12 = { -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f, -0.46472317f, 0.46472317f };
static const __m512 J_13 = { -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f, -0.82298387f, 0.82298387f };
static const __m512 J_14 = { -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f, -0.9350162f, 0.9350162f };
static const __m512 J_15 = { 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f };
static const __m512 J_16 = { 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f, 0.99270887f, -0.99270887f };
static const __m512 J_17 = { -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f, -0.23931566f, 0.23931566f };
static const __m512 J_18 = { -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f, -1.12784583f, 1.12784583f };
static const __m512 J_19 = { -0.169725f, 0.169725f, -0.169725f, 0.169725f, -0.169725f, 0.169725f, -0.169725f, 0.169725f, -0.169725f, 0.169725f, -0.169725f, 0.169725f, -0.169725f, 0.169725f, -0.169725f, 0.169725f };
static const __m512 J_20 = { -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f, -0.6957006f, 0.6957006f };
static const __m512 J_21 = { -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f, -0.19839949f, 0.19839949f };
static const __m512 J_22 = { -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f, -1.81569274f, 1.81569274f };
static const __m512 J_23 = { -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f, -1.1743319f, 1.1743319f };
static const __m512 K_0 = { 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f, 0.06847264f };
static const __m512 K_1 = { 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f, 0.34430071f };
static const __m512 K_10 = { 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f, 3.6510934f };
static const __m512 K_11 = { -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f, -0.22376403f };
static const __m512 K_2 = { 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f, 0.6627734f };
static const __m512 K_3 = { 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f, 0.27389055f };
static const __m512 K_4 = { 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f, 0.377202854f };
static const __m512 K_5 = { 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f, 0.8169834f };
static const __m512 K_6 = { 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f, 2.6510934f };
static const __m512 K_7 = { 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f, 0.72610945f };
static const __m512 K_8 = { -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f, -0.30816847f };
static const __m512 K_9 = { 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f, 1.3772029f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix13_fcp_column_later_bwd_avx512_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    char *out12 = out + 12 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 8; i; i--) {
            const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
            const __m512 v2 = _mm512_loadu_ps((const float *)z12);
            const __m512 v5 = _mm512_add_ps(v1, v2);
            const __m512 v6 = _mm512_sub_ps(v1, v2);
            const __m512 v7 = SWAP(v6);
            const __m512 v3 = every_lane(tw);
            const __m512 v8 = _mm512_mul_ps(v3, v5);
            const __m512 v4 = every_lane(tw + 8);
            const __m512 v9 = _mm512_fnmadd_ps(v4, v7, v8);
            const __m512 v10 = _mm512_mul_ps(v3, v7);
            const __m512 v11 = _mm512_fmadd_ps(v4, v5, v10);
            const __m512 v12 = _mm512_loadu_ps((const float *)(z + 2 * L));
            const __m512 v13 = _mm512_loadu_ps((const float *)(z8 + L3));
            const __m512 v16 = _mm512_add_ps(v12, v13);
            const __m512 v17 = _mm512_sub_ps(v12, v13);
            const __m512 v18 = SWAP(v17);
            const __m512 v14 = every_lane(tw + 16);
            const __m512 v19 = _mm512_mul_ps(v14, v16);
            const __m512 v15 = every_lane(tw + 24);
            const __m512 v20 = _mm512_fnmadd_ps(v15, v18, v19);
            const __m512 v21 = _mm512_mul_ps(v14, v18);
            const __m512 v22 = _mm512_fmadd_ps(v15, v16, v21);
            const __m512 v23 = _mm512_loadu_ps((const float *)z4);
            const __m512 v24 = _mm512_loadu_ps((const float *)(z8 + L));
            const __m512 v27 = _mm512_add_ps(v23, v24);
            const __m512 v28 = _mm512_sub_ps(v23, v24);
            const __m512 v29 = SWAP(v28);
            const __m512 v25 = every_lane(tw + 32);
            const __m512 v30 = _mm512_mul_ps(v25, v27);
            const __m512 v26 = every_lane(tw + 40);
            const __m512 v31 = _mm512_fnmadd_ps(v26, v29, v30);
            const __m512 v32 = _mm512_mul_ps(v25, v29);
            const __m512 v33 = _mm512_fmadd_ps(v26, v27, v32);
            const __m512 v34 = _mm512_loadu_ps((const float *)z8);
            const __m512 v35 = _mm512_loadu_ps((const float *)(z4 + L));
            const __m512 v38 = _mm512_add_ps(v34, v35);
            const __m512 v39 = _mm512_sub_ps(v34, v35);
            const __m512 v40 = SWAP(v39);
            const __m512 v36 = every_lane(tw + 48);
            const __m512 v41 = _mm512_mul_ps(v36, v38);
            const __m512 v37 = every_lane(tw + 56);
            const __m512 v42 = _mm512_fnmadd_ps(v37, v40, v41);
            const __m512 v43 = _mm512_mul_ps(v36, v40);
            const __m512 v44 = _mm512_fmadd_ps(v37, v38, v43);
            const __m512 v45 = _mm512_loadu_ps((const float *)(z + L3));
            const __m512 v46 = _mm512_loadu_ps((const float *)(z8 + 2 * L));
            const __m512 v49 = _mm512_add_ps(v45, v46);
            const __m512 v50 = _mm512_sub_ps(v45, v46);
            const __m512 v51 = SWAP(v50);
            const __m512 v47 = every_lane(tw + 64);
            const __m512 v52 = _mm512_mul_ps(v47, v49);
            const __m512 v48 = every_lane(tw + 72);
            const __m512 v53 = _mm512_fnmadd_ps(v48, v51, v52);
            const __m512 v54 = _mm512_mul_ps(v47, v51);
            const __m512 v55 = _mm512_fmadd_ps(v48, v49, v54);
            const __m512 v56 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
            const __m512 v57 = _mm512_loadu_ps((const float *)(z4 + L3));
            const __m512 v60 = _mm512_add_ps(v56, v57);
            const __m512 v61 = _mm512_sub_ps(v56, v57);
            const __m512 v62 = SWAP(v61);
            const __m512 v58 = every_lane(tw + 80);
            const __m512 v63 = _mm512_mul_ps(v58, v60);
            const __m512 v59 = every_lane(tw + 88);
            const __m512 v64 = _mm512_fnmadd_ps(v59, v62, v63);
            const __m512 v65 = _mm512_mul_ps(v58, v62);
            const __m512 v66 = _mm512_fmadd_ps(v59, v60, v65);
            const __m512 v67 = _mm512_add_ps(v9, v42);
            const __m512 v68 = _mm512_add_ps(v20, v53);
            const __m512 v69 = _mm512_add_ps(v31, v64);
            const __m512 v70 = _mm512_sub_ps(v9, v42);
            const __m512 v71 = _mm512_sub_ps(v20, v53);
            const __m512 v72 = _mm512_sub_ps(v31, v64);
            const __m512 v0 = _mm512_loadu_ps((const float *)z);
            const __m512 v73 = _mm512_add_ps(v0, v67);
            const __m512 v74 = _mm512_add_ps(v73, v68);
            const __m512 v75 = _mm512_add_ps(v74, v69);
            _mm512_storeu_ps((float *)out, v75);
            const __m512 v76 = _mm512_fmadd_ps(K_0, v67, v0);
            const __m512 v77 = _mm512_fmadd_ps(K_1, v68, v76);
            const __m512 v78 = _mm512_fnmadd_ps(K_2, v69, v77);
            const __m512 v79 = _mm512_fmadd_ps(K_3, v71, v70);
            const __m512 v80 = _mm512_fmadd_ps(K_4, v72, v79);
            const __m512 v81 = _mm512_fnmadd_ps(K_5, v80, v78);
            const __m512 v82 = _mm512_fmadd_ps(K_5, v80, v78);
            const __m512 v83 = _mm512_fnmadd_ps(K_2, v67, v0);
            const __m512 v84 = _mm512_fmadd_ps(K_0, v68, v83);
            const __m512 v85 = _mm512_fmadd_ps(K_1, v69, v84);
            const __m512 v86 = _mm512_fnmadd_ps(K_6, v71, v70);
            const __m512 v87 = _mm512_fnmadd_ps(K_7, v72, v86);
            const __m512 v88 = _mm512_fnmadd_ps(K_8, v87, v85);
            const __m512 v89 = _mm512_fmadd_ps(K_8, v87, v85);
            const __m512 v90 = _mm512_fmadd_ps(K_1, v67, v0);
            const __m512 v91 = _mm512_fnmadd_ps(K_2, v68, v90);
            const __m512 v92 = _mm512_fmadd_ps(K_0, v69, v91);
            const __m512 v93 = _mm512_fmadd_ps(K_9, v71, v70);
            const __m512 v94 = _mm512_fnmadd_ps(K_10, v72, v93);
            const __m512 v95 = _mm512_fnmadd_ps(K_11, v94, v92);
            const __m512 v96 = _mm512_fmadd_ps(K_11, v94, v92);
            const __m512 v97 = _mm512_add_ps(v11, v44);
            const __m512 v98 = _mm512_add_ps(v22, v55);
            const __m512 v99 = _mm512_add_ps(v33, v66);
            const __m512 v100 = _mm512_mul_ps(J_12, v97);
            const __m512 v101 = _mm512_fmadd_ps(J_13, v98, v100);
            const __m512 v102 = _mm512_fmadd_ps(J_14, v99, v101);
            const __m512 v103 = _mm512_mul_ps(J_15, v97);
            const __m512 v104 = _mm512_fmadd_ps(J_12, v98, v103);
            const __m512 v105 = _mm512_fmadd_ps(J_13, v99, v104);
            const __m512 v106 = _mm512_mul_ps(J_16, v97);
            const __m512 v107 = _mm512_fnmadd_ps(J_17, v98, v106);
            const __m512 v108 = _mm512_fmadd_ps(J_12, v99, v107);
            const __m512 v109 = _mm512_fnmadd_ps(J_18, v44, v102);
            const __m512 v110 = _mm512_fmadd_ps(J_19, v55, v109);
            const __m512 v111 = _mm512_fnmadd_ps(J_20, v66, v110);
            const __m512 v112 = _mm512_fmadd_ps(J_21, v11, v102);
            const __m512 v113 = _mm512_fnmadd_ps(J_22, v22, v112);
            const __m512 v114 = _mm512_fnmadd_ps(J_23, v33, v113);
            const __m512 v115 = _mm512_fmadd_ps(J_23, v44, v105);
            const __m512 v116 = _mm512_fnmadd_ps(J_18, v55, v115);
            const __m512 v117 = _mm512_fmadd_ps(J_19, v66, v116);
            const __m512 v118 = _mm512_fnmadd_ps(J_20, v11, v105);
            const __m512 v119 = _mm512_fmadd_ps(J_21, v22, v118);
            const __m512 v120 = _mm512_fnmadd_ps(J_22, v33, v119);
            const __m512 v121 = _mm512_fmadd_ps(J_22, v44, v108);
            const __m512 v122 = _mm512_fmadd_ps(J_23, v55, v121);
            const __m512 v123 = _mm512_fnmadd_ps(J_18, v66, v122);
            const __m512 v124 = _mm512_fmadd_ps(J_19, v11, v108);
            const __m512 v125 = _mm512_fnmadd_ps(J_20, v22, v124);
            const __m512 v126 = _mm512_fmadd_ps(J_21, v33, v125);
            const __m512 v127 = _mm512_add_ps(v82, v111);
            const __m512 v128 = _mm512_sub_ps(v82, v111);
            _mm512_storeu_ps((float *)(out + S), v127);
            _mm512_storeu_ps((float *)out12, v128);
            const __m512 v129 = _mm512_add_ps(v89, v117);
            const __m512 v130 = _mm512_sub_ps(v89, v117);
            _mm512_storeu_ps((float *)(out4 + S3), v129);
            _mm512_storeu_ps((float *)(out4 + 2 * S), v130);
            const __m512 v131 = _mm512_add_ps(v96, v123);
            const __m512 v132 = _mm512_sub_ps(v96, v123);
            _mm512_storeu_ps((float *)(out8 + 2 * S), v131);
            _mm512_storeu_ps((float *)(out + S3), v132);
            const __m512 v133 = _mm512_add_ps(v81, v114);
            const __m512 v134 = _mm512_sub_ps(v81, v114);
            _mm512_storeu_ps((float *)(out4 + S), v133);
            _mm512_storeu_ps((float *)out8, v134);
            const __m512 v135 = _mm512_add_ps(v88, v120);
            const __m512 v136 = _mm512_sub_ps(v88, v120);
            _mm512_storeu_ps((float *)(out8 + S), v135);
            _mm512_storeu_ps((float *)out4, v136);
            const __m512 v137 = _mm512_add_ps(v95, v126);
            const __m512 v138 = _mm512_sub_ps(v95, v126);
            _mm512_storeu_ps((float *)(out8 + S3), v137);
            _mm512_storeu_ps((float *)(out + 2 * S), v138);
            z += 64; z4 += 64; z8 += 64; z12 += 64; out += 64; out4 += 64; out8 += 64; out12 += 64;
        }
        if (tail) {
            const __m512 v1 = load_first((const float *)(z + L), tail);
            const __m512 v2 = load_first((const float *)z12, tail);
            const __m512 v5 = _mm512_add_ps(v1, v2);
            const __m512 v6 = _mm512_sub_ps(v1, v2);
            const __m512 v7 = SWAP(v6);
            const __m512 v3 = every_lane(tw);
            const __m512 v8 = _mm512_mul_ps(v3, v5);
            const __m512 v4 = every_lane(tw + 8);
            const __m512 v9 = _mm512_fnmadd_ps(v4, v7, v8);
            const __m512 v10 = _mm512_mul_ps(v3, v7);
            const __m512 v11 = _mm512_fmadd_ps(v4, v5, v10);
            const __m512 v12 = load_first((const float *)(z + 2 * L), tail);
            const __m512 v13 = load_first((const float *)(z8 + L3), tail);
            const __m512 v16 = _mm512_add_ps(v12, v13);
            const __m512 v17 = _mm512_sub_ps(v12, v13);
            const __m512 v18 = SWAP(v17);
            const __m512 v14 = every_lane(tw + 16);
            const __m512 v19 = _mm512_mul_ps(v14, v16);
            const __m512 v15 = every_lane(tw + 24);
            const __m512 v20 = _mm512_fnmadd_ps(v15, v18, v19);
            const __m512 v21 = _mm512_mul_ps(v14, v18);
            const __m512 v22 = _mm512_fmadd_ps(v15, v16, v21);
            const __m512 v23 = load_first((const float *)z4, tail);
            const __m512 v24 = load_first((const float *)(z8 + L), tail);
            const __m512 v27 = _mm512_add_ps(v23, v24);
            const __m512 v28 = _mm512_sub_ps(v23, v24);
            const __m512 v29 = SWAP(v28);
            const __m512 v25 = every_lane(tw + 32);
            const __m512 v30 = _mm512_mul_ps(v25, v27);
            const __m512 v26 = every_lane(tw + 40);
            const __m512 v31 = _mm512_fnmadd_ps(v26, v29, v30);
            const __m512 v32 = _mm512_mul_ps(v25, v29);
            const __m512 v33 = _mm512_fmadd_ps(v26, v27, v32);
            const __m512 v34 = load_first((const float *)z8, tail);
            const __m512 v35 = load_first((const float *)(z4 + L), tail);
            const __m512 v38 = _mm512_add_ps(v34, v35);
            const __m512 v39 = _mm512_sub_ps(v34, v35);
            const __m512 v40 = SWAP(v39);
            const __m512 v36 = every_lane(tw + 48);
            const __m512 v41 = _mm512_mul_ps(v36, v38);
            const __m512 v37 = every_lane(tw + 56);
            const __m512 v42 = _mm512_fnmadd_ps(v37, v40, v41);
            const __m512 v43 = _mm512_mul_ps(v36, v40);
            const __m512 v44 = _mm512_fmadd_ps(v37, v38, v43);
            const __m512 v45 = load_first((const float *)(z + L3), tail);
            const __m512 v46 = load_first((const float *)(z8 + 2 * L), tail);
            const __m512 v49 = _mm512_add_ps(v45, v46);
            const __m512 v50 = _mm512_sub_ps(v45, v46);
            const __m512 v51 = SWAP(v50);
            const __m512 v47 = every_lane(tw + 64);
            const __m512 v52 = _mm512_mul_ps(v47, v49);
            const __m512 v48 = every_lane(tw + 72);
            const __m512 v53 = _mm512_fnmadd_ps(v48, v51, v52);
            const __m512 v54 = _mm512_mul_ps(v47, v51);
            const __m512 v55 = _mm512_fmadd_ps(v48, v49, v54);
            const __m512 v56 = load_first((const float *)(z4 + 2 * L), tail);
            const __m512 v57 = load_first((const float *)(z4 + L3), tail);
            const __m512 v60 = _mm512_add_ps(v56, v57);
            const __m512 v61 = _mm512_sub_ps(v56, v57);
            const __m512 v62 = SWAP(v61);
            const __m512 v58 = every_lane(tw + 80);
            const __m512 v63 = _mm512_mul_ps(v58, v60);
            const __m512 v59 = every_lane(tw + 88);
            const __m512 v64 = _mm512_fnmadd_ps(v59, v62, v63);
            const __m512 v65 = _mm512_mul_ps(v58, v62);
            const __m512 v66 = _mm512_fmadd_ps(v59, v60, v65);
            const __m512 v67 = _mm512_add_ps(v9, v42);
            const __m512 v68 = _mm512_add_ps(v20, v53);
            const __m512 v69 = _mm512_add_ps(v31, v64);
            const __m512 v70 = _mm512_sub_ps(v9, v42);
            const __m512 v71 = _mm512_sub_ps(v20, v53);
            const __m512 v72 = _mm512_sub_ps(v31, v64);
            const __m512 v0 = load_first((const float *)z, tail);
            const __m512 v73 = _mm512_add_ps(v0, v67);
            const __m512 v74 = _mm512_add_ps(v73, v68);
            const __m512 v75 = _mm512_add_ps(v74, v69);
            store_first((float *)out, v75, tail);
            const __m512 v76 = _mm512_fmadd_ps(K_0, v67, v0);
            const __m512 v77 = _mm512_fmadd_ps(K_1, v68, v76);
            const __m512 v78 = _mm512_fnmadd_ps(K_2, v69, v77);
            const __m512 v79 = _mm512_fmadd_ps(K_3, v71, v70);
            const __m512 v80 = _mm512_fmadd_ps(K_4, v72, v79);
            const __m512 v81 = _mm512_fnmadd_ps(K_5, v80, v78);
            const __m512 v82 = _mm512_fmadd_ps(K_5, v80, v78);
            const __m512 v83 = _mm512_fnmadd_ps(K_2, v67, v0);
            const __m512 v84 = _mm512_fmadd_ps(K_0, v68, v83);
            const __m512 v85 = _mm512_fmadd_ps(K_1, v69, v84);
            const __m512 v86 = _mm512_fnmadd_ps(K_6, v71, v70);
            const __m512 v87 = _mm512_fnmadd_ps(K_7, v72, v86);
            const __m512 v88 = _mm512_fnmadd_ps(K_8, v87, v85);
            const __m512 v89 = _mm512_fmadd_ps(K_8, v87, v85);
            const __m512 v90 = _mm512_fmadd_ps(K_1, v67, v0);
            const __m512 v91 = _mm512_fnmadd_ps(K_2, v68, v90);
            const __m512 v92 = _mm512_fmadd_ps(K_0, v69, v91);
            const __m512 v93 = _mm512_fmadd_ps(K_9, v71, v70);
            const __m512 v94 = _mm512_fnmadd_ps(K_10, v72, v93);
            const __m512 v95 = _mm512_fnmadd_ps(K_11, v94, v92);
            const __m512 v96 = _mm512_fmadd_ps(K_11, v94, v92);
            const __m512 v97 = _mm512_add_ps(v11, v44);
            const __m512 v98 = _mm512_add_ps(v22, v55);
            const __m512 v99 = _mm512_add_ps(v33, v66);
            const __m512 v100 = _mm512_mul_ps(J_12, v97);
            const __m512 v101 = _mm512_fmadd_ps(J_13, v98, v100);
            const __m512 v102 = _mm512_fmadd_ps(J_14, v99, v101);
            const __m512 v103 = _mm512_mul_ps(J_15, v97);
            const __m512 v104 = _mm512_fmadd_ps(J_12, v98, v103);
            const __m512 v105 = _mm512_fmadd_ps(J_13, v99, v104);
            const __m512 v106 = _mm512_mul_ps(J_16, v97);
            const __m512 v107 = _mm512_fnmadd_ps(J_17, v98, v106);
            const __m512 v108 = _mm512_fmadd_ps(J_12, v99, v107);
            const __m512 v109 = _mm512_fnmadd_ps(J_18, v44, v102);
            const __m512 v110 = _mm512_fmadd_ps(J_19, v55, v109);
            const __m512 v111 = _mm512_fnmadd_ps(J_20, v66, v110);
            const __m512 v112 = _mm512_fmadd_ps(J_21, v11, v102);
            const __m512 v113 = _mm512_fnmadd_ps(J_22, v22, v112);
            const __m512 v114 = _mm512_fnmadd_ps(J_23, v33, v113);
            const __m512 v115 = _mm512_fmadd_ps(J_23, v44, v105);
            const __m512 v116 = _mm512_fnmadd_ps(J_18, v55, v115);
            const __m512 v117 = _mm512_fmadd_ps(J_19, v66, v116);
            const __m512 v118 = _mm512_fnmadd_ps(J_20, v11, v105);
            const __m512 v119 = _mm512_fmadd_ps(J_21, v22, v118);
            const __m512 v120 = _mm512_fnmadd_ps(J_22, v33, v119);
            const __m512 v121 = _mm512_fmadd_ps(J_22, v44, v108);
            const __m512 v122 = _mm512_fmadd_ps(J_23, v55, v121);
            const __m512 v123 = _mm512_fnmadd_ps(J_18, v66, v122);
            const __m512 v124 = _mm512_fmadd_ps(J_19, v11, v108);
            const __m512 v125 = _mm512_fnmadd_ps(J_20, v22, v124);
            const __m512 v126 = _mm512_fmadd_ps(J_21, v33, v125);
            const __m512 v127 = _mm512_add_ps(v82, v111);
            const __m512 v128 = _mm512_sub_ps(v82, v111);
            store_first((float *)(out + S), v127, tail);
            store_first((float *)out12, v128, tail);
            const __m512 v129 = _mm512_add_ps(v89, v117);
            const __m512 v130 = _mm512_sub_ps(v89, v117);
            store_first((float *)(out4 + S3), v129, tail);
            store_first((float *)(out4 + 2 * S), v130, tail);
            const __m512 v131 = _mm512_add_ps(v96, v123);
            const __m512 v132 = _mm512_sub_ps(v96, v123);
            store_first((float *)(out8 + 2 * S), v131, tail);
            store_first((float *)(out + S3), v132, tail);
            const __m512 v133 = _mm512_add_ps(v81, v114);
            const __m512 v134 = _mm512_sub_ps(v81, v114);
            store_first((float *)(out4 + S), v133, tail);
            store_first((float *)out8, v134, tail);
            const __m512 v135 = _mm512_add_ps(v88, v120);
            const __m512 v136 = _mm512_sub_ps(v88, v120);
            store_first((float *)(out8 + S), v135, tail);
            store_first((float *)out4, v136, tail);
            const __m512 v137 = _mm512_add_ps(v95, v126);
            const __m512 v138 = _mm512_sub_ps(v95, v126);
            store_first((float *)(out8 + S3), v137, tail);
            store_first((float *)(out + 2 * S), v138, tail);
        }
        z += next; z4 += next; z8 += next; z12 += next; out += next; out4 += next; out8 += next; out12 += next; tw += 96;
    }
}
