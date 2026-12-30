/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_fcp_column_later_bwd_avx512_f32 - a later stage of FCP over the columns of a plane, of
 * radix 7.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 7 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 24 constants for every digit, 8 bytes each, the constants of the
 *   butterfly with its twiddles in them: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 7 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first, and the cosine that this leaves as a factor
 *   is in the constants of the next operations.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             38: 10 add/sub, 2 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         7 / 7, and 24 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix7_fcp_column_later_bwd_avx512_f32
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

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix7_fcp_column_later_bwd_avx512_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    char *out4 = out + 4 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 8; i; i--) {
            const __m512 v1 = _mm512_loadu_ps((const float *)(z + L));
            const __m512 v2 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
            const __m512 v4 = _mm512_add_ps(v1, v2);
            const __m512 v5 = _mm512_sub_ps(v1, v2);
            const __m512 v6 = SWAP(v5);
            const __m512 v3 = every_lane(tw);
            const __m512 v7 = _mm512_fnmadd_ps(v3, v6, v4);
            const __m512 v8 = _mm512_fmadd_ps(v3, v4, v6);
            const __m512 v9 = _mm512_loadu_ps((const float *)(z + 2 * L));
            const __m512 v10 = _mm512_loadu_ps((const float *)(z4 + L));
            const __m512 v12 = _mm512_add_ps(v9, v10);
            const __m512 v13 = _mm512_sub_ps(v9, v10);
            const __m512 v14 = SWAP(v13);
            const __m512 v11 = every_lane(tw + 8);
            const __m512 v15 = _mm512_fnmadd_ps(v11, v14, v12);
            const __m512 v16 = _mm512_fmadd_ps(v11, v12, v14);
            const __m512 v17 = _mm512_loadu_ps((const float *)(z + L3));
            const __m512 v18 = _mm512_loadu_ps((const float *)z4);
            const __m512 v20 = _mm512_add_ps(v17, v18);
            const __m512 v21 = _mm512_sub_ps(v17, v18);
            const __m512 v22 = SWAP(v21);
            const __m512 v19 = every_lane(tw + 16);
            const __m512 v23 = _mm512_fnmadd_ps(v19, v22, v20);
            const __m512 v24 = _mm512_fmadd_ps(v19, v20, v22);
            const __m512 v25 = every_lane(tw + 24);
            const __m512 v0 = _mm512_loadu_ps((const float *)z);
            const __m512 v26 = _mm512_fmadd_ps(v25, v7, v0);
            const __m512 v27 = every_lane(tw + 32);
            const __m512 v28 = _mm512_fmadd_ps(v27, v15, v26);
            const __m512 v29 = every_lane(tw + 40);
            const __m512 v30 = _mm512_fmadd_ps(v29, v23, v28);
            _mm512_storeu_ps((float *)out, v30);
            const __m512 v31 = every_lane(tw + 48);
            const __m512 v32 = _mm512_fmadd_ps(v31, v7, v0);
            const __m512 v33 = every_lane(tw + 56);
            const __m512 v34 = _mm512_fmadd_ps(v33, v15, v32);
            const __m512 v35 = every_lane(tw + 64);
            const __m512 v36 = _mm512_fmadd_ps(v35, v23, v34);
            const __m512 v37 = every_lane(tw + 72);
            const __m512 v38 = _mm512_fmadd_ps(v37, v16, v8);
            const __m512 v39 = every_lane(tw + 80);
            const __m512 v40 = _mm512_fmadd_ps(v39, v24, v38);
            const __m512 v41 = every_lane(tw + 88);
            const __m512 v42 = _mm512_mul_ps(v41, v40);
            const __m512 v43 = _mm512_add_ps(v36, v42);
            const __m512 v44 = _mm512_sub_ps(v36, v42);
            _mm512_storeu_ps((float *)(out + S), v43);
            _mm512_storeu_ps((float *)(out4 + 2 * S), v44);
            const __m512 v45 = every_lane(tw + 96);
            const __m512 v46 = _mm512_fmadd_ps(v45, v7, v0);
            const __m512 v47 = every_lane(tw + 104);
            const __m512 v48 = _mm512_fmadd_ps(v47, v15, v46);
            const __m512 v49 = every_lane(tw + 112);
            const __m512 v50 = _mm512_fmadd_ps(v49, v23, v48);
            const __m512 v51 = every_lane(tw + 120);
            const __m512 v52 = _mm512_fmadd_ps(v51, v16, v8);
            const __m512 v53 = every_lane(tw + 128);
            const __m512 v54 = _mm512_fmadd_ps(v53, v24, v52);
            const __m512 v55 = every_lane(tw + 136);
            const __m512 v56 = _mm512_mul_ps(v55, v54);
            const __m512 v57 = _mm512_add_ps(v50, v56);
            const __m512 v58 = _mm512_sub_ps(v50, v56);
            _mm512_storeu_ps((float *)(out + 2 * S), v57);
            _mm512_storeu_ps((float *)(out4 + S), v58);
            const __m512 v59 = every_lane(tw + 144);
            const __m512 v60 = _mm512_fmadd_ps(v59, v7, v0);
            const __m512 v61 = every_lane(tw + 152);
            const __m512 v62 = _mm512_fmadd_ps(v61, v15, v60);
            const __m512 v63 = every_lane(tw + 160);
            const __m512 v64 = _mm512_fmadd_ps(v63, v23, v62);
            const __m512 v65 = every_lane(tw + 168);
            const __m512 v66 = _mm512_fmadd_ps(v65, v16, v8);
            const __m512 v67 = every_lane(tw + 176);
            const __m512 v68 = _mm512_fmadd_ps(v67, v24, v66);
            const __m512 v69 = every_lane(tw + 184);
            const __m512 v70 = _mm512_fmadd_ps(v69, v68, v64);
            const __m512 v71 = _mm512_fnmadd_ps(v69, v68, v64);
            _mm512_storeu_ps((float *)(out + S3), v70);
            _mm512_storeu_ps((float *)out4, v71);
            z += 64; z4 += 64; out += 64; out4 += 64;
        }
        if (tail) {
            const __m512 v1 = load_first((const float *)(z + L), tail);
            const __m512 v2 = load_first((const float *)(z4 + 2 * L), tail);
            const __m512 v4 = _mm512_add_ps(v1, v2);
            const __m512 v5 = _mm512_sub_ps(v1, v2);
            const __m512 v6 = SWAP(v5);
            const __m512 v3 = every_lane(tw);
            const __m512 v7 = _mm512_fnmadd_ps(v3, v6, v4);
            const __m512 v8 = _mm512_fmadd_ps(v3, v4, v6);
            const __m512 v9 = load_first((const float *)(z + 2 * L), tail);
            const __m512 v10 = load_first((const float *)(z4 + L), tail);
            const __m512 v12 = _mm512_add_ps(v9, v10);
            const __m512 v13 = _mm512_sub_ps(v9, v10);
            const __m512 v14 = SWAP(v13);
            const __m512 v11 = every_lane(tw + 8);
            const __m512 v15 = _mm512_fnmadd_ps(v11, v14, v12);
            const __m512 v16 = _mm512_fmadd_ps(v11, v12, v14);
            const __m512 v17 = load_first((const float *)(z + L3), tail);
            const __m512 v18 = load_first((const float *)z4, tail);
            const __m512 v20 = _mm512_add_ps(v17, v18);
            const __m512 v21 = _mm512_sub_ps(v17, v18);
            const __m512 v22 = SWAP(v21);
            const __m512 v19 = every_lane(tw + 16);
            const __m512 v23 = _mm512_fnmadd_ps(v19, v22, v20);
            const __m512 v24 = _mm512_fmadd_ps(v19, v20, v22);
            const __m512 v25 = every_lane(tw + 24);
            const __m512 v0 = load_first((const float *)z, tail);
            const __m512 v26 = _mm512_fmadd_ps(v25, v7, v0);
            const __m512 v27 = every_lane(tw + 32);
            const __m512 v28 = _mm512_fmadd_ps(v27, v15, v26);
            const __m512 v29 = every_lane(tw + 40);
            const __m512 v30 = _mm512_fmadd_ps(v29, v23, v28);
            store_first((float *)out, v30, tail);
            const __m512 v31 = every_lane(tw + 48);
            const __m512 v32 = _mm512_fmadd_ps(v31, v7, v0);
            const __m512 v33 = every_lane(tw + 56);
            const __m512 v34 = _mm512_fmadd_ps(v33, v15, v32);
            const __m512 v35 = every_lane(tw + 64);
            const __m512 v36 = _mm512_fmadd_ps(v35, v23, v34);
            const __m512 v37 = every_lane(tw + 72);
            const __m512 v38 = _mm512_fmadd_ps(v37, v16, v8);
            const __m512 v39 = every_lane(tw + 80);
            const __m512 v40 = _mm512_fmadd_ps(v39, v24, v38);
            const __m512 v41 = every_lane(tw + 88);
            const __m512 v42 = _mm512_mul_ps(v41, v40);
            const __m512 v43 = _mm512_add_ps(v36, v42);
            const __m512 v44 = _mm512_sub_ps(v36, v42);
            store_first((float *)(out + S), v43, tail);
            store_first((float *)(out4 + 2 * S), v44, tail);
            const __m512 v45 = every_lane(tw + 96);
            const __m512 v46 = _mm512_fmadd_ps(v45, v7, v0);
            const __m512 v47 = every_lane(tw + 104);
            const __m512 v48 = _mm512_fmadd_ps(v47, v15, v46);
            const __m512 v49 = every_lane(tw + 112);
            const __m512 v50 = _mm512_fmadd_ps(v49, v23, v48);
            const __m512 v51 = every_lane(tw + 120);
            const __m512 v52 = _mm512_fmadd_ps(v51, v16, v8);
            const __m512 v53 = every_lane(tw + 128);
            const __m512 v54 = _mm512_fmadd_ps(v53, v24, v52);
            const __m512 v55 = every_lane(tw + 136);
            const __m512 v56 = _mm512_mul_ps(v55, v54);
            const __m512 v57 = _mm512_add_ps(v50, v56);
            const __m512 v58 = _mm512_sub_ps(v50, v56);
            store_first((float *)(out + 2 * S), v57, tail);
            store_first((float *)(out4 + S), v58, tail);
            const __m512 v59 = every_lane(tw + 144);
            const __m512 v60 = _mm512_fmadd_ps(v59, v7, v0);
            const __m512 v61 = every_lane(tw + 152);
            const __m512 v62 = _mm512_fmadd_ps(v61, v15, v60);
            const __m512 v63 = every_lane(tw + 160);
            const __m512 v64 = _mm512_fmadd_ps(v63, v23, v62);
            const __m512 v65 = every_lane(tw + 168);
            const __m512 v66 = _mm512_fmadd_ps(v65, v16, v8);
            const __m512 v67 = every_lane(tw + 176);
            const __m512 v68 = _mm512_fmadd_ps(v67, v24, v66);
            const __m512 v69 = every_lane(tw + 184);
            const __m512 v70 = _mm512_fmadd_ps(v69, v68, v64);
            const __m512 v71 = _mm512_fnmadd_ps(v69, v68, v64);
            store_first((float *)(out + S3), v70, tail);
            store_first((float *)out4, v71, tail);
        }
        z += next; z4 += next; out += next; out4 += next; tw += 192;
    }
}
