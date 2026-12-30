/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_fcp_column_later_bwd_avx512_f32 - a later stage of FCP over the columns of a plane, of
 * radix 8.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 8 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 11 constants for every digit, 8 bytes each, the constants of the
 *   butterfly with its twiddles in them: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The digits are signed: leg 8 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first, and the cosine that this leaves as a factor
 *   is in the constants of the next operations.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             34: 8 add/sub, 1 mul, 25 fused multiply-add, 0 sign flips
 *   shuffles               4
 *   loads / stores         8 / 8, and 11 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix8_fcp_column_later_bwd_avx512_f32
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
static const __m512 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix8_fcp_column_later_bwd_avx512_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
            const __m512 v1 = _mm512_loadu_ps((const float *)z4);
            const __m512 v3 = SWAP(v1);
            const __m512 v2 = every_lane(tw);
            const __m512 v4 = _mm512_fnmadd_ps(v2, v3, v1);
            const __m512 v5 = every_lane(tw + 8);
            const __m512 v0 = _mm512_loadu_ps((const float *)z);
            const __m512 v6 = _mm512_fnmadd_ps(v5, v4, v0);
            const __m512 v7 = _mm512_fmadd_ps(v5, v4, v0);
            const __m512 v8 = _mm512_loadu_ps((const float *)(z + 2 * L));
            const __m512 v9 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
            const __m512 v11 = _mm512_add_ps(v8, v9);
            const __m512 v12 = _mm512_sub_ps(v8, v9);
            const __m512 v13 = SWAP(v12);
            const __m512 v10 = every_lane(tw + 16);
            const __m512 v14 = _mm512_fnmadd_ps(v10, v13, v11);
            const __m512 v15 = _mm512_fmadd_ps(v10, v11, v13);
            const __m512 v16 = every_lane(tw + 24);
            const __m512 v17 = _mm512_fnmadd_ps(v16, v14, v7);
            const __m512 v18 = _mm512_fmadd_ps(v16, v14, v7);
            const __m512 v19 = every_lane(tw + 32);
            const __m512 v20 = _mm512_fmadd_ps(v19, v15, v6);
            const __m512 v21 = _mm512_fnmadd_ps(v19, v15, v6);
            const __m512 v22 = _mm512_loadu_ps((const float *)(z + L));
            const __m512 v23 = _mm512_loadu_ps((const float *)(z4 + L3));
            const __m512 v25 = _mm512_add_ps(v22, v23);
            const __m512 v26 = _mm512_sub_ps(v22, v23);
            const __m512 v27 = SWAP(v26);
            const __m512 v24 = every_lane(tw + 40);
            const __m512 v28 = _mm512_fnmadd_ps(v24, v27, v25);
            const __m512 v29 = _mm512_fmadd_ps(v24, v25, v27);
            const __m512 v30 = _mm512_loadu_ps((const float *)(z + L3));
            const __m512 v31 = _mm512_loadu_ps((const float *)(z4 + L));
            const __m512 v33 = _mm512_add_ps(v30, v31);
            const __m512 v34 = _mm512_sub_ps(v30, v31);
            const __m512 v35 = SWAP(v34);
            const __m512 v32 = every_lane(tw + 48);
            const __m512 v36 = _mm512_fnmadd_ps(v32, v35, v33);
            const __m512 v37 = _mm512_fmadd_ps(v32, v33, v35);
            const __m512 v38 = every_lane(tw + 56);
            const __m512 v39 = _mm512_fnmadd_ps(v38, v36, v28);
            const __m512 v40 = _mm512_fmadd_ps(v38, v36, v28);
            const __m512 v41 = _mm512_fnmadd_ps(v38, v37, v29);
            const __m512 v42 = _mm512_fmadd_ps(v38, v37, v29);
            const __m512 v43 = every_lane(tw + 64);
            const __m512 v44 = _mm512_fnmadd_ps(v43, v40, v18);
            const __m512 v45 = _mm512_fmadd_ps(v43, v40, v18);
            _mm512_storeu_ps((float *)out, v45);
            _mm512_storeu_ps((float *)out4, v44);
            const __m512 v46 = every_lane(tw + 72);
            const __m512 v47 = _mm512_fmadd_ps(v46, v41, v17);
            const __m512 v48 = _mm512_fnmadd_ps(v46, v41, v17);
            _mm512_storeu_ps((float *)(out + 2 * S), v47);
            _mm512_storeu_ps((float *)(out4 + 2 * S), v48);
            const __m512 v49 = _mm512_fmadd_ps(K_turn, v42, v39);
            const __m512 v50 = _mm512_fnmadd_ps(K_turn, v42, v39);
            const __m512 v51 = every_lane(tw + 80);
            const __m512 v52 = _mm512_mul_ps(v51, v49);
            const __m512 v53 = _mm512_sub_ps(v20, v52);
            const __m512 v54 = _mm512_add_ps(v20, v52);
            _mm512_storeu_ps((float *)(out + S), v54);
            _mm512_storeu_ps((float *)(out4 + S), v53);
            const __m512 v55 = _mm512_fnmadd_ps(v51, v50, v21);
            const __m512 v56 = _mm512_fmadd_ps(v51, v50, v21);
            _mm512_storeu_ps((float *)(out + S3), v55);
            _mm512_storeu_ps((float *)(out4 + S3), v56);
            z += 64; z4 += 64; out += 64; out4 += 64;
        }
        if (tail) {
            const __m512 v1 = load_first((const float *)z4, tail);
            const __m512 v3 = SWAP(v1);
            const __m512 v2 = every_lane(tw);
            const __m512 v4 = _mm512_fnmadd_ps(v2, v3, v1);
            const __m512 v5 = every_lane(tw + 8);
            const __m512 v0 = load_first((const float *)z, tail);
            const __m512 v6 = _mm512_fnmadd_ps(v5, v4, v0);
            const __m512 v7 = _mm512_fmadd_ps(v5, v4, v0);
            const __m512 v8 = load_first((const float *)(z + 2 * L), tail);
            const __m512 v9 = load_first((const float *)(z4 + 2 * L), tail);
            const __m512 v11 = _mm512_add_ps(v8, v9);
            const __m512 v12 = _mm512_sub_ps(v8, v9);
            const __m512 v13 = SWAP(v12);
            const __m512 v10 = every_lane(tw + 16);
            const __m512 v14 = _mm512_fnmadd_ps(v10, v13, v11);
            const __m512 v15 = _mm512_fmadd_ps(v10, v11, v13);
            const __m512 v16 = every_lane(tw + 24);
            const __m512 v17 = _mm512_fnmadd_ps(v16, v14, v7);
            const __m512 v18 = _mm512_fmadd_ps(v16, v14, v7);
            const __m512 v19 = every_lane(tw + 32);
            const __m512 v20 = _mm512_fmadd_ps(v19, v15, v6);
            const __m512 v21 = _mm512_fnmadd_ps(v19, v15, v6);
            const __m512 v22 = load_first((const float *)(z + L), tail);
            const __m512 v23 = load_first((const float *)(z4 + L3), tail);
            const __m512 v25 = _mm512_add_ps(v22, v23);
            const __m512 v26 = _mm512_sub_ps(v22, v23);
            const __m512 v27 = SWAP(v26);
            const __m512 v24 = every_lane(tw + 40);
            const __m512 v28 = _mm512_fnmadd_ps(v24, v27, v25);
            const __m512 v29 = _mm512_fmadd_ps(v24, v25, v27);
            const __m512 v30 = load_first((const float *)(z + L3), tail);
            const __m512 v31 = load_first((const float *)(z4 + L), tail);
            const __m512 v33 = _mm512_add_ps(v30, v31);
            const __m512 v34 = _mm512_sub_ps(v30, v31);
            const __m512 v35 = SWAP(v34);
            const __m512 v32 = every_lane(tw + 48);
            const __m512 v36 = _mm512_fnmadd_ps(v32, v35, v33);
            const __m512 v37 = _mm512_fmadd_ps(v32, v33, v35);
            const __m512 v38 = every_lane(tw + 56);
            const __m512 v39 = _mm512_fnmadd_ps(v38, v36, v28);
            const __m512 v40 = _mm512_fmadd_ps(v38, v36, v28);
            const __m512 v41 = _mm512_fnmadd_ps(v38, v37, v29);
            const __m512 v42 = _mm512_fmadd_ps(v38, v37, v29);
            const __m512 v43 = every_lane(tw + 64);
            const __m512 v44 = _mm512_fnmadd_ps(v43, v40, v18);
            const __m512 v45 = _mm512_fmadd_ps(v43, v40, v18);
            store_first((float *)out, v45, tail);
            store_first((float *)out4, v44, tail);
            const __m512 v46 = every_lane(tw + 72);
            const __m512 v47 = _mm512_fmadd_ps(v46, v41, v17);
            const __m512 v48 = _mm512_fnmadd_ps(v46, v41, v17);
            store_first((float *)(out + 2 * S), v47, tail);
            store_first((float *)(out4 + 2 * S), v48, tail);
            const __m512 v49 = _mm512_fmadd_ps(K_turn, v42, v39);
            const __m512 v50 = _mm512_fnmadd_ps(K_turn, v42, v39);
            const __m512 v51 = every_lane(tw + 80);
            const __m512 v52 = _mm512_mul_ps(v51, v49);
            const __m512 v53 = _mm512_sub_ps(v20, v52);
            const __m512 v54 = _mm512_add_ps(v20, v52);
            store_first((float *)(out + S), v54, tail);
            store_first((float *)(out4 + S), v53, tail);
            const __m512 v55 = _mm512_fnmadd_ps(v51, v50, v21);
            const __m512 v56 = _mm512_fmadd_ps(v51, v50, v21);
            store_first((float *)(out + S3), v55, tail);
            store_first((float *)(out4 + S3), v56, tail);
        }
        z += next; z4 += next; out += next; out4 += next; tw += 88;
    }
}
