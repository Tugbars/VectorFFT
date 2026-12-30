/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_fcp_column_later_bwd_avx2_f32 - a later stage of FCP over the columns of a plane, of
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
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             34: 9 add/sub, 1 mul, 24 fused multiply-add, 0 sign flips
 *   shuffles               4
 *   loads / stores         8 / 8, and 11 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix8_fcp_column_later_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
/* the first n values at p, n = 1, 2 or 3; nothing behind them is read, and the others are 0 */
static inline __attribute__((always_inline)) __m256 load_first(const float *p, int n)
{
    if (n == 1) return _mm256_zextps128_ps256(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)p)));
    const __m256 two = _mm256_zextps128_ps256(_mm_loadu_ps(p));
    return n == 2 ? two : _mm256_insertf128_ps(two, _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(p + 4))), 1);
}
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
/* the value at p in all four places of the vector */
static inline __attribute__((always_inline)) __m256 every_lane(const char *p)
{
    return _mm256_castsi256_ps(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)p)));
}
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };

void radix8_fcp_column_later_bwd_avx2_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
{
    const char *z = (const char *)from;
    char *out = (char *)to;
    const size_t L = 8 * Ls, S = 8 * OLs;
    const int tail = (int)(count % 4);
    (void)no_to; (void)no_table;
    (void)no_from;
    const char *tw = (const char *)table;
    const size_t next = 8 * Gs - 32 * (count / 4);
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    char *out4 = out + 4 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 4; i; i--) {
            const __m256 v1 = _mm256_loadu_ps((const float *)z4);
            const __m256 v3 = SWAP(v1);
            const __m256 v2 = every_lane(tw);
            const __m256 v4 = _mm256_fnmadd_ps(v2, v3, v1);
            const __m256 v5 = every_lane(tw + 8);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v6 = _mm256_fnmadd_ps(v5, v4, v0);
            const __m256 v7 = _mm256_fmadd_ps(v5, v4, v0);
            const __m256 v8 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v9 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
            const __m256 v11 = _mm256_add_ps(v8, v9);
            const __m256 v12 = _mm256_sub_ps(v8, v9);
            const __m256 v13 = SWAP(v12);
            const __m256 v10 = every_lane(tw + 16);
            const __m256 v14 = _mm256_fnmadd_ps(v10, v13, v11);
            const __m256 v15 = _mm256_fmadd_ps(v10, v11, v13);
            const __m256 v16 = every_lane(tw + 24);
            const __m256 v17 = _mm256_fnmadd_ps(v16, v14, v7);
            const __m256 v18 = _mm256_fmadd_ps(v16, v14, v7);
            const __m256 v19 = every_lane(tw + 32);
            const __m256 v20 = _mm256_fmadd_ps(v19, v15, v6);
            const __m256 v21 = _mm256_fnmadd_ps(v19, v15, v6);
            const __m256 v22 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v23 = _mm256_loadu_ps((const float *)(z4 + L3));
            const __m256 v25 = _mm256_add_ps(v22, v23);
            const __m256 v26 = _mm256_sub_ps(v22, v23);
            const __m256 v27 = SWAP(v26);
            const __m256 v24 = every_lane(tw + 40);
            const __m256 v28 = _mm256_fnmadd_ps(v24, v27, v25);
            const __m256 v29 = _mm256_fmadd_ps(v24, v25, v27);
            const __m256 v30 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v31 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v33 = _mm256_add_ps(v30, v31);
            const __m256 v34 = _mm256_sub_ps(v30, v31);
            const __m256 v35 = SWAP(v34);
            const __m256 v32 = every_lane(tw + 48);
            const __m256 v36 = _mm256_fnmadd_ps(v32, v35, v33);
            const __m256 v37 = _mm256_fmadd_ps(v32, v33, v35);
            const __m256 v38 = every_lane(tw + 56);
            const __m256 v39 = _mm256_fnmadd_ps(v38, v36, v28);
            const __m256 v40 = _mm256_fmadd_ps(v38, v36, v28);
            const __m256 v41 = _mm256_fnmadd_ps(v38, v37, v29);
            const __m256 v42 = _mm256_fmadd_ps(v38, v37, v29);
            const __m256 v43 = every_lane(tw + 64);
            const __m256 v44 = _mm256_fnmadd_ps(v43, v40, v18);
            const __m256 v45 = _mm256_fmadd_ps(v43, v40, v18);
            _mm256_storeu_ps((float *)out, v45);
            _mm256_storeu_ps((float *)out4, v44);
            const __m256 v46 = every_lane(tw + 72);
            const __m256 v47 = _mm256_fmadd_ps(v46, v41, v17);
            const __m256 v48 = _mm256_fnmadd_ps(v46, v41, v17);
            _mm256_storeu_ps((float *)(out + 2 * S), v47);
            _mm256_storeu_ps((float *)(out4 + 2 * S), v48);
            const __m256 v49 = _mm256_addsub_ps(v39, v42);
            const __m256 v50 = _mm256_fnmadd_ps(K_turn, v42, v39);
            const __m256 v51 = every_lane(tw + 80);
            const __m256 v52 = _mm256_mul_ps(v51, v49);
            const __m256 v53 = _mm256_sub_ps(v20, v52);
            const __m256 v54 = _mm256_add_ps(v20, v52);
            _mm256_storeu_ps((float *)(out + S), v54);
            _mm256_storeu_ps((float *)(out4 + S), v53);
            const __m256 v55 = _mm256_fnmadd_ps(v51, v50, v21);
            const __m256 v56 = _mm256_fmadd_ps(v51, v50, v21);
            _mm256_storeu_ps((float *)(out + S3), v55);
            _mm256_storeu_ps((float *)(out4 + S3), v56);
            z += 32; z4 += 32; out += 32; out4 += 32;
        }
        if (tail) {
            const __m256 v1 = load_first((const float *)z4, tail);
            const __m256 v3 = SWAP(v1);
            const __m256 v2 = every_lane(tw);
            const __m256 v4 = _mm256_fnmadd_ps(v2, v3, v1);
            const __m256 v5 = every_lane(tw + 8);
            const __m256 v0 = load_first((const float *)z, tail);
            const __m256 v6 = _mm256_fnmadd_ps(v5, v4, v0);
            const __m256 v7 = _mm256_fmadd_ps(v5, v4, v0);
            const __m256 v8 = load_first((const float *)(z + 2 * L), tail);
            const __m256 v9 = load_first((const float *)(z4 + 2 * L), tail);
            const __m256 v11 = _mm256_add_ps(v8, v9);
            const __m256 v12 = _mm256_sub_ps(v8, v9);
            const __m256 v13 = SWAP(v12);
            const __m256 v10 = every_lane(tw + 16);
            const __m256 v14 = _mm256_fnmadd_ps(v10, v13, v11);
            const __m256 v15 = _mm256_fmadd_ps(v10, v11, v13);
            const __m256 v16 = every_lane(tw + 24);
            const __m256 v17 = _mm256_fnmadd_ps(v16, v14, v7);
            const __m256 v18 = _mm256_fmadd_ps(v16, v14, v7);
            const __m256 v19 = every_lane(tw + 32);
            const __m256 v20 = _mm256_fmadd_ps(v19, v15, v6);
            const __m256 v21 = _mm256_fnmadd_ps(v19, v15, v6);
            const __m256 v22 = load_first((const float *)(z + L), tail);
            const __m256 v23 = load_first((const float *)(z4 + L3), tail);
            const __m256 v25 = _mm256_add_ps(v22, v23);
            const __m256 v26 = _mm256_sub_ps(v22, v23);
            const __m256 v27 = SWAP(v26);
            const __m256 v24 = every_lane(tw + 40);
            const __m256 v28 = _mm256_fnmadd_ps(v24, v27, v25);
            const __m256 v29 = _mm256_fmadd_ps(v24, v25, v27);
            const __m256 v30 = load_first((const float *)(z + L3), tail);
            const __m256 v31 = load_first((const float *)(z4 + L), tail);
            const __m256 v33 = _mm256_add_ps(v30, v31);
            const __m256 v34 = _mm256_sub_ps(v30, v31);
            const __m256 v35 = SWAP(v34);
            const __m256 v32 = every_lane(tw + 48);
            const __m256 v36 = _mm256_fnmadd_ps(v32, v35, v33);
            const __m256 v37 = _mm256_fmadd_ps(v32, v33, v35);
            const __m256 v38 = every_lane(tw + 56);
            const __m256 v39 = _mm256_fnmadd_ps(v38, v36, v28);
            const __m256 v40 = _mm256_fmadd_ps(v38, v36, v28);
            const __m256 v41 = _mm256_fnmadd_ps(v38, v37, v29);
            const __m256 v42 = _mm256_fmadd_ps(v38, v37, v29);
            const __m256 v43 = every_lane(tw + 64);
            const __m256 v44 = _mm256_fnmadd_ps(v43, v40, v18);
            const __m256 v45 = _mm256_fmadd_ps(v43, v40, v18);
            store_first((float *)out, v45, tail);
            store_first((float *)out4, v44, tail);
            const __m256 v46 = every_lane(tw + 72);
            const __m256 v47 = _mm256_fmadd_ps(v46, v41, v17);
            const __m256 v48 = _mm256_fnmadd_ps(v46, v41, v17);
            store_first((float *)(out + 2 * S), v47, tail);
            store_first((float *)(out4 + 2 * S), v48, tail);
            const __m256 v49 = _mm256_addsub_ps(v39, v42);
            const __m256 v50 = _mm256_fnmadd_ps(K_turn, v42, v39);
            const __m256 v51 = every_lane(tw + 80);
            const __m256 v52 = _mm256_mul_ps(v51, v49);
            const __m256 v53 = _mm256_sub_ps(v20, v52);
            const __m256 v54 = _mm256_add_ps(v20, v52);
            store_first((float *)(out + S), v54, tail);
            store_first((float *)(out4 + S), v53, tail);
            const __m256 v55 = _mm256_fnmadd_ps(v51, v50, v21);
            const __m256 v56 = _mm256_fmadd_ps(v51, v50, v21);
            store_first((float *)(out + S3), v55, tail);
            store_first((float *)(out4 + S3), v56, tail);
        }
        z += next; z4 += next; out += next; out4 += next; tw += 88;
    }
}
