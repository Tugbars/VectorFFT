/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix7_fcp_column_later_bwd_avx2_f32 - a later stage of FCP over the columns of a plane, of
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
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             38: 10 add/sub, 2 mul, 26 fused multiply-add, 0 sign flips
 *   shuffles               3
 *   loads / stores         7 / 7, and 24 broadcasts of a scalar
 *   values alive at once   10 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix7_fcp_column_later_bwd_avx2_f32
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

void radix7_fcp_column_later_bwd_avx2_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v2 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
            const __m256 v4 = _mm256_add_ps(v1, v2);
            const __m256 v5 = _mm256_sub_ps(v1, v2);
            const __m256 v6 = SWAP(v5);
            const __m256 v3 = every_lane(tw);
            const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
            const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
            const __m256 v9 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v10 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v12 = _mm256_add_ps(v9, v10);
            const __m256 v13 = _mm256_sub_ps(v9, v10);
            const __m256 v14 = SWAP(v13);
            const __m256 v11 = every_lane(tw + 8);
            const __m256 v15 = _mm256_fnmadd_ps(v11, v14, v12);
            const __m256 v16 = _mm256_fmadd_ps(v11, v12, v14);
            const __m256 v17 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v18 = _mm256_loadu_ps((const float *)z4);
            const __m256 v20 = _mm256_add_ps(v17, v18);
            const __m256 v21 = _mm256_sub_ps(v17, v18);
            const __m256 v22 = SWAP(v21);
            const __m256 v19 = every_lane(tw + 16);
            const __m256 v23 = _mm256_fnmadd_ps(v19, v22, v20);
            const __m256 v24 = _mm256_fmadd_ps(v19, v20, v22);
            const __m256 v25 = every_lane(tw + 24);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v26 = _mm256_fmadd_ps(v25, v7, v0);
            const __m256 v27 = every_lane(tw + 32);
            const __m256 v28 = _mm256_fmadd_ps(v27, v15, v26);
            const __m256 v29 = every_lane(tw + 40);
            const __m256 v30 = _mm256_fmadd_ps(v29, v23, v28);
            _mm256_storeu_ps((float *)out, v30);
            const __m256 v31 = every_lane(tw + 48);
            const __m256 v32 = _mm256_fmadd_ps(v31, v7, v0);
            const __m256 v33 = every_lane(tw + 56);
            const __m256 v34 = _mm256_fmadd_ps(v33, v15, v32);
            const __m256 v35 = every_lane(tw + 64);
            const __m256 v36 = _mm256_fmadd_ps(v35, v23, v34);
            const __m256 v37 = every_lane(tw + 72);
            const __m256 v38 = _mm256_fmadd_ps(v37, v16, v8);
            const __m256 v39 = every_lane(tw + 80);
            const __m256 v40 = _mm256_fmadd_ps(v39, v24, v38);
            const __m256 v41 = every_lane(tw + 88);
            const __m256 v42 = _mm256_mul_ps(v41, v40);
            const __m256 v43 = _mm256_add_ps(v36, v42);
            const __m256 v44 = _mm256_sub_ps(v36, v42);
            _mm256_storeu_ps((float *)(out + S), v43);
            _mm256_storeu_ps((float *)(out4 + 2 * S), v44);
            const __m256 v45 = every_lane(tw + 96);
            const __m256 v46 = _mm256_fmadd_ps(v45, v7, v0);
            const __m256 v47 = every_lane(tw + 104);
            const __m256 v48 = _mm256_fmadd_ps(v47, v15, v46);
            const __m256 v49 = every_lane(tw + 112);
            const __m256 v50 = _mm256_fmadd_ps(v49, v23, v48);
            const __m256 v51 = every_lane(tw + 120);
            const __m256 v52 = _mm256_fmadd_ps(v51, v16, v8);
            const __m256 v53 = every_lane(tw + 128);
            const __m256 v54 = _mm256_fmadd_ps(v53, v24, v52);
            const __m256 v55 = every_lane(tw + 136);
            const __m256 v56 = _mm256_mul_ps(v55, v54);
            const __m256 v57 = _mm256_add_ps(v50, v56);
            const __m256 v58 = _mm256_sub_ps(v50, v56);
            _mm256_storeu_ps((float *)(out + 2 * S), v57);
            _mm256_storeu_ps((float *)(out4 + S), v58);
            const __m256 v59 = every_lane(tw + 144);
            const __m256 v60 = _mm256_fmadd_ps(v59, v7, v0);
            const __m256 v61 = every_lane(tw + 152);
            const __m256 v62 = _mm256_fmadd_ps(v61, v15, v60);
            const __m256 v63 = every_lane(tw + 160);
            const __m256 v64 = _mm256_fmadd_ps(v63, v23, v62);
            const __m256 v65 = every_lane(tw + 168);
            const __m256 v66 = _mm256_fmadd_ps(v65, v16, v8);
            const __m256 v67 = every_lane(tw + 176);
            const __m256 v68 = _mm256_fmadd_ps(v67, v24, v66);
            const __m256 v69 = every_lane(tw + 184);
            const __m256 v70 = _mm256_fmadd_ps(v69, v68, v64);
            const __m256 v71 = _mm256_fnmadd_ps(v69, v68, v64);
            _mm256_storeu_ps((float *)(out + S3), v70);
            _mm256_storeu_ps((float *)out4, v71);
            z += 32; z4 += 32; out += 32; out4 += 32;
        }
        if (tail) {
            const __m256 v1 = load_first((const float *)(z + L), tail);
            const __m256 v2 = load_first((const float *)(z4 + 2 * L), tail);
            const __m256 v4 = _mm256_add_ps(v1, v2);
            const __m256 v5 = _mm256_sub_ps(v1, v2);
            const __m256 v6 = SWAP(v5);
            const __m256 v3 = every_lane(tw);
            const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
            const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
            const __m256 v9 = load_first((const float *)(z + 2 * L), tail);
            const __m256 v10 = load_first((const float *)(z4 + L), tail);
            const __m256 v12 = _mm256_add_ps(v9, v10);
            const __m256 v13 = _mm256_sub_ps(v9, v10);
            const __m256 v14 = SWAP(v13);
            const __m256 v11 = every_lane(tw + 8);
            const __m256 v15 = _mm256_fnmadd_ps(v11, v14, v12);
            const __m256 v16 = _mm256_fmadd_ps(v11, v12, v14);
            const __m256 v17 = load_first((const float *)(z + L3), tail);
            const __m256 v18 = load_first((const float *)z4, tail);
            const __m256 v20 = _mm256_add_ps(v17, v18);
            const __m256 v21 = _mm256_sub_ps(v17, v18);
            const __m256 v22 = SWAP(v21);
            const __m256 v19 = every_lane(tw + 16);
            const __m256 v23 = _mm256_fnmadd_ps(v19, v22, v20);
            const __m256 v24 = _mm256_fmadd_ps(v19, v20, v22);
            const __m256 v25 = every_lane(tw + 24);
            const __m256 v0 = load_first((const float *)z, tail);
            const __m256 v26 = _mm256_fmadd_ps(v25, v7, v0);
            const __m256 v27 = every_lane(tw + 32);
            const __m256 v28 = _mm256_fmadd_ps(v27, v15, v26);
            const __m256 v29 = every_lane(tw + 40);
            const __m256 v30 = _mm256_fmadd_ps(v29, v23, v28);
            store_first((float *)out, v30, tail);
            const __m256 v31 = every_lane(tw + 48);
            const __m256 v32 = _mm256_fmadd_ps(v31, v7, v0);
            const __m256 v33 = every_lane(tw + 56);
            const __m256 v34 = _mm256_fmadd_ps(v33, v15, v32);
            const __m256 v35 = every_lane(tw + 64);
            const __m256 v36 = _mm256_fmadd_ps(v35, v23, v34);
            const __m256 v37 = every_lane(tw + 72);
            const __m256 v38 = _mm256_fmadd_ps(v37, v16, v8);
            const __m256 v39 = every_lane(tw + 80);
            const __m256 v40 = _mm256_fmadd_ps(v39, v24, v38);
            const __m256 v41 = every_lane(tw + 88);
            const __m256 v42 = _mm256_mul_ps(v41, v40);
            const __m256 v43 = _mm256_add_ps(v36, v42);
            const __m256 v44 = _mm256_sub_ps(v36, v42);
            store_first((float *)(out + S), v43, tail);
            store_first((float *)(out4 + 2 * S), v44, tail);
            const __m256 v45 = every_lane(tw + 96);
            const __m256 v46 = _mm256_fmadd_ps(v45, v7, v0);
            const __m256 v47 = every_lane(tw + 104);
            const __m256 v48 = _mm256_fmadd_ps(v47, v15, v46);
            const __m256 v49 = every_lane(tw + 112);
            const __m256 v50 = _mm256_fmadd_ps(v49, v23, v48);
            const __m256 v51 = every_lane(tw + 120);
            const __m256 v52 = _mm256_fmadd_ps(v51, v16, v8);
            const __m256 v53 = every_lane(tw + 128);
            const __m256 v54 = _mm256_fmadd_ps(v53, v24, v52);
            const __m256 v55 = every_lane(tw + 136);
            const __m256 v56 = _mm256_mul_ps(v55, v54);
            const __m256 v57 = _mm256_add_ps(v50, v56);
            const __m256 v58 = _mm256_sub_ps(v50, v56);
            store_first((float *)(out + 2 * S), v57, tail);
            store_first((float *)(out4 + S), v58, tail);
            const __m256 v59 = every_lane(tw + 144);
            const __m256 v60 = _mm256_fmadd_ps(v59, v7, v0);
            const __m256 v61 = every_lane(tw + 152);
            const __m256 v62 = _mm256_fmadd_ps(v61, v15, v60);
            const __m256 v63 = every_lane(tw + 160);
            const __m256 v64 = _mm256_fmadd_ps(v63, v23, v62);
            const __m256 v65 = every_lane(tw + 168);
            const __m256 v66 = _mm256_fmadd_ps(v65, v16, v8);
            const __m256 v67 = every_lane(tw + 176);
            const __m256 v68 = _mm256_fmadd_ps(v67, v24, v66);
            const __m256 v69 = every_lane(tw + 184);
            const __m256 v70 = _mm256_fmadd_ps(v69, v68, v64);
            const __m256 v71 = _mm256_fnmadd_ps(v69, v68, v64);
            store_first((float *)(out + S3), v70, tail);
            store_first((float *)out4, v71, tail);
        }
        z += next; z4 += next; out += next; out4 += next; tw += 192;
    }
}
