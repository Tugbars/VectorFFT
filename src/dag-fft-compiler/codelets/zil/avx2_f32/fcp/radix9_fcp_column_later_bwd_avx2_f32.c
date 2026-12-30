/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_fcp_column_later_bwd_avx2_f32 - a later stage of FCP over the columns of a plane, of
 * radix 9.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   The butterflies of OGs digits, Gs complex values apart: 9 rows each, of count columns, which
 *   are neighbours in the rows. Ls and OLs are the distances of the legs in the input and in the
 *   output, in complex values. The two may be one array where the distances are the same.
 *   table holds a record of 16 constants for every digit, 8 bytes each, the constants of the
 *   butterfly with its twiddles in them: vfft_fcp_column_table in src/core/il/rank1/il_flatcp.h
 *   writes it. All columns of a row have the same twiddles.
 *   The butterfly is one of 3 x 3 points: three of radix 3 over the legs 0 3 6, 1 4 7 and 8 2 5,
 *   all under the same twiddles, then three over their results. The digits are signed, so the
 *   second and the third leg of each have conjugate twiddles. The two are added and subtracted
 *   first, and the cosine that this leaves as a factor is in the constants of the next
 *   operations.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             48: 10 add/sub, 0 mul, 38 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         9 / 9, and 16 broadcasts of a scalar
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx2_f32 --kernel radix9_fcp_column_later_bwd_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif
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
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx2_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx2_f32)

void radix9_fcp_column_later_bwd_avx2_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    const char *z8 = z + 8 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 4; i; i--) {
            const __m256 v29 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v30 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v32 = _mm256_sub_ps(v29, v30);
            const __m256 v17 = _mm256_loadu_ps((const float *)z4);
            const __m256 v18 = _mm256_loadu_ps((const float *)(z4 + L3));
            const __m256 v20 = _mm256_sub_ps(v17, v18);
            const __m256 v31 = _mm256_add_ps(v29, v30);
            const __m256 v33 = SWAP(v32);
            const __m256 v19 = _mm256_add_ps(v17, v18);
            const __m256 v3 = every_lane(tw);
            const __m256 v34 = _mm256_fnmadd_ps(v3, v33, v31);
            const __m256 v35 = _mm256_fmadd_ps(v3, v31, v33);
            const __m256 v11 = every_lane(tw + 16);
            const __m256 v28 = _mm256_loadu_ps((const float *)z8);
            const __m256 v37 = _mm256_fnmadd_ps(v11, v34, v28);
            const __m256 v21 = SWAP(v20);
            const __m256 v13 = every_lane(tw + 24);
            const __m256 v38 = _mm256_fmadd_ps(v13, v35, v37);
            const __m256 v22 = _mm256_fnmadd_ps(v3, v21, v19);
            const __m256 v16 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v25 = _mm256_fnmadd_ps(v11, v22, v16);
            const __m256 v23 = _mm256_fmadd_ps(v3, v19, v21);
            const __m256 v9 = every_lane(tw + 8);
            const __m256 v24 = _mm256_fmadd_ps(v9, v22, v16);
            const __m256 v36 = _mm256_fmadd_ps(v9, v34, v28);
            const __m256 v26 = _mm256_fmadd_ps(v13, v23, v25);
            const __m256 v39 = _mm256_fnmadd_ps(v13, v35, v37);
            const __m256 v55 = _mm256_sub_ps(v26, v38);
            const __m256 v1 = _mm256_loadu_ps((const float *)(z + L3));
            const __m256 v2 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
            const __m256 v5 = _mm256_sub_ps(v1, v2);
            const __m256 v42 = _mm256_sub_ps(v24, v36);
            const __m256 v41 = _mm256_fmadd_ps(v24, K_one, v36);
            const __m256 v43 = SWAP(v42);
            const __m256 v27 = _mm256_fnmadd_ps(v13, v23, v25);
            const __m256 v4 = _mm256_add_ps(v1, v2);
            const __m256 v6 = SWAP(v5);
            const __m256 v54 = _mm256_add_ps(v26, v38);
            const __m256 v67 = _mm256_fmadd_ps(v27, K_one, v39);
            const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
            const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
            const __m256 v0 = _mm256_loadu_ps((const float *)z);
            const __m256 v12 = _mm256_fnmadd_ps(v11, v7, v0);
            const __m256 v40 = every_lane(tw + 32);
            const __m256 v44 = _mm256_fnmadd_ps(v40, v43, v41);
            const __m256 v14 = _mm256_fmadd_ps(v13, v8, v12);
            const __m256 v15 = _mm256_fnmadd_ps(v13, v8, v12);
            const __m256 v56 = SWAP(v55);
            const __m256 v53 = every_lane(tw + 64);
            const __m256 v57 = _mm256_fnmadd_ps(v53, v56, v54);
            const __m256 v68 = _mm256_sub_ps(v27, v39);
            const __m256 v10 = _mm256_fmadd_ps(v9, v7, v0);
            const __m256 v46 = every_lane(tw + 40);
            const __m256 v47 = _mm256_fmadd_ps(v46, v44, v10);
            const __m256 v48 = every_lane(tw + 48);
            const __m256 v49 = _mm256_fnmadd_ps(v48, v44, v10);
            const __m256 v69 = SWAP(v68);
            const __m256 v66 = every_lane(tw + 96);
            const __m256 v70 = _mm256_fnmadd_ps(v66, v69, v67);
            const __m256 v61 = every_lane(tw + 80);
            const __m256 v62 = _mm256_fnmadd_ps(v61, v57, v14);
            const __m256 v58 = _mm256_fmadd_ps(v53, v54, v56);
            _mm256_storeu_ps((float *)out, v47);
            const __m256 v45 = _mm256_fmadd_ps(v40, v41, v43);
            const __m256 v59 = every_lane(tw + 72);
            const __m256 v60 = _mm256_fmadd_ps(v59, v57, v14);
            _mm256_storeu_ps((float *)(out + S), v60);
            const __m256 v63 = every_lane(tw + 88);
            const __m256 v65 = _mm256_fnmadd_ps(v63, v58, v62);
            const __m256 v50 = every_lane(tw + 56);
            const __m256 v51 = _mm256_fmadd_ps(v50, v45, v49);
            const __m256 v74 = every_lane(tw + 112);
            const __m256 v75 = _mm256_fnmadd_ps(v74, v70, v15);
            _mm256_storeu_ps((float *)(out + S3), v51);
            _mm256_storeu_ps((float *)(out4 + S3), v65);
            const __m256 v72 = every_lane(tw + 104);
            const __m256 v73 = _mm256_fmadd_ps(v72, v70, v15);
            _mm256_storeu_ps((float *)out8, v73);
            const __m256 v71 = _mm256_fmadd_ps(v66, v67, v69);
            const __m256 v76 = every_lane(tw + 120);
            const __m256 v78 = _mm256_fnmadd_ps(v76, v71, v75);
            const __m256 v77 = _mm256_fmadd_ps(v76, v71, v75);
            _mm256_storeu_ps((float *)(out4 + S), v78);
            const __m256 v64 = _mm256_fmadd_ps(v63, v58, v62);
            _mm256_storeu_ps((float *)(out + 2 * S), v77);
            _mm256_storeu_ps((float *)out4, v64);
            const __m256 v52 = _mm256_fnmadd_ps(v50, v45, v49);
            _mm256_storeu_ps((float *)(out4 + 2 * S), v52);
            z += 32; z4 += 32; z8 += 32; out += 32; out4 += 32; out8 += 32;
        }
        if (tail) {
            const __m256 v1 = load_first((const float *)(z + L3), tail);
            const __m256 v2 = load_first((const float *)(z4 + 2 * L), tail);
            const __m256 v4 = _mm256_add_ps(v1, v2);
            const __m256 v5 = _mm256_sub_ps(v1, v2);
            const __m256 v6 = SWAP(v5);
            const __m256 v3 = every_lane(tw);
            const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
            const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
            const __m256 v9 = every_lane(tw + 8);
            const __m256 v0 = load_first((const float *)z, tail);
            const __m256 v10 = _mm256_fmadd_ps(v9, v7, v0);
            const __m256 v11 = every_lane(tw + 16);
            const __m256 v12 = _mm256_fnmadd_ps(v11, v7, v0);
            const __m256 v13 = every_lane(tw + 24);
            const __m256 v14 = _mm256_fmadd_ps(v13, v8, v12);
            const __m256 v15 = _mm256_fnmadd_ps(v13, v8, v12);
            const __m256 v17 = load_first((const float *)z4, tail);
            const __m256 v18 = load_first((const float *)(z4 + L3), tail);
            const __m256 v19 = _mm256_add_ps(v17, v18);
            const __m256 v20 = _mm256_sub_ps(v17, v18);
            const __m256 v21 = SWAP(v20);
            const __m256 v22 = _mm256_fnmadd_ps(v3, v21, v19);
            const __m256 v23 = _mm256_fmadd_ps(v3, v19, v21);
            const __m256 v16 = load_first((const float *)(z + L), tail);
            const __m256 v24 = _mm256_fmadd_ps(v9, v22, v16);
            const __m256 v25 = _mm256_fnmadd_ps(v11, v22, v16);
            const __m256 v26 = _mm256_fmadd_ps(v13, v23, v25);
            const __m256 v27 = _mm256_fnmadd_ps(v13, v23, v25);
            const __m256 v29 = load_first((const float *)(z + 2 * L), tail);
            const __m256 v30 = load_first((const float *)(z4 + L), tail);
            const __m256 v31 = _mm256_add_ps(v29, v30);
            const __m256 v32 = _mm256_sub_ps(v29, v30);
            const __m256 v33 = SWAP(v32);
            const __m256 v34 = _mm256_fnmadd_ps(v3, v33, v31);
            const __m256 v35 = _mm256_fmadd_ps(v3, v31, v33);
            const __m256 v28 = load_first((const float *)z8, tail);
            const __m256 v36 = _mm256_fmadd_ps(v9, v34, v28);
            const __m256 v37 = _mm256_fnmadd_ps(v11, v34, v28);
            const __m256 v38 = _mm256_fmadd_ps(v13, v35, v37);
            const __m256 v39 = _mm256_fnmadd_ps(v13, v35, v37);
            const __m256 v41 = _mm256_add_ps(v24, v36);
            const __m256 v42 = _mm256_sub_ps(v24, v36);
            const __m256 v43 = SWAP(v42);
            const __m256 v40 = every_lane(tw + 32);
            const __m256 v44 = _mm256_fnmadd_ps(v40, v43, v41);
            const __m256 v45 = _mm256_fmadd_ps(v40, v41, v43);
            const __m256 v46 = every_lane(tw + 40);
            const __m256 v47 = _mm256_fmadd_ps(v46, v44, v10);
            store_first((float *)out, v47, tail);
            const __m256 v48 = every_lane(tw + 48);
            const __m256 v49 = _mm256_fnmadd_ps(v48, v44, v10);
            const __m256 v50 = every_lane(tw + 56);
            const __m256 v51 = _mm256_fmadd_ps(v50, v45, v49);
            const __m256 v52 = _mm256_fnmadd_ps(v50, v45, v49);
            store_first((float *)(out + S3), v51, tail);
            store_first((float *)(out4 + 2 * S), v52, tail);
            const __m256 v54 = _mm256_add_ps(v26, v38);
            const __m256 v55 = _mm256_sub_ps(v26, v38);
            const __m256 v56 = SWAP(v55);
            const __m256 v53 = every_lane(tw + 64);
            const __m256 v57 = _mm256_fnmadd_ps(v53, v56, v54);
            const __m256 v58 = _mm256_fmadd_ps(v53, v54, v56);
            const __m256 v59 = every_lane(tw + 72);
            const __m256 v60 = _mm256_fmadd_ps(v59, v57, v14);
            store_first((float *)(out + S), v60, tail);
            const __m256 v61 = every_lane(tw + 80);
            const __m256 v62 = _mm256_fnmadd_ps(v61, v57, v14);
            const __m256 v63 = every_lane(tw + 88);
            const __m256 v64 = _mm256_fmadd_ps(v63, v58, v62);
            const __m256 v65 = _mm256_fnmadd_ps(v63, v58, v62);
            store_first((float *)out4, v64, tail);
            store_first((float *)(out4 + S3), v65, tail);
            const __m256 v67 = _mm256_add_ps(v27, v39);
            const __m256 v68 = _mm256_sub_ps(v27, v39);
            const __m256 v69 = SWAP(v68);
            const __m256 v66 = every_lane(tw + 96);
            const __m256 v70 = _mm256_fnmadd_ps(v66, v69, v67);
            const __m256 v71 = _mm256_fmadd_ps(v66, v67, v69);
            const __m256 v72 = every_lane(tw + 104);
            const __m256 v73 = _mm256_fmadd_ps(v72, v70, v15);
            store_first((float *)out8, v73, tail);
            const __m256 v74 = every_lane(tw + 112);
            const __m256 v75 = _mm256_fnmadd_ps(v74, v70, v15);
            const __m256 v76 = every_lane(tw + 120);
            const __m256 v77 = _mm256_fmadd_ps(v76, v71, v75);
            const __m256 v78 = _mm256_fnmadd_ps(v76, v71, v75);
            store_first((float *)(out + 2 * S), v77, tail);
            store_first((float *)(out4 + S), v78, tail);
        }
        z += next; z4 += next; z8 += next; out += next; out4 += next; out8 += next; tw += 128;
    }
}
