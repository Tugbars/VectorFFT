/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_fcp_column_later_bwd_avx512_f32 - a later stage of FCP over the columns of a plane, of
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
 * Figures, one turn of the loop: 8 columns
 *   register width         512 bits (zmm): 16 floats in a register, 32 registers
 *   arithmetic             48: 12 add/sub, 0 mul, 36 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         9 / 9, and 16 broadcasts of a scalar
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix9_fcp_column_later_bwd_avx512_f32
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
void radix9_fcp_column_later_bwd_avx512_f32(const float *from, const float *no_from, float *to, float *no_to, const float *table, const float *no_table, size_t Ls, size_t Gs, size_t OLs, size_t OGs, size_t count)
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
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (; OGs; OGs--) {
        for (size_t i = count / 8; i; i--) {
            const __m512 v1 = _mm512_loadu_ps((const float *)(z + L3));
            const __m512 v2 = _mm512_loadu_ps((const float *)(z4 + 2 * L));
            const __m512 v4 = _mm512_add_ps(v1, v2);
            const __m512 v5 = _mm512_sub_ps(v1, v2);
            const __m512 v6 = SWAP(v5);
            const __m512 v3 = every_lane(tw);
            const __m512 v7 = _mm512_fnmadd_ps(v3, v6, v4);
            const __m512 v8 = _mm512_fmadd_ps(v3, v4, v6);
            const __m512 v9 = every_lane(tw + 8);
            const __m512 v0 = _mm512_loadu_ps((const float *)z);
            const __m512 v10 = _mm512_fmadd_ps(v9, v7, v0);
            const __m512 v11 = every_lane(tw + 16);
            const __m512 v12 = _mm512_fnmadd_ps(v11, v7, v0);
            const __m512 v13 = every_lane(tw + 24);
            const __m512 v14 = _mm512_fmadd_ps(v13, v8, v12);
            const __m512 v15 = _mm512_fnmadd_ps(v13, v8, v12);
            const __m512 v17 = _mm512_loadu_ps((const float *)z4);
            const __m512 v18 = _mm512_loadu_ps((const float *)(z4 + L3));
            const __m512 v19 = _mm512_add_ps(v17, v18);
            const __m512 v20 = _mm512_sub_ps(v17, v18);
            const __m512 v21 = SWAP(v20);
            const __m512 v22 = _mm512_fnmadd_ps(v3, v21, v19);
            const __m512 v23 = _mm512_fmadd_ps(v3, v19, v21);
            const __m512 v16 = _mm512_loadu_ps((const float *)(z + L));
            const __m512 v24 = _mm512_fmadd_ps(v9, v22, v16);
            const __m512 v25 = _mm512_fnmadd_ps(v11, v22, v16);
            const __m512 v26 = _mm512_fmadd_ps(v13, v23, v25);
            const __m512 v27 = _mm512_fnmadd_ps(v13, v23, v25);
            const __m512 v29 = _mm512_loadu_ps((const float *)(z + 2 * L));
            const __m512 v30 = _mm512_loadu_ps((const float *)(z4 + L));
            const __m512 v31 = _mm512_add_ps(v29, v30);
            const __m512 v32 = _mm512_sub_ps(v29, v30);
            const __m512 v33 = SWAP(v32);
            const __m512 v34 = _mm512_fnmadd_ps(v3, v33, v31);
            const __m512 v35 = _mm512_fmadd_ps(v3, v31, v33);
            const __m512 v28 = _mm512_loadu_ps((const float *)z8);
            const __m512 v36 = _mm512_fmadd_ps(v9, v34, v28);
            const __m512 v37 = _mm512_fnmadd_ps(v11, v34, v28);
            const __m512 v38 = _mm512_fmadd_ps(v13, v35, v37);
            const __m512 v39 = _mm512_fnmadd_ps(v13, v35, v37);
            const __m512 v41 = _mm512_add_ps(v24, v36);
            const __m512 v42 = _mm512_sub_ps(v24, v36);
            const __m512 v43 = SWAP(v42);
            const __m512 v40 = every_lane(tw + 32);
            const __m512 v44 = _mm512_fnmadd_ps(v40, v43, v41);
            const __m512 v45 = _mm512_fmadd_ps(v40, v41, v43);
            const __m512 v46 = every_lane(tw + 40);
            const __m512 v47 = _mm512_fmadd_ps(v46, v44, v10);
            _mm512_storeu_ps((float *)out, v47);
            const __m512 v48 = every_lane(tw + 48);
            const __m512 v49 = _mm512_fnmadd_ps(v48, v44, v10);
            const __m512 v50 = every_lane(tw + 56);
            const __m512 v51 = _mm512_fmadd_ps(v50, v45, v49);
            const __m512 v52 = _mm512_fnmadd_ps(v50, v45, v49);
            _mm512_storeu_ps((float *)(out + S3), v51);
            _mm512_storeu_ps((float *)(out4 + 2 * S), v52);
            const __m512 v54 = _mm512_add_ps(v26, v38);
            const __m512 v55 = _mm512_sub_ps(v26, v38);
            const __m512 v56 = SWAP(v55);
            const __m512 v53 = every_lane(tw + 64);
            const __m512 v57 = _mm512_fnmadd_ps(v53, v56, v54);
            const __m512 v58 = _mm512_fmadd_ps(v53, v54, v56);
            const __m512 v59 = every_lane(tw + 72);
            const __m512 v60 = _mm512_fmadd_ps(v59, v57, v14);
            _mm512_storeu_ps((float *)(out + S), v60);
            const __m512 v61 = every_lane(tw + 80);
            const __m512 v62 = _mm512_fnmadd_ps(v61, v57, v14);
            const __m512 v63 = every_lane(tw + 88);
            const __m512 v64 = _mm512_fmadd_ps(v63, v58, v62);
            const __m512 v65 = _mm512_fnmadd_ps(v63, v58, v62);
            _mm512_storeu_ps((float *)out4, v64);
            _mm512_storeu_ps((float *)(out4 + S3), v65);
            const __m512 v67 = _mm512_add_ps(v27, v39);
            const __m512 v68 = _mm512_sub_ps(v27, v39);
            const __m512 v69 = SWAP(v68);
            const __m512 v66 = every_lane(tw + 96);
            const __m512 v70 = _mm512_fnmadd_ps(v66, v69, v67);
            const __m512 v71 = _mm512_fmadd_ps(v66, v67, v69);
            const __m512 v72 = every_lane(tw + 104);
            const __m512 v73 = _mm512_fmadd_ps(v72, v70, v15);
            _mm512_storeu_ps((float *)out8, v73);
            const __m512 v74 = every_lane(tw + 112);
            const __m512 v75 = _mm512_fnmadd_ps(v74, v70, v15);
            const __m512 v76 = every_lane(tw + 120);
            const __m512 v77 = _mm512_fmadd_ps(v76, v71, v75);
            const __m512 v78 = _mm512_fnmadd_ps(v76, v71, v75);
            _mm512_storeu_ps((float *)(out + 2 * S), v77);
            _mm512_storeu_ps((float *)(out4 + S), v78);
            z += 64; z4 += 64; z8 += 64; out += 64; out4 += 64; out8 += 64;
        }
        if (tail) {
            const __m512 v1 = load_first((const float *)(z + L3), tail);
            const __m512 v2 = load_first((const float *)(z4 + 2 * L), tail);
            const __m512 v4 = _mm512_add_ps(v1, v2);
            const __m512 v5 = _mm512_sub_ps(v1, v2);
            const __m512 v6 = SWAP(v5);
            const __m512 v3 = every_lane(tw);
            const __m512 v7 = _mm512_fnmadd_ps(v3, v6, v4);
            const __m512 v8 = _mm512_fmadd_ps(v3, v4, v6);
            const __m512 v9 = every_lane(tw + 8);
            const __m512 v0 = load_first((const float *)z, tail);
            const __m512 v10 = _mm512_fmadd_ps(v9, v7, v0);
            const __m512 v11 = every_lane(tw + 16);
            const __m512 v12 = _mm512_fnmadd_ps(v11, v7, v0);
            const __m512 v13 = every_lane(tw + 24);
            const __m512 v14 = _mm512_fmadd_ps(v13, v8, v12);
            const __m512 v15 = _mm512_fnmadd_ps(v13, v8, v12);
            const __m512 v17 = load_first((const float *)z4, tail);
            const __m512 v18 = load_first((const float *)(z4 + L3), tail);
            const __m512 v19 = _mm512_add_ps(v17, v18);
            const __m512 v20 = _mm512_sub_ps(v17, v18);
            const __m512 v21 = SWAP(v20);
            const __m512 v22 = _mm512_fnmadd_ps(v3, v21, v19);
            const __m512 v23 = _mm512_fmadd_ps(v3, v19, v21);
            const __m512 v16 = load_first((const float *)(z + L), tail);
            const __m512 v24 = _mm512_fmadd_ps(v9, v22, v16);
            const __m512 v25 = _mm512_fnmadd_ps(v11, v22, v16);
            const __m512 v26 = _mm512_fmadd_ps(v13, v23, v25);
            const __m512 v27 = _mm512_fnmadd_ps(v13, v23, v25);
            const __m512 v29 = load_first((const float *)(z + 2 * L), tail);
            const __m512 v30 = load_first((const float *)(z4 + L), tail);
            const __m512 v31 = _mm512_add_ps(v29, v30);
            const __m512 v32 = _mm512_sub_ps(v29, v30);
            const __m512 v33 = SWAP(v32);
            const __m512 v34 = _mm512_fnmadd_ps(v3, v33, v31);
            const __m512 v35 = _mm512_fmadd_ps(v3, v31, v33);
            const __m512 v28 = load_first((const float *)z8, tail);
            const __m512 v36 = _mm512_fmadd_ps(v9, v34, v28);
            const __m512 v37 = _mm512_fnmadd_ps(v11, v34, v28);
            const __m512 v38 = _mm512_fmadd_ps(v13, v35, v37);
            const __m512 v39 = _mm512_fnmadd_ps(v13, v35, v37);
            const __m512 v41 = _mm512_add_ps(v24, v36);
            const __m512 v42 = _mm512_sub_ps(v24, v36);
            const __m512 v43 = SWAP(v42);
            const __m512 v40 = every_lane(tw + 32);
            const __m512 v44 = _mm512_fnmadd_ps(v40, v43, v41);
            const __m512 v45 = _mm512_fmadd_ps(v40, v41, v43);
            const __m512 v46 = every_lane(tw + 40);
            const __m512 v47 = _mm512_fmadd_ps(v46, v44, v10);
            store_first((float *)out, v47, tail);
            const __m512 v48 = every_lane(tw + 48);
            const __m512 v49 = _mm512_fnmadd_ps(v48, v44, v10);
            const __m512 v50 = every_lane(tw + 56);
            const __m512 v51 = _mm512_fmadd_ps(v50, v45, v49);
            const __m512 v52 = _mm512_fnmadd_ps(v50, v45, v49);
            store_first((float *)(out + S3), v51, tail);
            store_first((float *)(out4 + 2 * S), v52, tail);
            const __m512 v54 = _mm512_add_ps(v26, v38);
            const __m512 v55 = _mm512_sub_ps(v26, v38);
            const __m512 v56 = SWAP(v55);
            const __m512 v53 = every_lane(tw + 64);
            const __m512 v57 = _mm512_fnmadd_ps(v53, v56, v54);
            const __m512 v58 = _mm512_fmadd_ps(v53, v54, v56);
            const __m512 v59 = every_lane(tw + 72);
            const __m512 v60 = _mm512_fmadd_ps(v59, v57, v14);
            store_first((float *)(out + S), v60, tail);
            const __m512 v61 = every_lane(tw + 80);
            const __m512 v62 = _mm512_fnmadd_ps(v61, v57, v14);
            const __m512 v63 = every_lane(tw + 88);
            const __m512 v64 = _mm512_fmadd_ps(v63, v58, v62);
            const __m512 v65 = _mm512_fnmadd_ps(v63, v58, v62);
            store_first((float *)out4, v64, tail);
            store_first((float *)(out4 + S3), v65, tail);
            const __m512 v67 = _mm512_add_ps(v27, v39);
            const __m512 v68 = _mm512_sub_ps(v27, v39);
            const __m512 v69 = SWAP(v68);
            const __m512 v66 = every_lane(tw + 96);
            const __m512 v70 = _mm512_fnmadd_ps(v66, v69, v67);
            const __m512 v71 = _mm512_fmadd_ps(v66, v67, v69);
            const __m512 v72 = every_lane(tw + 104);
            const __m512 v73 = _mm512_fmadd_ps(v72, v70, v15);
            store_first((float *)out8, v73, tail);
            const __m512 v74 = every_lane(tw + 112);
            const __m512 v75 = _mm512_fnmadd_ps(v74, v70, v15);
            const __m512 v76 = every_lane(tw + 120);
            const __m512 v77 = _mm512_fmadd_ps(v76, v71, v75);
            const __m512 v78 = _mm512_fnmadd_ps(v76, v71, v75);
            store_first((float *)(out + 2 * S), v77, tail);
            store_first((float *)(out4 + S), v78, tail);
        }
        z += next; z4 += next; z8 += next; out += next; out4 += next; out8 += next; tw += 128;
    }
}
