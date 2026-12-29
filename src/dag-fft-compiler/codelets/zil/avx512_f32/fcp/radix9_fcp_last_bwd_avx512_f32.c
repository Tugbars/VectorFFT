/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix9_fcp_last_bwd_avx512_f32 - the last stage of FCP, of radix 9.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   z holds 9 runs, L bytes apart, and out receives the result in natural order, its legs S bytes
 *   apart. The two may be one array where nothing is left out.
 *   A run is a sequence of pieces, each of so many vectors. Where the first radix is no multiple
 *   of 4, the last vector of a piece holds only tail values that count: the next piece is then
 *   written over the others, skip bytes from the end of the vector, and the last vector of the
 *   last piece writes no more than tail values. Else tail is 0 and the pieces are whole vectors:
 *   one of them for the chain on one thread, and one for each row, skip bytes apart, in the form
 *   for several (il_flatcp_mt.h).
 *   The values are interleaved, 4 in a vector. All distances are in bytes.
 *   tw holds a record of 16 vectors for every 4 columns, the constants of the butterfly with its
 *   twiddles in them: _fcp_record in src/core/il/rank1/il_flatcp.h writes it.
 *   The butterfly is one of 3 x 3 points: three of radix 3 over the legs 0 3 6, 1 4 7 and 8 2 5,
 *   all under the same twiddles, then three over their results. The digits are signed, so the
 *   second and the third leg of each have conjugate twiddles. The two are added and subtracted
 *   first, and the cosine that this leaves as a factor is in the constants of the next
 *   operations.
 *   The backward transform reads the same table as the forward one: the signs of the imaginary
 *   parts are in the operations.
 *
 * Figures, one turn of the loop: 4 columns
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             48: 10 add/sub, 0 mul, 38 fused multiply-add, 0 sign flips
 *   shuffles               6
 *   loads / stores         25 / 9
 *   values alive at once   16 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel radix9_fcp_last_bwd_avx512_f32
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
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
/* one, by reference: a multiply-add by it stays one */
extern const float fcp_one_avx512_f32[8];
#define K_one (*(const __m256 *)fcp_one_avx512_f32)

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void radix9_fcp_last_bwd_avx512_f32(const char *z, char *out, const char *tw, size_t L, size_t S, size_t pieces, size_t vectors, ptrdiff_t skip, int tail)
{
    const size_t L3 = 3 * L;
    const size_t S3 = 3 * S;
    const char *z4 = z + 4 * L;
    const char *z8 = z + 8 * L;
    char *out4 = out + 4 * S;
    char *out8 = out + 8 * S;
    for (;;) {
#pragma GCC unroll 1
        for (size_t i = pieces == 1 && tail ? vectors - 1 : vectors; i; i--) {
            const __m256 v29 = _mm256_loadu_ps((const float *)(z + 2 * L));
            const __m256 v30 = _mm256_loadu_ps((const float *)(z4 + L));
            const __m256 v32 = _mm256_sub_ps(v29, v30);
            const __m256 v17 = _mm256_loadu_ps((const float *)z4);
            const __m256 v18 = _mm256_loadu_ps((const float *)(z4 + L3));
            const __m256 v20 = _mm256_sub_ps(v17, v18);
            const __m256 v31 = _mm256_add_ps(v29, v30);
            const __m256 v33 = SWAP(v32);
            const __m256 v19 = _mm256_add_ps(v17, v18);
            const __m256 v3 = _mm256_loadu_ps((const float *)tw);
            const __m256 v34 = _mm256_fnmadd_ps(v3, v33, v31);
            const __m256 v35 = _mm256_fmadd_ps(v3, v31, v33);
            const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v28 = _mm256_loadu_ps((const float *)z8);
            const __m256 v37 = _mm256_fnmadd_ps(v11, v34, v28);
            const __m256 v21 = SWAP(v20);
            const __m256 v13 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v38 = _mm256_fmadd_ps(v13, v35, v37);
            const __m256 v22 = _mm256_fnmadd_ps(v3, v21, v19);
            const __m256 v16 = _mm256_loadu_ps((const float *)(z + L));
            const __m256 v25 = _mm256_fnmadd_ps(v11, v22, v16);
            const __m256 v23 = _mm256_fmadd_ps(v3, v19, v21);
            const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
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
            const __m256 v40 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v44 = _mm256_fnmadd_ps(v40, v43, v41);
            const __m256 v14 = _mm256_fmadd_ps(v13, v8, v12);
            const __m256 v15 = _mm256_fnmadd_ps(v13, v8, v12);
            const __m256 v56 = SWAP(v55);
            const __m256 v53 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v57 = _mm256_fnmadd_ps(v53, v56, v54);
            const __m256 v68 = _mm256_sub_ps(v27, v39);
            const __m256 v10 = _mm256_fmadd_ps(v9, v7, v0);
            const __m256 v46 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v47 = _mm256_fmadd_ps(v46, v44, v10);
            const __m256 v48 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v49 = _mm256_fnmadd_ps(v48, v44, v10);
            const __m256 v69 = SWAP(v68);
            const __m256 v66 = _mm256_loadu_ps((const float *)(tw + 384));
            const __m256 v70 = _mm256_fnmadd_ps(v66, v69, v67);
            const __m256 v61 = _mm256_loadu_ps((const float *)(tw + 320));
            const __m256 v62 = _mm256_fnmadd_ps(v61, v57, v14);
            const __m256 v58 = _mm256_fmadd_ps(v53, v54, v56);
            _mm256_storeu_ps((float *)out, v47);
            const __m256 v45 = _mm256_fmadd_ps(v40, v41, v43);
            const __m256 v59 = _mm256_loadu_ps((const float *)(tw + 288));
            const __m256 v60 = _mm256_fmadd_ps(v59, v57, v14);
            _mm256_storeu_ps((float *)(out + S), v60);
            const __m256 v63 = _mm256_loadu_ps((const float *)(tw + 352));
            const __m256 v65 = _mm256_fnmadd_ps(v63, v58, v62);
            const __m256 v50 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v51 = _mm256_fmadd_ps(v50, v45, v49);
            const __m256 v74 = _mm256_loadu_ps((const float *)(tw + 448));
            const __m256 v75 = _mm256_fnmadd_ps(v74, v70, v15);
            _mm256_storeu_ps((float *)(out + S3), v51);
            _mm256_storeu_ps((float *)(out4 + S3), v65);
            const __m256 v72 = _mm256_loadu_ps((const float *)(tw + 416));
            const __m256 v73 = _mm256_fmadd_ps(v72, v70, v15);
            _mm256_storeu_ps((float *)out8, v73);
            const __m256 v71 = _mm256_fmadd_ps(v66, v67, v69);
            const __m256 v76 = _mm256_loadu_ps((const float *)(tw + 480));
            const __m256 v78 = _mm256_fnmadd_ps(v76, v71, v75);
            const __m256 v77 = _mm256_fmadd_ps(v76, v71, v75);
            _mm256_storeu_ps((float *)(out4 + S), v78);
            const __m256 v64 = _mm256_fmadd_ps(v63, v58, v62);
            _mm256_storeu_ps((float *)(out + 2 * S), v77);
            _mm256_storeu_ps((float *)out4, v64);
            const __m256 v52 = _mm256_fnmadd_ps(v50, v45, v49);
            _mm256_storeu_ps((float *)(out4 + 2 * S), v52);
            z += 32; z4 += 32; z8 += 32; out += 32; out4 += 32; out8 += 32; tw += 512;
        }
        if (!--pieces) break;
        out += skip; out4 += skip; out8 += skip;
    }
    if (tail) {
        const __m256 v1 = _mm256_loadu_ps((const float *)(z + L3));
        const __m256 v2 = _mm256_loadu_ps((const float *)(z4 + 2 * L));
        const __m256 v4 = _mm256_add_ps(v1, v2);
        const __m256 v5 = _mm256_sub_ps(v1, v2);
        const __m256 v6 = SWAP(v5);
        const __m256 v3 = _mm256_loadu_ps((const float *)tw);
        const __m256 v7 = _mm256_fnmadd_ps(v3, v6, v4);
        const __m256 v8 = _mm256_fmadd_ps(v3, v4, v6);
        const __m256 v9 = _mm256_loadu_ps((const float *)(tw + 32));
        const __m256 v0 = _mm256_loadu_ps((const float *)z);
        const __m256 v10 = _mm256_fmadd_ps(v9, v7, v0);
        const __m256 v11 = _mm256_loadu_ps((const float *)(tw + 64));
        const __m256 v12 = _mm256_fnmadd_ps(v11, v7, v0);
        const __m256 v13 = _mm256_loadu_ps((const float *)(tw + 96));
        const __m256 v14 = _mm256_fmadd_ps(v13, v8, v12);
        const __m256 v15 = _mm256_fnmadd_ps(v13, v8, v12);
        const __m256 v17 = _mm256_loadu_ps((const float *)z4);
        const __m256 v18 = _mm256_loadu_ps((const float *)(z4 + L3));
        const __m256 v19 = _mm256_add_ps(v17, v18);
        const __m256 v20 = _mm256_sub_ps(v17, v18);
        const __m256 v21 = SWAP(v20);
        const __m256 v22 = _mm256_fnmadd_ps(v3, v21, v19);
        const __m256 v23 = _mm256_fmadd_ps(v3, v19, v21);
        const __m256 v16 = _mm256_loadu_ps((const float *)(z + L));
        const __m256 v24 = _mm256_fmadd_ps(v9, v22, v16);
        const __m256 v25 = _mm256_fnmadd_ps(v11, v22, v16);
        const __m256 v26 = _mm256_fmadd_ps(v13, v23, v25);
        const __m256 v27 = _mm256_fnmadd_ps(v13, v23, v25);
        const __m256 v29 = _mm256_loadu_ps((const float *)(z + 2 * L));
        const __m256 v30 = _mm256_loadu_ps((const float *)(z4 + L));
        const __m256 v31 = _mm256_add_ps(v29, v30);
        const __m256 v32 = _mm256_sub_ps(v29, v30);
        const __m256 v33 = SWAP(v32);
        const __m256 v34 = _mm256_fnmadd_ps(v3, v33, v31);
        const __m256 v35 = _mm256_fmadd_ps(v3, v31, v33);
        const __m256 v28 = _mm256_loadu_ps((const float *)z8);
        const __m256 v36 = _mm256_fmadd_ps(v9, v34, v28);
        const __m256 v37 = _mm256_fnmadd_ps(v11, v34, v28);
        const __m256 v38 = _mm256_fmadd_ps(v13, v35, v37);
        const __m256 v39 = _mm256_fnmadd_ps(v13, v35, v37);
        const __m256 v41 = _mm256_add_ps(v24, v36);
        const __m256 v42 = _mm256_sub_ps(v24, v36);
        const __m256 v43 = SWAP(v42);
        const __m256 v40 = _mm256_loadu_ps((const float *)(tw + 128));
        const __m256 v44 = _mm256_fnmadd_ps(v40, v43, v41);
        const __m256 v45 = _mm256_fmadd_ps(v40, v41, v43);
        const __m256 v46 = _mm256_loadu_ps((const float *)(tw + 160));
        const __m256 v47 = _mm256_fmadd_ps(v46, v44, v10);
        store_first((float *)out, v47, tail);
        const __m256 v48 = _mm256_loadu_ps((const float *)(tw + 192));
        const __m256 v49 = _mm256_fnmadd_ps(v48, v44, v10);
        const __m256 v50 = _mm256_loadu_ps((const float *)(tw + 224));
        const __m256 v51 = _mm256_fmadd_ps(v50, v45, v49);
        const __m256 v52 = _mm256_fnmadd_ps(v50, v45, v49);
        store_first((float *)(out + S3), v51, tail);
        store_first((float *)(out4 + 2 * S), v52, tail);
        const __m256 v54 = _mm256_add_ps(v26, v38);
        const __m256 v55 = _mm256_sub_ps(v26, v38);
        const __m256 v56 = SWAP(v55);
        const __m256 v53 = _mm256_loadu_ps((const float *)(tw + 256));
        const __m256 v57 = _mm256_fnmadd_ps(v53, v56, v54);
        const __m256 v58 = _mm256_fmadd_ps(v53, v54, v56);
        const __m256 v59 = _mm256_loadu_ps((const float *)(tw + 288));
        const __m256 v60 = _mm256_fmadd_ps(v59, v57, v14);
        store_first((float *)(out + S), v60, tail);
        const __m256 v61 = _mm256_loadu_ps((const float *)(tw + 320));
        const __m256 v62 = _mm256_fnmadd_ps(v61, v57, v14);
        const __m256 v63 = _mm256_loadu_ps((const float *)(tw + 352));
        const __m256 v64 = _mm256_fmadd_ps(v63, v58, v62);
        const __m256 v65 = _mm256_fnmadd_ps(v63, v58, v62);
        store_first((float *)out4, v64, tail);
        store_first((float *)(out4 + S3), v65, tail);
        const __m256 v67 = _mm256_add_ps(v27, v39);
        const __m256 v68 = _mm256_sub_ps(v27, v39);
        const __m256 v69 = SWAP(v68);
        const __m256 v66 = _mm256_loadu_ps((const float *)(tw + 384));
        const __m256 v70 = _mm256_fnmadd_ps(v66, v69, v67);
        const __m256 v71 = _mm256_fmadd_ps(v66, v67, v69);
        const __m256 v72 = _mm256_loadu_ps((const float *)(tw + 416));
        const __m256 v73 = _mm256_fmadd_ps(v72, v70, v15);
        store_first((float *)out8, v73, tail);
        const __m256 v74 = _mm256_loadu_ps((const float *)(tw + 448));
        const __m256 v75 = _mm256_fnmadd_ps(v74, v70, v15);
        const __m256 v76 = _mm256_loadu_ps((const float *)(tw + 480));
        const __m256 v77 = _mm256_fmadd_ps(v76, v71, v75);
        const __m256 v78 = _mm256_fnmadd_ps(v76, v71, v75);
        store_first((float *)(out + 2 * S), v77, tail);
        store_first((float *)(out4 + S), v78, tail);
    }
}
