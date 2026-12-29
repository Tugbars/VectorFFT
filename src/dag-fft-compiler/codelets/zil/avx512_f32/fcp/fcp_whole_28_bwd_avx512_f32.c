/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_28_bwd_avx512_f32 - the transform of 28 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 28 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 4 x 7 points: transforms of 4 points over the 7 columns, then
 *   butterflies of radix 7 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             54: 22 add/sub, 2 mul, 30 fused multiply-add, 0 sign flips
 *   shuffles               20
 *   loads / stores         8 / 7
 *   values alive at once   13 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_28_bwd_avx512_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* shuffles, those within the 16-byte lanes in the forms that run on two ports */
#define PAIRLO(a, b) \
    _mm256_castsi256_ps(_mm256_unpacklo_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define PAIRHI(a, b) \
    _mm256_castsi256_ps(_mm256_unpackhi_epi64(_mm256_castps_si256(a), _mm256_castps_si256(b)))
#define SWAP(a) _mm256_castsi256_ps(_mm256_shuffle_epi32(_mm256_castps_si256(a), 0xB1))
#define LANES_LOW(a, b) _mm256_permute2f128_ps(a, b, 0x20)
#define LANES_HIGH(a, b) _mm256_permute2f128_ps(a, b, 0x31)
static const __m256 K_turn = { -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.22824347f, -0.22824347f, 0.48157462f, -0.48157462f, 0.7974734f, -0.7974734f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.48157462f, -0.48157462f, 1.25396034f, -1.25396034f, 4.381286f, -4.381286f };
static const __m256 W0_10 = { 0.5549581f, 0.5549581f, 0.44504187f, 0.44504187f, 0.13706334f, 0.13706334f, -0.30797853f, -0.30797853f };
static const __m256 W0_11 = { -0.7818315f, 0.7818315f, -0.7622293f, 0.7622293f, -0.70440583f, 0.70440583f, -0.6112605f, 0.6112605f };
static const __m256 W0_12 = { -0.22252093f, -0.22252093f, -0.21694187f, -0.21694187f, -0.200484434f, -0.200484434f, -0.17397387f, -0.17397387f };
static const __m256 W0_13 = { -0.90096887f, -0.90096887f, -0.8117449f, -0.8117449f, -0.5617449f, -0.5617449f, -0.200484434f, -0.200484434f };
static const __m256 W0_14 = { 0.6234898f, 0.6234898f, 0.48746396f, 0.48746396f, 0.13873953f, 0.13873953f, -0.2705221f, -0.2705221f };
static const __m256 W0_15 = { -0.44504187f, -0.44504187f, -0.41128053f, -0.41128053f, -0.30797853f, -0.30797853f, -0.12666557f, -0.12666557f };
static const __m256 W0_16 = { -0.80193774f, -0.80193774f, -0.64310413f, -0.64310413f, -0.198062264f, -0.198062264f, 0.44504187f, 0.44504187f };
static const __m256 W0_17 = { -0.9749279f, 0.9749279f, -0.95048443f, 0.95048443f, -0.8783797f, 0.8783797f, -0.7622293f, 0.7622293f };
static const __m256 W0_18 = { -0.90096887f, -0.90096887f, -0.8783797f, -0.8783797f, -0.8117449f, -0.8117449f, -0.70440583f, -0.70440583f };
static const __m256 W0_19 = { 0.6234898f, 0.6234898f, 0.5617449f, 0.5617449f, 0.38873953f, 0.38873953f, 0.13873953f, 0.13873953f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.7974734f, -0.7974734f, 4.381286f, -4.381286f, -2.0765214f, 2.0765214f };
static const __m256 W0_20 = { -0.22252093f, -0.22252093f, -0.17397387f, -0.17397387f, -0.049515566f, -0.049515566f, 0.096548215f, 0.096548215f };
static const __m256 W0_21 = { -1.8019377f, -1.8019377f, -1.6652409f, -1.6652409f, -1.2469796f, -1.2469796f, -0.51285843f, -0.51285843f };
static const __m256 W0_22 = { 2.2469796f, 2.2469796f, 1.8019377f, 1.8019377f, 0.5549581f, 0.5549581f, -1.2469796f, -1.2469796f };
static const __m256 W0_23 = { -0.43388374f, 0.43388374f, -0.42300537f, 0.42300537f, -0.39091574f, 0.39091574f, -0.33922397f, 0.33922397f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9749279f, 0.9749279f, 0.90096887f, 0.90096887f, 0.7818315f, 0.7818315f };
static const __m256 W0_4 = { 1.0f, 1.0f, 0.90096887f, 0.90096887f, 0.6234898f, 0.6234898f, 0.22252093f, 0.22252093f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.7818315f, 0.7818315f, 0.22252093f, 0.22252093f, -0.43388374f, -0.43388374f };
static const __m256 W0_6 = { 0.6234898f, 0.6234898f, 0.6078576f, 0.6078576f, 0.5617449f, 0.5617449f, 0.48746396f, 0.48746396f };
static const __m256 W0_7 = { -0.22252093f, -0.22252093f, -0.200484434f, -0.200484434f, -0.13873953f, -0.13873953f, -0.049515566f, -0.049515566f };
static const __m256 W0_8 = { -0.90096887f, -0.90096887f, -0.70440583f, -0.70440583f, -0.200484434f, -0.200484434f, 0.39091574f, 0.39091574f };
static const __m256 W0_9 = { 1.2469796f, 1.2469796f, 1.15238244f, 1.15238244f, 0.8629367f, 0.8629367f, 0.354909047f, 0.354909047f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_28_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 192));
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 136));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = SWAP(v7);
    const __m256 v9 = _mm256_add_ps(v2, v6);
    const __m256 v10 = _mm256_sub_ps(v2, v6);
    const __m256 v11 = _mm256_fmadd_ps(K_turn, v8, v3);
    const __m256 v12 = _mm256_fnmadd_ps(K_turn, v8, v3);
    const __m256 v13 = PAIRLO(v9, v11);
    const __m256 v14 = PAIRHI(v9, v11);
    const __m256 v15 = PAIRLO(v10, v12);
    const __m256 v16 = PAIRHI(v10, v12);
    const __m256 v18 = LANES_LOW(v14, v16);
    const __m256 v19 = LANES_HIGH(v13, v15);
    const __m256 v20 = LANES_HIGH(v14, v16);
    const __m256 v21 = _mm256_loadu_ps((const float *)x);
    const __m256 v22 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v23 = _mm256_add_ps(v21, v22);
    const __m256 v24 = _mm256_sub_ps(v21, v22);
    const __m256 v25 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v26 = _mm256_loadu_ps((const float *)(x + 168));
    const __m256 v27 = _mm256_add_ps(v25, v26);
    const __m256 v28 = _mm256_sub_ps(v25, v26);
    const __m256 v29 = SWAP(v28);
    const __m256 v30 = _mm256_add_ps(v23, v27);
    const __m256 v31 = _mm256_sub_ps(v23, v27);
    const __m256 v32 = _mm256_fmadd_ps(K_turn, v29, v24);
    const __m256 v33 = _mm256_fnmadd_ps(K_turn, v29, v24);
    const __m256 v34 = PAIRLO(v30, v32);
    const __m256 v35 = PAIRHI(v30, v32);
    const __m256 v36 = PAIRLO(v31, v33);
    const __m256 v37 = PAIRHI(v31, v33);
    const __m256 v38 = LANES_LOW(v34, v36);
    const __m256 v39 = LANES_LOW(v35, v37);
    const __m256 v40 = LANES_HIGH(v34, v36);
    const __m256 v41 = LANES_HIGH(v35, v37);
    const __m256 v42 = _mm256_add_ps(v39, v20);
    const __m256 v43 = _mm256_sub_ps(v39, v20);
    const __m256 v44 = SWAP(v43);
    const __m256 v45 = _mm256_fnmadd_ps(W0_0, v44, v42);
    const __m256 v46 = _mm256_fmadd_ps(W0_0, v42, v44);
    const __m256 v47 = _mm256_add_ps(v40, v19);
    const __m256 v48 = _mm256_sub_ps(v40, v19);
    const __m256 v49 = SWAP(v48);
    const __m256 v50 = _mm256_fnmadd_ps(W0_1, v49, v47);
    const __m256 v51 = _mm256_fmadd_ps(W0_1, v47, v49);
    const __m256 v52 = _mm256_add_ps(v41, v18);
    const __m256 v53 = _mm256_sub_ps(v41, v18);
    const __m256 v54 = SWAP(v53);
    const __m256 v55 = _mm256_fnmadd_ps(W0_2, v54, v52);
    const __m256 v56 = _mm256_fmadd_ps(W0_2, v52, v54);
    const __m256 v57 = _mm256_fmadd_ps(W0_3, v45, v38);
    const __m256 v58 = _mm256_fmadd_ps(W0_4, v50, v57);
    const __m256 v59 = _mm256_fmadd_ps(W0_5, v55, v58);
    const __m256 v60 = _mm256_fmadd_ps(W0_6, v45, v38);
    const __m256 v61 = _mm256_fmadd_ps(W0_7, v50, v60);
    const __m256 v62 = _mm256_fmadd_ps(W0_8, v55, v61);
    const __m256 v63 = _mm256_fmadd_ps(W0_9, v51, v46);
    const __m256 v64 = _mm256_fmadd_ps(W0_10, v56, v63);
    const __m256 v65 = _mm256_mul_ps(W0_11, v64);
    const __m256 v66 = _mm256_add_ps(v62, v65);
    const __m256 v67 = _mm256_sub_ps(v62, v65);
    const __m256 v68 = _mm256_fmadd_ps(W0_12, v45, v38);
    const __m256 v69 = _mm256_fmadd_ps(W0_13, v50, v68);
    const __m256 v70 = _mm256_fmadd_ps(W0_14, v55, v69);
    const __m256 v71 = _mm256_fmadd_ps(W0_15, v51, v46);
    const __m256 v72 = _mm256_fmadd_ps(W0_16, v56, v71);
    const __m256 v73 = _mm256_mul_ps(W0_17, v72);
    const __m256 v74 = _mm256_add_ps(v70, v73);
    const __m256 v75 = _mm256_sub_ps(v70, v73);
    const __m256 v76 = _mm256_fmadd_ps(W0_18, v45, v38);
    const __m256 v77 = _mm256_fmadd_ps(W0_19, v50, v76);
    const __m256 v78 = _mm256_fmadd_ps(W0_20, v55, v77);
    const __m256 v79 = _mm256_fmadd_ps(W0_21, v51, v46);
    const __m256 v80 = _mm256_fmadd_ps(W0_22, v56, v79);
    const __m256 v81 = _mm256_fmadd_ps(W0_23, v80, v78);
    const __m256 v82 = _mm256_fnmadd_ps(W0_23, v80, v78);
    _mm256_storeu_ps((float *)y, v59);
    _mm256_storeu_ps((float *)(y + 32), v66);
    _mm256_storeu_ps((float *)(y + 64), v74);
    _mm256_storeu_ps((float *)(y + 96), v81);
    _mm256_storeu_ps((float *)(y + 128), v82);
    _mm256_storeu_ps((float *)(y + 160), v75);
    _mm256_storeu_ps((float *)(y + 192), v67);
    return 0;
}
