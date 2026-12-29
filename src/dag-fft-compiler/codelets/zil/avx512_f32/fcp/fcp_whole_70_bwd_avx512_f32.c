/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* fcp_whole_70_bwd_avx512_f32 - the transform of 70 points, whole.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   One backward complex DFT of 70 points, not normalized, from in to out, which may be one
 *   array. The values are interleaved, and the buffers need no alignment beyond that of a number.
 *   The transform is one of 10 x 7 points: transforms of 10 points over the 7 columns, then
 *   butterflies of radix 7 under the twiddles of 4 rows, or of the rows that are left. The
 *   columns are taken in signed digits, so the legs j and -j of these butterflies have conjugate
 *   twiddles, and the constants hold the products of the twiddles and the butterfly.
 *   The kernel has the parameters of a plan's executor, so that a plan calls it without anything
 *   in between. It does not read the first two.
 *
 * Figures, the whole transform
 *   register width         256 bits (ymm): 8 floats in a register, 32 registers
 *   arithmetic             198: 78 add/sub, 6 mul, 114 fused multiply-add, 0 sign flips
 *   shuffles               55
 *   loads / stores         20 / 21
 *   values alive at once   27 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_fcp.exe --isa avx512_f32 --kernel fcp_whole_70_bwd_avx512_f32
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
#define LANES_SWAP(a) _mm256_permute2f128_ps(a, a, 0x01)
/* the first n values of v to p, n = 1, 2 or 3; nothing behind them is written */
static inline __attribute__((always_inline)) void store_first(float *p, __m256 v, int n)
{
    const __m128 low = _mm256_castps256_ps128(v);
    if (n == 1) { _mm_storel_pi((__m64 *)p, low); return; }
    _mm_storeu_ps(p, low);
    if (n == 3) _mm_storel_pi((__m64 *)(p + 4), _mm256_extractf128_ps(v, 1));
}
static const __m256 K_quarter = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
static const __m256 K_ratio_5 = { 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f, 0.618034f };
static const __m256 K_root_5 = { 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f, 0.559017f };
static const __m256 K_sin_5 = { -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f, -0.95105652f, 0.95105652f };
static const __m256 W0_0 = { 0.0f, 0.0f, 0.09000163f, -0.09000163f, 0.18147324f, -0.18147324f, 0.27598246f, -0.27598246f };
static const __m256 W0_1 = { 0.0f, 0.0f, 0.18147324f, -0.18147324f, 0.37530628f, -0.37530628f, 0.5974722f, -0.5974722f };
static const __m256 W0_10 = { 0.5549581f, 0.5549581f, 0.5371213f, 0.5371213f, 0.48418418f, 0.48418418f, 0.39784815f, 0.39784815f };
static const __m256 W0_11 = { -0.7818315f, 0.7818315f, -0.7786841f, 0.7786841f, -0.76926713f, 0.76926713f, -0.7536565f, 0.7536565f };
static const __m256 W0_12 = { -0.22252093f, -0.22252093f, -0.22162513f, -0.22162513f, -0.21894493f, -0.21894493f, -0.21450192f, -0.21450192f };
static const __m256 W0_13 = { -0.90096887f, -0.90096887f, -0.8864899f, -0.8864899f, -0.8435185f, -0.8435185f, -0.77343564f, -0.77343564f };
static const __m256 W0_14 = { 0.6234898f, 0.6234898f, 0.601021f, 0.601021f, 0.5352341f, 0.5352341f, 0.4308705f, 0.4308705f };
static const __m256 W0_15 = { -0.44504187f, -0.44504187f, -0.4396598f, -0.4396598f, -0.42346904f, -0.42346904f, -0.39632819f, -0.39632819f };
static const __m256 W0_16 = { -0.80193774f, -0.80193774f, -0.7761628f, -0.7761628f, -0.6996664f, -0.6996664f, -0.57490723f, -0.57490723f };
static const __m256 W0_17 = { -0.9749279f, 0.9749279f, -0.9710031f, 0.9710031f, -0.9592604f, 0.9592604f, -0.9397943f, 0.9397943f };
static const __m256 W0_18 = { -0.90096887f, -0.90096887f, -0.89734183f, -0.89734183f, -0.8864899f, -0.8864899f, -0.86850053f, -0.86850053f };
static const __m256 W0_19 = { 0.6234898f, 0.6234898f, 0.6134701f, 0.6134701f, 0.5837329f, 0.5837329f, 0.5352341f, 0.5352341f };
static const __m256 W0_2 = { 0.0f, 0.0f, 0.27598246f, -0.27598246f, 0.5974722f, -0.5974722f, 1.045918f, -1.045918f };
static const __m256 W0_20 = { -0.22252093f, -0.22252093f, -0.21450192f, -0.21450192f, -0.19102283f, -0.19102283f, -0.1537759f, -0.1537759f };
static const __m256 W0_21 = { -1.8019377f, -1.8019377f, -1.7801462f, -1.7801462f, -1.7145911f, -1.7145911f, -1.6047001f, -1.6047001f };
static const __m256 W0_22 = { 2.2469796f, 2.2469796f, 2.1747598f, 2.1747598f, 1.9604217f, 1.9604217f, 1.6108543f, 1.6108543f };
static const __m256 W0_23 = { -0.43388374f, 0.43388374f, -0.43213705f, 0.43213705f, -0.42691105f, 0.42691105f, -0.41824781f, 0.41824781f };
static const __m256 W0_3 = { 1.0f, 1.0f, 0.9959743f, 0.9959743f, 0.9839296f, 0.9839296f, 0.96396286f, 0.96396286f };
static const __m256 W0_4 = { 1.0f, 1.0f, 0.9839296f, 0.9839296f, 0.9362349f, 0.9362349f, 0.8584488f, 0.8584488f };
static const __m256 W0_5 = { 1.0f, 1.0f, 0.96396286f, 0.96396286f, 0.8584488f, 0.8584488f, 0.6910626f, 0.6910626f };
static const __m256 W0_6 = { 0.6234898f, 0.6234898f, 0.6209798f, 0.6209798f, 0.6134701f, 0.6134701f, 0.601021f, 0.601021f };
static const __m256 W0_7 = { -0.22252093f, -0.22252093f, -0.21894493f, -0.21894493f, -0.20833186f, -0.20833186f, -0.19102283f, -0.19102283f };
static const __m256 W0_8 = { -0.90096887f, -0.90096887f, -0.86850053f, -0.86850053f, -0.77343564f, -0.77343564f, -0.62262593f, -0.62262593f };
static const __m256 W0_9 = { 1.2469796f, 1.2469796f, 1.2318994f, 1.2318994f, 1.1865339f, 1.1865339f, 1.1104869f, 1.1104869f };
static const __m256 W1_0 = { 0.37530628f, -0.37530628f, 0.48157462f, -0.48157462f, 0.5974722f, -0.5974722f, 0.72654253f, -0.72654253f };
static const __m256 W1_1 = { 0.8736737f, -0.8736737f, 1.25396034f, -1.25396034f, 1.8583114f, -1.8583114f, 3.0776835f, -3.0776835f };
static const __m256 W1_10 = { 0.28088814f, 0.28088814f, 0.13706334f, 0.13706334f, -0.0290035965f, -0.0290035965f, -0.21197514f, -0.21197514f };
static const __m256 W1_11 = { -0.7319779f, 0.7319779f, -0.70440583f, 0.70440583f, -0.6711623f, 0.6711623f, -0.63251496f, 0.63251496f };
static const __m256 W1_12 = { -0.20833186f, -0.20833186f, -0.200484434f, -0.200484434f, -0.19102283f, -0.19102283f, -0.18002322f, -0.18002322f };
static const __m256 W1_13 = { -0.6784939f, -0.6784939f, -0.5617449f, -0.5617449f, -0.42694091f, -0.42694091f, -0.2784147f, -0.2784147f };
static const __m256 W1_14 = { 0.29545228f, 0.29545228f, 0.13873953f, 0.13873953f, -0.027972764f, -0.027972764f, -0.19266894f, -0.19266894f };
static const __m256 W1_15 = { -0.35797463f, -0.35797463f, -0.30797853f, -0.30797853f, -0.24566567f, -0.24566567f, -0.16999087f, -0.16999087f };
static const __m256 W1_16 = { -0.4058951f, -0.4058951f, -0.198062264f, -0.198062264f, 0.041911411f, 0.041911411f, 0.30631296f, 0.30631296f };
static const __m256 W1_17 = { -0.9127615f, 0.9127615f, -0.8783797f, 0.8783797f, -0.8369257f, 0.8369257f, -0.78873325f, 0.78873325f };
static const __m256 W1_18 = { -0.8435185f, -0.8435185f, -0.8117449f, -0.8117449f, -0.77343564f, -0.77343564f, -0.7288991f, -0.7288991f };
static const __m256 W1_19 = { 0.46953238f, 0.46953238f, 0.38873953f, 0.38873953f, 0.29545228f, 0.29545228f, 0.19266894f, 0.19266894f };
static const __m256 W1_2 = { 1.8583114f, -1.8583114f, 4.381286f, -4.381286f, -22.26673f, 22.26673f, -3.0776835f, 3.0776835f };
static const __m256 W1_20 = { -0.1054457f, -0.1054457f, -0.049515566f, -0.049515566f, 0.009983364f, 0.009983364f, 0.06876275f, 0.06876275f };
static const __m256 W1_21 = { -1.4494097f, -1.4494097f, -1.2469796f, -1.2469796f, -0.99468f, -0.99468f, -0.688279f, -0.688279f };
static const __m256 W1_22 = { 1.13729284f, 1.13729284f, 0.5549581f, 0.5549581f, -0.117433165f, -0.117433165f, -0.8582698f, -0.8582698f };
static const __m256 W1_23 = { -0.4062171f, 0.4062171f, -0.39091574f, 0.39091574f, -0.37246697f, 0.37246697f, -0.35101932f, 0.35101932f };
static const __m256 W1_3 = { 0.9362349f, 0.9362349f, 0.90096887f, 0.90096887f, 0.8584488f, 0.8584488f, 0.809017f, 0.809017f };
static const __m256 W1_4 = { 0.7530715f, 0.7530715f, 0.6234898f, 0.6234898f, 0.47386866f, 0.47386866f, 0.309017f, 0.309017f };
static const __m256 W1_5 = { 0.47386866f, 0.47386866f, 0.22252093f, 0.22252093f, -0.04486483f, -0.04486483f, -0.309017f, -0.309017f };
static const __m256 W1_6 = { 0.5837329f, 0.5837329f, 0.5617449f, 0.5617449f, 0.5352341f, 0.5352341f, 0.50441385f, 0.50441385f };
static const __m256 W1_7 = { -0.16757417f, -0.16757417f, -0.13873953f, -0.13873953f, -0.1054457f, -0.1054457f, -0.06876275f, -0.06876275f };
static const __m256 W1_8 = { -0.42694091f, -0.42694091f, -0.200484434f, -0.200484434f, 0.040421815f, 0.040421815f, 0.2784147f, 0.2784147f };
static const __m256 W1_9 = { 1.00302263f, 1.00302263f, 0.8629367f, 0.8629367f, 0.6883399f, 0.6883399f, 0.47630383f, 0.47630383f };
static const __m256 W2_0 = { 0.8736737f, -0.8736737f, 1.045918f, -1.045918f, 0.8736737f, -0.8736737f, 0.8736737f, -0.8736737f };
static const __m256 W2_1 = { 7.3822965f, -7.3822965f, -22.26673f, 22.26673f, 7.3822965f, -7.3822965f, 7.3822965f, -7.3822965f };
static const __m256 W2_10 = { -0.40597045f, -0.40597045f, -0.6047543f, -0.6047543f, -0.40597045f, -0.40597045f, -0.40597045f, -0.40597045f };
static const __m256 W2_11 = { -0.588775f, 0.588775f, -0.5402945f, 0.5402945f, -0.588775f, 0.588775f, -0.588775f, 0.588775f };
static const __m256 W2_12 = { -0.16757417f, -0.16757417f, -0.1537759f, -0.1537759f, -0.16757417f, -0.16757417f, -0.16757417f, -0.16757417f };
static const __m256 W2_13 = { -0.12093999f, -0.12093999f, 0.040421815f, 0.040421815f, -0.12093999f, -0.12093999f, -0.12093999f, -0.12093999f };
static const __m256 W2_14 = { -0.34347865f, -0.34347865f, -0.46953238f, -0.46953238f, -0.34347865f, -0.34347865f, -0.34347865f, -0.34347865f };
static const __m256 W2_15 = { -0.079327695f, -0.079327695f, 0.0288927899f, 0.0288927899f, -0.079327695f, -0.079327695f, -0.079327695f, -0.079327695f };
static const __m256 W2_16 = { 0.5866443f, 0.5866443f, 0.87389534f, 0.87389534f, 0.5866443f, 0.5866443f, 0.5866443f, 0.5866443f };
static const __m256 W2_17 = { -0.7341904f, 0.7341904f, -0.6737363f, 0.6737363f, -0.7341904f, 0.7341904f, -0.7341904f, 0.7341904f };
static const __m256 W2_18 = { -0.6784939f, -0.6784939f, -0.62262593f, -0.62262593f, -0.6784939f, -0.6784939f, -0.6784939f, -0.6784939f };
static const __m256 W2_19 = { 0.08369307f, 0.08369307f, -0.027972764f, -0.027972764f, 0.08369307f, 0.08369307f, 0.08369307f, 0.08369307f };
static const __m256 W2_2 = { -1.5149352f, 1.5149352f, -0.8736737f, 0.8736737f, -1.5149352f, 1.5149352f, -1.5149352f, 1.5149352f };
static const __m256 W2_20 = { 0.12258611f, 0.12258611f, 0.16757417f, 0.16757417f, 0.12258611f, 0.12258611f, 0.12258611f, 0.12258611f };
static const __m256 W2_21 = { -0.32119128f, -0.32119128f, 0.11698452f, 0.11698452f, -0.32119128f, -0.32119128f, -0.32119128f, -0.32119128f };
static const __m256 W2_22 = { -1.6437408f, -1.6437408f, -2.4486003f, -2.4486003f, -1.6437408f, -1.6437408f, -1.6437408f, -1.6437408f };
static const __m256 W2_23 = { -0.32674546f, 0.32674546f, -0.29984085f, 0.29984085f, -0.32674546f, 0.32674546f, -0.32674546f, 0.32674546f };
static const __m256 W2_3 = { 0.7530715f, 0.7530715f, 0.6910626f, 0.6910626f, 0.7530715f, 0.7530715f, 0.7530715f, 0.7530715f };
static const __m256 W2_4 = { 0.13423327f, 0.13423327f, -0.04486483f, -0.04486483f, 0.13423327f, 0.13423327f, 0.13423327f, 0.13423327f };
static const __m256 W2_5 = { -0.550897f, -0.550897f, -0.7530715f, -0.7530715f, -0.550897f, -0.550897f, -0.550897f, -0.550897f };
static const __m256 W2_6 = { 0.46953238f, 0.46953238f, 0.4308705f, 0.4308705f, 0.46953238f, 0.46953238f, 0.46953238f, 0.46953238f };
static const __m256 W2_7 = { -0.0298697117f, -0.0298697117f, 0.009983364f, 0.009983364f, -0.0298697117f, -0.0298697117f, -0.0298697117f, -0.0298697117f };
static const __m256 W2_8 = { 0.49634103f, 0.49634103f, 0.6784939f, 0.6784939f, 0.49634103f, 0.49634103f, 0.49634103f, 0.49634103f };
static const __m256 W2_9 = { 0.22227126f, 0.22227126f, -0.080955798f, -0.080955798f, 0.22227126f, 0.22227126f, 0.22227126f, 0.22227126f };

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
int fcp_whole_70_bwd_avx512_f32(const void *plan, int dir, const float *in, float *out)
{
    const char *const x = (const char *)in;
    char *const y = (char *)out;
    (void)plan;
    (void)dir;
    const __m256 v0 = _mm256_loadu_ps((const float *)(x + 528));
    const __m256 v1 = _mm256_loadu_ps((const float *)(x + 248));
    const __m256 v2 = _mm256_add_ps(v0, v1);
    const __m256 v3 = _mm256_sub_ps(v0, v1);
    const __m256 v4 = _mm256_loadu_ps((const float *)(x + 80));
    const __m256 v5 = _mm256_loadu_ps((const float *)(x + 360));
    const __m256 v6 = _mm256_add_ps(v4, v5);
    const __m256 v7 = _mm256_sub_ps(v4, v5);
    const __m256 v8 = _mm256_loadu_ps((const float *)(x + 192));
    const __m256 v9 = _mm256_loadu_ps((const float *)(x + 472));
    const __m256 v10 = _mm256_add_ps(v8, v9);
    const __m256 v11 = _mm256_sub_ps(v8, v9);
    const __m256 v12 = _mm256_loadu_ps((const float *)(x + 304));
    const __m256 v13 = _mm256_loadu_ps((const float *)(x + 24));
    const __m256 v14 = _mm256_add_ps(v12, v13);
    const __m256 v15 = _mm256_sub_ps(v12, v13);
    const __m256 v16 = _mm256_loadu_ps((const float *)(x + 416));
    const __m256 v17 = _mm256_loadu_ps((const float *)(x + 136));
    const __m256 v18 = _mm256_add_ps(v16, v17);
    const __m256 v19 = _mm256_sub_ps(v16, v17);
    const __m256 v20 = _mm256_add_ps(v6, v18);
    const __m256 v21 = _mm256_sub_ps(v6, v18);
    const __m256 v22 = SWAP(v21);
    const __m256 v23 = _mm256_add_ps(v10, v14);
    const __m256 v24 = _mm256_sub_ps(v10, v14);
    const __m256 v25 = SWAP(v24);
    const __m256 v26 = _mm256_add_ps(v20, v23);
    const __m256 v27 = _mm256_sub_ps(v20, v23);
    const __m256 v28 = _mm256_add_ps(v2, v26);
    const __m256 v29 = _mm256_fnmadd_ps(K_quarter, v26, v2);
    const __m256 v30 = _mm256_fmadd_ps(K_root_5, v27, v29);
    const __m256 v31 = _mm256_fnmadd_ps(K_root_5, v27, v29);
    const __m256 v32 = _mm256_fmadd_ps(K_ratio_5, v25, v22);
    const __m256 v33 = _mm256_fmsub_ps(K_ratio_5, v22, v25);
    const __m256 v34 = _mm256_fmadd_ps(K_sin_5, v32, v30);
    const __m256 v35 = _mm256_fnmadd_ps(K_sin_5, v32, v30);
    const __m256 v36 = _mm256_fmadd_ps(K_sin_5, v33, v31);
    const __m256 v37 = _mm256_fnmadd_ps(K_sin_5, v33, v31);
    const __m256 v38 = _mm256_add_ps(v7, v19);
    const __m256 v39 = _mm256_sub_ps(v7, v19);
    const __m256 v40 = SWAP(v39);
    const __m256 v41 = _mm256_add_ps(v11, v15);
    const __m256 v42 = _mm256_sub_ps(v11, v15);
    const __m256 v43 = SWAP(v42);
    const __m256 v44 = _mm256_add_ps(v38, v41);
    const __m256 v45 = _mm256_sub_ps(v38, v41);
    const __m256 v46 = _mm256_add_ps(v3, v44);
    const __m256 v47 = _mm256_fnmadd_ps(K_quarter, v44, v3);
    const __m256 v48 = _mm256_fmadd_ps(K_root_5, v45, v47);
    const __m256 v49 = _mm256_fnmadd_ps(K_root_5, v45, v47);
    const __m256 v50 = _mm256_fmadd_ps(K_ratio_5, v43, v40);
    const __m256 v51 = _mm256_fmsub_ps(K_ratio_5, v40, v43);
    const __m256 v52 = _mm256_fmadd_ps(K_sin_5, v50, v48);
    const __m256 v53 = _mm256_fnmadd_ps(K_sin_5, v50, v48);
    const __m256 v54 = _mm256_fmadd_ps(K_sin_5, v51, v49);
    const __m256 v55 = _mm256_fnmadd_ps(K_sin_5, v51, v49);
    const __m256 v56 = PAIRLO(v28, v52);
    const __m256 v57 = PAIRHI(v28, v52);
    const __m256 v58 = PAIRLO(v36, v55);
    const __m256 v59 = PAIRHI(v36, v55);
    const __m256 v61 = LANES_LOW(v57, v59);
    const __m256 v62 = LANES_HIGH(v56, v58);
    const __m256 v63 = LANES_HIGH(v57, v59);
    const __m256 v64 = PAIRLO(v35, v46);
    const __m256 v65 = PAIRHI(v35, v46);
    const __m256 v66 = PAIRLO(v34, v54);
    const __m256 v67 = PAIRHI(v34, v54);
    const __m256 v69 = LANES_LOW(v65, v67);
    const __m256 v70 = LANES_HIGH(v64, v66);
    const __m256 v71 = LANES_HIGH(v65, v67);
    const __m256 v72 = PAIRLO(v37, v53);
    const __m256 v73 = PAIRHI(v37, v53);
    const __m256 v74 = LANES_SWAP(v72);
    const __m256 v75 = LANES_SWAP(v73);
    const __m256 v76 = _mm256_loadu_ps((const float *)x);
    const __m256 v77 = _mm256_loadu_ps((const float *)(x + 280));
    const __m256 v78 = _mm256_add_ps(v76, v77);
    const __m256 v79 = _mm256_sub_ps(v76, v77);
    const __m256 v80 = _mm256_loadu_ps((const float *)(x + 112));
    const __m256 v81 = _mm256_loadu_ps((const float *)(x + 392));
    const __m256 v82 = _mm256_add_ps(v80, v81);
    const __m256 v83 = _mm256_sub_ps(v80, v81);
    const __m256 v84 = _mm256_loadu_ps((const float *)(x + 224));
    const __m256 v85 = _mm256_loadu_ps((const float *)(x + 504));
    const __m256 v86 = _mm256_add_ps(v84, v85);
    const __m256 v87 = _mm256_sub_ps(v84, v85);
    const __m256 v88 = _mm256_loadu_ps((const float *)(x + 336));
    const __m256 v89 = _mm256_loadu_ps((const float *)(x + 56));
    const __m256 v90 = _mm256_add_ps(v88, v89);
    const __m256 v91 = _mm256_sub_ps(v88, v89);
    const __m256 v92 = _mm256_loadu_ps((const float *)(x + 448));
    const __m256 v93 = _mm256_loadu_ps((const float *)(x + 168));
    const __m256 v94 = _mm256_add_ps(v92, v93);
    const __m256 v95 = _mm256_sub_ps(v92, v93);
    const __m256 v96 = _mm256_add_ps(v82, v94);
    const __m256 v97 = _mm256_sub_ps(v82, v94);
    const __m256 v98 = SWAP(v97);
    const __m256 v99 = _mm256_add_ps(v86, v90);
    const __m256 v100 = _mm256_sub_ps(v86, v90);
    const __m256 v101 = SWAP(v100);
    const __m256 v102 = _mm256_add_ps(v96, v99);
    const __m256 v103 = _mm256_sub_ps(v96, v99);
    const __m256 v104 = _mm256_add_ps(v78, v102);
    const __m256 v105 = _mm256_fnmadd_ps(K_quarter, v102, v78);
    const __m256 v106 = _mm256_fmadd_ps(K_root_5, v103, v105);
    const __m256 v107 = _mm256_fnmadd_ps(K_root_5, v103, v105);
    const __m256 v108 = _mm256_fmadd_ps(K_ratio_5, v101, v98);
    const __m256 v109 = _mm256_fmsub_ps(K_ratio_5, v98, v101);
    const __m256 v110 = _mm256_fmadd_ps(K_sin_5, v108, v106);
    const __m256 v111 = _mm256_fnmadd_ps(K_sin_5, v108, v106);
    const __m256 v112 = _mm256_fmadd_ps(K_sin_5, v109, v107);
    const __m256 v113 = _mm256_fnmadd_ps(K_sin_5, v109, v107);
    const __m256 v114 = _mm256_add_ps(v83, v95);
    const __m256 v115 = _mm256_sub_ps(v83, v95);
    const __m256 v116 = SWAP(v115);
    const __m256 v117 = _mm256_add_ps(v87, v91);
    const __m256 v118 = _mm256_sub_ps(v87, v91);
    const __m256 v119 = SWAP(v118);
    const __m256 v120 = _mm256_add_ps(v114, v117);
    const __m256 v121 = _mm256_sub_ps(v114, v117);
    const __m256 v122 = _mm256_add_ps(v79, v120);
    const __m256 v123 = _mm256_fnmadd_ps(K_quarter, v120, v79);
    const __m256 v124 = _mm256_fmadd_ps(K_root_5, v121, v123);
    const __m256 v125 = _mm256_fnmadd_ps(K_root_5, v121, v123);
    const __m256 v126 = _mm256_fmadd_ps(K_ratio_5, v119, v116);
    const __m256 v127 = _mm256_fmsub_ps(K_ratio_5, v116, v119);
    const __m256 v128 = _mm256_fmadd_ps(K_sin_5, v126, v124);
    const __m256 v129 = _mm256_fnmadd_ps(K_sin_5, v126, v124);
    const __m256 v130 = _mm256_fmadd_ps(K_sin_5, v127, v125);
    const __m256 v131 = _mm256_fnmadd_ps(K_sin_5, v127, v125);
    const __m256 v132 = PAIRLO(v104, v128);
    const __m256 v133 = PAIRHI(v104, v128);
    const __m256 v134 = PAIRLO(v112, v131);
    const __m256 v135 = PAIRHI(v112, v131);
    const __m256 v136 = LANES_LOW(v132, v134);
    const __m256 v137 = LANES_LOW(v133, v135);
    const __m256 v138 = LANES_HIGH(v132, v134);
    const __m256 v139 = LANES_HIGH(v133, v135);
    const __m256 v140 = PAIRLO(v111, v122);
    const __m256 v141 = PAIRHI(v111, v122);
    const __m256 v142 = PAIRLO(v110, v130);
    const __m256 v143 = PAIRHI(v110, v130);
    const __m256 v144 = LANES_LOW(v140, v142);
    const __m256 v145 = LANES_LOW(v141, v143);
    const __m256 v146 = LANES_HIGH(v140, v142);
    const __m256 v147 = LANES_HIGH(v141, v143);
    const __m256 v148 = PAIRLO(v113, v129);
    const __m256 v149 = PAIRHI(v113, v129);
    const __m256 v150 = LANES_SWAP(v148);
    const __m256 v151 = LANES_SWAP(v149);
    const __m256 v152 = _mm256_add_ps(v149, v75);
    const __m256 v153 = _mm256_sub_ps(v149, v75);
    const __m256 v154 = SWAP(v153);
    const __m256 v155 = _mm256_fnmadd_ps(W2_0, v154, v152);
    const __m256 v156 = _mm256_fmadd_ps(W2_0, v152, v154);
    const __m256 v157 = _mm256_add_ps(v150, v74);
    const __m256 v158 = _mm256_sub_ps(v150, v74);
    const __m256 v159 = SWAP(v158);
    const __m256 v160 = _mm256_fnmadd_ps(W2_1, v159, v157);
    const __m256 v161 = _mm256_fmadd_ps(W2_1, v157, v159);
    const __m256 v162 = _mm256_add_ps(v151, v73);
    const __m256 v163 = _mm256_sub_ps(v151, v73);
    const __m256 v164 = SWAP(v163);
    const __m256 v165 = _mm256_fnmadd_ps(W2_2, v164, v162);
    const __m256 v166 = _mm256_fmadd_ps(W2_2, v162, v164);
    const __m256 v167 = _mm256_fmadd_ps(W2_3, v155, v148);
    const __m256 v168 = _mm256_fmadd_ps(W2_4, v160, v167);
    const __m256 v169 = _mm256_fmadd_ps(W2_5, v165, v168);
    const __m256 v170 = _mm256_fmadd_ps(W2_6, v155, v148);
    const __m256 v171 = _mm256_fmadd_ps(W2_7, v160, v170);
    const __m256 v172 = _mm256_fmadd_ps(W2_8, v165, v171);
    const __m256 v173 = _mm256_fmadd_ps(W2_9, v161, v156);
    const __m256 v174 = _mm256_fmadd_ps(W2_10, v166, v173);
    const __m256 v175 = _mm256_mul_ps(W2_11, v174);
    const __m256 v176 = _mm256_add_ps(v172, v175);
    const __m256 v177 = _mm256_sub_ps(v172, v175);
    const __m256 v178 = _mm256_fmadd_ps(W2_12, v155, v148);
    const __m256 v179 = _mm256_fmadd_ps(W2_13, v160, v178);
    const __m256 v180 = _mm256_fmadd_ps(W2_14, v165, v179);
    const __m256 v181 = _mm256_fmadd_ps(W2_15, v161, v156);
    const __m256 v182 = _mm256_fmadd_ps(W2_16, v166, v181);
    const __m256 v183 = _mm256_mul_ps(W2_17, v182);
    const __m256 v184 = _mm256_add_ps(v180, v183);
    const __m256 v185 = _mm256_sub_ps(v180, v183);
    const __m256 v186 = _mm256_fmadd_ps(W2_18, v155, v148);
    const __m256 v187 = _mm256_fmadd_ps(W2_19, v160, v186);
    const __m256 v188 = _mm256_fmadd_ps(W2_20, v165, v187);
    const __m256 v189 = _mm256_fmadd_ps(W2_21, v161, v156);
    const __m256 v190 = _mm256_fmadd_ps(W2_22, v166, v189);
    const __m256 v191 = _mm256_fmadd_ps(W2_23, v190, v188);
    const __m256 v192 = _mm256_fnmadd_ps(W2_23, v190, v188);
    store_first((float *)(y + 64), v169, 2);
    store_first((float *)(y + 144), v176, 2);
    store_first((float *)(y + 224), v184, 2);
    store_first((float *)(y + 304), v191, 2);
    store_first((float *)(y + 384), v192, 2);
    store_first((float *)(y + 464), v185, 2);
    store_first((float *)(y + 544), v177, 2);
    const __m256 v193 = _mm256_add_ps(v137, v63);
    const __m256 v194 = _mm256_sub_ps(v137, v63);
    const __m256 v195 = SWAP(v194);
    const __m256 v196 = _mm256_fnmadd_ps(W0_0, v195, v193);
    const __m256 v197 = _mm256_fmadd_ps(W0_0, v193, v195);
    const __m256 v198 = _mm256_add_ps(v138, v62);
    const __m256 v199 = _mm256_sub_ps(v138, v62);
    const __m256 v200 = SWAP(v199);
    const __m256 v201 = _mm256_fnmadd_ps(W0_1, v200, v198);
    const __m256 v202 = _mm256_fmadd_ps(W0_1, v198, v200);
    const __m256 v203 = _mm256_add_ps(v139, v61);
    const __m256 v204 = _mm256_sub_ps(v139, v61);
    const __m256 v205 = SWAP(v204);
    const __m256 v206 = _mm256_fnmadd_ps(W0_2, v205, v203);
    const __m256 v207 = _mm256_fmadd_ps(W0_2, v203, v205);
    const __m256 v208 = _mm256_fmadd_ps(W0_3, v196, v136);
    const __m256 v209 = _mm256_fmadd_ps(W0_4, v201, v208);
    const __m256 v210 = _mm256_fmadd_ps(W0_5, v206, v209);
    const __m256 v211 = _mm256_fmadd_ps(W0_6, v196, v136);
    const __m256 v212 = _mm256_fmadd_ps(W0_7, v201, v211);
    const __m256 v213 = _mm256_fmadd_ps(W0_8, v206, v212);
    const __m256 v214 = _mm256_fmadd_ps(W0_9, v202, v197);
    const __m256 v215 = _mm256_fmadd_ps(W0_10, v207, v214);
    const __m256 v216 = _mm256_mul_ps(W0_11, v215);
    const __m256 v217 = _mm256_add_ps(v213, v216);
    const __m256 v218 = _mm256_sub_ps(v213, v216);
    const __m256 v219 = _mm256_fmadd_ps(W0_12, v196, v136);
    const __m256 v220 = _mm256_fmadd_ps(W0_13, v201, v219);
    const __m256 v221 = _mm256_fmadd_ps(W0_14, v206, v220);
    const __m256 v222 = _mm256_fmadd_ps(W0_15, v202, v197);
    const __m256 v223 = _mm256_fmadd_ps(W0_16, v207, v222);
    const __m256 v224 = _mm256_mul_ps(W0_17, v223);
    const __m256 v225 = _mm256_add_ps(v221, v224);
    const __m256 v226 = _mm256_sub_ps(v221, v224);
    const __m256 v227 = _mm256_fmadd_ps(W0_18, v196, v136);
    const __m256 v228 = _mm256_fmadd_ps(W0_19, v201, v227);
    const __m256 v229 = _mm256_fmadd_ps(W0_20, v206, v228);
    const __m256 v230 = _mm256_fmadd_ps(W0_21, v202, v197);
    const __m256 v231 = _mm256_fmadd_ps(W0_22, v207, v230);
    const __m256 v232 = _mm256_fmadd_ps(W0_23, v231, v229);
    const __m256 v233 = _mm256_fnmadd_ps(W0_23, v231, v229);
    _mm256_storeu_ps((float *)y, v210);
    _mm256_storeu_ps((float *)(y + 80), v217);
    _mm256_storeu_ps((float *)(y + 160), v225);
    _mm256_storeu_ps((float *)(y + 240), v232);
    _mm256_storeu_ps((float *)(y + 320), v233);
    _mm256_storeu_ps((float *)(y + 400), v226);
    _mm256_storeu_ps((float *)(y + 480), v218);
    const __m256 v234 = _mm256_add_ps(v145, v71);
    const __m256 v235 = _mm256_sub_ps(v145, v71);
    const __m256 v236 = SWAP(v235);
    const __m256 v237 = _mm256_fnmadd_ps(W1_0, v236, v234);
    const __m256 v238 = _mm256_fmadd_ps(W1_0, v234, v236);
    const __m256 v239 = _mm256_add_ps(v146, v70);
    const __m256 v240 = _mm256_sub_ps(v146, v70);
    const __m256 v241 = SWAP(v240);
    const __m256 v242 = _mm256_fnmadd_ps(W1_1, v241, v239);
    const __m256 v243 = _mm256_fmadd_ps(W1_1, v239, v241);
    const __m256 v244 = _mm256_add_ps(v147, v69);
    const __m256 v245 = _mm256_sub_ps(v147, v69);
    const __m256 v246 = SWAP(v245);
    const __m256 v247 = _mm256_fnmadd_ps(W1_2, v246, v244);
    const __m256 v248 = _mm256_fmadd_ps(W1_2, v244, v246);
    const __m256 v249 = _mm256_fmadd_ps(W1_3, v237, v144);
    const __m256 v250 = _mm256_fmadd_ps(W1_4, v242, v249);
    const __m256 v251 = _mm256_fmadd_ps(W1_5, v247, v250);
    const __m256 v252 = _mm256_fmadd_ps(W1_6, v237, v144);
    const __m256 v253 = _mm256_fmadd_ps(W1_7, v242, v252);
    const __m256 v254 = _mm256_fmadd_ps(W1_8, v247, v253);
    const __m256 v255 = _mm256_fmadd_ps(W1_9, v243, v238);
    const __m256 v256 = _mm256_fmadd_ps(W1_10, v248, v255);
    const __m256 v257 = _mm256_mul_ps(W1_11, v256);
    const __m256 v258 = _mm256_add_ps(v254, v257);
    const __m256 v259 = _mm256_sub_ps(v254, v257);
    const __m256 v260 = _mm256_fmadd_ps(W1_12, v237, v144);
    const __m256 v261 = _mm256_fmadd_ps(W1_13, v242, v260);
    const __m256 v262 = _mm256_fmadd_ps(W1_14, v247, v261);
    const __m256 v263 = _mm256_fmadd_ps(W1_15, v243, v238);
    const __m256 v264 = _mm256_fmadd_ps(W1_16, v248, v263);
    const __m256 v265 = _mm256_mul_ps(W1_17, v264);
    const __m256 v266 = _mm256_add_ps(v262, v265);
    const __m256 v267 = _mm256_sub_ps(v262, v265);
    const __m256 v268 = _mm256_fmadd_ps(W1_18, v237, v144);
    const __m256 v269 = _mm256_fmadd_ps(W1_19, v242, v268);
    const __m256 v270 = _mm256_fmadd_ps(W1_20, v247, v269);
    const __m256 v271 = _mm256_fmadd_ps(W1_21, v243, v238);
    const __m256 v272 = _mm256_fmadd_ps(W1_22, v248, v271);
    const __m256 v273 = _mm256_fmadd_ps(W1_23, v272, v270);
    const __m256 v274 = _mm256_fnmadd_ps(W1_23, v272, v270);
    _mm256_storeu_ps((float *)(y + 32), v251);
    _mm256_storeu_ps((float *)(y + 112), v258);
    _mm256_storeu_ps((float *)(y + 192), v266);
    _mm256_storeu_ps((float *)(y + 272), v273);
    _mm256_storeu_ps((float *)(y + 352), v274);
    _mm256_storeu_ps((float *)(y + 432), v267);
    _mm256_storeu_ps((float *)(y + 512), v259);
    return 0;
}
