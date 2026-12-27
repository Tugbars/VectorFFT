/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* radix8_zcv_mid16_avx2_f32 - a middle stage of ZCP for 16 transforms side by side, of radix 8,
 * in place.
 * Generated file: change the generator, not this file.
 *
 * What it computes
 *   io is a block of the work plane: 8 runs of S bytes side by side become one run. G blocks
 *   follow one another, all under the same twiddles.
 *   16 transforms stand side by side: an element of the work plane is two lines of 64 bytes, each
 *   with the real parts of 8 transforms and then their imaginary parts, in the order 0, 1, 4, 5,
 *   2, 3, 6, 7. All strides and distances are in bytes.
 *   tw holds one record for each column: the vectors c1, t1/c1, c3/c1, t3/c3, sqrt(1/2) c1, c2,
 *   t2/c2, c4, t4, each one number 8 times, where ck + i tk is the twiddle of leg k.
 *   The digits are signed: leg 8 - k stands for the digit -k, and its twiddle is the conjugate of
 *   leg k's. The two are added and subtracted first; the factor ck that this leaves goes into the
 *   fused operations of the next butterfly.
 *   It serves both directions of the transform. For 8 transforms side by side the kernels of one
 *   transform do this stage.
 *
 * Figures, one turn of the loop: 8 transforms
 *   register width         256 bits (ymm): 8 floats in a register, 16 registers
 *   arithmetic             68: 20 add/sub, 2 mul, 46 fused multiply-add, 0 sign flips
 *   shuffles               0
 *   loads / stores         25 / 16
 *   values alive at once   20 at most, in the order written
 *   stack, compiler        not measured for this code
 *
 * Made by
 *   emit_zcp.exe --isa avx2_f32 --kernel radix8_zcv_mid16_avx2_f32
 */
#include <immintrin.h>
#include <stddef.h>
/* The order of the statements decides which operations the core finds ready at one time. GCC's
 * scheduling after the register allocation would change it. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-schedule-insns2")
#endif

void radix8_zcv_mid16_avx2_f32(char *io, const char *tw, size_t S, int G)
{
    char *io4 = io + 4 * S;
    const size_t S3 = 3 * S;
    for (;;) {
        const char *const t0 = tw;
#pragma GCC unroll 1
        for (size_t i = S / 128; i; i--) {
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++, io += 64, io4 += 64) {
            const __m256 v6 = _mm256_loadu_ps((const float *)(io + S3 + 0));
            const __m256 v10 = _mm256_loadu_ps((const float *)(io4 + S + 0));
            const __m256 v33 = _mm256_add_ps(v6, v10);
            const __m256 v7 = _mm256_loadu_ps((const float *)(io + S3 + 32));
            const __m256 v11 = _mm256_loadu_ps((const float *)(io4 + S + 32));
            const __m256 v36 = _mm256_sub_ps(v7, v11);
            const __m256 v2 = _mm256_loadu_ps((const float *)(io + S + 0));
            const __m256 v14 = _mm256_loadu_ps((const float *)(io4 + S3 + 0));
            const __m256 v25 = _mm256_add_ps(v2, v14);
            const __m256 v3 = _mm256_loadu_ps((const float *)(io + S + 32));
            const __m256 v15 = _mm256_loadu_ps((const float *)(io4 + S3 + 32));
            const __m256 v28 = _mm256_sub_ps(v3, v15);
            const __m256 v9 = _mm256_loadu_ps((const float *)(io4 + 32));
            const __m256 v23 = _mm256_loadu_ps((const float *)(tw + 224));
            const __m256 v63 = _mm256_mul_ps(v9, v23);
            const __m256 v19 = _mm256_loadu_ps((const float *)(tw + 96));
            const __m256 v40 = _mm256_fmadd_ps(v19, v33, v36);
            const __m256 v35 = _mm256_sub_ps(v6, v10);
            const __m256 v34 = _mm256_add_ps(v7, v11);
            const __m256 v39 = _mm256_fnmadd_ps(v19, v34, v35);
            const __m256 v27 = _mm256_sub_ps(v2, v14);
            const __m256 v17 = _mm256_loadu_ps((const float *)(tw + 32));
            const __m256 v32 = _mm256_fmadd_ps(v17, v25, v28);
            const __m256 v26 = _mm256_add_ps(v3, v15);
            const __m256 v38 = _mm256_fmadd_ps(v19, v35, v34);
            const __m256 v8 = _mm256_loadu_ps((const float *)(io4 + 0));
            const __m256 v24 = _mm256_loadu_ps((const float *)(tw + 256));
            const __m256 v64 = _mm256_fmadd_ps(v8, v24, v63);
            const __m256 v61 = _mm256_mul_ps(v8, v23);
            const __m256 v29 = _mm256_fnmadd_ps(v17, v28, v25);
            const __m256 v37 = _mm256_fnmadd_ps(v19, v36, v33);
            const __m256 v31 = _mm256_fnmadd_ps(v17, v26, v27);
            const __m256 v30 = _mm256_fmadd_ps(v17, v27, v26);
            const __m256 v18 = _mm256_loadu_ps((const float *)(tw + 64));
            const __m256 v48 = _mm256_fnmadd_ps(v18, v40, v32);
            const __m256 v5 = _mm256_loadu_ps((const float *)(io + 2 * S + 32));
            const __m256 v13 = _mm256_loadu_ps((const float *)(io4 + 2 * S + 32));
            const __m256 v54 = _mm256_add_ps(v5, v13);
            const __m256 v43 = _mm256_fnmadd_ps(v18, v37, v29);
            const __m256 v41 = _mm256_fmadd_ps(v18, v37, v29);
            const __m256 v46 = _mm256_fmadd_ps(v18, v40, v32);
            const __m256 v56 = _mm256_sub_ps(v5, v13);
            const __m256 v42 = _mm256_fmadd_ps(v18, v38, v30);
            const __m256 v47 = _mm256_fnmadd_ps(v18, v39, v31);
            const __m256 v4 = _mm256_loadu_ps((const float *)(io + 2 * S + 0));
            const __m256 v12 = _mm256_loadu_ps((const float *)(io4 + 2 * S + 0));
            const __m256 v55 = _mm256_sub_ps(v4, v12);
            const __m256 v53 = _mm256_add_ps(v4, v12);
            const __m256 v45 = _mm256_fmadd_ps(v18, v39, v31);
            const __m256 v44 = _mm256_fnmadd_ps(v18, v38, v30);
            const __m256 v62 = _mm256_fnmadd_ps(v9, v24, v61);
            const __m256 v0 = _mm256_loadu_ps((const float *)(io + 0));
            const __m256 v67 = _mm256_sub_ps(v62, v0);
            const __m256 v22 = _mm256_loadu_ps((const float *)(tw + 192));
            const __m256 v58 = _mm256_fmadd_ps(v22, v55, v54);
            const __m256 v59 = _mm256_fnmadd_ps(v22, v54, v55);
            const __m256 v65 = _mm256_add_ps(v62, v0);
            const __m256 v57 = _mm256_fnmadd_ps(v22, v56, v53);
            const __m256 v60 = _mm256_fmadd_ps(v22, v53, v56);
            const __m256 v21 = _mm256_loadu_ps((const float *)(tw + 160));
            const __m256 v69 = _mm256_fmadd_ps(v21, v57, v65);
            const __m256 v71 = _mm256_fnmadd_ps(v21, v57, v65);
            const __m256 v49 = _mm256_add_ps(v43, v46);
            const __m256 v1 = _mm256_loadu_ps((const float *)(io + 32));
            const __m256 v66 = _mm256_add_ps(v64, v1);
            const __m256 v68 = _mm256_sub_ps(v64, v1);
            const __m256 v52 = _mm256_add_ps(v44, v45);
            const __m256 v50 = _mm256_sub_ps(v44, v45);
            const __m256 v51 = _mm256_sub_ps(v43, v46);
            const __m256 v16 = _mm256_loadu_ps((const float *)(tw + 0));
            const __m256 v79 = _mm256_fnmadd_ps(v16, v41, v69);
            const __m256 v77 = _mm256_fmadd_ps(v16, v41, v69);
            _mm256_storeu_ps((float *)(io4 + 0), v79);
            const __m256 v74 = _mm256_fnmsub_ps(v21, v59, v68);
            const __m256 v70 = _mm256_fmadd_ps(v21, v58, v66);
            const __m256 v72 = _mm256_fnmadd_ps(v21, v58, v66);
            const __m256 v76 = _mm256_fmsub_ps(v21, v59, v68);
            const __m256 v78 = _mm256_fmadd_ps(v16, v42, v70);
            const __m256 v80 = _mm256_fnmadd_ps(v16, v42, v70);
            const __m256 v20 = _mm256_loadu_ps((const float *)(tw + 128));
            const __m256 v88 = _mm256_fnmadd_ps(v20, v50, v74);
            _mm256_storeu_ps((float *)(io4 + 32), v80);
            const __m256 v75 = _mm256_fnmsub_ps(v21, v60, v67);
            _mm256_storeu_ps((float *)(io + 0), v77);
            _mm256_storeu_ps((float *)(io + 32), v78);
            const __m256 v90 = _mm256_fmadd_ps(v20, v52, v76);
            const __m256 v91 = _mm256_fnmadd_ps(v20, v51, v75);
            _mm256_storeu_ps((float *)(io4 + S + 32), v88);
            const __m256 v84 = _mm256_fmadd_ps(v16, v47, v72);
            const __m256 v92 = _mm256_fnmadd_ps(v20, v52, v76);
            const __m256 v89 = _mm256_fmadd_ps(v20, v51, v75);
            const __m256 v73 = _mm256_fmsub_ps(v21, v60, v67);
            const __m256 v83 = _mm256_fnmadd_ps(v16, v48, v71);
            const __m256 v87 = _mm256_fnmadd_ps(v20, v49, v73);
            _mm256_storeu_ps((float *)(io4 + S + 0), v87);
            const __m256 v81 = _mm256_fmadd_ps(v16, v48, v71);
            _mm256_storeu_ps((float *)(io + S3 + 0), v91);
            _mm256_storeu_ps((float *)(io + S3 + 32), v92);
            const __m256 v86 = _mm256_fmadd_ps(v20, v50, v74);
            _mm256_storeu_ps((float *)(io4 + S3 + 0), v89);
            _mm256_storeu_ps((float *)(io4 + S3 + 32), v90);
            const __m256 v82 = _mm256_fnmadd_ps(v16, v47, v72);
            _mm256_storeu_ps((float *)(io4 + 2 * S + 0), v83);
            _mm256_storeu_ps((float *)(io4 + 2 * S + 32), v84);
            _mm256_storeu_ps((float *)(io + 2 * S + 32), v82);
            const __m256 v85 = _mm256_fmadd_ps(v20, v49, v73);
            _mm256_storeu_ps((float *)(io + 2 * S + 0), v81);
            _mm256_storeu_ps((float *)(io + S + 32), v86);
            _mm256_storeu_ps((float *)(io + S + 0), v85);
        }
        tw += 288;
        }
        if (!--G) return;
        io += 7 * S; io4 += 7 * S; tw = t0;
    }
}
