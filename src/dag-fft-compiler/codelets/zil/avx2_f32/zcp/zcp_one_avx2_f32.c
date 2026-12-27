/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Tuğbars Heptaşkın */
/* zcp_one_avx2_f32 - the constant one of the ZCP kernels. A kernel that has more additions than
 * the ports of the adders can take writes some of them as multiply-adds by one. A compiler
 * that knows the value would turn those back into additions, so it stands in a file of its own.
 * Generated file: change the generator, not this file. */
extern const float zcp_one_avx2_f32[8];
const float zcp_one_avx2_f32[8] __attribute__((aligned(32))) = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
