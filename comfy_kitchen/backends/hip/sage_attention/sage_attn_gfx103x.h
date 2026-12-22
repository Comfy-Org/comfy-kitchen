// SPDX-FileCopyrightText: Copyright (c) 2024 SageAttention team.
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host-side entry points of the RDNA2 SageAttention port, over plain pointers and
// extents (../dlpack_bindings_gfx103x.cpp does the marshalling). Nothing here
// validates; the checks that exist (mask rank, contiguity, tile coverage) live
// in sage_attn_gfx103x.hip next to the launcher.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace sageattn_gfx103x {

// Q/K quantizer scale granularity. Fixes the scale buffer shapes; must match
// MIN_BLK_Q / MIN_BLK_K in sage_attn_gfx103x.hip.
constexpr int64_t kQuantGroupQ = 32;
constexpr int64_t kQuantGroupK = 16;

// Quantize Q and K to int8 with a per-row scale and a per-block scale. The caller
// allocates outputs: q_int8/k_int8 are [B, heads, len, head_dim] int8, q_scale/
// k_scale are [B, heads, groups] float32 with groups = ceil(len / block). On the
// skip_q path q_int8 and q_scale are not written.
struct QuantArgs {
    const void* q;
    const void* k;
    // The per-(b,h,d) K mean the quantizer subtracts before narrowing.
    // The caller computes it over K's sequence axis before the launch.
    const void* key_mean;
    int8_t* q_int8;
    int8_t* k_int8;
    float* q_scale;
    float* k_scale;
    int64_t batch, q_heads, kv_heads, q_len, kv_len, head_dim;
    int64_t q_stride_b, q_stride_n, q_stride_h;
    int64_t k_stride_b, k_stride_n, k_stride_h;
    int64_t q_groups, k_groups;
    double sm_scale;
    // 1 when q/k are bfloat16, 0 for float16.
    int src_bf16;
    // Nonzero leaves Q alone (the attention kernel quantizes it); q_int8 and
    // q_scale are unused.
    int skip_q;
};

// Attention launch args. Operands keep caller layouts; strides in elements. Q
// is either packed (q_is_packed) or an fp16/bf16 source the kernel quantizes
// in place for short KV (has_q_fp).
struct AttnArgs {
    const int8_t* q;
    const int8_t* k;
    const __half* v;
    void* out;
    const float* q_scale;
    const float* k_scale;
    // The fp16/bf16 Q source when has_q_fp, else unused.
    const void* q_fp;
    int64_t batch, q_heads, kv_heads, qo_len, kv_len, head_dim;
    int64_t q_stride_b, q_stride_n, q_stride_h;
    int64_t q_fp_stride_b, q_fp_stride_n, q_fp_stride_h;
    int64_t k_stride_b, k_stride_n, k_stride_h;
    int64_t v_stride_b, v_stride_n, v_stride_h;
    // Output batch / sequence / head strides; layout_is_hnd picks which of the
    // last two is which.
    int64_t o_stride_b, o_stride_seq, o_stride_head;
    int layout_is_hnd;
    int64_t qs_stride_b, qs_stride_h, ks_stride_b, ks_stride_h;
    double sm_scale;
    int causal;
    int q_is_packed;
    int has_q_fp;
    // 1 when q_fp is bfloat16, 0 for float16.
    int q_fp_bf16;
    int out_bf16;

    // Mask. Unused when mode is kNone. Raw masks use the caller's strides;
    // prepared forms are contiguous, which mask_contiguous asserts before the
    // kernel computes row addresses arithmetically. shape/stride are the mask's
    // own, up to rank 4.
    const void* mask;
    int mask_mode, mask_dtype, mask_ndim, mask_contiguous;
    int64_t mask_shape[4];
    int64_t mask_stride[4];
};

void gfx103x_launch_quant_qk(const QuantArgs& a, hipStream_t stream);
void gfx103x_launch_attn(const AttnArgs& a, hipStream_t stream);

}  // namespace sageattn_gfx103x
