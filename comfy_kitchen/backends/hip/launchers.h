// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Launchers called from more than one translation unit. They are extern "C", so a
// declaration that drifts from its definition still links and then corrupts the
// call frame; declaring them once where the definition can see it makes the
// compiler check instead.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

extern "C" {

// Fused 3D neighborhood attention over contiguous (B, T, H, W, NH, HD) tensors.
// dtype_code is a DTYPE_TO_CODE value: 1 float16, 2 bfloat16. See ops/na3d.hip.
void launch_na3d_kernel(const void* q, const void* k, const void* v, void* out, int batch,
                        int t_size, int h_size, int w_size, int num_heads, int head_dim, int kt,
                        int kh, int kw, int causal_t, int causal_h, int causal_w, float scale,
                        int dtype_code, hipStream_t stream);

// Window attention of (B, Tq, H, W, NH, HD) queries over (B, Tk, H, W, KVH, HD) key
// planes, n_windows (kh, kw) pairs. See ops/na3d.hip.
void launch_window_attention_kernel(const void* q, const void* k, const void* v, void* out,
                                    int batch, int tq, int tk, int h_size, int w_size,
                                    int num_heads, int kv_heads, int head_dim, const int* kh,
                                    const int* kw, int n_windows, int temporal_window, int clamp,
                                    float scale, int dtype_code, hipStream_t stream);

// BF16 decode attention over a fixed-capacity KV cache. The rows of one KV head
// are a (group, step) grid of query_length = groups * steps rows; `causal` gives
// row (g, s) the slot limit kv_lengths[b] - steps + s + 1. head_dim is 128 or
// 256. out_accum and lse_accum are read only when num_splits > 1. See
// ops/flash_decode.hip.
void launch_flash_decode(const void* q, const void* k, const void* v, const int* kv_lengths,
                         void* out, float* softmax_lse, float* out_accum, float* lse_accum,
                         int batch, int query_length, int steps, int heads, int head_dim,
                         int kv_capacity, int num_splits, bool causal,
                         int64_t q_batch_stride, int64_t q_group_stride, int64_t q_step_stride,
                         int64_t q_head_stride, int64_t k_batch_stride, int64_t k_row_stride,
                         int64_t k_head_stride, int64_t o_batch_stride, int64_t o_group_stride,
                         int64_t o_step_stride, int64_t o_head_stride, hipStream_t stream);

// Folds a verify tree's own rows (mask bit t = row t) into a prefix-only decode
// result; see ops/flash_decode.hip. heads is the query head count.
void launch_flash_decode_tree_merge(
    const void* out, const float* lse, const void* q, const void* k, const void* v, const int* mask,
    void* merged, int batch, int rows, int heads, int kv_heads, int64_t q_batch_stride,
    int64_t q_head_stride, int64_t q_row_stride, int64_t k_batch_stride, int64_t k_head_stride,
    int64_t k_row_stride, int64_t v_batch_stride, int64_t v_head_stride, int64_t v_row_stride,
    int64_t o_batch_stride, int64_t o_row_stride, int64_t m_batch_stride, int64_t m_row_stride,
    hipStream_t stream);

// Exact BF16 attention for 128- and 256-wide heads on gfx11 WMMA; see
// ops/bf16_attention.hip. q/k/v are [B, H(k), L, head_dim] with unit channel stride and
// every other stride a multiple of 8 elements; out is token-major,
// out[b, l, h * head_dim + c]. heads % kv_heads == 0. Returns 0 on launch, -1 off gfx11,
// -2 for an unsupported grid, -3 for an unsupported head width.
int launch_bf16_attention(const void* q, const void* k, const void* v, void* out, int head_dim,
                          int batch, int heads, int kv_heads, int q_len, int kv_len,
                          int64_t q_batch_stride, int64_t q_head_stride, int64_t q_row_stride,
                          int64_t k_batch_stride, int64_t k_head_stride, int64_t k_row_stride,
                          int64_t v_batch_stride, int64_t v_head_stride, int64_t v_row_stride,
                          int64_t o_batch_stride, int64_t o_row_stride, float scale,
                          hipStream_t stream);
// Queries per workgroup for a head width (0 when unsupported): the host's offset checks.
int bf16_attention_block_rows(int head_dim);
// Copy [1, H, L, 128] token-major to contiguous; row_stride is in BF16 elements.
void launch_pack_bf16_heads(const void* src, void* dst, int heads, int length,
                            int64_t row_stride, hipStream_t stream);

// ldc is c's row stride, so a caller writing an N-column slice of a wider output
// passes that output's width; a whole GEMM passes N.
void launch_int8_gemm_kernel(const void* a, const void* b, void* c, const void* scale_a,
                             const void* scale_b, int scale_b_stride, const void* bias,
                             int bias_code, int M, int N, int K, int ldc, int out_code,
                             hipStream_t stream);

// Up to three row-major [n[s], K] int8 weights against one quantized activation,
// one launch (gfx1151 dual-M kernel). swiglu = 0: c is [M, sum n] with weight s in
// its own column range. swiglu = 1: two weights of equal n, c is [M, n] =
// silu(a W_0^T) * (a W_1^T). scale_b[s] is weight s's per-channel float32 scale.
// Returns false, launching nothing, where the kernel does not serve the shape.
bool launch_int8_gemm_multi_kernel(const void* a, const void* const* b,
                                   const void* const* scale_b, const int* n, int segments,
                                   int swiglu, void* c, const void* scale_a, int M, int K,
                                   int out_code, hipStream_t stream);

// A is physically [M_tile, K_tile, 128, 128]; B is row-major, or when
// b_tiled is set, [N/256, K/64, 256, 64] (bf16 output, per-channel scale, no bias).
void launch_int8_gemm_a_tiled128_kernel(
    const void* a, const void* b, void* c, const void* scale_a,
    const void* scale_b, int scale_b_stride, const void* bias,
    int bias_code, int M, int N, int K, int ldc, int out_code,
    int b_tiled, hipStream_t stream);

// Exact BF16 RMSNorm followed by gate multiplication and residual add.
void launch_rms_gated_residual_bf16_kernel(
    const void* activation, const void* norm_weight, const void* residual,
    const void* gate, void* output, int rows, int width, float eps,
    hipStream_t stream);

// scale_code is a DTYPE_TO_CODE value: 0 float32, 5 e4m3 (passed as raw bytes).
// codebook is 16 floats, or null for the uniform levels. bits is 4 or 6.
void launch_dequant_int4_grouped_to_int8_kernel(const void* qw, const void* s_rel, int scale_code,
                                                const void* codebook, void* out, int64_t n,
                                                int64_t k, int group_size, int bits,
                                                hipStream_t stream);

// weight is the raw [N, K] weight, in_dtype_code 1 float16 or 2 bfloat16. bits 4 takes
// the 16-entry codebook at g 16, bits 6 uniform levels at g 16/32/64. s_rel is written
// as raw e4m3 bytes; seed is ignored unless stochastic is set.
void launch_quantize_wxa8_convrot_fused_kernel(const void* weight, const void* codebook,
                                               void* packed, void* s_rel, void* s_channel,
                                               int64_t n, int64_t k, int bits, int g,
                                               int in_dtype_code, bool stochastic, uint64_t seed,
                                               hipStream_t stream);

// Staged 4-bit requantize of an already rotated [N, K] weight, in_dtype_code 0 float32,
// 1 float16 or 2 bfloat16. Throws when the K/16 group scales do not fit in LDS.
void launch_quantize_w4a8_convrot_kernel(const void* rotated, const void* codebook, void* packed,
                                         void* s_rel, void* s_channel, int64_t n, int64_t k,
                                         int in_dtype_code, bool stochastic, uint64_t seed,
                                         hipStream_t stream);

// Widest K the fused requantize can take at this group size on the current device,
// 0 if unknown.
int wxa8_requant_max_k_kernel(int group_size);

void launch_w4a8_int8_gemm_chunked_kernel(const void* xq, const void* qw, const void* s_rel,
                                          int scale_code, const void* codebook,
                                          const void* s_channel, const void* xs, const void* bias,
                                          int bias_code, void* workspace, void* out, int M, int N,
                                          int K, int group_size, int chunk_cols, int bits,
                                          int out_code, hipStream_t stream);

// Sol-Attn sparse attention -- see sage_attention/sol_attn.hip. The whole pipeline
// runs over one caller-allocated workspace whose carve-up sol_attn_plan reports.
extern const char* const sol_attn_plan_names[];  // null-terminated
int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok, int64_t* out,
                  int cap);
void sol_producer_begin(void* workspace, int batch, int seq_len, int num_heads, int n_tok,
                        hipStream_t stream);
void sol_producer_chunk(void* workspace, const void* qkv, const void* fab, const void* qw,
                        const void* kw, const void* kmean, const void* vscale, const void* blen,
                        float rope_eps, int rot_dim, bool split_half, int t0, int M, int batch,
                        int seq_len, int num_heads, int n_tok, hipStream_t stream, void* staging);
void sol_attn_reorder(void* workspace, const void* staging, const void* order, const void* kmean,
                      const void* vscale, int batch, int seq_len, int num_heads, hipStream_t stream,
                      const void* vfac, int vfac_rows);
void sol_group_features(const void* staging, const void* dir8, const void* dsc, const void* doff,
                        void* feat, int batch, int seq_len, int num_heads, int b0, int nblocks,
                        hipStream_t stream);
// Its row-order planner - see sage_attention/sol_key_order.hip.
// Raw (B, T, H, D) rows -> int8 [BH, count, D] sampled basis rows, quantized per row.
void sol_key_sample_quant(const void* x, int elem, int64_t sB, int64_t sT, int64_t sH, int h,
                          int start, int step, int count, int bh, int head_dim, void* out,
                          hipStream_t stream);
// Raw (B, T, H, D) keys -> grouping features [BH, r1, 16] int8, rows [0, n) of the window.
void sol_key_features(const void* k, int elem, int64_t sB, int64_t sT, int64_t sH, int h,
                      int start, int n, int r1, const void* dir8, const void* dsc, int bh,
                      int head_dim, void* feat, hipStream_t stream);

void sol_key_basis(const void* q8, int64_t q_head, int64_t q_row, int nq, const void* k8,
                   int64_t k_head, int64_t k_row, int nk, const void* kmean, int bh, int head_dim,
                   void* scratch, void* dir8, void* dsc, void* doff, hipStream_t stream);
void sol_group_top(const void* feat, const void* src, void* dst, void* scratch, int bh, int n,
                   int size, int total, int levels, hipStream_t stream);
void sol_group_leaves(const void* feat, const void* perm, void* order, int bh, int n, int size,
                      int total, int T, int start, hipStream_t stream);
void launch_sol_attn_core(void* workspace, void* out, const void* vscale, void* kmean_next,
                          void* vamax_out, const void* blen, int tail, int batch, int seq_len,
                          int num_heads, float tau, float scale, int sink_start, int sink_end,
                          int sink_q_start, int sink_q_end, int n_tok, hipStream_t stream,
                          const void* order, int topk_count);
void launch_sol_attn(const void* q, const void* k, const void* v, void* out, void* workspace,
                     int batch, int seq_len, int key_len, int num_heads, int head_dim, int elem,
                     float tau, float scale,
                     const void* key_bias, const void* blen, int tail, int route,
                     int sink_start, int sink_end, int sink_q_start, int sink_q_end, int q_offset,
                     int64_t qs_b,
                     int64_t qs_t, int64_t qs_h, int64_t ks_b, int64_t ks_t, int64_t ks_h,
                     int64_t vs_b, int64_t vs_t, int64_t vs_h, int n_tok, hipStream_t stream,
                     const void* order, int topk_count);
void launch_vsa2_router(const void* q, const void* k, const void* rows, const void* order,
                        const void* start, const void* live, void* means, void* scores, int B,
                        int T, int H, int prefix_rows, int NV, float scale_log2, int elem,
                        hipStream_t stream);

}  // extern "C"
