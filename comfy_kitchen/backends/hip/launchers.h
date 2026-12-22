// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Launchers called from more than one translation unit. They are extern "C", so a
// declaration that drifts from its definition still links and then corrupts the
// call frame; declaring them once where the definition can see it makes the
// compiler check instead.
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

// True when the device is an APU rather than a discrete board. Part of the
// small-iGPU gate so that a discrete board of the same architecture stays on
// the upstream schedules.
inline bool comfy_is_integrated(int device) {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return false;
    int v = cache[device].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        v = (hipGetDeviceProperties(&prop, device) == hipSuccess && prop.integrated != 0)
                ? 1
                : 2;
        cache[device].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

inline bool comfy_is_integrated() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    return comfy_is_integrated(dev);
}

// True on the small RDNA3 integrated GPU (gfx1103) that carries the small-iGPU
// kernel tuning. dGPUs keep the upstream defaults: several block-size and
// dispatch choices tuned for a small integrated GPU are a regression on larger
// discrete parts. Host-safe (no device intrinsics), so both the .hip kernels
// and the dlpack bindings can consult it.
//
// Resolved for the given device ordinal and cached per ordinal, not once per
// process against device 0 and not against the *current* device: a box with
// both an iGPU and a dGPU sees two architectures, and the kernels run on the
// stream of the tensor's device, so the gate must answer for that tensor's
// device rather than whichever is current. The query stays off the hot path the
// same way device_wgp_count keeps its own.
inline bool comfy_small_igpu(int device) {
    constexpr int kMaxDevices = 16;
    // 0 unknown, 1 yes, 2 no. Racing threads write the same value and nothing
    // else is published through the cache, so relaxed.
    static std::atomic<int> cache[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return false;
    int v = cache[device].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        // gfx1103 ships only as an APU, but the integrated test keeps a
        // hypothetical discrete gfx1103 board on the upstream schedules.
        v = (hipGetDeviceProperties(&prop, device) == hipSuccess &&
             prop.integrated != 0 &&
             std::strstr(prop.gcnArchName, "gfx1103") != nullptr)
                ? 1
                : 2;
        cache[device].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// Current-device overload for the kernel-TU envelopes (hadamard, GEMM, rope,
// quant), which run on the device a launch stream was set current for. The
// bindings that can name the operand's device call the explicit-ordinal form.
inline bool comfy_small_igpu() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    return comfy_small_igpu(dev);
}

// True on RDNA3 (gfx11xx), as a FAMILY rather than one SKU.
//
// Same runtime query and the same per-ordinal cache as comfy_small_igpu above,
// and for the same reason: CMAKE_HIP_ARCHITECTURES compiles every device pass, so
// __gfx1100__ and friends exist only inside a device pass and a host launcher
// cannot see them. A gate written as `#if defined(COMFY_MMA_GFX11)` around host
// code therefore evaluates FALSE in the host pass on every architecture -- the
// branch is dead and the #else is what ships.
//
// The family rather than one SKU because what a tile table reads off the
// architecture is the WGP resource shape (SIMDs, VGPRs, LDS), which is a property
// of RDNA3. Resolved for the launching device, because a box can hold an iGPU
// and a dGPU at once.
inline bool comfy_gfx11(int device) {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return false;
    int v = cache[device].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        // "gfx11" matches gfx1100 through gfx1103 and gfx1150 through gfx1153,
        // and nothing else: gfx12 is spelled gfx12, and RDNA2 is gfx10, so
        // neither contains the substring.
        v = (hipGetDeviceProperties(&prop, device) == hipSuccess &&
             std::strstr(prop.gcnArchName, "gfx11") != nullptr)
                ? 1
                : 2;
        cache[device].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// Current-device overload, for the launchers that only see the stream's device.
inline bool comfy_gfx11() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    return comfy_gfx11(dev);
}

// True on RDNA2 (gfx103x), which has no matrix cores. The int8 and int4 GEMMs
// use VALU v_dot4_i32_i8 / v_dot8_i32_i4 instead of WMMA on these devices; fp16
// and bf16 have no VALU dot on RDNA2 and fall back to torch.
// Runtime check: CMAKE_HIP_ARCHITECTURES compiles for all targets, so the
// host code never sees __GFX10__; we must query the device at runtime.
inline bool comfy_is_gfx10(int device) {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    if (device < 0 || device >= kMaxDevices) return false;
    int v = cache[device].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            v = 2;
        } else {
            const char* n = prop.gcnArchName;
            v = (std::strstr(n, "gfx1030") || std::strstr(n, "gfx1031") ||
                 std::strstr(n, "gfx1032") || std::strstr(n, "gfx1033") ||
                 std::strstr(n, "gfx1034") || std::strstr(n, "gfx1035") ||
                 std::strstr(n, "gfx1036"))
                    ? 1
                    : 2;
        }
        cache[device].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

inline bool comfy_is_gfx10() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    return comfy_is_gfx10(dev);
}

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
                         int kv_capacity, int num_splits, bool causal, int window,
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

// FP16/BF16 WMMA GEMMs over A[M,K] @ B[N,K]^T. Returns false when the shape is
// declined and the caller must serve it (torch fallback). bias/rscale/resid are
// fp16. See ops/gemm_fp16.hip.
bool launch_fp16_gemm_kernel(const void* a, const void* b, void* d, const void* bias,
                             const void* rscale, const void* resid, int M, int N, int K,
                             hipStream_t stream);
bool launch_bf16_gemm_kernel(const void* a, const void* b, void* d, const void* bias,
                             const void* rscale, const void* resid, int M, int N, int K,
                             hipStream_t stream);

// ldc is c's row stride, so a caller writing an N-column slice of a wider output
// passes that output's width; a whole GEMM passes N.
void launch_int8_gemm_kernel(const void* a, const void* b, void* c, const void* scale_a,
                             const void* scale_b, int scale_b_stride, const void* bias,
                             int bias_code, int M, int N, int K, int ldc, int out_code,
                             hipStream_t stream);
// Same shape as launch_int8_gemm_kernel, but a and b are signed int4 packed two
// per byte (low nibble = even k), so a row is K / 2 bytes wide and K must be a
// multiple of 32. gfx10 only: other targets get a trapping stub and the binding
// refuses before reaching it.
void launch_int4_gemm_kernel(const void* a, const void* b, void* c, const void* scale_a,
                             const void* scale_b, int scale_b_stride, const void* bias,
                             int bias_code, int M, int N, int K, int ldc, int out_code,
                             hipStream_t stream);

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

// NVFP4: E2M1 packed two per byte (high nibble = even column) with one e4m3
// block scale per 16 columns in cuBLAS blocked layout. See ops/nvfp4.hip and
// nvfp4_utils.h for the codec and the layout.
//
// x is fp16/bf16/fp32 (in_dtype_code 0/1/2) over (rows, cols); out is rows x
// cols/2 uint8 and block_scales is raw e4m3 bytes over
// (RoundUp(rows,128), RoundUp(cols/16,4)). orig_rows/orig_cols are the input's
// own extents, which differ from rows/cols only when the caller padded to 16x16.
void launch_quantize_nvfp4_kernel(const void* x, const void* global_scale, void* out,
                                  void* block_scales, int rows, int cols, int orig_rows,
                                  int orig_cols, int input_dtype_code, bool hi_first,
                                  hipStream_t stream);

// The inverse: in is rows x cols/2 uint8, block_scales the same blocked e4m3
// buffer, out is rows x cols in output_dtype_code 0/1/2.
void launch_dequantize_nvfp4_kernel(const void* in, const void* global_scale,
                                    const void* block_scales, void* out, int64_t rows,
                                    int64_t cols, int output_dtype_code, bool hi_first,
                                    hipStream_t stream);

// out[M, N] = (a[M, K] @ b[N, K]^T) with each operand's block scales folded in,
// scaled by tsa[0] * tsb[0] and offset by bias[col]. K must be a multiple of 32.
void launch_scaled_mm_nvfp4_kernel(const void* a, const void* b, void* c, const void* sa,
                                   const void* sb, const void* tsa, const void* tsb,
                                   const void* bias, int bias_code, int M, int N, int K,
                                   int ldc, int out_code, hipStream_t stream);

// V unquantized and transposed to the packed [B*H*D, padded_N] layout the direct
// short-key kernel reads. Defined in sage_attention/quant_v_int8.hip.
void launch_sage_transpose_v(const void* v, void* out, int B, int H, int N, int D, int padded_N,
                             int64_t stride_b, int64_t stride_h, int64_t stride_n,
                             int input_dtype_code, hipStream_t stream);

// Direct fp16/bf16 attention (no int8 quantization) for short keys, mirroring
// the reference library's use_direct path. v is the fp16-transposed buffer.
void launch_sage_direct_attn(const void* q, const void* k, const void* v, void* o,
                             int64_t q_stride_b, int64_t q_stride_h, int64_t q_stride_n,
                             int64_t k_stride_b, int64_t k_stride_h, int64_t k_stride_n,
                             int64_t v_stride_b, int64_t v_stride_h, int64_t v_stride_d,
                             int64_t o_stride_b, int64_t o_stride_h, int64_t o_stride_n,
                             int batch, int qo_len, int kv_len, int num_qo_heads,
                             int num_kv_heads, int head_dim, float sm_scale, int dtype_code,
                             hipStream_t stream);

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
