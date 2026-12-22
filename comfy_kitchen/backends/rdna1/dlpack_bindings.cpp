// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include "launchers.h"
#include "sol_attn_widths.h"

// The Sol-Attn entries at the other head widths: CMake builds the Sol-Attn sources once per width and
// writes the list, SOL_WIDTHS(X, name) = X(64, name) ..., to sol_attn_widths.h.
extern "C" {
#define SOL_DECLARE(hd, name) decltype(name) name##_hd##hd;
SOL_WIDTHS(SOL_DECLARE, sol_attn_plan)
SOL_WIDTHS(SOL_DECLARE, sol_producer_begin)
SOL_WIDTHS(SOL_DECLARE, sol_producer_chunk)
SOL_WIDTHS(SOL_DECLARE, sol_attn_reorder)
SOL_WIDTHS(SOL_DECLARE, sol_group_features)
SOL_WIDTHS(SOL_DECLARE, launch_sol_attn_core)
SOL_WIDTHS(SOL_DECLARE, launch_sol_attn)
#undef SOL_DECLARE
}
#include "sage_attention/dense_mask.h"

namespace nb = nanobind;

// Maps a DLPack dtype onto comfy_kitchen.backends.eager.quantization.DTYPE_TO_CODE:
// 0=float32, 1=float16, 2=bfloat16, 3=uint8, 4=int8.
//
// The fp8 codes (5=e4m3, 6=e5m2) are never produced here. DLPack gives e4m3 and
// e5m2 their own dtype codes (10 and 12), which nanobind's dtype_code does not
// name, so an fp8 tensor would land in the -1 branch. The Python layer therefore
// hands fp8 across as uint8 and passes the fp8 code alongside it as an int.
int map_dtype_to_code(const nb::dlpack::dtype& dtype) {
    if (dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Float)) {
        if (dtype.bits == 32) return 0;
        if (dtype.bits == 16) return 1;
    } else if (dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bfloat) && dtype.bits == 16) {
        return 2;
    } else if (dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::UInt) && dtype.bits == 8) {
        return 3;
    } else if (dtype.code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) && dtype.bits == 8) {
        return 4;
    }
    return -1;
}

extern "C" {
void launch_quantize_per_tensor_fp8_kernel(const void*, const void*, void*, int64_t, int, int,
                                           hipStream_t);
void launch_dequantize_per_tensor_fp8_kernel(const void*, const void*, void*, int64_t, int, int,
                                             hipStream_t);
void launch_dequantize_nvfp4_kernel(const void*, const void*, const void*, void*, int64_t, int64_t,
                                    int, bool, hipStream_t);
void launch_dequantize_mxfp8_kernel(const void*, const void*, void*, int64_t, int64_t, int,
                                    hipStream_t);
void launch_stochastic_round_fp8_kernel(void*, const void*, int64_t, int, int, int, hipStream_t);

void launch_scaled_mm_fp8_kernel(const void*, const void*, void*, const void*, const void*,
                                 const void*, int, int, int, int, int, hipStream_t);
void launch_convrot_w4a4_gemm_kernel(const void*, const void*, void*, const void*, const void*,
                                     const void*, int, int, int, int, int, hipStream_t);
bool launch_fp16_gemm_kernel(const void*, const void*, void*, const void*, const void*,
                             const void*, int, int, int, hipStream_t);
bool launch_fp16_packed_linear_kernel(const void*, int, const void*, const void*, void*, void*,
                                      void*, const void*, int, void*, int, int, int, int,
                                      hipStream_t);
bool launch_q4_k_packed_linear_kernel(const void*, int, const void*, const void*, void*, void*,
                                      void*, void*, void*, void*, void*, const void*, int, void*,
                                      int, int, int, int, hipStream_t);
bool launch_q8_0_packed_linear_kernel(const void*, int, const void*, const void*, void*, void*,
                                      void*, void*, void*, const void*, int, void*, int, int, int,
                                      int, hipStream_t);
bool launch_int8_convrot_packed_linear_kernel(const void*, int, int, const void*, float,
                                              const void*, const void*, int, const void*, int,
                                              void*, void*, void*, void*, int, int, int, int,
                                              hipStream_t);
bool launch_fp16_conv3d_kernel(const void*, const void*, const void*, const void*, void*, int, int,
                               int, int, int, int, int, int, int, int, int, int, int, int, int,
                               int, int, int, int, int, int, int, int, int, int, const void*, int,
                               bool, hipStream_t);
bool launch_fp16_conv3d_phase_kernel(const void*, const void*, const void*, void*, int, int, int,
                                     int, int, int, int, int, int, int, int, int, int, int, int,
                                     int, int, int, int, int, int, int, int, int, const void*,
                                     int, hipStream_t);
void launch_transpose_cast_kernel(const void*, int, void*, int, int, int, int, int, const void*,
                                  hipStream_t);
void launch_packed_acc_scale_kernel(const void*, int, int64_t, const void*, int, int64_t, void*,
                                    void*, float, bool, hipStream_t);
bool launch_direct_conv3d_kernel(const void*, const void*, const void*, void*, int, int, int, int,
                                 int, int, int, int, int, int, int, int, int, int, int, int, int,
                                 int, int, int, int, int, hipStream_t);
bool launch_fp16_winograd_conv_kernel(const void*, const void*, int, const void*, void*, int, void*,
                                      int, int, int, int, int, int, int, int, int, int, int, int,
                                      int, int, int, const void*, hipStream_t);
void launch_depthwise_conv3d_kernel(const void*, int, const void*, int, const void*, int, void*,
                                    int, int, int, int, int, int, int, int, int, int, int, int,
                                    int, int, int, int, int, int, int, int, int, bool,
                                    hipStream_t);

void launch_quantize_int8_rowwise_kernel(const void*, int, void*, void*, int, int, hipStream_t);
void launch_quantize_int8_convrot_kernel(const void*, int, void*, void*, void*, void*, int, int,
                                         int, int, const void*, float, hipStream_t);
void launch_quantize_int8_tensorwise_kernel(const void*, int, void*, void*, void*, int64_t,
                                            hipStream_t);
void launch_dequantize_int8_simple_kernel(const void*, const void*, void*, int64_t, int64_t, int,
                                          int, hipStream_t);
void launch_dequantize_int8_convrot_weight_kernel(const void*, const void*, void*, int, int, int,
                                                  int, int, hipStream_t);
void launch_convrot_quant_int4_kernel(const void*, int, void*, void*, int, int, int, hipStream_t);
void launch_unpack_int4_kernel(const void*, void*, int64_t, hipStream_t);
int convrot_max_k_host(int);
int convrot_int8_needs_spill_host(int, int, int);

void launch_quantize_wxa8_convrot_fused_kernel(const void*, const void*, void*, void*, void*,
                                               int64_t, int64_t, int, int, int, bool, uint64_t,
                                               hipStream_t);
bool launch_w4a8_codebook_gemv_kernel(const void* xq, const void* qw, const void* s_rel,
                                      const void* codebook, const void* s_channel, const void* xs,
                                      const void* bias, int bias_code, void* out, int out_code,
                                      int M, int N, int K, int group_size, int bits,
                                      hipStream_t stream);
int wxa8_requant_max_k_kernel(int);
void launch_na3d_kernel(const void*, const void*, const void*, void*, int, int, int, int, int, int,
                        int, int, int, int, int, int, float, int, hipStream_t);

void launch_sage_quant_qk_int8(const void*, void*, void*, const void*, void*, void*, void*, int,
                               int, int, int, int, int, int, int, int64_t, int64_t, int64_t,
                               int64_t, int64_t, int64_t, int, int, hipStream_t,
                               const SageDenseMask16*);
void launch_sage_quant_v_int8(const void*, void*, void*, int, int, int, int, int, int64_t, int64_t,
                              int64_t, int, hipStream_t);
void launch_sage_prepare_key_mask(const void*, float*, int, int, int, int64_t, int64_t,
                                  int64_t, int, int, hipStream_t);
void launch_sage_prepare_dense_mask(const void*, void*, int, int, int, int, int64_t, int64_t,
                                    int64_t, int64_t, int, int, hipStream_t);
void launch_sage_int8_attn(const void*, const void*, const void*, void*, const void*, const void*,
                           const void*, const void*, int64_t, int64_t, int64_t, int64_t, int, int,
                           int, int, int, int, int, int, int, int, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           float, int, hipStream_t);
void launch_sage_f16_attn(const void*, const void*, const void*, void*, const void*, const void*,
                          const void*, const void*, int, int, int, int, int, int, int, int,
                          int64_t, int64_t, int64_t, float, hipStream_t);
void launch_sage_int8_block_sparse_attn(const void*, const void*, const void*, void*, const void*,
                                        const void*, const void*, const void*, int, int, int, int,
                                        int, int, int, int, int, int, int64_t, int64_t, int64_t,
                                        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                        int64_t, float, int, hipStream_t);

void launch_adaln_kernel(const void*, const void*, const void*, void*, int, int, int, int, float,
                         int, int, int, bool, hipStream_t);
void launch_group_norm_silu_pad3d(const void*, const void*, const void*, void*, void*, int, int,
                                  int, int, int, int, float, int, int, int, int, int, bool, bool,
                                  int, hipStream_t);
void launch_gemv_awq_kernel(const void*, const void*, const void*, const void*, const void*, void*,
                            int, int, int, int, int, int, int, int, hipStream_t);
void launch_svdquant_lora_down_kernel(const void*, const void*, void*, int, int, int, int, int,
                                      hipStream_t);
void launch_svdquant_quant_kernel(const void*, const void*, void*, void*, int, int, int, int, int,
                                  bool, hipStream_t);
void launch_svdquant_gemm_kernel(const void*, const void*, void*, const void*, const void*,
                                 const void*, const void*, const void*, int, int, int, int, int,
                                 int, int, int, int, int, bool, hipStream_t);
void launch_apply_rope_kernel(const void*, const void*, const void*, void*, void*, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int, int, bool, hipStream_t);
void launch_rms_rope_kernel(const void*, const void*, const void*, const void*, const void*, void*,
                            void*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, int,
                            int, float, bool, hipStream_t);
void launch_flash_attn(const void*, const void*, const void*, const void*, int, const int*, void*,
                       float*, float*, int, int, int, int, int, int, int, int, const int64_t*,
                       float, bool, hipStream_t);
}

static void check_hip_launch() {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("HIP kernel launch failed: ") + hipGetErrorString(err));
    }
}

using OptArray = std::optional<nb::ndarray<>>;

static const void* opt_data(const OptArray& t) {
    return t.has_value() ? t->data() : nullptr;
}

static int opt_code(const OptArray& t) {
    return t.has_value() ? map_dtype_to_code(t->dtype()) : 0;
}

// _C is importable, so these entry points cannot assume the Python layer put them
// together. The kernels dereference scale[0] and index up to numel off raw
// pointers, so a caller-supplied count larger than the tensor, or a scale of the
// wrong dtype, is an out-of-bounds device access rather than an exception.
// The epilogues cast the scales to raw float32 and index scale_a[row] up to M and
// scale_b[col * stride] up to N, so a short or wrongly-typed scale is an
// out-of-bounds device read rather than an exception.
static void require_scale_len(const nb::ndarray<>& s, size_t need, const char* fn,
                              const char* name) {
    if (map_dtype_to_code(s.dtype()) != 0) {
        throw std::runtime_error(std::string(fn) + ": " + name + " must be float32");
    }
    if (s.size() < need) {
        throw std::runtime_error(std::string(fn) + ": " + name + " has " +
                                 std::to_string(s.size()) + " elements, needs at least " +
                                 std::to_string(need));
    }
}

static void require_scale(const nb::ndarray<>& scale, const char* fn) {
    require_scale_len(scale, 1, fn, "scale");
}

// Every kernel takes raw pointers plus caller-supplied extents and indexes up to
// those extents with no bounds of its own, so a tensor smaller than the extents it
// is launched with is an out-of-bounds device access. _C is importable, so these
// are checked here rather than trusted from the Python layer.
static void require_len(const nb::ndarray<>& t, int64_t need, const char* fn, const char* name) {
    if (need < 0 || t.size() < static_cast<size_t>(need)) {
        throw std::runtime_error(std::string(fn) + ": " + name + " has " +
                                 std::to_string(t.size()) + " elements, needs at least " +
                                 std::to_string(need));
    }
}

// lo..hi are DTYPE_TO_CODE values: 0..2 float32/16/bfloat16, 3 uint8, 4 int8.
static void require_dtype(const nb::ndarray<>& t, int lo, int hi, const char* fn,
                          const char* name) {
    const int code = map_dtype_to_code(t.dtype());
    if (code < lo || code > hi) {
        throw std::runtime_error(std::string(fn) + ": " + name + " has an unsupported dtype");
    }
}

// Kernels that synthesize strides from extents instead of reading tensor strides
// require packed row-major operands, including views passed directly to _C.
static void require_packed_contiguous(const nb::ndarray<>& t, const char* fn, const char* name) {
    int64_t expected = 1;
    for (int axis = static_cast<int>(t.ndim()) - 1; axis >= 0; --axis) {
        if (t.shape(axis) != 1 && t.stride(axis) != expected) {
            throw std::runtime_error(std::string(fn) + ": " + name +
                                     " must be contiguous in the packed layout");
        }
        expected *= static_cast<int64_t>(t.shape(axis));
    }
}

// Mirrors kSvdGroup in ops/svdquant_w4a4.hip: one scale per 64-element group.
constexpr int kSvdGroup = 64;

static void require_positive(int v, const char* fn, const char* name) {
    if (v <= 0) {
        throw std::runtime_error(std::string(fn) + ": " + name + " must be positive, got " +
                                 std::to_string(v));
    }
}

// A negative extent survives require_len whenever it is multiplied by another
// negative one (M*K stays positive), then reaches a launcher where it becomes an
// enormous unsigned grid. Reject each extent on its own before any product.
static void require_nonneg(int v, const char* fn, const char* name) {
    if (v < 0) {
        throw std::runtime_error(std::string(fn) + ": " + name + " must be non-negative, got " +
                                 std::to_string(v));
    }
}

// The fp16 GEMMs take K as a row length in bytes, 2 * K as an int.
static void require_fp16_k(int k, const char* fn) {
    if (k > INT_MAX / 2) {
        throw std::runtime_error(std::string(fn) + ": K=" + std::to_string(k) +
                                 " is too large for an fp16 row");
    }
}

// The GEMM launchers pick the output element width from out_code, independently
// of c's own dtype, and write c at that width. A wider out_code than c's dtype
// overruns the allocation, so the two have to name the same type.
static void require_out_matches(const nb::ndarray<>& c, int out_code, const char* fn) {
    if (out_code != map_dtype_to_code(c.dtype())) {
        throw std::runtime_error(std::string(fn) + ": out_code does not match the output dtype");
    }
}

// The epilogues also index bias[col] up to N, decoded with bias_code.
static void require_bias(const OptArray& bias, int n, const char* fn) {
    if (!bias.has_value()) return;
    const int code = map_dtype_to_code(bias->dtype());
    if (code < 0 || code > 2) {
        throw std::runtime_error(std::string(fn) + ": bias must be float32/float16/bfloat16");
    }
    if (bias->size() < static_cast<size_t>(n)) {
        throw std::runtime_error(std::string(fn) + ": bias has " + std::to_string(bias->size()) +
                                 " elements, needs at least " + std::to_string(n));
    }
}

static void require_numel(int64_t numel, const nb::ndarray<>& t, const char* fn, const char* name) {
    if (numel < 0 || static_cast<size_t>(numel) > t.size()) {
        throw std::runtime_error(std::string(fn) + ": numel=" + std::to_string(numel) +
                                 " exceeds " + name + " (" + std::to_string(t.size()) +
                                 " elements)");
    }
}

// fp8 crosses as uint8 (see map_dtype_to_code), so the fp8 side is checked as a
// code and the float side against the tensor's own dtype.
static void require_code(int code, int lo, int hi, const char* fn, const char* name) {
    if (code < lo || code > hi) {
        throw std::runtime_error(std::string(fn) + ": unsupported " + name + " code " +
                                 std::to_string(code));
    }
}

void quantize_per_tensor_fp8(nb::ndarray<> input, nb::ndarray<> scale, nb::ndarray<> output,
                             int input_dtype_code, int output_dtype_code, int64_t numel,
                             uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_per_tensor_fp8";
    require_code(input_dtype_code, 0, 2, kFn, "input dtype");
    require_code(output_dtype_code, 5, 6, kFn, "output dtype");
    if (map_dtype_to_code(input.dtype()) != input_dtype_code) {
        throw std::runtime_error(std::string(kFn) + ": input dtype does not match its code");
    }
    // fp8 crosses as uint8; the output buffer must be that storage (as in scaled_mm_fp8).
    require_dtype(output, 3, 3, kFn, "output");
    require_scale(scale, kFn);
    require_numel(numel, input, kFn, "input");
    require_numel(numel, output, kFn, "output");

    launch_quantize_per_tensor_fp8_kernel(input.data(), scale.data(), output.data(), numel,
                                          input_dtype_code, output_dtype_code,
                                          reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void dequantize_per_tensor_fp8(nb::ndarray<> input, nb::ndarray<> scale, nb::ndarray<> output,
                               int input_dtype_code, int output_dtype_code, int64_t numel,
                               uintptr_t stream_ptr) {
    constexpr const char* kFn = "dequantize_per_tensor_fp8";
    require_code(input_dtype_code, 5, 6, kFn, "input dtype");
    require_code(output_dtype_code, 0, 2, kFn, "output dtype");
    if (map_dtype_to_code(output.dtype()) != output_dtype_code) {
        throw std::runtime_error(std::string(kFn) + ": output dtype does not match its code");
    }
    // fp8 crosses as uint8; the input buffer must be that storage (as in scaled_mm_fp8).
    require_dtype(input, 3, 3, kFn, "input");
    require_scale(scale, kFn);
    require_numel(numel, input, kFn, "input");
    require_numel(numel, output, kFn, "output");

    launch_dequantize_per_tensor_fp8_kernel(input.data(), scale.data(), output.data(), numel,
                                            input_dtype_code, output_dtype_code,
                                            reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void dequantize_nvfp4(nb::ndarray<> input, nb::ndarray<> global_scale, nb::ndarray<> block_scales,
                      nb::ndarray<> output, int output_dtype_code, bool hi_first,
                      uintptr_t stream_ptr) {
    constexpr const char* kFn = "dequantize_nvfp4";
    require_code(output_dtype_code, 0, 2, kFn, "output dtype");
    if (map_dtype_to_code(output.dtype()) != output_dtype_code) {
        throw std::runtime_error(std::string(kFn) + ": output dtype does not match its code");
    }
    // Packed fp4 and the e4m3 block scales both cross as uint8.
    require_dtype(input, 3, 3, kFn, "input");
    require_dtype(block_scales, 3, 3, kFn, "block_scales");
    require_scale(global_scale, kFn);
    for (const auto* operand : {&input, &global_scale, &block_scales, &output}) {
        if (operand->device_type() != nb::device::rocm::value ||
            operand->device_id() != input.device_id()) {
            throw std::runtime_error("dequantize_nvfp4: all operands must be on the same ROCm device");
        }
    }
    if (input.ndim() != 2 || output.ndim() != 2) {
        throw std::runtime_error(std::string(kFn) + ": input and output must be 2-D");
    }
    const int64_t rows = static_cast<int64_t>(input.shape(0));
    const int64_t cols = static_cast<int64_t>(input.shape(1)) * 2;
    if (static_cast<int64_t>(output.shape(0)) != rows ||
        static_cast<int64_t>(output.shape(1)) != cols) {
        throw std::runtime_error(std::string(kFn) + ": output shape does not match packed input");
    }
    // The kernel indexes the 128x4-tiled swizzled scale layout with no bounds of its own.
    const int64_t scale_len = (rows + 127) / 128 * 128 * (((cols / 16) + 3) / 4 * 4);
    require_len(block_scales, scale_len, kFn, "block_scales");
    if (rows && cols) {
        require_packed_contiguous(input, kFn, "input");
        require_packed_contiguous(block_scales, kFn, "block_scales");
        require_packed_contiguous(output, kFn, "output");
        // The kernel stores eight output values at a time through an aligned vector.
        if (reinterpret_cast<uintptr_t>(output.data()) % (8 * output.itemsize()) != 0) {
            throw std::runtime_error("dequantize_nvfp4: output must be aligned to eight elements");
        }
    }

    launch_dequantize_nvfp4_kernel(input.data(), global_scale.data(), block_scales.data(),
                                   output.data(), rows, cols, output_dtype_code, hi_first,
                                   reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void dequantize_mxfp8(nb::ndarray<> input, nb::ndarray<> block_scales, nb::ndarray<> output,
                      int output_dtype_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "dequantize_mxfp8";
    require_code(output_dtype_code, 0, 2, kFn, "output dtype");
    if (map_dtype_to_code(output.dtype()) != output_dtype_code) {
        throw std::runtime_error(std::string(kFn) + ": output dtype does not match its code");
    }
    // The e4m3 values and the e8m0 block scales both cross as uint8.
    require_dtype(input, 3, 3, kFn, "input");
    require_dtype(block_scales, 3, 3, kFn, "block_scales");
    for (const auto* operand : {&input, &block_scales, &output}) {
        if (operand->device_type() != nb::device::rocm::value ||
            operand->device_id() != input.device_id()) {
            throw std::runtime_error("dequantize_mxfp8: all operands must be on the same ROCm device");
        }
    }
    if (input.ndim() != 2 || output.ndim() != 2) {
        throw std::runtime_error(std::string(kFn) + ": input and output must be 2-D");
    }
    const int64_t rows = static_cast<int64_t>(input.shape(0));
    const int64_t cols = static_cast<int64_t>(input.shape(1));
    if (static_cast<int64_t>(output.shape(0)) != rows ||
        static_cast<int64_t>(output.shape(1)) != cols) {
        throw std::runtime_error(std::string(kFn) + ": output shape does not match input");
    }
    if (cols % 32 != 0) {
        throw std::runtime_error(std::string(kFn) + ": columns must be divisible by 32");
    }
    // The kernel indexes the 128x4-tiled swizzled scale layout with no bounds of its own.
    const int64_t scale_len = (rows + 127) / 128 * 128 * (((cols / 32) + 3) / 4 * 4);
    require_len(block_scales, scale_len, kFn, "block_scales");
    if (rows && cols) {
        require_packed_contiguous(input, kFn, "input");
        require_packed_contiguous(block_scales, kFn, "block_scales");
        require_packed_contiguous(output, kFn, "output");
        // The kernel stores eight output values at a time through an aligned vector.
        if (reinterpret_cast<uintptr_t>(output.data()) % (8 * output.itemsize()) != 0) {
            throw std::runtime_error("dequantize_mxfp8: output must be aligned to eight elements");
        }
    }

    launch_dequantize_mxfp8_kernel(input.data(), block_scales.data(), output.data(), rows, cols,
                                   output_dtype_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void stochastic_round_fp8(nb::ndarray<> rng_and_output, nb::ndarray<> input, int output_dtype_code,
                          int64_t numel, uintptr_t stream_ptr) {
    constexpr const char* kFn = "stochastic_round_fp8";
    int rng_dtype_code = map_dtype_to_code(rng_and_output.dtype());
    if (rng_dtype_code != 3) {
        throw std::runtime_error("stochastic_round_fp8 requires uint8 RNG storage");
    }
    int input_dtype_code = map_dtype_to_code(input.dtype());
    require_code(input_dtype_code, 0, 2, kFn, "input dtype");
    require_code(output_dtype_code, 5, 6, kFn, "output dtype");
    require_numel(numel, input, kFn, "input");
    require_numel(numel, rng_and_output, kFn, "rng");

    launch_stochastic_round_fp8_kernel(rng_and_output.data(), input.data(), numel, rng_dtype_code,
                                       input_dtype_code, output_dtype_code,
                                       reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void scaled_mm_fp8(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c, nb::ndarray<> scale_a,
                   nb::ndarray<> scale_b, OptArray bias, int M, int N, int K, int out_code,
                   uintptr_t stream_ptr) {
    constexpr const char* kFn = "scaled_mm_fp8";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    // fp8 crosses the boundary as uint8: a is (M, K), b is (N, K), c is (M, N).
    require_dtype(a, 3, 3, kFn, "a");
    require_dtype(b, 3, 3, kFn, "b");
    require_dtype(c, 0, 2, kFn, "c");
    require_out_matches(c, out_code, kFn);
    require_len(a, static_cast<int64_t>(M) * K, kFn, "a");
    require_len(b, static_cast<int64_t>(N) * K, kFn, "b");
    require_len(c, static_cast<int64_t>(M) * N, kFn, "c");
    // EpiTensorwise reads scale_a[0] * scale_b[0].
    require_scale_len(scale_a, 1, kFn, "scale_a");
    require_scale_len(scale_b, 1, kFn, "scale_b");
    require_bias(bias, N, kFn);

    launch_scaled_mm_fp8_kernel(a.data(), b.data(), c.data(), scale_a.data(), scale_b.data(),
                                opt_data(bias), opt_code(bias), M, N, K, out_code,
                                reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void int8_gemm(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c, nb::ndarray<> scale_a,
               nb::ndarray<> scale_b, int scale_b_stride, OptArray bias, int M, int N, int K,
               int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "int8_gemm";
    // EpiRowwise reads scale_a[row] over M rows and scale_b[col * stride] over N
    // columns; a stride of 0 collapses the weight scale to a single scalar.
    if (scale_b_stride != 0 && scale_b_stride != 1) {
        throw std::runtime_error(std::string(kFn) + ": scale_b_stride must be 0 or 1, got " +
                                 std::to_string(scale_b_stride));
    }
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    // a is (M, K) int8, b is (N, K) int8, c is (M, N).
    require_dtype(a, 4, 4, kFn, "a");
    require_dtype(b, 4, 4, kFn, "b");
    require_dtype(c, 0, 2, kFn, "c");
    require_out_matches(c, out_code, kFn);
    require_len(a, static_cast<int64_t>(M) * K, kFn, "a");
    require_len(b, static_cast<int64_t>(N) * K, kFn, "b");
    require_len(c, static_cast<int64_t>(M) * N, kFn, "c");
    require_scale_len(scale_a, static_cast<size_t>(M), kFn, "scale_a");
    require_scale_len(scale_b, scale_b_stride == 1 ? static_cast<size_t>(N) : 1, kFn, "scale_b");
    require_bias(bias, N, kFn);

    launch_int8_gemm_kernel(a.data(), b.data(), c.data(), scale_a.data(), scale_b.data(),
                            scale_b_stride, opt_data(bias), opt_code(bias), M, N, K, N /*ldc*/,
                            out_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void convrot_w4a4_gemm(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c, nb::ndarray<> x_scale,
                       nb::ndarray<> w_scale, OptArray bias, int M, int N, int K, int out_code,
                       uintptr_t stream_ptr) {
    constexpr const char* kFn = "convrot_w4a4_gemm";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    // int4 packs two nibbles per byte, so the operand rows are K / 2 bytes wide.
    if (K % 2 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be even, got " + std::to_string(K));
    }
    require_dtype(a, 4, 4, kFn, "a");
    require_dtype(b, 4, 4, kFn, "b");
    require_dtype(c, 0, 2, kFn, "c");
    require_out_matches(c, out_code, kFn);
    require_len(a, static_cast<int64_t>(M) * (K / 2), kFn, "a");
    require_len(b, static_cast<int64_t>(N) * (K / 2), kFn, "b");
    require_len(c, static_cast<int64_t>(M) * N, kFn, "c");
    // EpiRowwise with a stride of 1: per-row activation scale, per-column weight scale.
    require_scale_len(x_scale, static_cast<size_t>(M), kFn, "x_scale");
    require_scale_len(w_scale, static_cast<size_t>(N), kFn, "w_scale");
    require_bias(bias, N, kFn);

    launch_convrot_w4a4_gemm_kernel(a.data(), b.data(), c.data(), x_scale.data(), w_scale.data(),
                                    opt_data(bias), opt_code(bias), M, N, K, out_code,
                                    reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

static void require_fp16(const nb::ndarray<>& t, const char* fn, const char* name) {
    require_dtype(t, 1, 1, fn, name);
}

// D = A @ B^T + bias, or resid + rscale * (that). Every operand is fp16; false means
// the caller serves the shape.
bool fp16_gemm(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> d, OptArray bias, OptArray rscale,
               OptArray resid, int M, int N, int K, uintptr_t stream_ptr) {
    constexpr const char* kFn = "fp16_gemm";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_fp16_k(K, kFn);
    require_fp16(a, kFn, "a");
    require_fp16(b, kFn, "b");
    require_fp16(d, kFn, "d");
    require_len(a, static_cast<int64_t>(M) * K, kFn, "a");
    require_len(b, static_cast<int64_t>(N) * K, kFn, "b");
    require_len(d, static_cast<int64_t>(M) * N, kFn, "d");
    if (bias.has_value()) {
        require_fp16(*bias, kFn, "bias");
        require_len(*bias, N, kFn, "bias");
    }
    if (rscale.has_value() != resid.has_value()) {
        throw std::runtime_error(std::string(kFn) + ": rscale and resid must be given together");
    }
    if (resid.has_value()) {
        require_fp16(*rscale, kFn, "rscale");
        require_fp16(*resid, kFn, "resid");
        require_len(*rscale, N, kFn, "rscale");
        require_len(*resid, static_cast<int64_t>(M) * N, kFn, "resid");
    }
    const bool served = launch_fp16_gemm_kernel(
        a.data(), b.data(), d.data(), opt_data(bias), opt_data(rscale), opt_data(resid), M, N, K,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// D = (x @ w^T) + bias on packed fp16 math: x (fp32, fp16 or bf16) is scaled per row
// into x16 (fp16 scratch, scale in row_scale) against w_amax, the largest |w|. Up to
// kGemvF16MaxRows rows the GEMV also takes a bf16 or fp32 w in place. false means the
// caller serves the call.
bool fp16_packed_linear(nb::ndarray<> x, nb::ndarray<> w, nb::ndarray<> w_amax,
                        nb::ndarray<> x16, OptArray x16t, nb::ndarray<> row_scale, OptArray bias,
                        nb::ndarray<> d, int M, int N, int K, int out_code,
                        uintptr_t stream_ptr) {
    constexpr const char* kFn = "fp16_packed_linear";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_fp16_k(K, kFn);
    require_dtype(x, 0, 2, kFn, "x");
    const int w_code = map_dtype_to_code(w.dtype());
    require_dtype(w, M <= kGemvF16MaxRows ? 0 : 1, M <= kGemvF16MaxRows ? 2 : 1, kFn, "w");
    require_dtype(w_amax, 0, 0, kFn, "w_amax");
    require_dtype(x16, 1, 1, kFn, "x16");
    require_dtype(row_scale, 0, 0, kFn, "row_scale");
    require_dtype(d, 0, 2, kFn, "d");
    require_out_matches(d, out_code, kFn);
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(w, static_cast<int64_t>(N) * K, kFn, "w");
    require_len(w_amax, 1, kFn, "w_amax");
    require_len(x16, static_cast<int64_t>(M) * K, kFn, "x16");
    if (x16t.has_value()) {
        require_dtype(*x16t, 1, 1, kFn, "x16t");
        require_len(*x16t, static_cast<int64_t>((M + 127) / 128) * 128 * K, kFn, "x16t");
    }
    require_len(row_scale, M, kFn, "row_scale");
    require_len(d, static_cast<int64_t>(M) * N, kFn, "d");
    require_bias(bias, N, kFn);
    if (w_code != 1) {
        // Rows are read 16 bytes at a time.
        if (K % 8 != 0) return false;
        if (M > 0 && N > 0) {
            launch_gemv_f16_kernel(x.data(), map_dtype_to_code(x.dtype()), w.data(), w_code,
                                   opt_data(bias), opt_code(bias), d.data(), out_code, M, N, K,
                                   reinterpret_cast<hipStream_t>(stream_ptr));
            check_hip_launch();
        }
        return true;
    }
    const bool served = launch_fp16_packed_linear_kernel(
        x.data(), map_dtype_to_code(x.dtype()), w.data(), w_amax.data(), x16.data(),
        x16t.has_value() ? x16t->data() : nullptr, row_scale.data(), opt_data(bias),
        opt_code(bias), d.data(), out_code, M, N, K,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// Linear of x [M, K] against a GGUF Q8_0 weight, raw [N, K / 32 * 34] bytes, on the
// tiled packed GEMM (see ops/gemm_f16_packed.hip); w_amax holds 127, x16 / x16t / row_scale
// as for fp16_packed_linear, codes ([N, K] int8) and scales ([K / 32, N] fp16) scratch.
// false means the caller serves the call.
bool q8_0_packed_linear(nb::ndarray<> x, nb::ndarray<> raw, nb::ndarray<> w_amax,
                        nb::ndarray<> x16, nb::ndarray<> x16t, nb::ndarray<> row_scale,
                        nb::ndarray<> codes, nb::ndarray<> scales, OptArray bias, nb::ndarray<> d,
                        int M, int N, int K, int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "q8_0_packed_linear";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_fp16_k(K, kFn);
    if (K % 32 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be a multiple of 32");
    }
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(w_amax, 0, 0, kFn, "w_amax");
    require_dtype(x16, 1, 1, kFn, "x16");
    require_dtype(x16t, 1, 1, kFn, "x16t");
    require_dtype(row_scale, 0, 0, kFn, "row_scale");
    require_dtype(scales, 1, 1, kFn, "scales");
    require_dtype(d, 0, 2, kFn, "d");
    require_out_matches(d, out_code, kFn);
    if (raw.dtype() != nb::dtype<uint8_t>() || codes.dtype() != nb::dtype<int8_t>()) {
        throw std::runtime_error(std::string(kFn) + ": raw must be uint8 and codes int8");
    }
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(raw, static_cast<int64_t>(N) * (K / 32) * 34, kFn, "raw");
    require_len(w_amax, 1, kFn, "w_amax");
    require_len(x16, static_cast<int64_t>(M) * K, kFn, "x16");
    require_len(x16t, static_cast<int64_t>((M + 127) / 128) * 128 * K, kFn, "x16t");
    require_len(row_scale, M, kFn, "row_scale");
    require_len(codes, static_cast<int64_t>(N) * K, kFn, "codes");
    require_len(scales, static_cast<int64_t>(K / 32) * N, kFn, "scales");
    require_len(d, static_cast<int64_t>(M) * N, kFn, "d");
    require_bias(bias, N, kFn);
    const bool served = launch_q8_0_packed_linear_kernel(
        x.data(), map_dtype_to_code(x.dtype()), raw.data(), w_amax.data(), x16.data(), x16t.data(),
        row_scale.data(), codes.data(), scales.data(), opt_data(bias), opt_code(bias), d.data(),
        out_code, M, N, K, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// Linear of x [M, K] against a GGUF Q4_K weight, raw [N, K / 256 * 144] bytes, as
// q8_0_packed_linear (w_amax holds 8, the centred codes' bound), with offsets ([K / 32, N] fp16) and row_sums
// ([K / 32, M] fp32) scratch besides. false means the caller serves the call.
bool q4_k_packed_linear(nb::ndarray<> x, nb::ndarray<> raw, nb::ndarray<> w_amax,
                        nb::ndarray<> x16, nb::ndarray<> x16t, nb::ndarray<> row_scale,
                        nb::ndarray<> codes, nb::ndarray<> scales, nb::ndarray<> offsets,
                        nb::ndarray<> row_sums, OptArray bias, nb::ndarray<> d, int M, int N, int K,
                        int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "q4_k_packed_linear";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_fp16_k(K, kFn);
    if (K % 256 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be a multiple of 256");
    }
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(w_amax, 0, 0, kFn, "w_amax");
    require_dtype(x16, 1, 1, kFn, "x16");
    require_dtype(x16t, 1, 1, kFn, "x16t");
    require_dtype(row_scale, 0, 0, kFn, "row_scale");
    require_dtype(scales, 1, 1, kFn, "scales");
    require_dtype(offsets, 1, 1, kFn, "offsets");
    require_dtype(row_sums, 0, 0, kFn, "row_sums");
    require_dtype(d, 0, 2, kFn, "d");
    require_out_matches(d, out_code, kFn);
    if (raw.dtype() != nb::dtype<uint8_t>() || codes.dtype() != nb::dtype<int8_t>()) {
        throw std::runtime_error(std::string(kFn) + ": raw must be uint8 and codes int8");
    }
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(raw, static_cast<int64_t>(N) * (K / 256) * 144, kFn, "raw");
    require_len(w_amax, 1, kFn, "w_amax");
    require_len(x16, static_cast<int64_t>(M) * K, kFn, "x16");
    require_len(x16t, static_cast<int64_t>((M + 127) / 128) * 128 * K, kFn, "x16t");
    require_len(row_scale, M, kFn, "row_scale");
    require_len(codes, static_cast<int64_t>(N) * K, kFn, "codes");
    require_len(scales, static_cast<int64_t>(K / 32) * N, kFn, "scales");
    require_len(offsets, static_cast<int64_t>(K / 32) * N, kFn, "offsets");
    require_len(row_sums, static_cast<int64_t>(K / 32) * M, kFn, "row_sums");
    require_len(d, static_cast<int64_t>(M) * N, kFn, "d");
    require_bias(bias, N, kFn);
    const bool served = launch_q4_k_packed_linear_kernel(
        x.data(), map_dtype_to_code(x.dtype()), raw.data(), w_amax.data(), x16.data(), x16t.data(),
        row_scale.data(), codes.data(), scales.data(), offsets.data(), row_sums.data(),
        opt_data(bias), opt_code(bias), d.data(), out_code, M, N, K,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// ConvRot INT8 linear on the packed fp16 GEMM: x (with act_code as in
// quantize_int8_convrot) is rotated into x16 (fp16 scratch, scale in row_scale) and
// multiplied by the INT8 weight w, which the GEMM widens to fp16 as it reads it, under
// the INT8 rowwise epilogue. The fp16 scratch x16t holds M rounded up to a multiple of
// 128 rows, for the GEMM's tiled layout of x16. false means the caller serves the call.
bool int8_convrot_packed_linear(nb::ndarray<> x, int act_code, OptArray act_weight,
                                float act_eps, nb::ndarray<> w, nb::ndarray<> w_scale,
                                int w_scale_stride, OptArray bias, nb::ndarray<> x16,
                                nb::ndarray<> x16t, nb::ndarray<> row_scale, nb::ndarray<> d,
                                int M, int N, int K, int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "int8_convrot_packed_linear";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_fp16_k(K, kFn);
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(w, 4, 4, kFn, "w");
    require_dtype(w_scale, 0, 0, kFn, "w_scale");
    require_dtype(x16, 1, 1, kFn, "x16");
    require_dtype(x16t, 1, 1, kFn, "x16t");
    require_dtype(row_scale, 0, 0, kFn, "row_scale");
    require_dtype(d, 0, 2, kFn, "d");
    require_out_matches(d, out_code, kFn);
    const int64_t in_width = act_code == 2 ? 2 : 1;
    require_len(x, static_cast<int64_t>(M) * K * in_width, kFn, "x");
    require_len(w, static_cast<int64_t>(N) * K, kFn, "w");
    require_len(w_scale, w_scale_stride ? N : 1, kFn, "w_scale");
    require_len(x16, static_cast<int64_t>(M) * K, kFn, "x16");
    require_len(x16t, (static_cast<int64_t>(M) + 127) / 128 * 128 * K, kFn, "x16t");
    require_len(row_scale, M, kFn, "row_scale");
    require_len(d, static_cast<int64_t>(M) * N, kFn, "d");
    require_bias(bias, N, kFn);
    if (act_code == 3) {
        if (!act_weight.has_value()) {
            throw std::runtime_error(std::string(kFn) + ": rms_norm requires act_weight");
        }
        if (map_dtype_to_code(act_weight->dtype()) != map_dtype_to_code(x.dtype())) {
            throw std::runtime_error(std::string(kFn) + ": act_weight dtype must match x");
        }
        require_len(*act_weight, K, kFn, "act_weight");
    }
    const bool served = launch_int8_convrot_packed_linear_kernel(
        x.data(), map_dtype_to_code(x.dtype()), act_code,
        act_code == 3 ? act_weight->data() : nullptr, act_eps, w.data(), w_scale.data(),
        w_scale_stride, opt_data(bias), opt_code(bias), x16.data(), x16t.data(), row_scale.data(),
        d.data(), out_code, M, N, K, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// NDHWC conv3d, zero padding, x [N, D, H, W, C] and w [K, T, R, S, C] fp16 in that
// memory order; out and resid are [N, Z, P, Q, K] ([N, K, Z, P, Q] with out_ncdhw), fp16 or
// (with acc_scale) fp32 or bf16, and bias shares their dtype. false means the caller serves it.
bool fp16_conv3d(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, OptArray resid,
                 nb::ndarray<> out, int N, int D, int H, int W, int C, int K, int T, int R, int S,
                 int sd, int sh, int sw, uintptr_t stream_ptr, int64_t xs_w, int64_t xs_h,
                 int64_t xs_d, int64_t xs_n, int pd, int ph, int pw, OptArray acc_scale,
                 int dd, int dh, int dw, bool out_ncdhw) {
    constexpr const char* kFn = "fp16_conv3d";
    for (int64_t st : {xs_w, xs_h, xs_d, xs_n}) {
        if (st < 0 || st > INT32_MAX) {
            throw std::runtime_error(std::string(kFn) + ": stride out of range");
        }
    }
    require_nonneg(N, kFn, "N");
    require_positive(C, kFn, "C");
    require_nonneg(K, kFn, "K");
    require_positive(T, kFn, "T");
    require_positive(R, kFn, "R");
    require_positive(S, kFn, "S");
    require_positive(sd, kFn, "sd");
    require_positive(sh, kFn, "sh");
    require_positive(sw, kFn, "sw");
    require_nonneg(pd, kFn, "pd");
    require_nonneg(ph, kFn, "ph");
    require_nonneg(pw, kFn, "pw");
    require_positive(dd, kFn, "dd");
    require_positive(dh, kFn, "dh");
    require_positive(dw, kFn, "dw");
    // the dilated filter's extent on each axis
    const int TE = (T - 1) * dd + 1, RE = (R - 1) * dh + 1, SE = (S - 1) * dw + 1;
    if (D + 2 * pd < TE || H + 2 * ph < RE || W + 2 * pw < SE) {
        throw std::runtime_error(std::string(kFn) + ": input smaller than the filter");
    }
    const int Z = (D + 2 * pd - TE) / sd + 1, P = (H + 2 * ph - RE) / sh + 1,
              Q = (W + 2 * pw - SE) / sw + 1;
    const int64_t outs = static_cast<int64_t>(N) * Z * P * Q * K;
    require_fp16(x, kFn, "x");
    require_fp16(w, kFn, "w");
    require_dtype(out, 0, 2, kFn, "out");
    const int out_code = map_dtype_to_code(out.dtype());
    require_len(x, static_cast<int64_t>(N) * D * H * W * C, kFn, "x");
    require_len(w, static_cast<int64_t>(K) * T * R * S * C, kFn, "w");
    require_len(out, outs, kFn, "out");
    if (bias.has_value()) {
        require_dtype(*bias, out_code, out_code, kFn, "bias");
        require_len(*bias, K, kFn, "bias");
    }
    if (resid.has_value()) {
        require_dtype(*resid, out_code, out_code, kFn, "resid");
        require_len(*resid, outs, kFn, "resid");
    }
    if (acc_scale.has_value()) {
        require_dtype(*acc_scale, 0, 0, kFn, "acc_scale");
        require_len(*acc_scale, 1, kFn, "acc_scale");
    }
    const bool served = launch_fp16_conv3d_kernel(
        x.data(), w.data(), opt_data(bias), opt_data(resid), out.data(), N, D, H, W, C, K, T, R, S,
        Z, P, Q, sd, sh, sw, static_cast<int>(xs_w), static_cast<int>(xs_h),
        static_cast<int>(xs_d), static_cast<int>(xs_n), pd, ph, pw, dd, dh, dw, opt_data(acc_scale),
        out_code, out_ncdhw, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// The int4 quantizers pack two nibbles per byte, so the packed row is K / 2 bytes
// and an odd K would round it down and drop the tail.
static void require_convrot_group(int k, int group_size, const char* fn) {
    // A negative K divisible by group_size would clear the divisibility check below,
    // and with M=0 the length products collapse to zero, so it would otherwise reach
    // the launcher as a negative extent.
    require_nonneg(k, fn, "K");
    if (group_size != 16 && group_size != 64 && group_size != 256) {
        throw std::runtime_error(std::string(fn) + ": group_size must be 16, 64 or 256, got " +
                                 std::to_string(group_size));
    }
    if (k % group_size != 0) {
        throw std::runtime_error(std::string(fn) + ": K=" + std::to_string(k) +
                                 " is not divisible by group_size=" + std::to_string(group_size));
    }
}

// One phase of a transposed conv3d: a stride-1 conv of packed NDHWC fp16 x [N, D, H, W, C]
// with w [K, T, R, S, C], whose [Z, P, Q] output positions land at (z * uz + rz, ...) of the
// contiguous [N, K, Zf, Pf, Qf] out. pd/ph/pw are the leading zero padding (negative crops).
bool fp16_conv3d_phase(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, nb::ndarray<> out, int N,
                       int D, int H, int W, int C, int K, int T, int R, int S, int Z, int P, int Q,
                       int pd, int ph, int pw, int uz, int up, int uq, int rz, int rp, int rq,
                       int Zf, int Pf, int Qf, nb::ndarray<> acc_scale, uintptr_t stream_ptr) {
    constexpr const char* kFn = "fp16_conv3d_phase";
    require_nonneg(N, kFn, "N");
    for (int v : {D, H, W, C, T, R, S, uz, up, uq}) {
        require_positive(v, kFn, "extent");
    }
    for (int v : {K, Z, P, Q, rz, rp, rq}) {
        require_nonneg(v, kFn, "extent");
    }
    // every position the phase writes lies inside out
    if ((Z > 0 && (Z - 1) * static_cast<int64_t>(uz) + rz >= Zf) ||
        (P > 0 && (P - 1) * static_cast<int64_t>(up) + rp >= Pf) ||
        (Q > 0 && (Q - 1) * static_cast<int64_t>(uq) + rq >= Qf)) {
        throw std::runtime_error(std::string(kFn) + ": phase exceeds the output");
    }
    require_fp16(x, kFn, "x");
    require_fp16(w, kFn, "w");
    require_dtype(out, 0, 2, kFn, "out");
    const int out_code = map_dtype_to_code(out.dtype());
    require_len(x, static_cast<int64_t>(N) * D * H * W * C, kFn, "x");
    require_len(w, static_cast<int64_t>(K) * T * R * S * C, kFn, "w");
    require_len(out, static_cast<int64_t>(N) * K * Zf * Pf * Qf, kFn, "out");
    if (bias.has_value()) {
        require_dtype(*bias, out_code, out_code, kFn, "bias");
        require_len(*bias, K, kFn, "bias");
    }
    require_dtype(acc_scale, 0, 0, kFn, "acc_scale");
    require_len(acc_scale, 1, kFn, "acc_scale");
    const bool served = launch_fp16_conv3d_phase_kernel(
        x.data(), w.data(), opt_data(bias), out.data(), N, D, H, W, C, K, T, R, S, Z, P, Q, pd,
        ph, pw, uz, up, uq, rz, rp, rq, Zf, Pf, Qf, acc_scale.data(), out_code,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// Depthwise conv3d (or its transpose) of contiguous x [N, C, D, H, W] with w [C, 1, T, R, S]
// into out [N, C, Z, P, Q]; every tensor fp32, fp16 or bf16.
void depthwise_conv3d(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, nb::ndarray<> out, int N,
                      int C, int D, int H, int W, int Z, int P, int Q, int T, int R, int S, int sd,
                      int sh, int sw, int pd, int ph, int pw, int dd, int dh, int dw,
                      bool transpose, uintptr_t stream_ptr) {
    constexpr const char* kFn = "depthwise_conv3d";
    require_nonneg(N, kFn, "N");
    for (int v : {C, D, H, W, T, R, S, sd, sh, sw, dd, dh, dw}) {
        require_positive(v, kFn, "extent");
    }
    for (int v : {Z, P, Q, pd, ph, pw}) {
        require_nonneg(v, kFn, "extent");
    }
    // the last output position's taps must reach no further than the kernel bounds-checks
    const auto in_range = [&](int in, int o, int taps, int s, int pad, int dil) {
        if (o == 0) return true;
        const int64_t span = static_cast<int64_t>(taps - 1) * dil + 1;
        return transpose ? (static_cast<int64_t>(in - 1) * s - 2 * pad + span + s - 1 >= o)
                         : (static_cast<int64_t>(o - 1) * s + span <= in + 2 * static_cast<int64_t>(pad));
    };
    if (!in_range(D, Z, T, sd, pd, dd) || !in_range(H, P, R, sh, ph, dh) ||
        !in_range(W, Q, S, sw, pw, dw) || (transpose && (dd != 1 || dh != 1 || dw != 1))) {
        throw std::runtime_error(std::string(kFn) + ": output extent does not match the conv");
    }
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(w, 0, 2, kFn, "w");
    require_dtype(out, 0, 2, kFn, "out");
    require_len(x, static_cast<int64_t>(N) * C * D * H * W, kFn, "x");
    require_len(w, static_cast<int64_t>(C) * T * R * S, kFn, "w");
    require_len(out, static_cast<int64_t>(N) * C * Z * P * Q, kFn, "out");
    // the launcher's grid indexes the [N, C, Z, P] rows with an int
    if (static_cast<int64_t>(N) * C * Z * P > INT_MAX) {
        throw std::runtime_error(std::string(kFn) + ": too many output rows");
    }
    if (bias.has_value()) {
        require_dtype(*bias, 0, 2, kFn, "bias");
        require_len(*bias, C, kFn, "bias");
    }
    launch_depthwise_conv3d_kernel(
        x.data(), map_dtype_to_code(x.dtype()), w.data(), map_dtype_to_code(w.dtype()),
        opt_data(bias), bias.has_value() ? map_dtype_to_code(bias->dtype()) : 0, out.data(),
        map_dtype_to_code(out.dtype()), N, C, D, H, W, Z, P, Q, T, R, S, sd, sh, sw, pd, ph, pw,
        dd, dh, dw, transpose, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Direct conv3d of contiguous x [N, C, D, H, W] with fp32 w [K, C, T, R, S] and bias into
// out [N, K, Z, P, Q] of x's dtype (fp32, fp16 or bf16). false means the caller serves the
// call.
bool direct_conv3d(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, nb::ndarray<> out, int N,
                   int C, int K, int D, int H, int W, int Z, int P, int Q, int T, int R, int S,
                   int sd, int sh, int sw, int pd, int ph, int pw, int dd, int dh, int dw,
                   uintptr_t stream_ptr) {
    constexpr const char* kFn = "direct_conv3d";
    require_nonneg(N, kFn, "N");
    for (int v : {C, K, D, H, W, T, R, S, sd, sh, sw, dd, dh, dw}) {
        require_positive(v, kFn, "extent");
    }
    for (int v : {Z, P, Q, pd, ph, pw}) {
        require_nonneg(v, kFn, "extent");
    }
    // the last output position's taps must reach no further than the kernel bounds-checks
    const auto in_range = [](int in, int o, int taps, int s, int pad, int dil) {
        return o == 0 || static_cast<int64_t>(o - 1) * s + static_cast<int64_t>(taps - 1) * dil + 1 <=
                             in + 2 * static_cast<int64_t>(pad);
    };
    if (!in_range(D, Z, T, sd, pd, dd) || !in_range(H, P, R, sh, ph, dh) ||
        !in_range(W, Q, S, sw, pw, dw)) {
        throw std::runtime_error(std::string(kFn) + ": output extent does not match the conv");
    }
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(w, 0, 0, kFn, "w");
    require_out_matches(out, map_dtype_to_code(x.dtype()), kFn);
    require_len(x, static_cast<int64_t>(N) * C * D * H * W, kFn, "x");
    require_len(w, static_cast<int64_t>(K) * C * T * R * S, kFn, "w");
    require_len(out, static_cast<int64_t>(N) * K * Z * P * Q, kFn, "out");
    if (bias.has_value()) {
        require_dtype(*bias, 0, 0, kFn, "bias");
        require_len(*bias, K, kFn, "bias");
    }
    const bool served = launch_direct_conv3d_kernel(
        x.data(), w.data(), opt_data(bias), out.data(), map_dtype_to_code(x.dtype()), N, C, K, D,
        H, W, Z, P, Q, T, R, S, sd, sh, sw, pd, ph, pw, dd, dh, dw,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// Winograd conv3d of the scaled NDHWC fp16 x [N, D, H, W, Cp] with w [K, C, T, 3, 3] into the
// contiguous out [N, K, Z, P, Q], whose dtype bias shares; u is int32 scratch for the
// transformed filter. false means the caller serves the call.
bool fp16_winograd_conv(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, nb::ndarray<> out,
                        nb::ndarray<> u, int N, int D, int H, int W, int Cp, int C, int K, int T,
                        int Z, int P, int Q, int sd, int pd, int ph, int pw,
                        nb::ndarray<> acc_scale, uintptr_t stream_ptr) {
    constexpr const char* kFn = "fp16_winograd_conv";
    require_nonneg(N, kFn, "N");
    for (int v : {D, H, W, Cp, C, K, T, sd}) {
        require_positive(v, kFn, "extent");
    }
    for (int v : {Z, P, Q, pd, ph, pw}) {
        require_nonneg(v, kFn, "extent");
    }
    if (P != H + 2 * ph - 2 || Q != W + 2 * pw - 2 ||
        (Z > 0 && static_cast<int64_t>(Z - 1) * sd + T > D + 2 * static_cast<int64_t>(pd))) {
        throw std::runtime_error(std::string(kFn) + ": output extent does not match the conv");
    }
    require_dtype(x, 1, 1, kFn, "x");
    require_dtype(w, 0, 2, kFn, "w");
    require_dtype(out, 0, 2, kFn, "out");
    require_dtype(acc_scale, 0, 0, kFn, "acc_scale");
    require_len(acc_scale, 1, kFn, "acc_scale");
    require_len(x, static_cast<int64_t>(N) * D * H * W * Cp, kFn, "x");
    require_len(w, static_cast<int64_t>(K) * C * T * 9, kFn, "w");
    require_len(out, static_cast<int64_t>(N) * K * Z * P * Q, kFn, "out");
    if (u.dtype() != nb::dtype<int32_t>() || Cp % 16 != 0 ||
        static_cast<int64_t>(u.size()) < static_cast<int64_t>((K + 31) / 32) * (static_cast<int64_t>(T) * Cp / 16) * 4096) {
        throw std::runtime_error(std::string(kFn) + ": u must be int32 scratch for the transformed filter");
    }
    if (bias.has_value()) {
        require_out_matches(*bias, map_dtype_to_code(out.dtype()), kFn);
        require_len(*bias, K, kFn, "bias");
    }
    const bool served = launch_fp16_winograd_conv_kernel(
        x.data(), w.data(), map_dtype_to_code(w.dtype()), opt_data(bias), out.data(),
        map_dtype_to_code(out.dtype()), u.data(), N, D, H, W, Cp, C, K, T, Z, P, Q, sd, pd, ph, pw,
        acc_scale.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// MIOpen's Winograd RxS kernels (miopen_winograd/), embedded by embed_hsaco.cmake in the
// order of kWinoNames.
namespace comfy::hip_backend {
extern const unsigned char* const kWinoBlobs[];
extern const size_t kWinoBlobSizes[];
}  // namespace comfy::hip_backend

static const char* const kWinoNames[] = {
    "miopenSp3AsmConv_v30_3_1_gfx10_fp32_f2x3_stride1",
    "miopenSp3AsmConv_v30_3_1_gfx10_fp32_f2x3_stride2",
    "miopenSp3AsmConv_v30_3_1_gfx10_fp32_f3x2_stride1",
    "miopenSp3AsmConv_v30_3_1_gfx10_fp32_f3x2_stride2",
    "miopenSp3AsmConv_v30_3_1_gfx10_fp32_f2x3_dilation2",
    "miopenSp3AsmConv_v30_3_1_gfx10_fp32_f3x2_dilation2",
};

// The kernels' argument block, laid out as their metadata (Conv_Winograd_v30_3_1_metadata.inc)
// declares it and filled as MIOpen's ConvBinWinoRxS<>::GetSolution fills it for a forward
// conv or a backward-data one: element strides, one group, no activation.
struct WinoArgs {
    uint32_t N, C, H, W, K, n_groups;
    uint64_t flags;
    const void* in;
    const void* weights;
    void* out;
    void* reserved_ptr;
    uint32_t R, S;
    int32_t pad_h, pad_w;
    uint32_t out_h, out_w;
    const void* bias;
    float alpha, beta;
    uint64_t d_offset, f_offset, o_offset, b_offset;
    uint32_t d_strides[4], f_strides[4], o_strides[4];  // N/K, C, H, W
    uint32_t G, d_G_stride, f_G_stride, o_G_stride;
    uint8_t activation_mode, sync_limit, sync_period, reserved8;
    uint32_t reserved32;
    uint64_t hidden[5];  // global offsets and unused hidden arguments
};
static_assert(offsetof(WinoArgs, flags) == 24 && offsetof(WinoArgs, R) == 64 &&
              offsetof(WinoArgs, bias) == 88 && offsetof(WinoArgs, d_offset) == 104 &&
              offsetof(WinoArgs, d_strides) == 136 && offsetof(WinoArgs, G) == 184 &&
              offsetof(WinoArgs, activation_mode) == 200 && sizeof(WinoArgs) == 248,
              "WinoArgs must match the kernels' kernarg segment");

// Each kernel's function on the current device, its code object loaded on first use. The
// modules stay loaded for the process: six code objects of 33-42 KB.
static hipFunction_t wino_function(int variant) {
    static std::mutex mutex;
    static std::map<std::pair<int, int>, hipFunction_t> functions;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        throw std::runtime_error("fp32_winograd_conv2d: no current HIP device");
    }
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(device, variant);
    if (auto it = functions.find(key); it != functions.end()) {
        return it->second;
    }
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    if (hipModuleLoadData(&module, comfy::hip_backend::kWinoBlobs[variant]) != hipSuccess ||
        hipModuleGetFunction(&function, module, kWinoNames[variant]) != hipSuccess) {
        (void)hipGetLastError();
        throw std::runtime_error(std::string("fp32_winograd_conv2d: cannot load ") + kWinoNames[variant]);
    }
    functions.emplace(key, function);
    return function;
}

// conv2d of contiguous fp32 x [N, C, H, W] with contiguous fp32 w [K, C, R, S] into contiguous
// fp32 out [N, K, out_h, out_w], or with transposed set conv_transpose2d with w [C, K, R, S]
// (out_h and out_w then include any output padding); bias fp32 [K] or none, zero padding
// (the conv's own, not the backward one), stride 1 or 2 on both axes, on the kernel
// `variant` indexes (kWinoNames) with n_groups workgroups (one per CU). A transposed conv at
// stride 2 takes a dilation2 kernel, as MIOpen's backward data does.
void fp32_winograd_conv2d(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, nb::ndarray<> out,
                          int N, int C, int H, int W, int K, int R, int S, int pad_h, int pad_w,
                          int out_h, int out_w, int variant, bool transposed, int n_groups,
                          uintptr_t stream_ptr) {
    constexpr const char* kFn = "fp32_winograd_conv2d";
    for (int v : {N, C, H, W, K, R, S, out_h, out_w, n_groups}) {
        require_positive(v, kFn, "extent");
    }
    require_nonneg(pad_h, kFn, "pad_h");
    require_nonneg(pad_w, kFn, "pad_w");
    // forward: kernels 0-3; transposed: the stride-1 kernels (0, 2) or the dilation2 ones (4, 5)
    if (transposed ? !(variant == 0 || variant == 2 || variant == 4 || variant == 5)
                   : !(variant >= 0 && variant <= 3)) {
        throw std::runtime_error(std::string(kFn) + ": variant does not match the direction");
    }
    const int stride = (transposed ? variant >= 4 : variant % 2 == 1) ? 2 : 1;
    if (transposed) {
        // the backward pad must not be negative, and only output padding (< stride) may
        // extend the output past the transposed conv's own extent
        const auto fits = [&](int in, int taps, int pad, int o) {
            const int base = (in - 1) * stride - 2 * pad + taps;
            return pad <= taps - 1 && base <= o && o < base + stride;
        };
        if (!fits(H, R, pad_h, out_h) || !fits(W, S, pad_w, out_w)) {
            throw std::runtime_error(std::string(kFn) + ": output extent does not match the conv");
        }
    } else if ((H + 2 * pad_h - R) / stride + 1 != out_h || (W + 2 * pad_w - S) / stride + 1 != out_w) {
        throw std::runtime_error(std::string(kFn) + ": output extent does not match the conv");
    }
    require_dtype(x, 0, 0, kFn, "x");
    require_dtype(w, 0, 0, kFn, "w");
    require_dtype(out, 0, 0, kFn, "out");
    require_len(x, static_cast<int64_t>(N) * C * H * W, kFn, "x");
    require_len(w, static_cast<int64_t>(K) * C * R * S, kFn, "w");
    require_len(out, static_cast<int64_t>(N) * K * out_h * out_w, kFn, "out");
    if (bias.has_value()) {
        require_dtype(*bias, 0, 0, kFn, "bias");
        require_len(*bias, K, kFn, "bias");
    }
    // F_NKC_STRIDES | F_GROUP_STRIDES | F_USE_ACTIVATION_MODE, as MIOpen sets for v30, and
    // F_BIAS (the fused-bias path of its conv + bias fusion) when a bias is given
    constexpr uint64_t kFlags = (1u << 9) | (1u << 10) | (1u << 14);
    constexpr uint64_t kBias = 1u << 7;
    // F_REVERSE_R | F_REVERSE_S | F_FLIP_K_C, MIOpen's backward-data flags
    constexpr uint64_t kBackward = (1u << 0) | (1u << 1) | (1u << 2);
    const uint32_t hw = static_cast<uint32_t>(H) * W, rs = static_cast<uint32_t>(R) * S;
    const uint32_t ohw = static_cast<uint32_t>(out_h) * out_w;
    WinoArgs args{};
    args.N = N, args.C = C, args.H = H, args.W = W, args.K = K;
    args.n_groups = n_groups;
    args.flags = kFlags | (bias.has_value() ? kBias : 0) | (transposed ? kBackward : 0);
    args.in = x.data(), args.weights = w.data(), args.out = out.data();
    args.R = R, args.S = S;
    args.pad_h = transposed ? R - 1 - pad_h : pad_h;
    args.pad_w = transposed ? S - 1 - pad_w : pad_w;
    args.out_h = out_h, args.out_w = out_w;
    args.bias = opt_data(bias);
    const uint32_t d[4] = {C * hw, hw, static_cast<uint32_t>(W), 1};
    // w is read as [K, C, R, S], or for a transposed conv as torch's [C, K, R, S]
    const uint32_t f[4] = {transposed ? rs : C * rs, transposed ? K * rs : rs, static_cast<uint32_t>(S), 1};
    const uint32_t o[4] = {K * ohw, ohw, static_cast<uint32_t>(out_w), 1};
    std::memcpy(args.d_strides, d, sizeof(d));
    std::memcpy(args.f_strides, f, sizeof(f));
    std::memcpy(args.o_strides, o, sizeof(o));
    args.G = 1, args.d_G_stride = d[0], args.f_G_stride = K * f[0], args.o_G_stride = o[0];
    size_t size = sizeof(args);
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                      HIP_LAUNCH_PARAM_END};
    if (hipModuleLaunchKernel(wino_function(variant), n_groups, 1, 1, 256, 1, 1, 0,
                              reinterpret_cast<hipStream_t>(stream_ptr), nullptr, config) != hipSuccess) {
        (void)hipGetLastError();
        throw std::runtime_error(std::string(kFn) + ": launch failed");
    }
}

// out[0] = the power of two the packed convs scale x (or, with scale_weight, the weight) by,
// from the largest |x| and |w| of two dense float tensors. bits is a zeroed two-element
// int32 scratch.
void packed_acc_scale(nb::ndarray<> x, nb::ndarray<> w, nb::ndarray<> bits, nb::ndarray<> out,
                      float stage_ratio, bool scale_weight, uintptr_t stream_ptr) {
    constexpr const char* kFn = "packed_acc_scale";
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(w, 0, 2, kFn, "w");
    require_dtype(out, 0, 0, kFn, "out");
    require_len(out, 1, kFn, "out");
    if (bits.dtype() != nb::dtype<int32_t>() || bits.size() < 2) {
        throw std::runtime_error(std::string(kFn) + ": bits must be two int32");
    }
    launch_packed_acc_scale_kernel(x.data(), map_dtype_to_code(x.dtype()),
                                   static_cast<int64_t>(x.size()), w.data(),
                                   map_dtype_to_code(w.dtype()), static_cast<int64_t>(w.size()),
                                   bits.data(), out.data(), stage_ratio, scale_weight,
                                   reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Packed [N, A, B] x -> packed [N, B, AP] out, each element divided by divisor[0] and each
// output row's tail (a >= A) zero-filled.
void transpose_cast(nb::ndarray<> x, nb::ndarray<> out, int N, int A, int B,
                    nb::ndarray<> divisor, uintptr_t stream_ptr, int AP) {
    constexpr const char* kFn = "transpose_cast";
    require_nonneg(N, kFn, "N");
    require_nonneg(A, kFn, "A");
    require_nonneg(B, kFn, "B");
    if (AP == 0) {
        AP = A;
    }
    if (AP < A) {
        throw std::runtime_error(std::string(kFn) + ": AP must be at least A");
    }
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(out, 0, 2, kFn, "out");
    require_len(x, static_cast<int64_t>(N) * A * B, kFn, "x");
    require_len(out, static_cast<int64_t>(N) * AP * B, kFn, "out");
    require_dtype(divisor, 0, 0, kFn, "divisor");
    require_len(divisor, 1, kFn, "divisor");
    launch_transpose_cast_kernel(x.data(), map_dtype_to_code(x.dtype()), out.data(),
                                 map_dtype_to_code(out.dtype()), N, A, AP, B, divisor.data(),
                                 reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void quantize_int8_rowwise(nb::ndarray<> x, nb::ndarray<> q, nb::ndarray<> scales, int M, int K,
                           uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_int8_rowwise";
    require_nonneg(M, kFn, "M");
    require_nonneg(K, kFn, "K");
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(q, 4, 4, kFn, "q");
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(q, static_cast<int64_t>(M) * K, kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");

    launch_quantize_int8_rowwise_kernel(x.data(), map_dtype_to_code(x.dtype()), q.data(),
                                        scales.data(), M, K,
                                        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// act_code folds an activation into the rotation's load. rms_norm (code 3) reads a
// K-element act_weight in x's dtype and act_eps.
void quantize_int8_convrot(nb::ndarray<> x, nb::ndarray<> q, nb::ndarray<> scales,
                           OptArray spill_rotated, OptArray spill_partials, int M, int K,
                           int group_size, int act_code, uintptr_t stream_ptr,
                           OptArray act_weight = std::nullopt, float act_eps = 0.0f) {
    constexpr const char* kFn = "quantize_int8_convrot";
    require_nonneg(M, kFn, "M");
    require_convrot_group(K, group_size, kFn);
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(q, 4, 4, kFn, "q");
    // K is the activated (written) width; swiglu (code 2, see INPUT_ACT_TO_CODE)
    // reads a [gate | up] row twice as wide. The launcher rejects unknown codes.
    const int64_t in_width = act_code == 2 ? 2 : 1;
    require_len(x, static_cast<int64_t>(M) * K * in_width, kFn, "x");
    require_len(q, static_cast<int64_t>(M) * K, kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");

    void* spill_rotated_ptr = nullptr;
    void* spill_partials_ptr = nullptr;
    if (spill_rotated.has_value()) {
        require_dtype(*spill_rotated, 0, 2, kFn, "spill_rotated");
        require_len(*spill_rotated, static_cast<int64_t>(M) * K, kFn, "spill_rotated");
        if (map_dtype_to_code(spill_rotated->dtype()) != map_dtype_to_code(x.dtype())) {
            throw std::runtime_error(std::string(kFn) + ": spill_rotated dtype must match x");
        }
        spill_rotated_ptr = spill_rotated->data();
    }
    if (spill_partials.has_value()) {
        require_dtype(*spill_partials, 0, 0, kFn, "spill_partials");
        require_len(*spill_partials, static_cast<int64_t>(M) * (K / 256), kFn, "spill_partials");
        spill_partials_ptr = spill_partials->data();
    }
    if (act_code == 3) {
        if (!act_weight.has_value()) {
            throw std::runtime_error(std::string(kFn) + ": rms_norm requires act_weight");
        }
        if (map_dtype_to_code(act_weight->dtype()) != map_dtype_to_code(x.dtype())) {
            throw std::runtime_error(std::string(kFn) + ": act_weight dtype must match x");
        }
        require_len(*act_weight, K, kFn, "act_weight");
    }

    launch_quantize_int8_convrot_kernel(x.data(), map_dtype_to_code(x.dtype()), q.data(),
                                        scales.data(), spill_rotated_ptr, spill_partials_ptr, M, K,
                                        group_size, act_code,
                                        act_code == 3 ? act_weight->data() : nullptr, act_eps,
                                        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void quantize_int8_tensorwise(nb::ndarray<> x, nb::ndarray<> q, nb::ndarray<> scale,
                              nb::ndarray<> scratch, int64_t numel, uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_int8_tensorwise";
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(q, 4, 4, kFn, "q");
    require_len(x, numel, kFn, "x");
    require_len(q, numel, kFn, "q");
    require_scale_len(scale, 1, kFn, "scale");
    // scratch is the kernel's int32 atomic accumulator, not a float scale: it has
    // to be a single 4-byte element, and the kernel atomicMaxes into it, so it must
    // start at zero rather than carry a stale absmax from the caller's buffer.
    require_len(scratch, 1, kFn, "scratch");
    if (scratch.dtype().bits != 32) {
        throw std::runtime_error(std::string(kFn) + ": scratch must be a 32-bit element");
    }
    auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (hipMemsetAsync(scratch.data(), 0, sizeof(unsigned int), stream) != hipSuccess) {
        throw std::runtime_error(std::string(kFn) + ": failed to clear scratch");
    }

    launch_quantize_int8_tensorwise_kernel(x.data(), map_dtype_to_code(x.dtype()), q.data(),
                                           scale.data(), scratch.data(), numel, stream);
    check_hip_launch();
}

void dequantize_int8_simple(nb::ndarray<> q, nb::ndarray<> scale, nb::ndarray<> out,
                            int64_t inner_dim, int scale_mode, uintptr_t stream_ptr) {
    constexpr const char* kFn = "dequantize_int8_simple";
    require_dtype(q, 4, 4, kFn, "q");
    require_scale_len(scale, 0, kFn, "scale");
    require_dtype(out, 0, 2, kFn, "out");
    if (out.size() != q.size()) {
        throw std::runtime_error(std::string(kFn) + ": output shape mismatch");
    }
    if (scale_mode < 0 || scale_mode > 2) {
        throw std::runtime_error(std::string(kFn) + ": invalid scale mode");
    }

    const int64_t numel = static_cast<int64_t>(q.size());
    if (numel > 0) {
        if (inner_dim <= 0) {
            throw std::runtime_error(std::string(kFn) + ": inner_dim must be positive");
        }
        size_t expected_scale = 1;
        if (scale_mode == 1) {
            expected_scale = q.size();
        } else if (scale_mode == 2) {
            if (numel % inner_dim != 0) {
                throw std::runtime_error(
                    std::string(kFn) + ": numel must be divisible by inner_dim");
            }
            expected_scale = static_cast<size_t>(numel / inner_dim);
        }
        if (scale.size() != expected_scale) {
            throw std::runtime_error(
                std::string(kFn) + ": scale has " + std::to_string(scale.size()) +
                " elements, expected " + std::to_string(expected_scale));
        }
    }

    launch_dequantize_int8_simple_kernel(
        q.data(), scale.data(), out.data(), numel, inner_dim, scale_mode,
        map_dtype_to_code(out.dtype()), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void dequantize_int8_convrot_weight(nb::ndarray<> q, nb::ndarray<> scale, nb::ndarray<> out,
                                    int M, int K, int group_size, uintptr_t stream_ptr) {
    constexpr const char* kFn = "dequantize_int8_convrot_weight";
    require_nonneg(M, kFn, "M");
    require_convrot_group(K, group_size, kFn);
    require_dtype(q, 4, 4, kFn, "q");
    require_scale_len(scale, 0, kFn, "scale");
    require_dtype(out, 0, 2, kFn, "out");
    require_len(q, static_cast<int64_t>(M) * K, kFn, "q");
    require_len(out, static_cast<int64_t>(M) * K, kFn, "out");
    if (q.size() != out.size() ||
        q.size() != static_cast<size_t>(static_cast<int64_t>(M) * K)) {
        throw std::runtime_error(std::string(kFn) + ": input/output shape mismatch");
    }
    if (scale.size() != 1 && scale.size() != static_cast<size_t>(M)) {
        throw std::runtime_error(
            std::string(kFn) + ": scale must contain one value or one value per row");
    }

    launch_dequantize_int8_convrot_weight_kernel(
        q.data(), scale.data(), out.data(), M, K, static_cast<int>(scale.size()),
        group_size, map_dtype_to_code(out.dtype()),
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void convrot_quant_int4(nb::ndarray<> x, nb::ndarray<> q, nb::ndarray<> scales, int M, int K,
                        int group_size, uintptr_t stream_ptr) {
    constexpr const char* kFn = "convrot_quant_int4";
    require_nonneg(M, kFn, "M");
    require_convrot_group(K, group_size, kFn);
    if (K % 2 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be even, got " + std::to_string(K));
    }
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(q, 4, 4, kFn, "q");
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(q, static_cast<int64_t>(M) * (K / 2), kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");

    launch_convrot_quant_int4_kernel(x.data(), map_dtype_to_code(x.dtype()), q.data(),
                                     scales.data(), M, K, group_size,
                                     reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void unpack_int4(nb::ndarray<> q, nb::ndarray<> out, int64_t nbytes, uintptr_t stream_ptr) {
    constexpr const char* kFn = "unpack_int4";
    require_dtype(q, 4, 4, kFn, "q");
    require_dtype(out, 4, 4, kFn, "out");
    require_len(q, nbytes, kFn, "q");
    require_len(out, nbytes * 2, kFn, "out");  // one byte unpacks to two nibbles

    launch_unpack_int4_kernel(q.data(), out.data(), nbytes,
                              reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// scale_code names the s_rel storage: 0 float32, 5 e4m3 (crossing as uint8, as
// elsewhere). codebook is optional; without it the levels are uniform.
// Fused ConvRot + W4A8/W6A8 requantize from the raw weight [N, K]: packed codes
// [N, K*bits/8], raw e4m3 s_rel [N, K/group_size] and f32 s_channel [N] in one launch.
// codebook is 16 floats at 4 bits and ignored at 6. The rotation reads 16-byte
// vectors, so the weight has to start 16-byte aligned.
void quantize_wxa8_convrot_fused(nb::ndarray<> weight, nb::ndarray<> codebook,
                                 nb::ndarray<> packed, nb::ndarray<> s_rel,
                                 nb::ndarray<> s_channel, int N, int K, int bits, int group_size,
                                 bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_wxa8_convrot_fused";
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    if (!(((bits == 3 || bits == 4) && group_size == 16) ||
          ((bits == 5 || bits == 6) && (group_size == 16 || group_size == 32 || group_size == 64)))) {
        throw std::runtime_error(std::string(kFn) +
                                 ": bits/group_size must be 3/16, 4/16, 5/{16,32,64} or 6/{16,32,64}");
    }
    if (K % 256 != 0 || K % group_size != 0) {
        throw std::runtime_error(std::string(kFn) +
                                 ": K must be a multiple of 256 and of group_size");
    }
    require_dtype(weight, 1, 2, kFn, "weight");
    require_dtype(packed, 4, 4, kFn, "packed");
    require_dtype(s_rel, 3, 3, kFn, "s_rel");
    require_scale_len(s_channel, static_cast<size_t>(N), kFn, "s_channel");
    if (bits == 3 || bits == 4) {
        require_scale_len(codebook, bits == 4 ? 16 : 8, kFn, "codebook");
    }
    require_len(weight, static_cast<int64_t>(N) * K, kFn, "weight");
    require_len(packed, static_cast<int64_t>(N) * K * bits / 8, kFn, "packed");
    require_len(s_rel, static_cast<int64_t>(N) * (K / group_size), kFn, "s_rel");
    if (reinterpret_cast<uintptr_t>(weight.data()) % 16 != 0) {
        throw std::runtime_error(std::string(kFn) + ": weight must be 16-byte aligned");
    }

    launch_quantize_wxa8_convrot_fused_kernel(
        weight.data(), (bits == 3 || bits == 4) ? codebook.data() : nullptr, packed.data(), s_rel.data(),
        s_channel.data(), N, K, bits, group_size, map_dtype_to_code(weight.dtype()), stochastic,
        seed, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Staged W4A8 requantize of an already rotated [N, K] weight (float32, float16 or
// bfloat16): packed int4 codes [N, K/2], raw e4m3 s_rel [N, K/16], f32 s_channel [N].
// Takes what the fused kernel declines: fp32 weights and rows too wide for its LDS row.
void quantize_w4a8_convrot(nb::ndarray<> rotated, nb::ndarray<> codebook, nb::ndarray<> packed,
                           nb::ndarray<> s_rel, nb::ndarray<> s_channel, int N, int K,
                           bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_w4a8_convrot";
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    if (K % 16 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be a multiple of 16");
    }
    require_dtype(rotated, 0, 2, kFn, "rotated");
    require_dtype(packed, 4, 4, kFn, "packed");
    require_dtype(s_rel, 3, 3, kFn, "s_rel");
    require_scale_len(s_channel, static_cast<size_t>(N), kFn, "s_channel");
    require_scale_len(codebook, 16, kFn, "codebook");
    require_len(rotated, static_cast<int64_t>(N) * K, kFn, "rotated");
    require_len(packed, static_cast<int64_t>(N) * (K / 2), kFn, "packed");
    require_len(s_rel, static_cast<int64_t>(N) * (K / 16), kFn, "s_rel");

    launch_quantize_w4a8_convrot_kernel(rotated.data(), codebook.data(), packed.data(),
                                        s_rel.data(), s_channel.data(), N, K,
                                        map_dtype_to_code(rotated.dtype()), stochastic, seed,
                                        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Code width implied by the packed [N, K * bits / 8] row: K/2 bytes at 4 bits,
// 3K/4 at 6. The length checks only bound the buffer from below, so the width is
// read from the shape rather than inferred from the element count. 6-bit storage
// is uniform, needs K % 32 so rows and the high plane stay aligned, and a group a
// multiple of 16 so one scale covers each decode vector.
static int w4a8_bits(const nb::ndarray<>& qdata, int N, int K, int group_size,
                     bool has_codebook, const char* fn) {
    if (qdata.ndim() != 2 || static_cast<int64_t>(qdata.shape(0)) != N) {
        throw std::runtime_error(std::string(fn) + ": qdata must be [N, K * bits / 8]");
    }
    const int64_t cols = static_cast<int64_t>(qdata.shape(1));
    if (K == 0) {
        return 4;
    }
    const int64_t bits = cols * 8 / K;
    if ((bits < 3 || bits > 6) || cols * 8 != static_cast<int64_t>(K) * bits) {
        throw std::runtime_error(std::string(fn) +
                                 ": packed width must be 3K/8, K/2, 5K/8 or 3K/4 (3/4/5/6-bit)");
    }
    if (bits == 6 && (K % 32 != 0 || group_size < 16 || group_size % 16 != 0)) {
        throw std::runtime_error(std::string(fn) +
                                 ": 6-bit storage needs K % 32 == 0 and group_size a "
                                 "multiple of 16");
    }
    if (bits == 6 && has_codebook) {
        throw std::runtime_error(std::string(fn) + ": 6-bit storage has no codebook");
    }
    if ((bits == 3 || bits == 5) &&
        (K % 64 != 0 || group_size < 16 || group_size % 16 != 0)) {
        throw std::runtime_error(std::string(fn) +
                                 ": 3/5-bit storage needs K % 64 == 0 and group_size a multiple of 16");
    }
    if (bits == 3 && !has_codebook) {
        throw std::runtime_error(std::string(fn) + ": 3-bit storage needs its 8-entry codebook");
    }
    if (bits == 5 && has_codebook) {
        throw std::runtime_error(std::string(fn) + ": 5-bit storage has no codebook");
    }
    return static_cast<int>(bits);
}

void dequant_int4_grouped_to_int8(nb::ndarray<> qdata, nb::ndarray<> s_rel, int scale_code,
                                  OptArray codebook, nb::ndarray<> out, int N, int K,
                                  int group_size, uintptr_t stream_ptr) {
    constexpr const char* kFn = "dequant_int4_grouped_to_int8";
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_positive(group_size, kFn, "group_size");
    if (scale_code != 0 && scale_code != 5) {
        throw std::runtime_error(std::string(kFn) + ": s_rel must be float32 or float8_e4m3fn");
    }
    if (K % group_size != 0) {
        throw std::runtime_error(std::string(kFn) + ": group_size must divide K");
    }
    require_dtype(qdata, 4, 4, kFn, "qdata");
    require_dtype(out, 4, 4, kFn, "out");
    require_dtype(s_rel, scale_code == 0 ? 0 : 3, scale_code == 0 ? 0 : 3, kFn, "s_rel");
    const int bits = w4a8_bits(qdata, N, K, group_size, codebook.has_value(), kFn);
    require_len(qdata, static_cast<int64_t>(N) * K * bits / 8, kFn, "qdata");
    require_len(out, static_cast<int64_t>(N) * K, kFn, "out");
    require_len(s_rel, static_cast<int64_t>(N) * (K / group_size), kFn, "s_rel");
    if (codebook.has_value()) {
        require_scale_len(*codebook, bits == 3 ? 8 : 16, kFn, "codebook");
    }

    launch_dequant_int4_grouped_to_int8_kernel(
        qdata.data(), s_rel.data(), scale_code, opt_data(codebook), out.data(), N, K, group_size,
        bits, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Chunked W4A8: decode chunk_cols weight columns at a time and run the INT8 GEMM
// on each chunk, writing an N-wide slice of out. xq/xs are the already rotated and
// quantized activation, so the loop only touches the weight.
void w4a8_int8_gemm_chunked(nb::ndarray<> xq, nb::ndarray<> qdata, nb::ndarray<> s_rel,
                            int scale_code, OptArray codebook, nb::ndarray<> s_channel,
                            nb::ndarray<> xs, OptArray bias, nb::ndarray<> workspace,
                            nb::ndarray<> out, int M, int N, int K, int group_size, int chunk_cols,
                            int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "w4a8_int8_gemm_chunked";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_positive(group_size, kFn, "group_size");
    require_positive(chunk_cols, kFn, "chunk_cols");
    if (scale_code != 0 && scale_code != 5) {
        throw std::runtime_error(std::string(kFn) + ": s_rel must be float32 or float8_e4m3fn");
    }
    if (K % group_size != 0) {
        throw std::runtime_error(std::string(kFn) + ": group_size must divide K");
    }
    require_dtype(xq, 4, 4, kFn, "xq");
    require_dtype(qdata, 4, 4, kFn, "qdata");
    require_dtype(workspace, 4, 4, kFn, "workspace");
    require_dtype(out, 0, 2, kFn, "out");
    require_out_matches(out, out_code, kFn);
    require_dtype(s_rel, scale_code == 0 ? 0 : 3, scale_code == 0 ? 0 : 3, kFn, "s_rel");
    require_len(xq, static_cast<int64_t>(M) * K, kFn, "xq");
    const int bits = w4a8_bits(qdata, N, K, group_size, codebook.has_value(), kFn);
    require_len(qdata, static_cast<int64_t>(N) * K * bits / 8, kFn, "qdata");
    require_len(s_rel, static_cast<int64_t>(N) * (K / group_size), kFn, "s_rel");
    require_len(out, static_cast<int64_t>(M) * N, kFn, "out");
    // Every chunk decodes into the same scratch, so it has to hold the widest one.
    require_len(workspace, static_cast<int64_t>(chunk_cols < N ? chunk_cols : N) * K, kFn,
                "workspace");
    require_scale_len(s_channel, static_cast<size_t>(N), kFn, "s_channel");
    require_scale_len(xs, static_cast<size_t>(M), kFn, "xs");
    require_bias(bias, N, kFn);
    if (codebook.has_value()) {
        require_scale_len(*codebook, bits == 3 ? 8 : 16, kFn, "codebook");
    }

    launch_w4a8_int8_gemm_chunked_kernel(
        xq.data(), qdata.data(), s_rel.data(), scale_code, opt_data(codebook), s_channel.data(),
        xs.data(), opt_data(bias), opt_code(bias), workspace.data(), out.data(), M, N, K,
        group_size, chunk_cols, bits, out_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Decode W4A8: one wave per output column dequantizes the INT4 weight in registers
// and dots it against the INT8 activation, with no workspace in between. Returns
// false when the shape is outside its envelope so the caller runs the chunked
// path instead; the two agree bit for bit where both apply.
bool w4a8_codebook_gemv(nb::ndarray<> xq, nb::ndarray<> qdata, nb::ndarray<> s_rel,
                        OptArray codebook, nb::ndarray<> s_channel, nb::ndarray<> xs,
                        OptArray bias, nb::ndarray<> out, int M, int N, int K, int group_size,
                        int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "w4a8_codebook_gemv";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_positive(group_size, kFn, "group_size");
    if (K % group_size != 0) {
        throw std::runtime_error(std::string(kFn) + ": group_size must divide K");
    }
    require_dtype(xq, 4, 4, kFn, "xq");
    require_dtype(qdata, 4, 4, kFn, "qdata");
    require_dtype(out, 0, 2, kFn, "out");
    require_out_matches(out, out_code, kFn);
    // The kernel reads the group scale as raw e4m3 bytes; an fp32 s_rel stays on
    // the chunked path, which dispatches on scale_code.
    require_dtype(s_rel, 3, 3, kFn, "s_rel");
    require_len(xq, static_cast<int64_t>(M) * K, kFn, "xq");
    const int bits = w4a8_bits(qdata, N, K, group_size, codebook.has_value(), kFn);
    require_len(qdata, static_cast<int64_t>(N) * K * bits / 8, kFn, "qdata");
    require_len(s_rel, static_cast<int64_t>(N) * (K / group_size), kFn, "s_rel");
    require_len(out, static_cast<int64_t>(M) * N, kFn, "out");
    require_scale_len(s_channel, static_cast<size_t>(N), kFn, "s_channel");
    require_scale_len(xs, static_cast<size_t>(M), kFn, "xs");
    require_bias(bias, N, kFn);
    if (codebook.has_value()) {
        require_scale_len(*codebook, bits == 3 ? 8 : 16, kFn, "codebook");
    }

    const bool used = launch_w4a8_codebook_gemv_kernel(
        xq.data(), qdata.data(), s_rel.data(), opt_data(codebook), s_channel.data(), xs.data(),
        opt_data(bias), opt_code(bias), out.data(), out_code, M, N, K, group_size, bits,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return used;
}

// subtract_mean selects LayerNorm (adaln) or RMSNorm (rms_adaln) statistics.
static void adaln_impl(const char* kFn, nb::ndarray<>& x, nb::ndarray<>& scale,
                       nb::ndarray<>& shift, nb::ndarray<>& out, int N, int D, int scale_group,
                       int shift_group, float eps, bool subtract_mean, uintptr_t stream_ptr) {
    require_nonneg(N, kFn, "N");
    require_nonneg(D, kFn, "D");
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(out, 0, 2, kFn, "out");
    require_dtype(scale, 0, 2, kFn, "scale");
    require_dtype(shift, 0, 2, kFn, "shift");
    // The launcher gets one dtype code (x's) and writes out at that width, so a
    // wider x than out would overrun the output buffer.
    if (map_dtype_to_code(out.dtype()) != map_dtype_to_code(x.dtype())) {
        throw std::runtime_error(std::string(kFn) + ": out must have the same dtype as x");
    }
    require_len(x, static_cast<int64_t>(N) * D, kFn, "x");
    require_len(out, static_cast<int64_t>(N) * D, kFn, "out");
    // The kernel reads scale[(row / scale_group) * D + i] for row < N, i < D. An
    // empty input divides by nothing and launches no blocks, and the group sizes
    // the caller derives from it are 0, so only constrain them when there are rows.
    if (N > 0 && D > 0) {
        require_positive(scale_group, kFn, "scale_group");
        require_positive(shift_group, kFn, "shift_group");
        require_len(scale, (static_cast<int64_t>(N - 1) / scale_group + 1) * D, kFn, "scale");
        require_len(shift, (static_cast<int64_t>(N - 1) / shift_group + 1) * D, kFn, "shift");
    }

    launch_adaln_kernel(x.data(), scale.data(), shift.data(), out.data(), N, D, scale_group,
                        shift_group, eps, map_dtype_to_code(x.dtype()),
                        map_dtype_to_code(scale.dtype()), map_dtype_to_code(shift.dtype()),
                        subtract_mean, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Per-frame GroupNorm + SiLU + causal conv padding over NDHWC storage. weight and
// bias absent -> pad only, and the workspace is not read.
void group_norm_silu_pad3d(nb::ndarray<> x, OptArray weight, OptArray bias, nb::ndarray<> out,
                           OptArray workspace, int B, int C, int T, int H, int W, int num_groups,
                           float eps, int left, int right, int top, int bottom, int front,
                           bool silu, bool zero_pad, uintptr_t stream_ptr) {
    constexpr const char* kFn = "group_norm_silu_pad3d";
    require_nonneg(B, kFn, "B");
    require_positive(C, kFn, "C");
    require_nonneg(T, kFn, "T");
    require_nonneg(H, kFn, "H");
    require_nonneg(W, kFn, "W");
    require_nonneg(left, kFn, "left");
    require_nonneg(right, kFn, "right");
    require_nonneg(top, kFn, "top");
    require_nonneg(bottom, kFn, "bottom");
    require_nonneg(front, kFn, "front");
    const int code = map_dtype_to_code(x.dtype());
    if (code != 1 && code != 2) {
        throw std::runtime_error(std::string(kFn) + ": x must be float16 or bfloat16");
    }
    require_dtype(out, code, code, kFn, "out");
    require_len(x, static_cast<int64_t>(B) * C * T * H * W, kFn, "x");
    require_len(out,
                static_cast<int64_t>(B) * C * (T + static_cast<int64_t>(front)) *
                    (H + static_cast<int64_t>(top) + bottom) *
                    (W + static_cast<int64_t>(left) + right),
                kFn, "out");
    if (weight.has_value() != bias.has_value()) {
        throw std::runtime_error(std::string(kFn) + ": weight and bias must be given together");
    }
    if (weight.has_value()) {
        require_positive(num_groups, kFn, "num_groups");
        require_dtype(*weight, code, code, kFn, "weight");
        require_dtype(*bias, code, code, kFn, "bias");
        require_len(*weight, C, kFn, "weight");
        require_len(*bias, C, kFn, "bias");
        if (!workspace.has_value()) {
            throw std::runtime_error(std::string(kFn) + ": the norm needs a workspace");
        }
        require_dtype(*workspace, 0, 0, kFn, "workspace");
        const int64_t chunks = (static_cast<int64_t>(H) * W + 1023) / 1024;
        require_len(*workspace, 2 * static_cast<int64_t>(B) * T * (chunks * C + num_groups), kFn,
                    "workspace");
    }
    launch_group_norm_silu_pad3d(x.data(), opt_data(weight), opt_data(bias), out.data(),
                                 weight.has_value() ? workspace->data() : nullptr, B, C, T, H, W,
                                 num_groups, eps, left, right, top, bottom, front, silu, zero_pad,
                                 code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Fused 3D neighborhood attention. Every extent is caller-supplied and the kernel
// indexes up to it, so the operands are sized here rather than trusted.
void na3d(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> out, int batch,
          int t_size, int h_size, int w_size, int num_heads, int head_dim, int kt, int kh, int kw,
          int causal_t, int causal_h, int causal_w, float scale, int dtype_code,
          uintptr_t stream_ptr) {
    constexpr const char* kFn = "na3d";
    require_positive(batch, kFn, "batch");
    require_positive(t_size, kFn, "t_size");
    require_positive(h_size, kFn, "h_size");
    require_positive(w_size, kFn, "w_size");
    require_positive(num_heads, kFn, "num_heads");
    require_positive(head_dim, kFn, "head_dim");
    require_positive(kt, kFn, "kt");
    require_positive(kh, kFn, "kh");
    require_positive(kw, kFn, "kw");
    if (dtype_code != 1 && dtype_code != 2) {
        throw std::runtime_error(std::string(kFn) + ": q must be float16 or bfloat16");
    }
    // The kernel reads k and v off bare pointers with q's extents, so a differing
    // dtype or a shorter operand is an out-of-bounds device read.
    const int64_t need = static_cast<int64_t>(batch) * t_size * h_size * w_size * num_heads *
                         head_dim;
    require_dtype(q, dtype_code, dtype_code, kFn, "q");
    require_dtype(k, dtype_code, dtype_code, kFn, "k");
    require_dtype(v, dtype_code, dtype_code, kFn, "v");
    require_dtype(out, dtype_code, dtype_code, kFn, "out");
    require_len(q, need, kFn, "q");
    require_len(k, need, kFn, "k");
    require_len(v, need, kFn, "v");
    require_len(out, need, kFn, "out");

    launch_na3d_kernel(q.data(), k.data(), v.data(), out.data(), batch, t_size, h_size, w_size,
                       num_heads, head_dim, kt, kh, kw, causal_t, causal_h, causal_w, scale,
                       dtype_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void adaln(nb::ndarray<> x, nb::ndarray<> scale, nb::ndarray<> shift, nb::ndarray<> out, int N,
           int D, int scale_group, int shift_group, float eps, uintptr_t stream_ptr) {
    adaln_impl("adaln", x, scale, shift, out, N, D, scale_group, shift_group, eps,
               /*subtract_mean=*/true, stream_ptr);
}

void rms_adaln(nb::ndarray<> x, nb::ndarray<> scale, nb::ndarray<> shift, nb::ndarray<> out, int N,
               int D, int scale_group, int shift_group, float eps, uintptr_t stream_ptr) {
    adaln_impl("rms_adaln", x, scale, shift, out, N, D, scale_group, shift_group, eps,
               /*subtract_mean=*/false, stream_ptr);
}

// x is (batch, dim1, dim2, head_dim); freqs is (fb, fd1, fd2, rot_dim/2, 2, 2).
// Shapes and strides are read off the arrays so the broadcast rules stay in one
// place rather than being recomputed on the Python side. Shared by apply_rope and
// rms_rope, which index both tensors the same way. rot_dim is the rotated head-dim
// prefix; 0 rotates everything.
static int64_t require_rope_shapes(const nb::ndarray<>& x, const nb::ndarray<>& freqs,
                                   const char* fn, int64_t rot_dim = 0) {
    // map_dtype_to_code returns -1 for anything else, which the device decoder
    // would misread; the other operands are checked against x's dtype separately.
    require_dtype(x, 0, 2, fn, "x");
    require_dtype(freqs, 0, 2, fn, "freqs_cis");
    if (x.ndim() != 4) throw std::runtime_error(std::string(fn) + " expects a 4D input");
    if (freqs.ndim() != 6) throw std::runtime_error(std::string(fn) + " expects a 6D freqs_cis");

    // Only the rotated prefix is paired, so an odd head_dim is fine as long as the
    // resolved rot is even: the leftover tail is norm-only. apply_rope stays
    // covered because its rot resolves to head_dim.
    const int64_t head_dim = static_cast<int64_t>(x.shape(3));
    const int64_t rot = rot_dim > 0 ? rot_dim : head_dim;
    if (rot % 2 != 0 || rot > head_dim) {
        throw std::runtime_error(std::string(fn) + " expects an even rot_dim <= head_dim");
    }

    // The kernel indexes freqs as (fb, fd1, fd2, rot_dim/2, 2, 2), broadcasting a
    // leading dim only when it is 1. Anything else walks off the end of the array.
    if (freqs.shape(3) != static_cast<size_t>(rot / 2) || freqs.shape(4) != 2 ||
        freqs.shape(5) != 2) {
        throw std::runtime_error(std::string(fn) +
                                 " expects freqs_cis trailing dims (rot_dim/2, 2, 2)");
    }
    for (size_t i = 0; i < 3; ++i) {
        if (freqs.shape(i) != 1 && freqs.shape(i) != x.shape(i)) {
            throw std::runtime_error(
                std::string(fn) +
                " expects each leading freqs_cis dim to be 1 or match the input");
        }
    }
    return rot;
}

// An output is walked with its own strides, so it only has to match the extents.
static void require_rope_extents(const nb::ndarray<>& x, const nb::ndarray<>& t, const char* name,
                                 const char* fn) {
    if (t.ndim() != 4 || t.dtype() != x.dtype()) {
        throw std::runtime_error(std::string(fn) + " expects " + name +
                                 " to be 4D with the input's dtype");
    }
    for (size_t i = 0; i < 4; ++i) {
        if (t.shape(i) != x.shape(i)) {
            throw std::runtime_error(std::string(fn) + " expects " + name +
                                     " to have the input's shape");
        }
    }
}

// A q/k pair is read off one set of strides and one dtype code, so the two have
// to agree on both. The stride of a length-1 axis is skipped: it is only ever
// multiplied by index zero.
static void require_rope_layout(const nb::ndarray<>& x, const nb::ndarray<>& t, const char* name,
                                const char* fn) {
    require_rope_extents(x, t, name, fn);
    for (size_t i = 0; i < 4; ++i) {
        if (x.shape(i) > 1 && t.stride(i) != x.stride(i)) {
            throw std::runtime_error(std::string(fn) + " expects " + name +
                                     " to have the input's strides");
        }
    }
}

void apply_rope(nb::ndarray<> xq, OptArray xk, nb::ndarray<> freqs, nb::ndarray<> xq_out,
                OptArray xk_out, bool split_half, uintptr_t stream_ptr) {
    constexpr const char* kFn = "apply_rope";
    require_rope_shapes(xq, freqs, kFn);

    if (xk.has_value() != xk_out.has_value()) {
        throw std::runtime_error("apply_rope expects xk and xk_out together or not at all");
    }
    // Inputs share one stride set and outputs another, so the two sets are
    // independent: xq may be a strided view while xq_out is dense.
    require_rope_extents(xq, xq_out, "xq_out", kFn);
    if (xk.has_value()) {
        require_rope_layout(xq, *xk, "xk", kFn);
        require_rope_layout(xq_out, *xk_out, "xk_out", kFn);
    }

    launch_apply_rope_kernel(
        xq.data(), xk.has_value() ? xk->data() : nullptr, freqs.data(), xq_out.data(),
        xk_out.has_value() ? xk_out->data() : nullptr,
        static_cast<int64_t>(xq.shape(0)), static_cast<int64_t>(xq.shape(1)),
        static_cast<int64_t>(xq.shape(2)), static_cast<int64_t>(xq.shape(3)),
        static_cast<int64_t>(freqs.shape(0)), static_cast<int64_t>(freqs.shape(1)),
        static_cast<int64_t>(freqs.shape(2)),
        static_cast<int64_t>(xq.stride(0)), static_cast<int64_t>(xq.stride(1)),
        static_cast<int64_t>(xq.stride(2)), static_cast<int64_t>(xq.stride(3)),
        static_cast<int64_t>(xq_out.stride(0)), static_cast<int64_t>(xq_out.stride(1)),
        static_cast<int64_t>(xq_out.stride(2)), static_cast<int64_t>(xq_out.stride(3)),
        static_cast<int64_t>(freqs.stride(0)), static_cast<int64_t>(freqs.stride(1)),
        static_cast<int64_t>(freqs.stride(2)), static_cast<int64_t>(freqs.stride(3)),
        static_cast<int64_t>(freqs.stride(4)), static_cast<int64_t>(freqs.stride(5)),
        map_dtype_to_code(xq.dtype()), map_dtype_to_code(freqs.dtype()), split_half,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Fused RMSNorm + RoPE. Same operand layout as apply_rope, plus a per-head_dim
// weight for each input.
void rms_rope(nb::ndarray<> q, OptArray k, nb::ndarray<> freqs, nb::ndarray<> q_scale,
              OptArray k_scale, nb::ndarray<> q_out, OptArray k_out, float epsilon,
              bool split_half, uintptr_t stream_ptr, int64_t rot_dim) {
    constexpr const char* kFn = "rms_rope";
    const int64_t rot = require_rope_shapes(q, freqs, kFn, rot_dim);

    // k, its scale and its output are one operand set.
    if (k.has_value() != k_out.has_value() || k.has_value() != k_scale.has_value()) {
        throw std::runtime_error("rms_rope expects k, k_scale and k_out together or not at all");
    }
    require_rope_extents(q, q_out, "q_out", kFn);
    if (k.has_value()) {
        require_rope_layout(q, *k, "k", kFn);
        require_rope_layout(q_out, *k_out, "k_out", kFn);
    }

    // The weight is indexed by element within the row, so it needs one entry per
    // head_dim, decoded with a single code shared by both weights.
    const int64_t head_dim = static_cast<int64_t>(q.shape(3));
    require_dtype(q_scale, 0, 2, kFn, "q_scale");
    require_len(q_scale, head_dim, kFn, "q_scale");
    if (k_scale.has_value()) {
        if (k_scale->dtype() != q_scale.dtype()) {
            throw std::runtime_error("rms_rope expects k_scale to have q_scale's dtype");
        }
        require_len(*k_scale, head_dim, kFn, "k_scale");
    }

    launch_rms_rope_kernel(
        q.data(), k.has_value() ? k->data() : nullptr, freqs.data(), q_scale.data(),
        k_scale.has_value() ? k_scale->data() : nullptr, q_out.data(),
        k_out.has_value() ? k_out->data() : nullptr,
        static_cast<int64_t>(q.shape(0)), static_cast<int64_t>(q.shape(1)),
        static_cast<int64_t>(q.shape(2)), head_dim, rot,
        static_cast<int64_t>(freqs.shape(0)), static_cast<int64_t>(freqs.shape(1)),
        static_cast<int64_t>(freqs.shape(2)),
        static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(q.stride(1)),
        static_cast<int64_t>(q.stride(2)), static_cast<int64_t>(q.stride(3)),
        static_cast<int64_t>(q_out.stride(0)), static_cast<int64_t>(q_out.stride(1)),
        static_cast<int64_t>(q_out.stride(2)), static_cast<int64_t>(q_out.stride(3)),
        static_cast<int64_t>(freqs.stride(0)), static_cast<int64_t>(freqs.stride(1)),
        static_cast<int64_t>(freqs.stride(2)), static_cast<int64_t>(freqs.stride(3)),
        static_cast<int64_t>(freqs.stride(4)), static_cast<int64_t>(freqs.stride(5)),
        map_dtype_to_code(q.dtype()), map_dtype_to_code(freqs.dtype()),
        map_dtype_to_code(q_scale.dtype()), epsilon, split_half,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Float flash attention (ops/flash_attn.hip): q and o [B, Hq, Sq, D], k and v
// [B, Hk, Sk, D] with Hq a multiple of Hk, any strides but a unit last one, D 64, 128 or 256.
// q, k, v and o share fp32, fp16 or bf16, or decode rows at D 64/128 take fp32 q and o over
// fp16 k and v. mask is an additive [B, Hq, Sq, Sk] float tensor
// (broadcast dims as zero strides) or a uint8 keep mask; kv_lengths an int32 [B] count of
// valid keys. With num_splits > 1 o_accum ([splits, B, Hq, Sq, D]) and lse_accum
// ([splits, B, Hq, Sq]) are the fp32 scratch the combine pass reads.
void flash_attention(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, OptArray mask,
                     OptArray kv_lengths, nb::ndarray<> o, OptArray o_accum, OptArray lse_accum,
                     int num_splits, float scale, uintptr_t stream_ptr) {
    constexpr const char* kFn = "flash_attention";
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || o.ndim() != 4) {
        throw std::runtime_error(std::string(kFn) + ": q, k, v and o must be 4D");
    }
    const int batch = static_cast<int>(q.shape(0));
    const int heads_q = static_cast<int>(q.shape(1));
    const int q_len = static_cast<int>(q.shape(2));
    const int head_dim = static_cast<int>(q.shape(3));
    const int heads_kv = static_cast<int>(k.shape(1));
    const int kv_len = static_cast<int>(k.shape(2));
    require_positive(batch, kFn, "batch");
    require_positive(q_len, kFn, "q_len");
    require_positive(kv_len, kFn, "kv_len");
    require_positive(heads_kv, kFn, "heads_kv");
    if ((head_dim != 64 && head_dim != 128 && head_dim != 256) || heads_q % heads_kv != 0 ||
        static_cast<int>(k.shape(0)) != batch || static_cast<int>(k.shape(3)) != head_dim) {
        throw std::runtime_error(std::string(kFn) + ": invalid q/k dimensions");
    }
    for (int d = 0; d < 4; ++d) {
        if (v.shape(d) != k.shape(d)) throw std::runtime_error(std::string(kFn) + ": k/v shape mismatch");
        if (o.shape(d) != q.shape(d)) throw std::runtime_error(std::string(kFn) + ": o must match q's shape");
    }
    int code = map_dtype_to_code(q.dtype());
    require_dtype(q, 0, 2, kFn, "q");
    // one-wave blocks when a wave holds every row (16 at HD 64, 8 at HD 128)
    const bool few_rows = static_cast<int64_t>(heads_q / heads_kv) * q_len <= 32 / (head_dim / 16) * 2;
    const int kv_code = map_dtype_to_code(k.dtype());
    if (map_dtype_to_code(v.dtype()) != kv_code || map_dtype_to_code(o.dtype()) != code) {
        throw std::runtime_error(std::string(kFn) + ": k and v, and q and o, must share a dtype");
    }
    if (code == 0 && kv_code == 1 && few_rows && head_dim <= 128) {
        code = 3;  // fp32 decode over an fp16 KV cache
    } else if (kv_code != code) {
        throw std::runtime_error(std::string(kFn) + ": q, k, v and o must share a dtype (or fp32 q and o with fp16 k and v for decode rows at head dim 64 or 128)");
    }
    // Rows are read 8 elements (16 or 32 bytes) at a time and written 4 at a time.
    const nb::ndarray<>* rowed[] = {&q, &k, &v};
    for (const nb::ndarray<>* t : rowed) {
        if (t->stride(3) != 1 || t->stride(0) % 8 || t->stride(1) % 8 || t->stride(2) % 8 ||
            reinterpret_cast<uintptr_t>(t->data()) % 16) {
            throw std::runtime_error(std::string(kFn) + ": q, k and v need a unit last stride, strides that are multiples of 8 and 16-byte aligned data");
        }
    }
    if (o.stride(3) != 1 || o.stride(0) % 4 || o.stride(1) % 4 || o.stride(2) % 4 ||
        reinterpret_cast<uintptr_t>(o.data()) % 8) {
        throw std::runtime_error(std::string(kFn) + ": o needs a unit last stride and strides that are multiples of 4");
    }
    int mask_code = 0;
    if (mask.has_value()) {
        if (mask->ndim() != 4 || static_cast<int>(mask->shape(0)) != batch ||
            static_cast<int>(mask->shape(1)) != heads_q || static_cast<int>(mask->shape(2)) != q_len ||
            static_cast<int>(mask->shape(3)) != kv_len) {
            throw std::runtime_error(std::string(kFn) + ": mask must be [B, Hq, Sq, Sk] (broadcast as zero strides)");
        }
        mask_code = map_dtype_to_code(mask->dtype());
        require_code(mask_code, 0, 3, kFn, "mask dtype");
    }
    if (kv_lengths.has_value() &&
        (kv_lengths->ndim() != 1 || kv_lengths->size() != static_cast<size_t>(batch) ||
         kv_lengths->stride(0) != 1 ||
         kv_lengths->dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
         kv_lengths->dtype().bits != 32)) {
        throw std::runtime_error(std::string(kFn) + ": kv_lengths must be contiguous int32 [B]");
    }
    const size_t rows = static_cast<size_t>(batch) * heads_q * q_len;
    if (num_splits < 1 || num_splits > 64 ||
        (num_splits > 1 && (!o_accum.has_value() || !lse_accum.has_value() ||
                            map_dtype_to_code(o_accum->dtype()) != 0 ||
                            map_dtype_to_code(lse_accum->dtype()) != 0 ||
                            o_accum->size() != rows * head_dim * num_splits ||
                            lse_accum->size() != rows * num_splits))) {
        throw std::runtime_error(std::string(kFn) + ": invalid split workspace");
    }
    // Pinned host memory reports kDLCUDAHost and is still a host pointer.
    std::vector<const nb::ndarray<>*> operands = {&q, &k, &v, &o};
    if (mask.has_value()) operands.push_back(&*mask);
    if (kv_lengths.has_value()) operands.push_back(&*kv_lengths);
    if (num_splits > 1) {
        operands.push_back(&*o_accum);
        operands.push_back(&*lse_accum);
    }
    for (const nb::ndarray<>* t : operands) {
        if (t->device_type() != nb::device::rocm::value || t->device_id() != q.device_id()) {
            throw std::runtime_error(std::string(kFn) + ": every operand must be ROCm device memory on q's device");
        }
    }
    const int64_t strides[16] = {
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        mask.has_value() ? mask->stride(0) : 0, mask.has_value() ? mask->stride(1) : 0,
        mask.has_value() ? mask->stride(2) : 0, mask.has_value() ? mask->stride(3) : 0};
    launch_flash_attn(
        q.data(), k.data(), v.data(), opt_data(mask), mask_code,
        kv_lengths.has_value() ? static_cast<const int*>(kv_lengths->data()) : nullptr, o.data(),
        num_splits > 1 ? static_cast<float*>(o_accum->data()) : nullptr,
        num_splits > 1 ? static_cast<float*>(lse_accum->data()) : nullptr, batch, heads_kv,
        heads_q / heads_kv, q_len, kv_len, head_dim, num_splits, code, strides, scale, few_rows,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void gemv_awq_w4a16(nb::ndarray<> x, nb::ndarray<> qweight, nb::ndarray<> wscales,
                    nb::ndarray<> wzeros, OptArray bias, nb::ndarray<> out, int M, int N, int K,
                    int group_size, uintptr_t stream_ptr) {
    constexpr const char* kFn = "gemv_awq_w4a16";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    // The launcher enforces the packing invariants (group_size a positive multiple
    // of 8, K a multiple of both 8 and group_size); these are the operand extents.
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(qweight, 4, 4, kFn, "qweight");
    require_dtype(out, 0, 2, kFn, "out");
    require_dtype(wscales, 0, 2, kFn, "wscales");
    require_dtype(wzeros, 0, 2, kFn, "wzeros");
    // Only wscales' dtype code reaches the kernel; it decodes wzeros with the same
    // code, so a differing wzeros dtype would be misread.
    if (map_dtype_to_code(wzeros.dtype()) != map_dtype_to_code(wscales.dtype())) {
        throw std::runtime_error(std::string(kFn) + ": wzeros must have the same dtype as wscales");
    }
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(out, static_cast<int64_t>(M) * N, kFn, "out");
    if (group_size > 0 && K % 2 == 0) {
        require_len(qweight, static_cast<int64_t>(N) * (K / 2), kFn, "qweight");
        // scale and zero are read at (k / group_size) * N + n.
        const int64_t groups = static_cast<int64_t>(K) / group_size;
        require_len(wscales, groups * N, kFn, "wscales");
        require_len(wzeros, groups * N, kFn, "wzeros");
    }
    require_bias(bias, N, kFn);

    launch_gemv_awq_kernel(x.data(), qweight.data(), wscales.data(), wzeros.data(), opt_data(bias),
                           out.data(), M, N, K, group_size, map_dtype_to_code(x.dtype()),
                           map_dtype_to_code(wscales.dtype()), opt_code(bias),
                           map_dtype_to_code(out.dtype()),
                           reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void svdquant_lora_down(nb::ndarray<> x, nb::ndarray<> lora_down, nb::ndarray<> lora_act, int M,
                        int K, int R, uintptr_t stream_ptr) {
    constexpr const char* kFn = "svdquant_lora_down";
    require_nonneg(M, kFn, "M");
    require_nonneg(K, kFn, "K");
    require_nonneg(R, kFn, "R");
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(lora_down, 0, 2, kFn, "lora_down");
    // The launcher writes lora_act through a float*, so it must be float32 storage.
    require_dtype(lora_act, 0, 0, kFn, "lora_act");
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(lora_down, static_cast<int64_t>(K) * R, kFn, "lora_down");
    require_len(lora_act, static_cast<int64_t>(M) * R, kFn, "lora_act");

    launch_svdquant_lora_down_kernel(x.data(), lora_down.data(), lora_act.data(), M, K, R,
                                     map_dtype_to_code(x.dtype()),
                                     map_dtype_to_code(lora_down.dtype()),
                                     reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void svdquant_quantize(nb::ndarray<> x, nb::ndarray<> smooth, nb::ndarray<> q,
                       nb::ndarray<> ascales, int M, int M_pad, int K, bool act_unsigned,
                       uintptr_t stream_ptr) {
    constexpr const char* kFn = "svdquant_quantize";
    if (K % kSvdGroup != 0) {
        throw std::runtime_error(std::string(kFn) + ": K=" + std::to_string(K) +
                                 " must be a multiple of " + std::to_string(kSvdGroup));
    }
    if (M_pad < M) {
        throw std::runtime_error(std::string(kFn) + ": M_pad must be at least M");
    }
    require_nonneg(M, kFn, "M");
    require_nonneg(K, kFn, "K");
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(smooth, 0, 2, kFn, "smooth");
    require_dtype(q, 4, 4, kFn, "q");
    require_dtype(ascales, 0, 2, kFn, "ascales");
    // The launcher passes only ascales' dtype code; the kernel decodes smooth with
    // it too, so a differing smooth dtype would be misread.
    if (map_dtype_to_code(smooth.dtype()) != map_dtype_to_code(ascales.dtype())) {
        throw std::runtime_error(std::string(kFn) + ": smooth must have the same dtype as ascales");
    }
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(smooth, K, kFn, "smooth");
    require_len(q, static_cast<int64_t>(M_pad) * (K / 2), kFn, "q");
    // ascales is (K / 64, M_pad): the group stride is M_pad.
    require_len(ascales, (static_cast<int64_t>(K) / kSvdGroup) * M_pad, kFn, "ascales");

    launch_svdquant_quant_kernel(x.data(), smooth.data(), q.data(), ascales.data(), M, M_pad, K,
                                 map_dtype_to_code(x.dtype()), map_dtype_to_code(ascales.dtype()),
                                 act_unsigned, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void svdquant_gemm(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c, nb::ndarray<> ascales,
                   nb::ndarray<> wscales, nb::ndarray<> lora_act, nb::ndarray<> lora_up,
                   OptArray bias, int M, int N, int K, int R, bool act_unsigned,
                   uintptr_t stream_ptr) {
    constexpr const char* kFn = "svdquant_gemm";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_nonneg(R, kFn, "R");
    if (K % kSvdGroup != 0) {
        throw std::runtime_error(std::string(kFn) + ": K=" + std::to_string(K) +
                                 " must be a multiple of " + std::to_string(kSvdGroup));
    }
    require_dtype(a, 4, 4, kFn, "act");
    require_dtype(b, 4, 4, kFn, "wgt");
    require_dtype(c, 0, 2, kFn, "out");
    require_dtype(ascales, 0, 2, kFn, "ascales");
    require_dtype(wscales, 0, 2, kFn, "wscales");
    require_dtype(lora_act, 0, 2, kFn, "lora_act");
    require_dtype(lora_up, 0, 2, kFn, "lora_up");

    const int64_t groups = static_cast<int64_t>(K) / kSvdGroup;
    require_len(a, static_cast<int64_t>(M) * (K / 2), kFn, "act");
    require_len(b, static_cast<int64_t>(N) * (K / 2), kFn, "wgt");
    require_len(c, static_cast<int64_t>(M) * N, kFn, "out");
    // The kernel reads ascales at g * M + row, so M is also its row stride.
    require_len(ascales, groups * M, kFn, "ascales");
    require_len(wscales, groups * N, kFn, "wscales");
    require_len(lora_act, static_cast<int64_t>(M) * R, kFn, "lora_act");
    require_len(lora_up, static_cast<int64_t>(N) * R, kFn, "lora_up");
    require_bias(bias, N, kFn);

    launch_svdquant_gemm_kernel(
        a.data(), b.data(), c.data(), ascales.data(), wscales.data(), lora_act.data(),
        lora_up.data(), opt_data(bias), M, N, K, R, map_dtype_to_code(ascales.dtype()),
        map_dtype_to_code(wscales.dtype()), map_dtype_to_code(lora_act.dtype()),
        map_dtype_to_code(lora_up.dtype()), opt_code(bias), map_dtype_to_code(c.dtype()),
        act_unsigned, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// ---------------------------------------------------------------------------
// INT8 attention
//
// Buffer shapes differ from the CUDA backend because the scale granularity does;
// see sage_attention/quant_qk_int8.hip. _C is importable on its own, so every
// extent the kernels index off a raw pointer is checked here rather than trusted
// from the Python layer.
// ---------------------------------------------------------------------------

// Must match kCtaQ and the key tile in sage_attention/int8_attn.hip.
constexpr int kSageCtaQ = 128;
constexpr int kSageCtaK = 64;
constexpr int kSageKeyGroup = 16;

static bool sage_is_supported_arch(const char* gcn_arch_name) {
    const std::string arch(gcn_arch_name);
    const std::string base = arch.substr(0, arch.find(':'));
    return base == "gfx1010" || base == "gfx90c";
}

static void sage_require_supported_arch(const nb::ndarray<>& tensor, const char* fn) {
    hipDeviceProp_t properties{};
    const hipError_t err = hipGetDeviceProperties(&properties, tensor.device_id());
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(fn) + ": could not query HIP device properties: " +
                                 hipGetErrorString(err));
    }
    if (!sage_is_supported_arch(properties.gcnArchName)) {
        throw std::runtime_error(std::string(fn) +
                                 ": requires a validated HIP attention architecture; device is " +
                                 properties.gcnArchName);
    }
}

static int sage_padded_q(int qo_len) { return ((qo_len + kSageCtaQ - 1) / kSageCtaQ) * kSageCtaQ; }

static int sage_padded_k(int kv_len, int cta_k) { return ((kv_len + cta_k - 1) / cta_k) * cta_k; }

static void sage_check_cta_k(int cta_k, const char* fn) {
    if (cta_k != 64 && cta_k != 128) {
        throw std::runtime_error(std::string(fn) + ": cta_k must be 64 or 128");
    }
}

// Same selection the CUDA backend makes: short keys take the cheap H4 blocks,
// longer ones the widest Hadamard that fits the head dimension. Q and K must
// agree on it or their dot products change. 128 is the signed H128; padded D256
// keeps the plain one, which is 129.
static int sage_rotation(int kv_len, int head_dim) {
    if (kv_len <= 256) return 4;
    if (head_dim >= 256) return 129;
    return head_dim >= 128 ? 128 : 64;
}

static void sage_check_shapes(const nb::ndarray<>& q, const nb::ndarray<>& k,
                              const nb::ndarray<>& v, const char* fn) {
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
        throw std::runtime_error(std::string(fn) + ": q, k and v must be 4D [B, H, L, D]");
    }
    const int head_dim = static_cast<int>(q.shape(3));
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        throw std::runtime_error(std::string(fn) + ": head_dim must be 64, 128 or 256, got " +
                                 std::to_string(head_dim));
    }
    if (k.shape(0) != q.shape(0) || v.shape(0) != q.shape(0) || v.shape(1) != k.shape(1) ||
        v.shape(2) != k.shape(2) || k.shape(3) != q.shape(3) || v.shape(3) != q.shape(3)) {
        throw std::runtime_error(std::string(fn) + ": incompatible q, k and v shapes");
    }
    // The modulo below divides by the k/v head count, and _C is importable, so a
    // zero here would be a SIGFPE rather than an exception.
    if (q.shape(0) == 0 || q.shape(1) == 0 || k.shape(1) == 0 || q.shape(2) == 0 ||
        k.shape(2) == 0) {
        throw std::runtime_error(
            std::string(fn) + ": batch, head counts and sequence lengths must be positive");
    }
    if (q.shape(1) % k.shape(1) != 0) {
        throw std::runtime_error(std::string(fn) +
                                 ": q head count must be a multiple of the k/v head count");
    }
}

static void sage_check_quantized(const nb::ndarray<>& q_int8, const nb::ndarray<>& q_scale,
                                 const nb::ndarray<>& k_int8, const nb::ndarray<>& k_scale,
                                 const nb::ndarray<>& v_int8, const nb::ndarray<>& v_scale,
                                 int batch, int q_heads, int kv_heads, int qo_len, int kv_len,
                                 int head_dim, int cta_k, const char* fn) {
    const int64_t padded_q = sage_padded_q(qo_len);
    const int64_t padded_k = sage_padded_k(kv_len, cta_k);
    require_dtype(q_int8, 4, 4, fn, "q_int8");
    require_dtype(k_int8, 4, 4, fn, "k_int8");
    require_dtype(v_int8, 4, 4, fn, "v_int8");
    require_len(q_int8, static_cast<int64_t>(batch) * q_heads * qo_len * head_dim, fn, "q_int8");
    require_len(k_int8, static_cast<int64_t>(batch) * kv_heads * kv_len * head_dim, fn, "k_int8");
    require_len(v_int8, static_cast<int64_t>(batch) * kv_heads * head_dim * padded_k, fn,
                "v_int8");
    require_scale_len(q_scale, static_cast<size_t>(batch) * q_heads * padded_q, fn, "q_scale");
    require_scale_len(k_scale, static_cast<size_t>(batch) * kv_heads * (padded_k / kSageKeyGroup),
                      fn, "k_scale");
    require_scale_len(v_scale, static_cast<size_t>(batch) * kv_heads * head_dim, fn, "v_scale");
    // The quantizers and sage_attend both synthesize every stride from the
    // extents, so a strided view would be written, and later read, as though it
    // were packed. Both entry points reach this helper.
    require_packed_contiguous(q_int8, fn, "q_int8");
    require_packed_contiguous(k_int8, fn, "k_int8");
    require_packed_contiguous(v_int8, fn, "v_int8");
    require_packed_contiguous(q_scale, fn, "q_scale");
    require_packed_contiguous(k_scale, fn, "k_scale");
    require_packed_contiguous(v_scale, fn, "v_scale");
}

static void sage_quantize(const nb::ndarray<>& q, const nb::ndarray<>& k, const nb::ndarray<>& v,
                          const nb::ndarray<>& q_int8, const nb::ndarray<>& q_scale,
                          const nb::ndarray<>& k_int8, const nb::ndarray<>& k_scale,
                          const nb::ndarray<>& v_int8, const nb::ndarray<>& v_scale,
                          const nb::ndarray<>& anchor_indices, int input_dtype_code, int cta_k,
                          hipStream_t stream, const char* fn,
                          const SageDenseMask16* dense_mask = nullptr) {
    const int batch = static_cast<int>(q.shape(0));
    const int q_heads = static_cast<int>(q.shape(1));
    const int qo_len = static_cast<int>(q.shape(2));
    const int head_dim = static_cast<int>(q.shape(3));
    const int kv_heads = static_cast<int>(k.shape(1));
    const int kv_len = static_cast<int>(k.shape(2));
    const int padded_k = sage_padded_k(kv_len, cta_k);

    if (input_dtype_code < 0 || input_dtype_code > 2) {
        throw std::runtime_error(std::string(fn) +
                                 ": input dtype must be float32, float16 or bfloat16");
    }
    require_dtype(q, input_dtype_code, input_dtype_code, fn, "q");
    require_dtype(k, input_dtype_code, input_dtype_code, fn, "k");
    require_dtype(v, input_dtype_code, input_dtype_code, fn, "v");
    if (q.stride(3) != 1 || k.stride(3) != 1 || v.stride(3) != 1) {
        throw std::runtime_error(std::string(fn) +
                                 ": the last dimension of q, k and v must be contiguous");
    }
    sage_check_quantized(q_int8, q_scale, k_int8, k_scale, v_int8, v_scale, batch, q_heads,
                         kv_heads, qo_len, kv_len, head_dim, cta_k, fn);
    // The detector writes one index per (batch, kv head); there is no int32 code
    // in map_dtype_to_code, so the width is what gets checked.
    if (anchor_indices.dtype().bits != 32) {
        throw std::runtime_error(std::string(fn) + ": anchor_indices must be a 32-bit element");
    }
    require_len(anchor_indices, static_cast<int64_t>(batch) * kv_heads, fn, "anchor_indices");

    launch_sage_quant_qk_int8(q.data(), q_int8.data(), q_scale.data(), k.data(), k_int8.data(),
                              k_scale.data(), anchor_indices.data(), batch, q_heads, qo_len,
                              sage_padded_q(qo_len), kv_heads, kv_len, padded_k / kSageKeyGroup,
                              head_dim, q.stride(0), q.stride(1), q.stride(2), k.stride(0),
                              k.stride(1), k.stride(2), input_dtype_code,
                              sage_rotation(kv_len, head_dim), stream, dense_mask);

    launch_sage_quant_v_int8(v.data(), v_int8.data(), v_scale.data(), batch, kv_heads, kv_len,
                             head_dim, padded_k, v.stride(0), v.stride(1), v.stride(2),
                             input_dtype_code, stream);
}

static int sage_prepared_mask_width(int kv_len) {
    const int tiles = (kv_len + kSageCtaK - 1) / kSageCtaK;
    return ((tiles * (kSageCtaK + 1) + 3) / 4) * 4;
}

// A prepared row holds padded FP32 key biases followed by one descriptor per
// 64-key tile. Dtype code 4 is internal to this layout, never a public mask dtype.
static void sage_mask_info(const OptArray& attn_mask, int batch, int q_heads, int qo_len,
                           int kv_len, const void*& ptr, int64_t& stride_b, int64_t& stride_h,
                           int64_t& stride_q, int64_t& stride_k, int& dtype_code,
                           const char* fn) {
    ptr = nullptr;
    stride_b = stride_h = stride_q = stride_k = 0;
    dtype_code = -1;
    if (!attn_mask.has_value()) return;

    const auto& mask = attn_mask.value();
    if (mask.ndim() == 5) {
        const bool bit_packed =
            mask.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::Int) &&
            mask.dtype().bits == 32;
        if ((mask.shape(0) != 1 && mask.shape(0) != batch) ||
            (mask.shape(1) != 1 && mask.shape(1) != q_heads) ||
            mask.shape(2) != (qo_len + 15) / 16 || mask.shape(3) != (kv_len + 63) / 64 ||
            mask.shape(4) != (bit_packed ? 32 : 1024)) {
            throw std::runtime_error(std::string(fn) + ": invalid prepared dense mask shape");
        }
        const int packed_dtype = map_dtype_to_code(mask.dtype());
        if ((packed_dtype < 0 || packed_dtype > 2) && !bit_packed) {
            throw std::runtime_error(std::string(fn) + ": prepared dense mask must be float32, float16, bfloat16 or int32");
        }
        require_packed_contiguous(mask, fn, "prepared dense mask");
        ptr = mask.data();
        stride_b = mask.shape(0) == 1 ? 0 : mask.stride(0);
        stride_h = mask.shape(1) == 1 ? 0 : mask.stride(1);
        stride_k = 1;
        dtype_code = bit_packed ? 7 : (packed_dtype == 2 ? 8 : (packed_dtype == 1 ? 9 : 5));
        return;
    }
    if (mask.ndim() == 3) {
        if ((mask.shape(0) != 1 && mask.shape(0) != batch) ||
            (mask.shape(1) != 1 && mask.shape(1) != q_heads) ||
            mask.shape(2) != sage_prepared_mask_width(kv_len)) {
            throw std::runtime_error(std::string(fn) + ": invalid prepared key mask shape");
        }
        require_dtype(mask, 0, 0, fn, "prepared key mask");
        require_packed_contiguous(mask, fn, "prepared key mask");
        ptr = mask.data();
        stride_b = mask.shape(0) == 1 ? 0 : mask.stride(0);
        stride_h = mask.shape(1) == 1 ? 0 : mask.stride(1);
        stride_k = 1;
        dtype_code = 4;
        return;
    }
    if (mask.ndim() != 4 || static_cast<int>(mask.shape(0)) != batch ||
        static_cast<int>(mask.shape(1)) != q_heads || static_cast<int>(mask.shape(2)) != qo_len ||
        static_cast<int>(mask.shape(3)) != kv_len) {
        throw std::runtime_error(std::string(fn) +
                                 ": attention mask must be expanded to [B, H_q, Lq, Lk]");
    }
    if (mask.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::Bool)) {
        dtype_code = 3;
    } else {
        // map_dtype_to_code gives uint8 the same code 3 that marks a bool mask
        // here, and mask_keep would then read it as one. Only the float codes may
        // come through this branch.
        dtype_code = map_dtype_to_code(mask.dtype());
        if (dtype_code > 2) dtype_code = -1;
    }
    if (dtype_code < 0 || dtype_code > 3) {
        throw std::runtime_error(std::string(fn) +
                                 ": attention mask must be bool, float16, bfloat16 or float32");
    }
    ptr = mask.data();
    stride_b = mask.stride(0);
    stride_h = mask.stride(1);
    stride_q = mask.stride(2);
    stride_k = mask.stride(3);
}

void sage_prepare_key_mask(nb::ndarray<> mask, nb::ndarray<> packed, uintptr_t stream_ptr) {
    constexpr const char* fn = "sage_prepare_key_mask";
    if (mask.ndim() != 4 || mask.shape(0) == 0 || mask.shape(1) == 0 ||
        mask.shape(2) != 1 || mask.shape(3) == 0 ||
        mask.device_type() != nb::device::rocm::value ||
        mask.device_type() != packed.device_type() || mask.device_id() != packed.device_id()) {
        throw std::runtime_error(std::string(fn) + ": expected [B,H,1,K] on the output device");
    }
    const void* ptr;
    int64_t sb, sh, sq, sk;
    int dtype;
    const int batch = mask.shape(0), heads = mask.shape(1), kv_len = mask.shape(3);
    sage_mask_info(mask, batch, heads, 1, kv_len, ptr, sb, sh, sq, sk, dtype, fn);
    if (packed.ndim() != 3 || packed.shape(0) != batch || packed.shape(1) != heads ||
        packed.shape(2) != sage_prepared_mask_width(kv_len)) {
        throw std::runtime_error(std::string(fn) + ": invalid prepared key mask shape");
    }
    require_dtype(packed, 0, 0, fn, "packed");
    require_packed_contiguous(packed, fn, "packed");
    launch_sage_prepare_key_mask(ptr, static_cast<float*>(packed.data()), batch, heads, kv_len,
                                sb, sh, sk, dtype, packed.shape(2),
                                reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void sage_prepare_dense_mask(nb::ndarray<> mask, nb::ndarray<> packed, uintptr_t stream_ptr) {
    constexpr const char* fn = "sage_prepare_dense_mask";
    if (mask.ndim() != 4 || mask.shape(0) == 0 || mask.shape(1) == 0 ||
        mask.shape(2) == 0 || mask.shape(3) == 0 ||
        mask.device_type() != nb::device::rocm::value ||
        mask.device_type() != packed.device_type() || mask.device_id() != packed.device_id()) {
        throw std::runtime_error(std::string(fn) + ": expected [B,H,Q,K] on the output device");
    }
    const void* ptr;
    int64_t sb, sh, sq, sk;
    int dtype;
    const int batch = mask.shape(0), heads = mask.shape(1), qo_len = mask.shape(2), kv_len = mask.shape(3);
    sage_mask_info(mask, batch, heads, qo_len, kv_len, ptr, sb, sh, sq, sk, dtype, fn);
    const void* out_ptr;
    int64_t ob, oh, oq, ok;
    int out_dtype;
    if (packed.ndim() != 5 || packed.shape(0) != batch || packed.shape(1) != heads) {
        throw std::runtime_error(std::string(fn) + ": invalid prepared dense mask shape");
    }
    sage_mask_info(packed, batch, heads, qo_len, kv_len, out_ptr, ob, oh, oq, ok, out_dtype, fn);
    if (out_dtype == 7 && dtype != 3) {
        throw std::runtime_error(std::string(fn) + ": bit-packed preparation requires a Boolean mask");
    }
    launch_sage_prepare_dense_mask(ptr, packed.data(), batch, heads, qo_len, kv_len,
                                  sb, sh, sq, sk, dtype, out_dtype,
                                  reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

static void sage_attend(const nb::ndarray<>& q_int8, const nb::ndarray<>& k_int8,
                        const nb::ndarray<>& v_int8, const nb::ndarray<>& o,
                        const nb::ndarray<>& q_scale, const nb::ndarray<>& k_scale,
                        const nb::ndarray<>& v_scale, const OptArray& attn_mask, int batch,
                        int q_heads, int kv_heads, int qo_len, int kv_len, int head_dim,
                        int cta_k, float sm_scale, int output_dtype_code, hipStream_t stream,
                        const char* fn) {
    if (output_dtype_code != 1 && output_dtype_code != 2) {
        throw std::runtime_error(std::string(fn) + ": output dtype must be float16 or bfloat16");
    }
    require_dtype(o, output_dtype_code, output_dtype_code, fn, "o");
    require_len(o, static_cast<int64_t>(batch) * q_heads * qo_len * head_dim, fn, "o");
    // The output strides below are synthesized from the extents rather than read
    // from o, so anything but the packed layout would be written as though it
    // were packed. Both entry points reach this, so the check belongs here.
    if (o.ndim() != 4 || static_cast<int>(o.shape(0)) != batch ||
        static_cast<int>(o.shape(1)) != q_heads || static_cast<int>(o.shape(2)) != qo_len ||
        static_cast<int>(o.shape(3)) != head_dim) {
        throw std::runtime_error(std::string(fn) + ": o must be [B, H_q, Lq, D]");
    }
    require_packed_contiguous(o, fn, "o");

    const void* mask_ptr = nullptr;
    int64_t mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k;
    int mask_dtype_code;
    if (attn_mask.has_value() &&
        (attn_mask->device_type() != nb::device::rocm::value ||
         attn_mask->device_id() != q_int8.device_id())) {
        throw std::runtime_error(std::string(fn) + ": attention mask must be on q's ROCm device");
    }
    sage_mask_info(attn_mask, batch, q_heads, qo_len, kv_len, mask_ptr, mask_stride_b,
                   mask_stride_h, mask_stride_q, mask_stride_k, mask_dtype_code, fn);

    const int padded_k = sage_padded_k(kv_len, cta_k);
    launch_sage_int8_attn(
        q_int8.data(), k_int8.data(), v_int8.data(), o.data(), q_scale.data(), k_scale.data(),
        v_scale.data(), mask_ptr, mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k,
        mask_dtype_code, cta_k, batch, qo_len, kv_len, sage_padded_q(qo_len), q_heads,
        kv_heads, head_dim, padded_k / kSageKeyGroup,
        static_cast<int64_t>(q_heads) * qo_len * head_dim, static_cast<int64_t>(qo_len) * head_dim,
        static_cast<int64_t>(kv_heads) * kv_len * head_dim,
        static_cast<int64_t>(kv_len) * head_dim,
        static_cast<int64_t>(kv_heads) * head_dim * padded_k,
        static_cast<int64_t>(head_dim) * padded_k, padded_k,
        static_cast<int64_t>(q_heads) * qo_len * head_dim, static_cast<int64_t>(qo_len) * head_dim,
        head_dim, sm_scale, output_dtype_code, stream);
    check_hip_launch();
}

// Quantize plus attention in one call. Every scratch buffer is allocated by the
// Python layer.
void sage_sdpa(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> o,
               nb::ndarray<> q_int8, nb::ndarray<> q_scale, nb::ndarray<> k_int8,
               nb::ndarray<> k_scale, nb::ndarray<> v_int8, nb::ndarray<> v_scale,
               nb::ndarray<> anchor_indices, float sm_scale, int cta_k, int input_dtype_code,
               int output_dtype_code, uintptr_t stream_ptr, OptArray attn_mask = std::nullopt,
               OptArray raw_dense_mask = std::nullopt) {
    constexpr const char* kFn = "sage_sdpa";
    sage_require_supported_arch(q, kFn);
    sage_check_shapes(q, k, v, kFn);
    sage_check_cta_k(cta_k, kFn);
    const auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int batch = static_cast<int>(q.shape(0));
    const int q_heads = static_cast<int>(q.shape(1));
    const int qo_len = static_cast<int>(q.shape(2));
    const int head_dim = static_cast<int>(q.shape(3));
    const int kv_heads = static_cast<int>(k.shape(1));
    const int kv_len = static_cast<int>(k.shape(2));

    SageDenseMask16 fused_mask;
    if (raw_dense_mask.has_value()) {
        const auto& raw = raw_dense_mask.value();
        const auto fail = [kFn](const char* message) {
            throw std::runtime_error(std::string(kFn) + ": fused dense mask " + message);
        };
        if (!attn_mask.has_value() || raw.ndim() != 4 ||
            head_dim > 128 || qo_len <= 1 || qo_len > 256 || kv_len <= 64 || kv_len > 2048 ||
            raw.stride(2) == 0) {
            fail("requires a short dense input and a prepared output");
        }
        const auto& prepared = attn_mask.value();
        if (raw.device_type() != nb::device::rocm::value ||
            raw.device_type() != q.device_type() || raw.device_id() != q.device_id() ||
            prepared.device_type() != q.device_type() || prepared.device_id() != q.device_id()) {
            fail("buffers must be on the Q device");
        }
        const void* ptr;
        const void* prepared_ptr;
        int64_t sb, sh, sq, sk, pb, ph, pq, pk;
        int code, prepared_code;
        sage_mask_info(raw_dense_mask, batch, q_heads, qo_len, kv_len,
                       ptr, sb, sh, sq, sk, code, kFn);
        sage_mask_info(attn_mask, batch, q_heads, qo_len, kv_len,
                       prepared_ptr, pb, ph, pq, pk, prepared_code, kFn);
        if ((code != 1 && code != 2) || prepared_code != (code == 1 ? 9 : 8)) {
            fail("input and output must have the same float16 or bfloat16 dtype");
        }
        const int mask_batch = sb == 0 ? 1 : batch;
        const int mask_heads = sh == 0 ? 1 : q_heads;
        if (prepared.shape(0) != mask_batch || prepared.shape(1) != mask_heads) {
            fail("output must match the compact input batch and head counts");
        }
        if (reinterpret_cast<uintptr_t>(prepared.data()) % 8 != 0) {
            fail("output must be eight-byte aligned");
        }
        fused_mask = {static_cast<const uint16_t*>(ptr), static_cast<uint16_t*>(prepared.data()),
                      mask_batch, mask_heads, qo_len, kv_len, code, sb, sh, sq, sk};
    }
    sage_quantize(q, k, v, q_int8, q_scale, k_int8, k_scale, v_int8, v_scale, anchor_indices,
                  input_dtype_code, cta_k, stream, kFn, &fused_mask);
    check_hip_launch();
    sage_attend(q_int8, k_int8, v_int8, o, q_scale, k_scale, v_scale, attn_mask, batch, q_heads,
                kv_heads, qo_len, kv_len, head_dim, cta_k, sm_scale, output_dtype_code, stream,
                kFn);
}

// Quantization half of the split API. Deliberately the same launches with the
// same tiling as sage_sdpa, so deferring the attention until after the caller
// releases q, k and v changes no numbers.
void sage_sdpa_quantize(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> q_int8,
                        nb::ndarray<> q_scale, nb::ndarray<> k_int8, nb::ndarray<> k_scale,
                        nb::ndarray<> v_int8, nb::ndarray<> v_scale,
                        nb::ndarray<> anchor_indices, int cta_k, int input_dtype_code,
                        uintptr_t stream_ptr) {
    constexpr const char* kFn = "sage_sdpa_quantize";
    sage_require_supported_arch(q, kFn);
    sage_check_shapes(q, k, v, kFn);
    sage_check_cta_k(cta_k, kFn);
    sage_quantize(q, k, v, q_int8, q_scale, k_int8, k_scale, v_int8, v_scale, anchor_indices,
                  input_dtype_code, cta_k, reinterpret_cast<hipStream_t>(stream_ptr), kFn);
    check_hip_launch();
}

// Attention half of the split API, over the packed layouts sage_sdpa_quantize
// produced. No floating-point q, k or v is retained or reconstructed.
void sage_sdpa_prequantized(nb::ndarray<> q_int8, nb::ndarray<> k_int8, nb::ndarray<> v_int8,
                            nb::ndarray<> o, nb::ndarray<> q_scale, nb::ndarray<> k_scale,
                            nb::ndarray<> v_scale, int cta_k, float sm_scale,
                            int output_dtype_code, uintptr_t stream_ptr,
                            OptArray attn_mask = std::nullopt) {
    constexpr const char* kFn = "sage_sdpa_prequantized";
    sage_require_supported_arch(q_int8, kFn);
    if (q_int8.ndim() != 4 || k_int8.ndim() != 4 || o.ndim() != 4 || v_int8.ndim() != 2) {
        throw std::runtime_error(std::string(kFn) +
                                 ": q, k and o must be 4D and packed v must be 2D");
    }
    sage_check_cta_k(cta_k, kFn);
    const int batch = static_cast<int>(q_int8.shape(0));
    const int q_heads = static_cast<int>(q_int8.shape(1));
    const int qo_len = static_cast<int>(q_int8.shape(2));
    const int head_dim = static_cast<int>(q_int8.shape(3));
    const int kv_heads = static_cast<int>(k_int8.shape(1));
    const int kv_len = static_cast<int>(k_int8.shape(2));
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        throw std::runtime_error(std::string(kFn) + ": head_dim must be 64, 128 or 256, got " +
                                 std::to_string(head_dim));
    }
    if (batch == 0 || q_heads == 0 || kv_heads == 0 || qo_len == 0 || kv_len == 0) {
        throw std::runtime_error(
            std::string(kFn) + ": batch, head counts and sequence lengths must be positive");
    }
    if (static_cast<int>(k_int8.shape(0)) != batch ||
        static_cast<int>(k_int8.shape(3)) != head_dim || q_heads % kv_heads != 0) {
        throw std::runtime_error(std::string(kFn) + ": incompatible quantized tensor shapes");
    }
    sage_check_quantized(q_int8, q_scale, k_int8, k_scale, v_int8, v_scale, batch, q_heads,
                         kv_heads, qo_len, kv_len, head_dim, cta_k, kFn);
    // V is packed as [B * H_kv * D, padded_k], and padded_k follows cta_k. Element
    // count alone cannot tell a buffer packed against a different cta_k from a
    // correct one, and the kernel would read shifted rows rather than fail.
    if (v_int8.shape(1) != static_cast<size_t>(sage_padded_k(kv_len, cta_k))) {
        throw std::runtime_error(std::string(kFn) + ": packed v row width " +
                                 std::to_string(v_int8.shape(1)) + " does not match cta_k " +
                                 std::to_string(cta_k));
    }

    sage_attend(q_int8, k_int8, v_int8, o, q_scale, k_scale, v_scale, attn_mask, batch, q_heads,
                kv_heads, qo_len, kv_len, head_dim, cta_k, sm_scale, output_dtype_code,
                reinterpret_cast<hipStream_t>(stream_ptr), kFn);
}

// Unquantized attention over fp16 q, k and v on the fp16 FMA kernel. q_scale ([B, H_q])
// and k_scale, v_scale ([B, H_kv]) are fp32 powers of two that keep the kernel's fp16
// chains in range (see int8_attn_fp16_kernel); the Python layer computes them.
void sage_f16_sdpa(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> o,
                   nb::ndarray<> q_scale, nb::ndarray<> k_scale, nb::ndarray<> v_scale,
                   float sm_scale, uintptr_t stream_ptr) {
    constexpr const char* kFn = "sage_f16_sdpa";
    sage_require_supported_arch(q, kFn);
    sage_check_shapes(q, k, v, kFn);
    const int batch = static_cast<int>(q.shape(0));
    const int q_heads = static_cast<int>(q.shape(1));
    const int qo_len = static_cast<int>(q.shape(2));
    const int head_dim = static_cast<int>(q.shape(3));
    const int kv_heads = static_cast<int>(k.shape(1));
    const int kv_len = static_cast<int>(k.shape(2));
    if (head_dim == 256 || sm_scale < 0.0f) {
        throw std::runtime_error(std::string(kFn) + ": needs head_dim 64 or 128 and a nonnegative scale");
    }
    const nb::ndarray<>* tensors[] = {&q, &k, &v, &o};
    const char* names[] = {"q", "k", "v", "o"};
    for (int i = 0; i < 4; ++i) {
        require_dtype(*tensors[i], 1, 1, kFn, names[i]);
        require_packed_contiguous(*tensors[i], kFn, names[i]);
    }
    require_len(o, static_cast<int64_t>(batch) * q_heads * qo_len * head_dim, kFn, "o");
    require_len(q_scale, static_cast<int64_t>(batch) * q_heads, kFn, "q_scale");
    require_len(k_scale, static_cast<int64_t>(batch) * kv_heads, kFn, "k_scale");
    require_len(v_scale, static_cast<int64_t>(batch) * kv_heads, kFn, "v_scale");
    require_dtype(q_scale, 0, 0, kFn, "q_scale");
    require_dtype(k_scale, 0, 0, kFn, "k_scale");
    require_dtype(v_scale, 0, 0, kFn, "v_scale");
    launch_sage_f16_attn(q.data(), k.data(), v.data(), o.data(), q_scale.data(), k_scale.data(),
                         v_scale.data(), nullptr, 0, 128, batch, qo_len, kv_len, q_heads, kv_heads,
                         head_dim, static_cast<int64_t>(q_heads) * qo_len * head_dim,
                         static_cast<int64_t>(qo_len) * head_dim, head_dim, sm_scale,
                         reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Block-sparse attention over packed layouts from sage_sdpa_quantize at cta_k 64:
// query block b of head h reads the key tiles lut[batch, h, b, :]. The kernel trusts
// the lut's extents, so they are all checked here; tile values outside K are skipped.
void sage_block_sparse_prequantized(nb::ndarray<> q_int8, nb::ndarray<> k_int8,
                                    nb::ndarray<> v_int8, nb::ndarray<> o, nb::ndarray<> q_scale,
                                    nb::ndarray<> k_scale, nb::ndarray<> v_scale,
                                    nb::ndarray<> lut, int block_q, float sm_scale,
                                    int output_dtype_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "sage_block_sparse_prequantized";
    constexpr int kCtaK = 64;
    sage_require_supported_arch(q_int8, kFn);
    // Unmasked fp16 stays on the fp16 kernel, as sage_int8_sdpa does: Q, K and V are
    // [B, H, L, D] contiguous and the scales are one power of two per head.
    if (map_dtype_to_code(q_int8.dtype()) == 1) {
        sage_check_shapes(q_int8, k_int8, v_int8, kFn);
        const int batch = static_cast<int>(q_int8.shape(0));
        const int q_heads = static_cast<int>(q_int8.shape(1));
        const int qo_len = static_cast<int>(q_int8.shape(2));
        const int head_dim = static_cast<int>(q_int8.shape(3));
        const int kv_heads = static_cast<int>(k_int8.shape(1));
        const int kv_len = static_cast<int>(k_int8.shape(2));
        if (head_dim != 64 && head_dim != 128) {
            throw std::runtime_error(std::string(kFn) + ": fp16 needs head_dim 64 or 128");
        }
        if (block_q != 64 && block_q != 128) {
            throw std::runtime_error(std::string(kFn) + ": block_q must be 64 or 128");
        }
        const nb::ndarray<>* tensors[] = {&q_int8, &k_int8, &v_int8};
        const char* names[] = {"q", "k", "v"};
        for (int i = 0; i < 3; ++i) {
            require_dtype(*tensors[i], 1, 1, kFn, names[i]);
            require_packed_contiguous(*tensors[i], kFn, names[i]);
        }
        require_dtype(o, 1, 1, kFn, "o");
        if (static_cast<int>(o.shape(0)) != batch || static_cast<int>(o.shape(1)) != q_heads ||
            static_cast<int>(o.shape(2)) != qo_len || static_cast<int>(o.shape(3)) != head_dim) {
            throw std::runtime_error(std::string(kFn) + ": o must be [B, H_q, Lq, D]");
        }
        if (o.stride(3) != 1) {
            throw std::runtime_error(std::string(kFn) + ": o must be contiguous along D");
        }
        require_len(q_scale, static_cast<int64_t>(batch) * q_heads, kFn, "q_scale");
        require_len(k_scale, static_cast<int64_t>(batch) * kv_heads, kFn, "k_scale");
        require_len(v_scale, static_cast<int64_t>(batch) * kv_heads, kFn, "v_scale");
        require_dtype(q_scale, 0, 0, kFn, "q_scale");
        require_dtype(k_scale, 0, 0, kFn, "k_scale");
        require_dtype(v_scale, 0, 0, kFn, "v_scale");
        const int topk = static_cast<int>(lut.shape(3));
        if (lut.ndim() != 4 || lut.dtype() != nb::dtype<int32_t>() ||
            static_cast<int>(lut.shape(0)) != batch || static_cast<int>(lut.shape(1)) != q_heads ||
            static_cast<int>(lut.shape(2)) != (qo_len + block_q - 1) / block_q || topk <= 0) {
            throw std::runtime_error(std::string(kFn) +
                                     ": lut must be int32 [B, H_q, ceil(Lq / block_q), topk]");
        }
        require_packed_contiguous(lut, kFn, "lut");
        if (lut.device_type() != nb::device::rocm::value || lut.device_id() != q_int8.device_id()) {
            throw std::runtime_error(std::string(kFn) + ": lut must be on q's ROCm device");
        }
        if (sm_scale < 0.0f) {
            throw std::runtime_error(std::string(kFn) + ": needs a nonnegative scale");
        }
        launch_sage_f16_attn(
            q_int8.data(), k_int8.data(), v_int8.data(), o.data(), q_scale.data(), k_scale.data(),
            v_scale.data(), lut.data(), topk, block_q, batch, qo_len, kv_len, q_heads, kv_heads,
            head_dim, o.stride(0), o.stride(1), o.stride(2), sm_scale,
            reinterpret_cast<hipStream_t>(stream_ptr));
        check_hip_launch();
        return;
    }
    if (q_int8.ndim() != 4 || k_int8.ndim() != 4 || o.ndim() != 4 || v_int8.ndim() != 2 ||
        lut.ndim() != 4) {
        throw std::runtime_error(std::string(kFn) +
                                 ": q, k, o and lut must be 4D and packed v must be 2D");
    }
    const int batch = static_cast<int>(q_int8.shape(0));
    const int q_heads = static_cast<int>(q_int8.shape(1));
    const int qo_len = static_cast<int>(q_int8.shape(2));
    const int head_dim = static_cast<int>(q_int8.shape(3));
    const int kv_heads = static_cast<int>(k_int8.shape(1));
    const int kv_len = static_cast<int>(k_int8.shape(2));
    if (batch == 0 || q_heads == 0 || kv_heads == 0 || qo_len == 0 || kv_len == 0) {
        throw std::runtime_error(
            std::string(kFn) + ": batch, head counts and sequence lengths must be positive");
    }
    if (static_cast<int>(k_int8.shape(0)) != batch ||
        static_cast<int>(k_int8.shape(3)) != head_dim || q_heads % kv_heads != 0) {
        throw std::runtime_error(std::string(kFn) + ": incompatible quantized tensor shapes");
    }
    sage_check_quantized(q_int8, q_scale, k_int8, k_scale, v_int8, v_scale, batch, q_heads,
                         kv_heads, qo_len, kv_len, head_dim, kCtaK, kFn);
    const int padded_k = sage_padded_k(kv_len, kCtaK);
    if (v_int8.shape(1) != static_cast<size_t>(padded_k)) {
        throw std::runtime_error(std::string(kFn) + ": v must be packed with cta_k 64");
    }
    if (block_q <= 0) {
        throw std::runtime_error(std::string(kFn) + ": block_q must be positive");
    }
    const int topk = static_cast<int>(lut.shape(3));
    if (lut.dtype() != nb::dtype<int32_t>() || static_cast<int>(lut.shape(0)) != batch ||
        static_cast<int>(lut.shape(1)) != q_heads ||
        static_cast<int>(lut.shape(2)) != (qo_len + block_q - 1) / block_q || topk <= 0) {
        throw std::runtime_error(std::string(kFn) +
                                 ": lut must be int32 [B, H_q, ceil(Lq / block_q), topk]");
    }
    require_packed_contiguous(lut, kFn, "lut");
    if (lut.device_type() != nb::device::rocm::value || lut.device_id() != q_int8.device_id()) {
        throw std::runtime_error(std::string(kFn) + ": lut must be on q's ROCm device");
    }
    if (output_dtype_code < 0 || output_dtype_code > 2) {
        throw std::runtime_error(std::string(kFn) + ": output dtype must be float32, float16 or bfloat16");
    }
    require_dtype(o, output_dtype_code, output_dtype_code, kFn, "o");
    if (static_cast<int>(o.shape(0)) != batch || static_cast<int>(o.shape(1)) != q_heads ||
        static_cast<int>(o.shape(2)) != qo_len || static_cast<int>(o.shape(3)) != head_dim) {
        throw std::runtime_error(std::string(kFn) + ": o must be [B, H_q, Lq, D]");
    }
    // o may be a strided view, such as a [B, Lq, H_q, D] buffer transposed, so a model
    // that stores attention outputs sequence-major gets them without a copy.
    if (o.stride(3) != 1) {
        throw std::runtime_error(std::string(kFn) + ": o must be contiguous along D");
    }

    launch_sage_int8_block_sparse_attn(
        q_int8.data(), k_int8.data(), v_int8.data(), o.data(), q_scale.data(), k_scale.data(),
        v_scale.data(), lut.data(), topk, block_q, batch, qo_len, kv_len, sage_padded_q(qo_len),
        q_heads, kv_heads, head_dim, padded_k / kSageKeyGroup,
        static_cast<int64_t>(q_heads) * qo_len * head_dim, static_cast<int64_t>(qo_len) * head_dim,
        static_cast<int64_t>(kv_heads) * kv_len * head_dim,
        static_cast<int64_t>(kv_len) * head_dim,
        static_cast<int64_t>(kv_heads) * head_dim * padded_k,
        static_cast<int64_t>(head_dim) * padded_k, padded_k, o.stride(0), o.stride(1), o.stride(2),
        sm_scale, output_dtype_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}


// ---------------------------------------------------------------------------
// Sol-Attn sparse attention
// ---------------------------------------------------------------------------
//
// _C is importable, so none of this can assume the Python layer put it together.
// The kernels reach q/k/v and the workspace as bare pointers sized from (B, T, H),
// so a short buffer, or a layout the 16-byte staging loads cannot use, is an
// out-of-bounds device access rather than an exception.

// The kernels read these as packed arrays of one dtype, so an element count on
// its own is not enough: a narrower dtype makes the buffer shorter in bytes than
// the kernel reads, and a strided view of the right count is accessed as though
// it were packed. `code` is a DTYPE_TO_CODE value.
static void sol_need_elems(const nb::ndarray<>& a, int64_t n, int code, const char* fn,
                           const char* what) {
    if (static_cast<int64_t>(a.size()) != n) {
        throw std::runtime_error(std::string(fn) + ": " + what + " must have " +
                                 std::to_string(n) + " elements, got " + std::to_string(a.size()));
    }
    if (map_dtype_to_code(a.dtype()) != code) {
        throw std::runtime_error(std::string(fn) + ": " + what + " has an unsupported dtype");
    }
    int64_t expect = 1;
    for (int i = static_cast<int>(a.ndim()) - 1; i >= 0; --i) {
        if (a.shape(i) > 1 && a.stride(i) != expect) {
            throw std::runtime_error(std::string(fn) + ": " + what + " must be contiguous");
        }
        expect *= static_cast<int64_t>(a.shape(i));
    }
}

// Extents size every workspace slot and every grid, and they reach the kernels as
// plain ints. A non-positive one plans a workspace nothing checks again.
static void sol_need_extents(int64_t batch, int64_t seq_len, int64_t num_heads, const char* fn) {
    if (batch <= 0 || seq_len <= 0 || num_heads <= 0) {
        throw std::runtime_error(std::string(fn) +
                                 ": batch, seq_len and num_heads must all be positive");
    }
}

// Both sinks are half-open [start, end) block ranges, mirroring
// sol_attn_common_call_rule on the Python side. A negative start would make the
// routing kernel emit that many extra list entries, wrapped to huge uint16 block
// ids, and overrun the per-query row.
static void sol_need_sinks(int64_t start, int64_t end, const char* fn, const char* what) {
    if (start < 0 || end < 0 || end < start) {
        throw std::runtime_error(std::string(fn) + ": " + what +
                                 " must be a [start, end) range with 0 <= start <= end");
    }
}

static void sol_check_block_len(const nb::ndarray<>& b, int64_t seq_len, const char* fn) {
    if (b.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        b.dtype().bits != 32 || b.ndim() != 1 || b.stride(0) != 1 ||
        static_cast<int64_t>(b.size()) != (seq_len + 63) / 64) {
        throw std::runtime_error(std::string(fn) +
                                 ": block_len must be a contiguous 1-D int32 array of "
                                 "ceil(T/64) elements");
    }
}

// staging: `ws` is a row order's staging buffer (the Plan's "stage" bytes), not the workspace
// A Sol-Attn entry as built for the `head_dim` in scope.
#define SOL_PICK(hd, name) head_dim == hd ? name##_hd##hd :
#define SOL_FN(name)                                                                       \
    (SOL_WIDTHS(SOL_PICK, name) head_dim == 128                                            \
         ? name                                                                            \
         : throw std::runtime_error("sol_attn: no build for head_dim " + std::to_string(head_dim)))

static void sol_need_workspace(const nb::ndarray<>& ws, int64_t batch, int64_t seq_len,
                               int64_t key_len, int64_t num_heads, int64_t head_dim,
                               int64_t token_aug, const char* fn, bool staging = false) {
    int64_t v[64];
    const int n = SOL_FN(sol_attn_plan)(static_cast<int>(batch), static_cast<int>(seq_len),
                                static_cast<int>(key_len), static_cast<int>(num_heads),
                                static_cast<int>(token_aug), v, 64);
    // the last two slots are "stage" and "total"
    if (n > 64 || static_cast<int64_t>(ws.size()) < v[n - (staging ? 2 : 1)]) {
        throw std::runtime_error(std::string(fn) +
                                 (staging ? ": staging buffer" : ": workspace") +
                                 " too small for this shape");
    }
    // sol_attn_plan reports byte offsets and the Python layer slices the workspace
    // with them to read the block means back out, so a workspace of anything but
    // bytes reads the wrong slots. The size check above already bounds the
    // allocation, since no element is narrower than a byte; this pins the units.
    if (map_dtype_to_code(ws.dtype()) != 3) {
        throw std::runtime_error(std::string(fn) + ": workspace must be a uint8 array");
    }
}

// q/k/v/out element code for launch_sol_attn: 0 = bfloat16, 1 = float16, -1 = neither
static int sol_elem_code(const nb::ndarray<>& a) {
    const int code = map_dtype_to_code(a.dtype());
    return code == 2 ? 0 : code == 1 ? 1 : -1;
}
static void sol_need_bthd(const nb::ndarray<>& a, int64_t b, int64_t t, int64_t h, int64_t d,
                          int elem, const char* fn, const char* what) {
    if (a.ndim() != 4 || sol_elem_code(a) != elem ||
        a.shape(0) != static_cast<size_t>(b) || a.shape(1) != static_cast<size_t>(t) ||
        a.shape(2) != static_cast<size_t>(h) || a.shape(3) != static_cast<size_t>(d)) {
        throw std::runtime_error(std::string(fn) + ": " + what +
                                 " must be a (B, T, H, D) array of q's dtype (bfloat16 or float16)");
    }
}

// The kernels stage rows with 16-byte loads: unit last stride, 16-byte base, and
// leading strides (of non-singleton dims) that keep every row 16-byte aligned.
static void sol_need_staging_layout(const nb::ndarray<>& a, const char* fn, const char* what) {
    bool ok = a.stride(3) == 1 && reinterpret_cast<uintptr_t>(a.data()) % 16 == 0;
    for (int i = 0; i < 3; ++i) ok = ok && (a.shape(i) <= 1 || a.stride(i) % 8 == 0);
    if (!ok) {
        throw std::runtime_error(
            std::string(fn) + ": " + what +
            " must have a contiguous last dim, a 16-byte aligned base and leading strides that "
            "are multiples of 8");
    }
}

static void sol_need_contiguous(const nb::ndarray<>& a, const char* fn, const char* what) {
    int64_t expect = 1;
    for (int i = static_cast<int>(a.ndim()) - 1; i >= 0; --i) {
        if (a.shape(i) > 1 && a.stride(i) != expect) {
            throw std::runtime_error(std::string(fn) + ": " + what + " must be contiguous");
        }
        expect *= static_cast<int64_t>(a.shape(i));
    }
}

// Per-head row order: contiguous int32, B*H*T elements.
static void sol_need_order(const nb::ndarray<>& order, int64_t batch, int64_t seq_len,
                           int64_t num_heads, const char* fn) {
    if (order.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        order.dtype().bits != 32 ||
        static_cast<int64_t>(order.size()) != batch * num_heads * seq_len) {
        throw std::runtime_error(std::string(fn) +
                                 ": order must be an int32 array of B*H*T row indices");
    }
    sol_need_contiguous(order, fn, "order");
}

// Workspace dims and slot byte offsets, from the C++ Plan (the one definition).
// key_len < 0: k/v as long as q.
nb::dict sol_attn_plan_py(int64_t batch, int64_t seq_len, int64_t num_heads,
                          int64_t token_aug = 0, int64_t key_len = -1, int64_t head_dim = 128) {
    int64_t v[64];
    const int n = SOL_FN(sol_attn_plan)(static_cast<int>(batch), static_cast<int>(seq_len),
                                static_cast<int>(key_len < 0 ? seq_len : key_len),
                                static_cast<int>(num_heads), static_cast<int>(token_aug), v, 64);
    if (n > 64) throw std::runtime_error("sol_attn_plan: Plan grew past the binding's buffer");
    nb::dict d;
    for (int i = 0; i < n && sol_attn_plan_names[i]; ++i) d[sol_attn_plan_names[i]] = v[i];
    return d;
}

void sol_attn(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> out,
              nb::ndarray<> workspace, int64_t batch, int64_t seq_len, int64_t num_heads,
              int64_t head_dim, float tau, float scale, int64_t sink_start, int64_t sink_end,
              int64_t sink_q_start, int64_t sink_q_end, uintptr_t stream_ptr,
              OptArray key_bias = std::nullopt, OptArray block_len = std::nullopt,
              int64_t tail = 1,   // 0 none, 1 per query block, 2 per row
              int64_t token_aug = 0, int64_t q_offset = 0, OptArray order = std::nullopt,
              int64_t topk_count = -1) {   // >= 0: top-k with this many blocks beyond the sinks
    constexpr const char* kFn = "sol_attn";
    auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
    sol_need_extents(batch, seq_len, num_heads, kFn);
    // k and v may be longer than q (seq_len is q's length)
    const int64_t key_len = k.ndim() == 4 ? static_cast<int64_t>(k.shape(1)) : seq_len;
    if (q_offset < 0 || q_offset > key_len - seq_len) {  // also k shorter than q
        throw std::runtime_error(std::string(kFn) +
                                 ": q_offset must leave the queries inside the keys");
    }
    sol_need_sinks(sink_start, sink_end, kFn, "sink_blocks");
    sol_need_sinks(sink_q_start, sink_q_end, kFn, "sink_q");
    if (block_len && key_len != seq_len) {
        throw std::runtime_error(std::string(kFn) + ": block_len needs q and k of the same length");
    }
    if (block_len) sol_check_block_len(*block_len, seq_len, kFn);
    const int elem = sol_elem_code(q);
    if (elem < 0) throw std::runtime_error(std::string(kFn) + ": q must be bfloat16 or float16");
    sol_need_bthd(q, batch, seq_len, num_heads, head_dim, elem, kFn, "q");
    sol_need_bthd(k, batch, key_len, num_heads, head_dim, elem, kFn, "k");
    sol_need_bthd(v, batch, key_len, num_heads, head_dim, elem, kFn, "v");
    sol_need_bthd(out, batch, seq_len, num_heads, head_dim, elem, kFn, "out");
    sol_need_staging_layout(q, kFn, "q");
    sol_need_staging_layout(k, kFn, "k");
    sol_need_staging_layout(v, kFn, "v");
    sol_need_contiguous(out, kFn, "out");
    sol_need_workspace(workspace, batch, seq_len, key_len, num_heads, head_dim, token_aug, kFn);
    if (key_bias) sol_need_elems(*key_bias, batch * key_len, 0, kFn, "key_bias");
    if (order) {
        if (key_len != seq_len || q_offset != 0 || block_len || key_bias) {
            throw std::runtime_error(std::string(kFn) +
                                     ": order needs q and k of one length and no q_offset, "
                                     "block_len or key_bias");
        }
        sol_need_order(*order, batch, seq_len, num_heads, kFn);
    }
    // Explicit strides: only the last dim must be contiguous (BHND views go in as-is).
    SOL_FN(launch_sol_attn)(q.data(), k.data(), v.data(), out.data(), workspace.data(),
                    static_cast<int>(batch), static_cast<int>(seq_len),
                    static_cast<int>(key_len), static_cast<int>(num_heads),
                    static_cast<int>(head_dim), elem, tau, scale,
                    opt_data(key_bias), opt_data(block_len), static_cast<int>(tail), 1,
                    static_cast<int>(sink_start), static_cast<int>(sink_end),
                    static_cast<int>(sink_q_start), static_cast<int>(sink_q_end),
                    static_cast<int>(q_offset), q.stride(0),
                    q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0),
                    v.stride(1), v.stride(2), static_cast<int>(token_aug), stream,
                    opt_data(order), static_cast<int>(topk_count));
    check_hip_launch();
}

static void vsa2_need_int(const nb::ndarray<>& a, int bits, int64_t n, const char* what) {
    if (a.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        a.dtype().bits != bits || static_cast<int64_t>(a.size()) != n) {
        throw std::runtime_error(std::string("vsa2_router: ") + what + " must be int" +
                                 std::to_string(bits) + " with " + std::to_string(n) +
                                 " elements");
    }
    sol_need_contiguous(a, "vsa2_router", what);
}

// rows: the input row at each layout row, -1 for padding.
void vsa2_router(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> rows, nb::ndarray<> window_order,
                 nb::ndarray<> window_start, nb::ndarray<> window_live, nb::ndarray<> means,
                 nb::ndarray<> scores, int64_t prefix_rows, float scale, uintptr_t stream_ptr) {
    const int elem = sol_elem_code(q);
    if (q.ndim() != 4 || q.shape(3) != 128 || elem < 0)
        throw std::runtime_error("vsa2_router: q must be a (B, T, H, 128) bfloat16 or float16 array");
    const int64_t B = q.shape(0), T = q.shape(1), H = q.shape(2);
    const int64_t NV = static_cast<int64_t>(window_live.size());
    sol_need_bthd(k, B, T, H, 128, elem, "vsa2_router", "k");
    sol_need_contiguous(q, "vsa2_router", "q");
    sol_need_contiguous(k, "vsa2_router", "k");
    sol_need_staging_layout(q, "vsa2_router", "q");
    sol_need_staging_layout(k, "vsa2_router", "k");
    if (NV < 1 || prefix_rows < 0 || prefix_rows + NV * 128 != static_cast<int64_t>(rows.size()))
        throw std::runtime_error(
            "vsa2_router: rows must cover prefix_rows and then 128 rows per video tile");
    vsa2_need_int(rows, 32, prefix_rows + NV * 128, "rows");
    vsa2_need_int(window_order, 16, NV * 128, "window_order");
    vsa2_need_int(window_start, 16, NV * 17, "window_start");
    vsa2_need_int(window_live, 32, NV, "window_live");
    sol_need_elems(means, 2 * B * H * NV * 16 * 128, 1, "vsa2_router", "means");
    sol_need_elems(scores, B * H * NV * NV, 0, "vsa2_router", "scores");
    launch_vsa2_router(q.data(), k.data(), rows.data(), window_order.data(), window_start.data(),
                       window_live.data(), means.data(), scores.data(), static_cast<int>(B),
                       static_cast<int>(T), static_cast<int>(H), static_cast<int>(prefix_rows),
                       static_cast<int>(NV), scale * 1.4426950408889634f, elem,
                       reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// VSA2's fine branch on one batch item: sol's preprocess and exact stages over the
// routed lists the caller wrote into the workspace, through order ([H, S] int32, the
// input row at each layout row, -1 for padding).
void vsa2_fine(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> out,
               nb::ndarray<> workspace, nb::ndarray<> order, nb::ndarray<> block_len,
               float scale, uintptr_t stream_ptr) {
    constexpr const char* kFn = "vsa2_fine";
    const int elem = sol_elem_code(q);
    if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(3) != 128 || elem < 0)
        throw std::runtime_error("vsa2_fine: q must be a (1, T, H, 128) bfloat16 or float16 array");
    const int64_t T = q.shape(1), H = q.shape(2), S = static_cast<int64_t>(block_len.size()) * 64;
    sol_need_bthd(k, 1, T, H, 128, elem, kFn, "k");
    sol_need_bthd(v, 1, T, H, 128, elem, kFn, "v");
    sol_need_bthd(out, 1, T, H, 128, elem, kFn, "out");
    sol_need_staging_layout(q, kFn, "q");
    sol_need_staging_layout(k, kFn, "k");
    sol_need_staging_layout(v, kFn, "v");
    sol_need_contiguous(out, kFn, "out");
    sol_need_extents(1, S, H, kFn);
    sol_need_workspace(workspace, 1, S, S, H, 128, 0, kFn);
    sol_check_block_len(block_len, S, kFn);
    sol_need_order(order, 1, S, H, kFn);
    launch_sol_attn(q.data(), k.data(), v.data(), out.data(), workspace.data(), 1,
                    static_cast<int>(S), static_cast<int>(S), static_cast<int>(H), 128, elem, 1.0f,
                    scale, nullptr, block_len.data(), 0, 0, 0, 0, 0, 0, 0, q.stride(0),
                    q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0),
                    v.stride(1), v.stride(2), 0, reinterpret_cast<hipStream_t>(stream_ptr),
                    order.data(), -1);
    check_hip_launch();
}

void sol_producer_begin_py(nb::ndarray<> workspace, int64_t batch, int64_t seq_len,
                           int64_t num_heads, uintptr_t stream_ptr, int64_t token_aug = 0,
                           int64_t head_dim = 128) {
    sol_need_extents(batch, seq_len, num_heads, "sol_producer_begin");
    sol_need_workspace(workspace, batch, seq_len, seq_len, num_heads, head_dim, token_aug,
                       "sol_producer_begin");
    SOL_FN(sol_producer_begin)(workspace.data(), static_cast<int>(batch), static_cast<int>(seq_len),
                       static_cast<int>(num_heads), static_cast<int>(token_aug),
                       reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void sol_producer_chunk_py(nb::ndarray<> workspace, nb::ndarray<> qkv, nb::ndarray<> fab,
                           nb::ndarray<> qw, nb::ndarray<> kw, nb::ndarray<> kmean,
                           nb::ndarray<> vscale, float rope_eps, int64_t rot_dim, int64_t t0,
                           int64_t m, int64_t batch, int64_t seq_len, int64_t num_heads,
                           uintptr_t stream_ptr, OptArray block_len = std::nullopt,
                           int64_t token_aug = 0, bool split_half = true,
                           OptArray staging = std::nullopt, int64_t head_dim = 128) {
    constexpr const char* kFn = "sol_producer_chunk";
    sol_need_extents(batch, seq_len, num_heads, kFn);
    if (batch != 1) throw std::runtime_error(std::string(kFn) + ": the producer path is B=1 only");
    if (t0 < 0 || m < 0 || t0 + m > seq_len || (m && t0 % 64)) {
        throw std::runtime_error(
            std::string(kFn) +
            ": chunk [t0, t0 + m) must lie in [0, seq_len] with a 64-aligned start");
    }
    if (block_len) sol_check_block_len(*block_len, seq_len, kFn);
    sol_need_workspace(workspace, batch, seq_len, seq_len, num_heads, head_dim, token_aug, kFn);
    if (staging) {
        sol_need_workspace(*staging, batch, seq_len, seq_len, num_heads, head_dim, 0, kFn, true);
    }
    if (rot_dim <= 0 || rot_dim > head_dim || rot_dim % (head_dim / 16)) {
        throw std::runtime_error(std::string(kFn) +
                                 ": rot_dim must be a multiple of head_dim / 16 in (0, head_dim]");
    }
    sol_need_elems(qkv, m * 3 * num_heads * head_dim, 2, kFn, "qkv");
    sol_need_elems(fab, seq_len * rot_dim * 2, 0, kFn, "fab");
    sol_need_elems(qw, head_dim, 2, kFn, "qw");
    sol_need_elems(kw, head_dim, 2, kFn, "kw");
    sol_need_elems(kmean, batch * num_heads * head_dim, 0, kFn, "kmean");
    sol_need_elems(vscale, batch * num_heads * head_dim, 0, kFn, "vscale");
    SOL_FN(sol_producer_chunk)(workspace.data(), qkv.data(), fab.data(), qw.data(), kw.data(),
                       kmean.data(), vscale.data(), opt_data(block_len), rope_eps,
                       static_cast<int>(rot_dim), split_half, static_cast<int>(t0),
                       static_cast<int>(m), static_cast<int>(batch), static_cast<int>(seq_len),
                       static_cast<int>(num_heads), static_cast<int>(token_aug),
                       reinterpret_cast<hipStream_t>(stream_ptr),
                       staging ? staging->data() : nullptr);
    check_hip_launch();
}

void sol_group_features_py(nb::ndarray<> staging, nb::ndarray<> dir8, nb::ndarray<> dsc,
                           nb::ndarray<> doff, nb::ndarray<> feat, int64_t batch, int64_t seq_len,
                           int64_t num_heads, int64_t b0, int64_t nblocks, uintptr_t stream_ptr,
                           int64_t head_dim = 128) {
    constexpr const char* kFn = "sol_group_features";
    sol_need_extents(batch, seq_len, num_heads, kFn);
    sol_need_workspace(staging, batch, seq_len, seq_len, num_heads, head_dim, 0, kFn, true);
    const int64_t bh = batch * num_heads;
    if (b0 < 0 || nblocks <= 0) {
        throw std::runtime_error(std::string(kFn) + ": b0 and nblocks must select whole blocks");
    }
    sol_need_elems(dir8, bh * 16 * head_dim, 4, kFn, "dir8");
    sol_need_elems(dsc, bh * 16, 0, kFn, "dsc");
    sol_need_elems(doff, bh * 16, 0, kFn, "doff");
    sol_need_elems(feat, bh * (nblocks * 64 + 1) * 16, 4, kFn, "feat");
    SOL_FN(sol_group_features)(staging.data(), dir8.data(), dsc.data(), doff.data(), feat.data(),
                       static_cast<int>(batch), static_cast<int>(seq_len),
                       static_cast<int>(num_heads), static_cast<int>(b0),
                       static_cast<int>(nblocks), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

static void sol_need_int32(const nb::ndarray<>& a, const char* fn, const char* what) {
    if (a.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) || a.dtype().bits != 32) {
        throw std::runtime_error(std::string(fn) + ": " + what + " must be int32");
    }
    sol_need_contiguous(a, fn, what);
}

void sol_key_basis_py(nb::ndarray<> q8, nb::ndarray<> k8, nb::ndarray<> kmean,
                      nb::ndarray<> scratch, nb::ndarray<> dir8, nb::ndarray<> dsc,
                      nb::ndarray<> doff, uintptr_t stream_ptr) {
    constexpr const char* kFn = "sol_key_basis";
    for (const auto* x : {&q8, &k8}) {
        if (x->ndim() != 3 || map_dtype_to_code(x->dtype()) != 4 || x->stride(2) != 1 ||
            x->shape(1) < 1 || x->shape(0) != q8.shape(0) || x->shape(2) != q8.shape(2) ||
            x->shape(2) % 32 || x->shape(2) < 32 || x->shape(2) > 256) {
            throw std::runtime_error(std::string(kFn) + ": q8 and k8 must be int8 [B*H, rows, D], "
                                                        "D a multiple of 32, at most 256");
        }
        // rows are read 16 bytes at a time
        if (reinterpret_cast<uintptr_t>(x->data()) % 16 || x->stride(0) % 16 || x->stride(1) % 16) {
            throw std::runtime_error(std::string(kFn) + ": q8 and k8 rows must be 16-byte aligned");
        }
    }
    const int64_t bh = q8.shape(0), d = q8.shape(2);
    sol_need_elems(kmean, bh * d, 0, kFn, "kmean");
    sol_need_int32(scratch, kFn, "scratch");
    if (static_cast<int64_t>(scratch.size()) != bh * 6 * (d + 1) * d) {
        throw std::runtime_error(std::string(kFn) + ": scratch must be [B*H, 6, D + 1, D]");
    }
    sol_need_elems(dir8, bh * 16 * d, 4, kFn, "dir8");
    sol_need_elems(dsc, bh * 16, 0, kFn, "dsc");
    sol_need_elems(doff, bh * 16, 0, kFn, "doff");
    sol_key_basis(q8.data(), q8.stride(0), q8.stride(1), static_cast<int>(q8.shape(1)), k8.data(),
                  k8.stride(0), k8.stride(1), static_cast<int>(k8.shape(1)), kmean.data(),
                  static_cast<int>(bh), static_cast<int>(d), scratch.data(), dir8.data(),
                  dsc.data(), doff.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// feat [BH, n + 1, 16] int8 and a row order [BH, nodes * size] int32; returns the slots per head
static int64_t sol_need_tree(const nb::ndarray<>& feat, const nb::ndarray<>& perm, int64_t size,
                             const char* fn) {
    if (feat.ndim() != 3 || map_dtype_to_code(feat.dtype()) != 4 || feat.shape(1) < 2 ||
        feat.shape(2) != 16 || perm.ndim() != 2 || perm.shape(0) != feat.shape(0) || size <= 0 ||
        perm.shape(1) % size || perm.shape(1) + 1 < feat.shape(1)) {
        throw std::runtime_error(std::string(fn) + ": feat must be int8 [BH, n + 1, 16], the row "
                                                   "orders int32 [BH, nodes * size]");
    }
    sol_need_contiguous(feat, fn, "feat");
    sol_need_int32(perm, fn, "the row order");
    return static_cast<int64_t>(perm.shape(1));
}

void sol_group_top_py(nb::ndarray<> feat, OptArray src, nb::ndarray<> dst, nb::ndarray<> scratch,
                      int64_t size, int64_t levels, uintptr_t stream_ptr) {
    constexpr const char* kFn = "sol_group_top";
    const int64_t total = sol_need_tree(feat, dst, size, kFn), bh = feat.shape(0);
    if (src && sol_need_tree(feat, *src, size, kFn) != total) {
        throw std::runtime_error(std::string(kFn) + ": src and dst must have one shape");
    }
    if (levels < 1 || levels > 5 || size % (64 << levels)) {
        throw std::runtime_error(std::string(kFn) +
                                 ": 1 to 5 levels, down to nodes of whole 64-slot blocks");
    }
    sol_need_int32(scratch, kFn, "scratch");
    if (static_cast<int64_t>(scratch.size()) != bh * total) {
        throw std::runtime_error(std::string(kFn) + ": scratch must hold a word per slot");
    }
    sol_group_top(feat.data(), opt_data(src), dst.data(), scratch.data(), static_cast<int>(bh),
                  static_cast<int>(feat.shape(1)) - 1, static_cast<int>(size),
                  static_cast<int>(total), static_cast<int>(levels),
                  reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void sol_group_leaves_py(nb::ndarray<> feat, OptArray perm, nb::ndarray<> order, int64_t start,
                         int64_t size, uintptr_t stream_ptr) {
    constexpr const char* kFn = "sol_group_leaves";
    sol_need_tree(feat, order, 1, kFn);
    const int64_t bh = feat.shape(0), n = feat.shape(1) - 1, t = order.shape(1);
    const int64_t total = perm ? sol_need_tree(feat, *perm, size, kFn) : size;
    if (start < 0 || start + n > t || total < n) {
        throw std::runtime_error(std::string(kFn) +
                                 ": the rows must fit order from start on, and the nodes");
    }
    sol_group_leaves(feat.data(), opt_data(perm), order.data(), static_cast<int>(bh),
                     static_cast<int>(n), static_cast<int>(size), static_cast<int>(total),
                     static_cast<int>(t), static_cast<int>(start),
                     reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void sol_attn_reorder_py(nb::ndarray<> workspace, nb::ndarray<> staging, nb::ndarray<> order,
                         nb::ndarray<> kmean, nb::ndarray<> vscale, int64_t batch, int64_t seq_len, int64_t num_heads,
                         uintptr_t stream_ptr, OptArray vfac = std::nullopt,
                         int64_t vfac_rows = 0, int64_t head_dim = 128) {
    constexpr const char* kFn = "sol_attn_reorder";
    sol_need_extents(batch, seq_len, num_heads, kFn);
    sol_need_workspace(workspace, batch, seq_len, seq_len, num_heads, head_dim, 0, kFn);
    sol_need_workspace(staging, batch, seq_len, seq_len, num_heads, head_dim, 0, kFn, true);
    if (vfac) {
        if (vfac_rows <= 0) {
            throw std::runtime_error(std::string(kFn) + ": vfac_rows must be positive with vfac");
        }
        sol_need_elems(*vfac, ((seq_len + vfac_rows - 1) / vfac_rows) * batch * num_heads * head_dim, 0,
                       kFn, "vfac");
    }
    sol_need_order(order, batch, seq_len, num_heads, kFn);
    sol_need_elems(kmean, batch * num_heads * head_dim, 0, kFn, "kmean");
    sol_need_elems(vscale, batch * num_heads * head_dim, 0, kFn, "vscale");
    SOL_FN(sol_attn_reorder)(workspace.data(), staging.data(), order.data(), kmean.data(), vscale.data(),
                     static_cast<int>(batch), static_cast<int>(seq_len),
                     static_cast<int>(num_heads), reinterpret_cast<hipStream_t>(stream_ptr),
                     opt_data(vfac), static_cast<int>(vfac_rows));
    check_hip_launch();
}

void sol_attn_core_py(nb::ndarray<> workspace, nb::ndarray<> out, nb::ndarray<> vscale,
                      nb::ndarray<> kmean_next, nb::ndarray<> vamax_out, int64_t batch,
                      int64_t seq_len, int64_t num_heads, float tau, float scale,
                      int64_t sink_start, int64_t sink_end, int64_t sink_q_start,
                      int64_t sink_q_end, uintptr_t stream_ptr, OptArray block_len = std::nullopt,
                      int64_t tail = 1,   // 0 none, 1 per query block, 2 per row
                      int64_t token_aug = 0, OptArray order = std::nullopt,
                      int64_t topk_count = -1, int64_t head_dim = 128) {
    constexpr const char* kFn = "sol_attn_core";
    sol_need_extents(batch, seq_len, num_heads, kFn);
    sol_need_sinks(sink_start, sink_end, kFn, "sink_blocks");
    sol_need_sinks(sink_q_start, sink_q_end, kFn, "sink_q");
    const int64_t stats = batch * num_heads * head_dim;
    sol_need_elems(vscale, stats, 0, kFn, "vscale");
    sol_need_elems(kmean_next, stats, 0, kFn, "kmean_next");
    sol_need_elems(vamax_out, stats, 0, kFn, "vamax_out");
    if (block_len) sol_check_block_len(*block_len, seq_len, kFn);
    sol_need_workspace(workspace, batch, seq_len, seq_len, num_heads, head_dim, token_aug, kFn);
    sol_need_elems(out, batch * seq_len * num_heads * head_dim, 2, kFn, "out");
    if (order) sol_need_order(*order, batch, seq_len, num_heads, kFn);
    SOL_FN(launch_sol_attn_core)(workspace.data(), out.data(), vscale.data(), kmean_next.data(),
                         vamax_out.data(), opt_data(block_len), static_cast<int>(tail),
                         static_cast<int>(batch), static_cast<int>(seq_len),
                         static_cast<int>(num_heads), tau, scale,
                         static_cast<int>(sink_start), static_cast<int>(sink_end),
                         static_cast<int>(sink_q_start), static_cast<int>(sink_q_end),
                         static_cast<int>(token_aug), reinterpret_cast<hipStream_t>(stream_ptr),
                         opt_data(order), static_cast<int>(topk_count));
    check_hip_launch();
}

NB_MODULE(_C, m) {
    m.doc() = "ComfyKitchen RDNA1 (gfx1010) backend native operations";
#define SOL_LIST(hd, name) hd,
    m.attr("sol_attn_head_dims") = nb::make_tuple(SOL_WIDTHS(SOL_LIST, _) 128);   // the widths built in
#undef SOL_LIST
    m.def("sol_attn_plan", &sol_attn_plan_py,
          "Workspace dims, slot byte offsets and total bytes for this shape and token budget",
          nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"),
          nb::arg("token_aug") = 0, nb::arg("key_len") = -1, nb::arg("head_dim") = 128);
    m.def("sol_attn", &sol_attn,
          "Sol-Attn training-free sparse attention (BF16 or FP16 in/out, head_dim in "
          "sol_attn_head_dims)",
          nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("out"), nb::arg("workspace"),
          nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"), nb::arg("head_dim"),
          nb::arg("tau"), nb::arg("scale"), nb::arg("sink_start"), nb::arg("sink_end"),
          nb::arg("sink_q_start"), nb::arg("sink_q_end"), nb::arg("stream_ptr"),
          nb::arg("key_bias") = nb::none(), nb::arg("block_len") = nb::none(),
          nb::arg("tail") = 1, nb::arg("token_aug") = 0, nb::arg("q_offset") = 0,
          nb::arg("order") = nb::none(), nb::arg("topk_count") = -1);

    m.def("vsa2_router", &vsa2_router,
          "VSA2 router scores: window means, then each query window's softmax over every key "
          "window, pooled to tile pairs",
          nb::arg("q"), nb::arg("k"), nb::arg("rows"), nb::arg("window_order"),
          nb::arg("window_start"), nb::arg("window_live"), nb::arg("means"), nb::arg("scores"),
          nb::arg("prefix_rows"), nb::arg("scale"), nb::arg("stream_ptr"));

    m.def("vsa2_fine", &vsa2_fine,
          "VSA2 fine branch: Sol-Attn's INT8 exact stage over caller-written routed lists, "
          "through a row order",
          nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("out"), nb::arg("workspace"),
          nb::arg("order"), nb::arg("block_len"), nb::arg("scale"), nb::arg("stream_ptr"));
    m.def("sol_producer_begin", &sol_producer_begin_py,
          nb::arg("workspace"), nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"),
          nb::arg("stream_ptr"), nb::arg("token_aug") = 0, nb::arg("head_dim") = 128);
    m.def("sol_producer_chunk", &sol_producer_chunk_py,
          nb::arg("workspace"), nb::arg("qkv"), nb::arg("fab"), nb::arg("qw"), nb::arg("kw"),
          nb::arg("kmean"), nb::arg("vscale"), nb::arg("rope_eps"), nb::arg("rot_dim"),
          nb::arg("t0"), nb::arg("m"), nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"),
          nb::arg("stream_ptr"), nb::arg("block_len") = nb::none(),
          nb::arg("token_aug") = 0, nb::arg("split_half") = true, nb::arg("staging") = nb::none(),
          nb::arg("head_dim") = 128);
    m.def("sol_group_features", &sol_group_features_py,
          "Sol-Attn producer path: row-order planner features of the staged int8 keys",
          nb::arg("staging"), nb::arg("dir8"), nb::arg("dsc"), nb::arg("doff"), nb::arg("feat"),
          nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"), nb::arg("b0"),
          nb::arg("nblocks"), nb::arg("stream_ptr"), nb::arg("head_dim") = 128);
    m.def("sol_key_basis", &sol_key_basis_py,
          "Sol-Attn row-order planner: the map from keys to grouping features, from int8 queries and keys",
          nb::arg("q8"), nb::arg("k8"), nb::arg("kmean"), nb::arg("scratch"), nb::arg("dir8"),
          nb::arg("dsc"), nb::arg("doff"), nb::arg("stream_ptr"));
    m.def("sol_group_top", &sol_group_top_py,
          "Sol-Attn row-order planner: up to five levels of the grouping tree, src (None: the identity) -> dst",
          nb::arg("feat"), nb::arg("src").none(), nb::arg("dst"), nb::arg("scratch"), nb::arg("size"),
          nb::arg("levels"), nb::arg("stream_ptr"));
    m.def("sol_group_leaves", &sol_group_leaves_py,
          "Sol-Attn row-order planner: the last levels of the grouping tree, perm (None: the identity) -> order",
          nb::arg("feat"), nb::arg("perm").none(), nb::arg("order"), nb::arg("start"), nb::arg("size"),
          nb::arg("stream_ptr"));
    m.def("sol_attn_reorder", &sol_attn_reorder_py,
          "Sol-Attn producer path: regroup the staged raster carriers into a per-head row order",
          nb::arg("workspace"), nb::arg("staging"), nb::arg("order"), nb::arg("kmean"),
          nb::arg("vscale"),
          nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"), nb::arg("stream_ptr"),
          nb::arg("vfac") = nb::none(), nb::arg("vfac_rows") = 0, nb::arg("head_dim") = 128);
    m.def("sol_attn_core", &sol_attn_core_py,
          nb::arg("workspace"), nb::arg("out"), nb::arg("vscale"), nb::arg("kmean_next"),
          nb::arg("vamax_out"), nb::arg("batch"), nb::arg("seq_len"), nb::arg("num_heads"),
          nb::arg("tau"), nb::arg("scale"), nb::arg("sink_start"), nb::arg("sink_end"),
          nb::arg("sink_q_start"), nb::arg("sink_q_end"), nb::arg("stream_ptr"),
          nb::arg("block_len") = nb::none(), nb::arg("tail") = 1, nb::arg("token_aug") = 0,
          nb::arg("order") = nb::none(), nb::arg("topk_count") = -1, nb::arg("head_dim") = 128);
    m.def("quantize_per_tensor_fp8", &quantize_per_tensor_fp8);
    m.def("dequantize_per_tensor_fp8", &dequantize_per_tensor_fp8);
    m.def("dequantize_nvfp4", &dequantize_nvfp4);
    m.def("dequantize_mxfp8", &dequantize_mxfp8);
    m.def("stochastic_round_fp8", &stochastic_round_fp8);
    m.def("scaled_mm_fp8", &scaled_mm_fp8);
    m.def("int8_gemm", &int8_gemm);
    m.def("convrot_w4a4_gemm", &convrot_w4a4_gemm);
    m.def("fp16_gemm", &fp16_gemm, nb::arg("a"), nb::arg("b"), nb::arg("d"),
          nb::arg("bias").none(), nb::arg("rscale").none(), nb::arg("resid").none(), nb::arg("M"),
          nb::arg("N"), nb::arg("K"), nb::arg("stream_ptr"));
    m.def("fp16_packed_linear", &fp16_packed_linear, nb::arg("x"), nb::arg("w"),
          nb::arg("w_amax"), nb::arg("x16"), nb::arg("x16t").none(), nb::arg("row_scale"),
          nb::arg("bias").none(), nb::arg("d"), nb::arg("M"), nb::arg("N"), nb::arg("K"), nb::arg("out_code"),
          nb::arg("stream_ptr"));
    m.def("q4_k_packed_linear", &q4_k_packed_linear, nb::arg("x"), nb::arg("raw"),
          nb::arg("w_amax"), nb::arg("x16"), nb::arg("x16t"), nb::arg("row_scale"),
          nb::arg("codes"), nb::arg("scales"), nb::arg("offsets"), nb::arg("row_sums"),
          nb::arg("bias").none(), nb::arg("d"), nb::arg("M"), nb::arg("N"), nb::arg("K"),
          nb::arg("out_code"), nb::arg("stream_ptr"));
    m.def("q8_0_packed_linear", &q8_0_packed_linear, nb::arg("x"), nb::arg("raw"),
          nb::arg("w_amax"), nb::arg("x16"), nb::arg("x16t"), nb::arg("row_scale"),
          nb::arg("codes"), nb::arg("scales"), nb::arg("bias").none(), nb::arg("d"), nb::arg("M"),
          nb::arg("N"), nb::arg("K"), nb::arg("out_code"), nb::arg("stream_ptr"));
    m.def("int8_convrot_packed_linear", &int8_convrot_packed_linear, nb::arg("x"),
          nb::arg("act_code"), nb::arg("act_weight").none(), nb::arg("act_eps"), nb::arg("w"),
          nb::arg("w_scale"), nb::arg("w_scale_stride"), nb::arg("bias").none(), nb::arg("x16"),
          nb::arg("x16t"), nb::arg("row_scale"), nb::arg("d"), nb::arg("M"), nb::arg("N"),
          nb::arg("K"), nb::arg("out_code"), nb::arg("stream_ptr"));
    m.def("fp16_conv3d", &fp16_conv3d, nb::arg("x"), nb::arg("w"), nb::arg("bias").none(),
          nb::arg("resid").none(), nb::arg("out"), nb::arg("N"), nb::arg("D"), nb::arg("H"),
          nb::arg("W"), nb::arg("C"), nb::arg("K"), nb::arg("T"), nb::arg("R"), nb::arg("S"),
          nb::arg("sd"), nb::arg("sh"), nb::arg("sw"), nb::arg("stream_ptr"), nb::arg("xs_w") = 0,
          nb::arg("xs_h") = 0, nb::arg("xs_d") = 0, nb::arg("xs_n") = 0, nb::arg("pd") = 0,
          nb::arg("ph") = 0, nb::arg("pw") = 0, nb::arg("acc_scale").none() = nb::none(),
          nb::arg("dd") = 1, nb::arg("dh") = 1, nb::arg("dw") = 1, nb::arg("out_ncdhw") = false);
    m.def("transpose_cast", &transpose_cast, nb::arg("x"), nb::arg("out"), nb::arg("N"),
          nb::arg("A"), nb::arg("B"), nb::arg("divisor"), nb::arg("stream_ptr"),
          nb::arg("AP") = 0);
    m.def("packed_acc_scale", &packed_acc_scale, nb::arg("x"), nb::arg("w"), nb::arg("bits"),
          nb::arg("out"), nb::arg("stage_ratio"), nb::arg("scale_weight"), nb::arg("stream_ptr"));
    m.def("fp16_conv3d_phase", &fp16_conv3d_phase, nb::arg("x"), nb::arg("w"),
          nb::arg("bias").none(), nb::arg("out"), nb::arg("N"), nb::arg("D"), nb::arg("H"),
          nb::arg("W"), nb::arg("C"), nb::arg("K"), nb::arg("T"), nb::arg("R"), nb::arg("S"),
          nb::arg("Z"), nb::arg("P"), nb::arg("Q"), nb::arg("pd"), nb::arg("ph"), nb::arg("pw"),
          nb::arg("uz"), nb::arg("up"), nb::arg("uq"), nb::arg("rz"), nb::arg("rp"),
          nb::arg("rq"), nb::arg("Zf"), nb::arg("Pf"), nb::arg("Qf"), nb::arg("acc_scale"),
          nb::arg("stream_ptr"));
    m.def("fp16_winograd_conv", &fp16_winograd_conv, nb::arg("x"), nb::arg("w"),
          nb::arg("bias").none(), nb::arg("out"), nb::arg("u"), nb::arg("N"), nb::arg("D"),
          nb::arg("H"), nb::arg("W"), nb::arg("Cp"), nb::arg("C"), nb::arg("K"), nb::arg("T"),
          nb::arg("Z"), nb::arg("P"), nb::arg("Q"), nb::arg("sd"), nb::arg("pd"), nb::arg("ph"),
          nb::arg("pw"), nb::arg("acc_scale"), nb::arg("stream_ptr"));
    m.def("fp32_winograd_conv2d", &fp32_winograd_conv2d, nb::arg("x"), nb::arg("w"),
          nb::arg("bias").none(), nb::arg("out"), nb::arg("N"), nb::arg("C"), nb::arg("H"),
          nb::arg("W"), nb::arg("K"), nb::arg("R"), nb::arg("S"), nb::arg("pad_h"),
          nb::arg("pad_w"), nb::arg("out_h"), nb::arg("out_w"), nb::arg("variant"),
          nb::arg("transposed"), nb::arg("n_groups"), nb::arg("stream_ptr"));
    m.def("direct_conv3d", &direct_conv3d, nb::arg("x"), nb::arg("w"), nb::arg("bias").none(),
          nb::arg("out"), nb::arg("N"), nb::arg("C"), nb::arg("K"), nb::arg("D"), nb::arg("H"),
          nb::arg("W"), nb::arg("Z"), nb::arg("P"), nb::arg("Q"), nb::arg("T"), nb::arg("R"),
          nb::arg("S"), nb::arg("sd"), nb::arg("sh"), nb::arg("sw"), nb::arg("pd"), nb::arg("ph"),
          nb::arg("pw"), nb::arg("dd"), nb::arg("dh"), nb::arg("dw"), nb::arg("stream_ptr"));
    m.def("depthwise_conv3d", &depthwise_conv3d, nb::arg("x"), nb::arg("w"),
          nb::arg("bias").none(), nb::arg("out"), nb::arg("N"), nb::arg("C"), nb::arg("D"),
          nb::arg("H"), nb::arg("W"), nb::arg("Z"), nb::arg("P"), nb::arg("Q"), nb::arg("T"),
          nb::arg("R"), nb::arg("S"), nb::arg("sd"), nb::arg("sh"), nb::arg("sw"), nb::arg("pd"),
          nb::arg("ph"), nb::arg("pw"), nb::arg("dd"), nb::arg("dh"), nb::arg("dw"),
          nb::arg("transpose"), nb::arg("stream_ptr"));
    m.def("quantize_int8_rowwise", &quantize_int8_rowwise);
    m.def("quantize_int8_convrot", &quantize_int8_convrot, nb::arg("x"), nb::arg("q"),
          nb::arg("scales"), nb::arg("spill_rotated").none(), nb::arg("spill_partials").none(),
          nb::arg("M"), nb::arg("K"), nb::arg("group_size"), nb::arg("act_code"),
          nb::arg("stream_ptr"), nb::arg("act_weight") = nb::none(), nb::arg("act_eps") = 0.0f);
    m.def("quantize_int8_tensorwise", &quantize_int8_tensorwise);
    m.def("dequantize_int8_simple", &dequantize_int8_simple);
    m.def("dequantize_int8_convrot_weight", &dequantize_int8_convrot_weight);
    m.def("convrot_quant_int4", &convrot_quant_int4);
    m.def("convrot_max_k", &convrot_max_k_host);
    m.def("convrot_int8_needs_spill", &convrot_int8_needs_spill_host, nb::arg("m"),
          nb::arg("k"), nb::arg("in_code"));
    m.def("unpack_int4", &unpack_int4);
    m.def("dequant_int4_grouped_to_int8", &dequant_int4_grouped_to_int8);
    m.def("quantize_wxa8_convrot_fused", &quantize_wxa8_convrot_fused);
    m.def("wxa8_requant_max_k", &wxa8_requant_max_k_kernel, nb::arg("group_size"));
    m.def("quantize_w4a8_convrot", &quantize_w4a8_convrot);
    m.def("w4a8_int8_gemm_chunked", &w4a8_int8_gemm_chunked);
    m.def("w4a8_codebook_gemv", &w4a8_codebook_gemv);
    m.def("na3d", &na3d);
    m.def("sage_prepare_key_mask", &sage_prepare_key_mask,
          nb::arg("mask"), nb::arg("packed"), nb::arg("stream_ptr"));
    m.def("sage_prepare_dense_mask", &sage_prepare_dense_mask,
          nb::arg("mask"), nb::arg("packed"), nb::arg("stream_ptr"));
    m.def("sage_sdpa", &sage_sdpa, nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("o"),
          nb::arg("q_int8"), nb::arg("q_scale"), nb::arg("k_int8"), nb::arg("k_scale"),
          nb::arg("v_int8"), nb::arg("v_scale"), nb::arg("anchor_indices"), nb::arg("sm_scale"),
          nb::arg("cta_k"), nb::arg("input_dtype_code"), nb::arg("output_dtype_code"),
          nb::arg("stream_ptr"), nb::arg("attn_mask") = nb::none(),
          nb::arg("raw_dense_mask") = nb::none());
    m.def("sage_sdpa_quantize", &sage_sdpa_quantize, nb::arg("q"), nb::arg("k"), nb::arg("v"),
          nb::arg("q_int8"), nb::arg("q_scale"), nb::arg("k_int8"), nb::arg("k_scale"),
          nb::arg("v_int8"), nb::arg("v_scale"), nb::arg("anchor_indices"), nb::arg("cta_k"),
          nb::arg("input_dtype_code"), nb::arg("stream_ptr"));
    m.def("sage_sdpa_prequantized", &sage_sdpa_prequantized, nb::arg("q_int8"), nb::arg("k_int8"),
          nb::arg("v_int8"), nb::arg("o"), nb::arg("q_scale"), nb::arg("k_scale"),
          nb::arg("v_scale"), nb::arg("cta_k"), nb::arg("sm_scale"),
          nb::arg("output_dtype_code"), nb::arg("stream_ptr"), nb::arg("attn_mask") = nb::none());
    m.def("sage_block_sparse_prequantized", &sage_block_sparse_prequantized);
    m.def("sage_f16_sdpa", &sage_f16_sdpa, nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("o"),
          nb::arg("q_scale"), nb::arg("k_scale"), nb::arg("v_scale"), nb::arg("sm_scale"),
          nb::arg("stream_ptr"));
    m.def("adaln", &adaln);
    m.def("rms_adaln", &rms_adaln);
    m.def("group_norm_silu_pad3d", &group_norm_silu_pad3d, nb::arg("x"), nb::arg("weight").none(),
          nb::arg("bias").none(), nb::arg("out"), nb::arg("workspace").none(), nb::arg("B"),
          nb::arg("C"), nb::arg("T"), nb::arg("H"), nb::arg("W"), nb::arg("num_groups"),
          nb::arg("eps"), nb::arg("left"), nb::arg("right"), nb::arg("top"), nb::arg("bottom"),
          nb::arg("front"), nb::arg("silu"), nb::arg("zero_pad"), nb::arg("stream_ptr"));
    m.def("apply_rope", &apply_rope);
    m.def("rms_rope", &rms_rope);
    m.def("flash_attention", &flash_attention, nb::arg("q"), nb::arg("k"), nb::arg("v"),
          nb::arg("mask").none(), nb::arg("kv_lengths").none(), nb::arg("o"),
          nb::arg("o_accum").none(), nb::arg("lse_accum").none(), nb::arg("num_splits"),
          nb::arg("scale"), nb::arg("stream_ptr"));
    m.def("gemv_awq_w4a16", &gemv_awq_w4a16);
    m.def("svdquant_lora_down", &svdquant_lora_down);
    m.def("svdquant_quantize", &svdquant_quantize);
    m.def("svdquant_gemm", &svdquant_gemm);
}
