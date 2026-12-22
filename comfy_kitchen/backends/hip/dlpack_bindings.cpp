// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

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

// Defined in dlpack_bindings_gfx103x.cpp. Declared here rather than in a header
// of its own, which is what the rest of this file does: the definition and the
// documentation sit together, and this is the one line that has to name it.
void register_gfx103x_ops(nb::module_& m);

extern "C" {
void launch_quantize_per_tensor_fp8_kernel(const void*, const void*, void*, int64_t, int, int,
                                           hipStream_t);
void launch_dequantize_per_tensor_fp8_kernel(const void*, const void*, void*, int64_t, int, int,
                                             hipStream_t);
void launch_stochastic_round_fp8_kernel(void*, const void*, int64_t, int, int, int, hipStream_t);
void launch_dequantize_nvfp4_kernel(const void*, const void*, const void*, void*, int64_t, int64_t,
                                    int, bool, hipStream_t);
void launch_dequantize_mxfp8_kernel(const void*, const void*, void*, int64_t, int64_t, int,
                                    hipStream_t);

void launch_scaled_mm_fp8_kernel(const void*, const void*, void*, const void*, const void*,
                                 const void*, int, int, int, int, int, hipStream_t);
void launch_convrot_w4a4_gemm_kernel(const void*, const void*, void*, const void*, const void*,
                                     const void*, int, int, int, int, int, hipStream_t);
bool launch_fp16_gemm_kernel(const void*, const void*, void*, const void*, const void*,
                             const void*, int, int, int, hipStream_t);
bool launch_fp16_conv3d_kernel(const void*, const void*, const void*, const void*, void*, int, int,
                               int, int, int, int, int, int, int, int, int, int, int, int, int,
                               int, int, int, int, bool, bool, hipStream_t);

void launch_quantize_int8_rowwise_kernel(const void*, int, void*, void*, int, int, bool, hipStream_t);
void launch_quantize_int8_convrot_kernel(const void*, int, void*, void*, void*, void*, int, int,
                                         int, int, const void*, float, bool, hipStream_t);
void launch_quantize_int8_convrot_modulated_kernel(
    const void*, const void*, void*, void*, int, int, int, bool, hipStream_t);
void launch_quantize_int8_convrot_rms_modulated_fused_stats_kernel(
    const void*, const void*, const void*, void*, void*, int, int, int,
    float, bool, hipStream_t);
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
bool launch_gated_delta_decode_fused_kernel(
    const void* mixed_qkv, const void* x, const void* w_a, const void* w_b, const void* dt_bias,
    const void* g_decay, void* state, void* out, void* snapshots, const void* z,
    const void* norm_w, float eps, int B, int Hv, int Hk, int S, int DK, int DV, int C, int Hd,
    int key_dim, float scale, int dtype_code, hipStream_t stream);
bool launch_deltanet_conv_step_kernel(const void* proj, void* conv_state, const void* conv_w,
                                      const void* conv_b, void* conv_out, void* conv_snaps, int B,
                                      int C, int S, int KS, int dtype_code, hipStream_t stream);
bool launch_gated_delta_decode_deferred_kernel(
    const void* x, const void* w_a, const void* w_b, const void* dt_bias, const void* g_decay,
    const void* qkv_buf, void* gates_buf, void* sumsq_buf, const void* ctl, void* state,
    void* out, const void* z, const void* norm_w, float eps, int B, int Hv, int Hk, int S, int DK,
    int DV, int C, int Hd, int key_dim, float scale, int dtype_code, hipStream_t stream);
bool launch_deltanet_conv_deferred_kernel(const void* proj, void* proj_buf, void* conv_state,
                                          const void* conv_w, const void* conv_b, void* qkv_buf,
                                          const void* ctl, int B, int C, int S, int KS,
                                          int dtype_code, hipStream_t stream);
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

void launch_adaln_kernel(const void*, const void*, const void*, void*, int, int, int, int, float,
                         int, int, int, bool, hipStream_t);
void launch_group_norm_silu_pad3d(const void*, const void*, const void*, void*, void*,
                                  const void*, int, int, int, int, int, int, float, int, int, int,
                                  int, int, bool, bool, int64_t, int, hipStream_t);
void launch_group_norm_stats3d(const void*, void*, void*, int, int, int, int, int, int, float,
                               int64_t, int, hipStream_t);
void launch_ndhwc_to_nchw_transpose(const void*, void*, int64_t, int64_t, int, int64_t, int,
                                   hipStream_t);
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
// The three NVFP4 launchers are declared in launchers.h, which this file includes.
int64_t memmove_flag_count(int64_t);
void launch_memmove(void*, const void*, int64_t, void*, hipStream_t);

// 3D Delaunay steps, looped from Python, see ops/delaunay3d.hip.
void launch_delaunay_vote(const void* pt_tet, const void* pt_prio, int n_pts, void* vote, hipStream_t stream);
void launch_delaunay_split(int n_tets, const void* vote, const void* split_rank, const void* prio_to_pt,
                           void* tet_v, void* tet_opp, void* alive, void* pt_tet, void* active, hipStream_t stream);
void launch_delaunay_relocate_split(int n_pts, const void* vote, const void* split_rank, int base_new,
                                    const void* tet_v, const void* points, void* pt_tet, hipStream_t stream);
void launch_delaunay_flip_detect(int n_active, const void* active_list, const void* active_flag,
                                 const void* tet_v, const void* tet_opp, const void* points, void* cand_info,
                                 void* cand_n, void* cand_m, void* owner, void* retry, hipStream_t stream);
void launch_delaunay_flip_decide(int n_cand, const void* active_list, const void* cand_info, const void* cand_n,
                                 const void* cand_m, const void* owner, void* exec, void* active_next,
                                 hipStream_t stream);
void launch_delaunay_flip_execute(int n_cand, const void* active_list, const void* exec, const void* cand_n,
                                  const void* cand_m, const void* slot_rank, const void* run_rank, int base_new,
                                  const void* points, void* tet_v, void* tet_opp, void* alive, void* flipped,
                                  void* redirect, void* pend, void* new_tets, void* active_next,
                                  hipStream_t stream);
void launch_delaunay_flip_fixup(int n_run, const void* new_tets, const void* flipped, const void* redirect,
                                void* tet_opp, void* pend, hipStream_t stream);
void launch_delaunay_relocate_flip(int n_pts, const void* flipped, const void* new_tets, const void* tet_v,
                                   const void* points, void* pt_tet, hipStream_t stream);
void launch_delaunay_compact(int n_tets, const void* alive, const void* new_index, const void* tet_v,
                             const void* tet_opp, void* out_tets, void* out_nbr, hipStream_t stream);

// Triangle BVH and closest-point queries, see ops/mesh_bvh.hip.
void launch_mesh_bvh_build(const void* codes, const void* tris, int n_leaves, void* child, void* parent,
                           void* visits, void* box, hipStream_t stream);
void launch_closest_point_on_mesh(const void* points, int n_points, const void* tris, const void* tri_index,
                                  int n_leaves, const void* child, const void* box, float max_dist, void* dist,
                                  void* closest, void* face, hipStream_t stream);
void launch_closest_hit_on_mesh(const void* origins, const void* directions, int n_rays, const void* tris,
                                const void* tri_index, int n_leaves, const void* child, const void* box, float tmin,
                                float tmax, bool cull_backface, void* t, void* face, hipStream_t stream);

// Union-find connected components, see ops/connected_components.hip.
void launch_connected_components(const void* edges, int64_t n_edges, bool edges_int64, int n_nodes,
                                 void* parent, void* labels, hipStream_t stream);

// Edge-collapse checks, see ops/edge_collapse.hip.
void launch_edge_collapse_checks(const void* verts, const void* faces, const void* offsets, void* cursor, void* fan,
                                 const void* edges, const void* positions, int n_corners, int n_edges,
                                 float cos_threshold, void* flips, void* skinny, void* link_ok, hipStream_t stream);

// Push-relabel min cut on bounded-degree graphs, see ops/min_cut.hip.
void launch_min_cut_init(int n, int K, const void* nbr, const void* cap, void* r, void* rev, hipStream_t stream);
void launch_min_cut_global_relabel(int n, int K, const void* nbr, const void* rev, const void* r, const void* rt,
                                   float tol, int big, void* h, void* lists, void* counts, hipStream_t stream);
void launch_min_cut_rebuild_active(int n, const void* e, const void* h, float tol, int big, void* list, void* count,
                                   void* queued, hipStream_t stream);
void launch_min_cut_iterate(int n, int K, const void* nbr, const void* rev, void* r, void* e, void* rt, void* h,
                            void* inc, void* hn, float tol, int big, const void* list, const void* count,
                            void* list_out, void* count_out, void* queued, void* active, hipStream_t stream);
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

void int4_gemm(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c, nb::ndarray<> scale_a,
               nb::ndarray<> scale_b, int scale_b_stride, OptArray bias, int M, int N, int K,
               int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "int4_gemm";
    if (scale_b_stride != 0 && scale_b_stride != 1) {
        throw std::runtime_error(std::string(kFn) + ": scale_b_stride must be 0 or 1, got " +
                                 std::to_string(scale_b_stride));
    }
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    // int4 packs two nibbles per byte, so the operand rows are K / 2 bytes wide.
    if (K % 32 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be a multiple of 32, got " +
                                 std::to_string(K));
    }
    // The kernel reads 16 bytes at a time, which is 32 k-values, and assumes a
    // whole number of those per row.
    require_dtype(a, 4, 4, kFn, "a");
    require_dtype(b, 4, 4, kFn, "b");
    require_dtype(c, 0, 2, kFn, "c");
    require_out_matches(c, out_code, kFn);
    require_len(a, static_cast<int64_t>(M) * (K / 2), kFn, "a");
    require_len(b, static_cast<int64_t>(N) * (K / 2), kFn, "b");
    require_len(c, static_cast<int64_t>(M) * N, kFn, "c");
    require_scale_len(scale_a, static_cast<size_t>(M), kFn, "scale_a");
    require_scale_len(scale_b, scale_b_stride == 1 ? static_cast<size_t>(N) : 1, kFn, "scale_b");
    require_bias(bias, N, kFn);

    launch_int4_gemm_kernel(a.data(), b.data(), c.data(), scale_a.data(), scale_b.data(),
                            scale_b_stride, opt_data(bias), opt_code(bias), M, N, K, N /*ldc*/,
                            out_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void rms_gated_residual_bf16(
    nb::ndarray<> activation, nb::ndarray<> norm_weight,
    nb::ndarray<> residual, nb::ndarray<> gate, nb::ndarray<> output,
    int rows, int width, float eps, uintptr_t stream_ptr) {
    constexpr const char* kFn = "rms_gated_residual_bf16";
    require_nonneg(rows, kFn, "rows");
    if (width <= 0 || width % 4 != 0) {
        throw std::runtime_error(
            std::string(kFn) + ": width must be positive and divisible by 4");
    }
    require_dtype(activation, 2, 2, kFn, "activation");
    require_dtype(norm_weight, 2, 2, kFn, "norm_weight");
    require_dtype(residual, 2, 2, kFn, "residual");
    require_dtype(gate, 2, 2, kFn, "gate");
    require_dtype(output, 2, 2, kFn, "output");
    const int64_t numel = static_cast<int64_t>(rows) * width;
    require_len(activation, numel, kFn, "activation");
    require_len(norm_weight, width, kFn, "norm_weight");
    require_len(residual, numel, kFn, "residual");
    require_len(gate, width, kFn, "gate");
    require_len(output, numel, kFn, "output");
    require_packed_contiguous(activation, kFn, "activation");
    require_packed_contiguous(norm_weight, kFn, "norm_weight");
    require_packed_contiguous(residual, kFn, "residual");
    require_packed_contiguous(gate, kFn, "gate");
    require_packed_contiguous(output, kFn, "output");
    const nb::ndarray<>* vector_operands[] = {
        &activation, &norm_weight, &residual, &gate, &output};
    for (const nb::ndarray<>* operand : vector_operands) {
        if (reinterpret_cast<uintptr_t>(operand->data()) % 8 != 0) {
            throw std::runtime_error(
                std::string(kFn) + ": all operands must be 8-byte aligned");
        }
    }

    launch_rms_gated_residual_bf16_kernel(
        activation.data(), norm_weight.data(), residual.data(), gate.data(),
        output.data(), rows, width, eps,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void int8_gemm_a_tiled128(
    nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c,
    nb::ndarray<> scale_a, nb::ndarray<> scale_b, int scale_b_stride,
    OptArray bias, int M, int N, int K, int out_code, uintptr_t stream_ptr,
    int b_tiled) {
    constexpr const char* kFn = "int8_gemm_a_tiled128";
    if (scale_b_stride != 0 && scale_b_stride != 1) {
        throw std::runtime_error(std::string(kFn) +
                                 ": scale_b_stride must be 0 or 1");
    }
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    if (N <= 0 || K <= 0 || K % 128 != 0) {
        throw std::runtime_error(
            std::string(kFn) +
            ": requires positive N/K and K divisible by 128");
    }
    if (b_tiled && N % 256 != 0) {
        throw std::runtime_error(
            std::string(kFn) + ": tiled B requires N divisible by 256");
    }
    require_dtype(a, 4, 4, kFn, "a");
    require_dtype(b, 4, 4, kFn, "b");
    require_dtype(c, 0, 2, kFn, "c");
    require_out_matches(c, out_code, kFn);
    const int64_t padded_m = (static_cast<int64_t>(M) + 127) / 128 * 128;
    require_len(a, padded_m * K, kFn, "a");
    require_len(b, static_cast<int64_t>(N) * K, kFn, "b");
    require_len(c, static_cast<int64_t>(M) * N, kFn, "c");
    require_scale_len(scale_a, static_cast<size_t>(M), kFn, "scale_a");
    require_scale_len(scale_b, scale_b_stride == 1 ? static_cast<size_t>(N) : 1,
                      kFn, "scale_b");
    require_bias(bias, N, kFn);

    launch_int8_gemm_a_tiled128_kernel(
        a.data(), b.data(), c.data(), scale_a.data(), scale_b.data(),
        scale_b_stride, opt_data(bias), opt_code(bias), M, N, K, N,
        out_code, b_tiled, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// The NVFP4 block scales are e4m3, which crosses as uint8 (map_dtype_to_code has
// no name for DLPack codes 10/12), so they are checked as uint8 rather than as a
// float. Their length is the blocked buffer: RoundUp(rows,128) rows of
// RoundUp(cols/16, 4) bytes.
static size_t nvfp4_scale_elems(int rows, int blocks) {
    // Widened before the rounding offset is added, not after. `rows + 127` in int
    // overflows for a rows near INT_MAX, and signed overflow is undefined, so the
    // capacity check could accept a buffer that is too small and the kernel would
    // then read past it. These extents come through the binding as open inputs.
    const int64_t r = (static_cast<int64_t>(rows) + 127) & ~static_cast<int64_t>(127);
    const int64_t b = (static_cast<int64_t>(blocks) + 3) & ~static_cast<int64_t>(3);
    return static_cast<size_t>(r) * static_cast<size_t>(b);
}

void quantize_nvfp4(nb::ndarray<> x, nb::ndarray<> global_scale, nb::ndarray<> out,
                    nb::ndarray<> block_scales, int rows, int cols, int orig_rows,
                    int orig_cols, int input_dtype_code, bool hi_first,
                    uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_nvfp4";
    require_code(input_dtype_code, 0, 2, kFn, "input dtype");
    if (map_dtype_to_code(x.dtype()) != input_dtype_code) {
        throw std::runtime_error(std::string(kFn) + ": input dtype does not match its code");
    }
    require_nonneg(rows, kFn, "rows");
    require_nonneg(cols, kFn, "cols");
    require_nonneg(orig_rows, kFn, "orig_rows");
    require_nonneg(orig_cols, kFn, "orig_cols");
    // One scale per 16 elements, and one packed byte per 2, so the PADDED column
    // count must be a whole number of blocks or a block would straddle the row's
    // end. orig_rows/orig_cols are unconstrained: a padded call is exactly the
    // case where they are not multiples of 16, which is why they are separate.
    if (cols % 16 != 0) {
        throw std::runtime_error(std::string(kFn) + ": cols must be a multiple of 16, got " +
                                 std::to_string(cols));
    }
    // The output is the padded 16x16 grid, so a caller-supplied extent SMALLER
    // than the input's would have the kernel address the input past its end.
    if (orig_rows > rows || orig_cols > cols) {
        throw std::runtime_error(std::string(kFn) +
                                 ": the padded extents must not be smaller than the original "
                                 "ones");
    }
    require_dtype(out, 3, 3, kFn, "out");
    require_dtype(block_scales, 3, 3, kFn, "block_scales");
    require_scale(global_scale, kFn);
    require_numel(static_cast<int64_t>(rows) * (cols / 2), out, kFn, "out");
    require_numel(nvfp4_scale_elems(rows, cols / 16), block_scales, kFn, "block_scales");

    launch_quantize_nvfp4_kernel(x.data(), global_scale.data(), out.data(),
                                 block_scales.data(), rows, cols, orig_rows, orig_cols,
                                 input_dtype_code, hi_first,
                                 reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void scaled_mm_nvfp4(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> c, nb::ndarray<> sa,
                     nb::ndarray<> sb, nb::ndarray<> tsa, nb::ndarray<> tsb, OptArray bias,
                     int M, int N, int K, int ldc, int out_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "scaled_mm_nvfp4";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_nonneg(ldc, kFn, "ldc");
    // A packed row is K/2 bytes and a block scale covers 16 elements, so K must be
    // a whole number of 32-element chunks for the 16-byte row loads to stay inside
    // the row and for a chunk's two scales to stay adjacent in the blocked layout.
    if (K % 32 != 0) {
        throw std::runtime_error(std::string(kFn) + ": K must be a multiple of 32, got " +
                                 std::to_string(K));
    }
    if (ldc < N) {
        throw std::runtime_error(std::string(kFn) + ": ldc=" + std::to_string(ldc) +
                                 " is smaller than N=" + std::to_string(N));
    }
    // E2M1 crosses as uint8: a is (M, K/2), b is (N, K/2), c is (M, ldc).
    require_dtype(a, 3, 3, kFn, "a");
    require_dtype(b, 3, 3, kFn, "b");
    require_dtype(c, 0, 2, kFn, "c");
    require_dtype(sa, 3, 3, kFn, "block_scale_a");
    require_dtype(sb, 3, 3, kFn, "block_scale_b");
    require_out_matches(c, out_code, kFn);
    require_len(a, static_cast<int64_t>(M) * (K / 2), kFn, "a");
    require_len(b, static_cast<int64_t>(N) * (K / 2), kFn, "b");
    require_len(c, static_cast<int64_t>(M) * ldc, kFn, "c");
    require_len(sa, nvfp4_scale_elems(M, K / 16), kFn, "block_scale_a");
    require_len(sb, nvfp4_scale_elems(N, K / 16), kFn, "block_scale_b");
    require_scale(tsa, kFn);
    require_scale(tsb, kFn);
    require_bias(bias, N, kFn);

    launch_scaled_mm_nvfp4_kernel(a.data(), b.data(), c.data(), sa.data(), sb.data(), tsa.data(),
                                  tsb.data(), opt_data(bias), opt_code(bias), M, N, K, ldc,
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

// Same envelope as fp16_gemm, every operand bf16 (bias/rscale/resid stay fp16:
// the Python layer converts them). false means the caller serves the shape.
bool bf16_gemm(nb::ndarray<> a, nb::ndarray<> b, nb::ndarray<> d, OptArray bias, OptArray rscale,
               OptArray resid, int M, int N, int K, uintptr_t stream_ptr) {
    constexpr const char* kFn = "bf16_gemm";
    require_nonneg(M, kFn, "M");
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    require_dtype(a, 2, 2, kFn, "a");
    require_dtype(b, 2, 2, kFn, "b");
    require_dtype(d, 2, 2, kFn, "d");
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
    const bool served = launch_bf16_gemm_kernel(
        a.data(), b.data(), d.data(), opt_data(bias), opt_data(rscale), opt_data(resid), M, N, K,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return served;
}

// NDHWC conv3d, zero padding, x [N, D, H, W, C] and w [K, T, R, S, C] in that
// memory order; out and resid are [N, Z, P, Q, K]. All operands are fp16 or all are bf16.
// false means the caller serves it.
bool fp16_conv3d(nb::ndarray<> x, nb::ndarray<> w, OptArray bias, OptArray resid,
                 nb::ndarray<> out, int N, int D, int H, int W, int C, int K, int T, int R, int S,
                 int sd, int sh, int sw, uintptr_t stream_ptr, int64_t xs_w, int64_t xs_h,
                 int64_t xs_d, int64_t xs_n, bool zero_border) {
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
    if (D < T || H < R || W < S) {
        throw std::runtime_error(std::string(kFn) + ": input smaller than the filter");
    }
    const int Z = (D - T) / sd + 1, P = (H - R) / sh + 1, Q = (W - S) / sw + 1;
    // With a zero border the output is the input's size: the border is
    // (R-1)/2 and (S-1)/2.
    const int Zo = Z;  // the zero border covers the spatial dims only
    const int Po = zero_border ? (H + 2 * ((R - 1) / 2) - R) / sh + 1 : P;
    const int Qo = zero_border ? (W + 2 * ((S - 1) / 2) - S) / sw + 1 : Q;
    const int64_t outs = static_cast<int64_t>(N) * Zo * Po * Qo * K;
    const int dtype = map_dtype_to_code(x.dtype());
    require_code(dtype, 1, 2, kFn, "x dtype");
    auto require_dtype = [&](const nb::ndarray<>& t, const char* name) {
        if (map_dtype_to_code(t.dtype()) != dtype) {
            throw std::runtime_error(std::string(kFn) + ": " + name + " must have x's dtype");
        }
    };
    require_dtype(w, "w");
    require_dtype(out, "out");
    require_len(x, static_cast<int64_t>(N) * D * H * W * C, kFn, "x");
    require_len(w, static_cast<int64_t>(K) * T * R * S * C, kFn, "w");
    require_len(out, outs, kFn, "out");
    if (bias.has_value()) {
        require_dtype(*bias, "bias");
        require_len(*bias, K, kFn, "bias");
    }
    if (resid.has_value()) {
        require_dtype(*resid, "resid");
        require_len(*resid, outs, kFn, "resid");
    }
    const bool served = launch_fp16_conv3d_kernel(
        x.data(), w.data(), opt_data(bias), opt_data(resid), out.data(), N, D, H, W, C, K, T, R, S,
        Zo, Po, Qo, sd, sh, sw, static_cast<int>(xs_w), static_cast<int>(xs_h),
        static_cast<int>(xs_d), static_cast<int>(xs_n), zero_border, dtype == 2,
        reinterpret_cast<hipStream_t>(stream_ptr));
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

void memmove_bytes(nb::ndarray<uint8_t, nb::ndim<1>, nb::device::rocm> dst,
                   nb::ndarray<uint8_t, nb::ndim<1>, nb::device::rocm> src,
                   nb::ndarray<int32_t, nb::ndim<1>, nb::device::rocm> flags, uintptr_t stream_ptr) {
    const int64_t nbytes = dst.size();
    if (src.size() != static_cast<size_t>(nbytes) || nbytes % 16 || dst.stride(0) != 1 || src.stride(0) != 1
            || reinterpret_cast<uintptr_t>(dst.data()) % 16 || reinterpret_cast<uintptr_t>(src.data()) % 16
            || flags.stride(0) != 1 || flags.size() < static_cast<size_t>(memmove_flag_count(nbytes)))
        throw std::runtime_error("memmove: ranges must be equal, 16-byte aligned multiples of 16 bytes with enough flags");
    launch_memmove(dst.data(), src.data(), nbytes, flags.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void quantize_int8_rowwise(nb::ndarray<> x, nb::ndarray<> q, nb::ndarray<> scales, int M, int K,
                           uintptr_t stream_ptr, bool tiled_output = false) {
    constexpr const char* kFn = "quantize_int8_rowwise";
    require_nonneg(M, kFn, "M");
    require_nonneg(K, kFn, "K");
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(q, 4, 4, kFn, "q");
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    const int64_t q_rows = tiled_output ? (static_cast<int64_t>(M) + 127) / 128 * 128 : M;
    require_len(q, q_rows * K, kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");
    require_packed_contiguous(x, kFn, "x");
    require_packed_contiguous(q, kFn, "q");
    require_packed_contiguous(scales, kFn, "scales");
    // The vector path reads 16-byte rows and stores 4- or 8-byte chunks; the
    // scalar path has no alignment requirement beyond the element type.
    if (K % ((map_dtype_to_code(x.dtype()) == 0) ? 4 : 8) == 0) {
        if (reinterpret_cast<uintptr_t>(x.data()) % 16 != 0) {
            throw std::runtime_error(std::string(kFn) + ": x must be 16-byte aligned");
        }
        const uintptr_t q_align = (map_dtype_to_code(x.dtype()) == 0) ? 4 : 8;
        if (reinterpret_cast<uintptr_t>(q.data()) % q_align != 0) {
            throw std::runtime_error(std::string(kFn) + ": q must be " +
                                     std::to_string(q_align) + "-byte aligned");
        }
    }

    launch_quantize_int8_rowwise_kernel(x.data(), map_dtype_to_code(x.dtype()), q.data(),
                                        scales.data(), M, K, tiled_output,
                                        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// act_code folds an activation into the rotation's load. rms_norm (code 3) reads a
// K-element act_weight in x's dtype and act_eps.
void quantize_int8_convrot(nb::ndarray<> x, nb::ndarray<> q, nb::ndarray<> scales,
                           OptArray spill_rotated, OptArray spill_partials, int M, int K,
                           int group_size, int act_code, uintptr_t stream_ptr,
                           OptArray act_weight = std::nullopt, float act_eps = 0.0f,
                           bool tiled_output = false) {
    constexpr const char* kFn = "quantize_int8_convrot";
    require_nonneg(M, kFn, "M");
    require_convrot_group(K, group_size, kFn);
    require_dtype(x, 0, 2, kFn, "x");
    require_dtype(q, 4, 4, kFn, "q");
    // K is the activated (written) width; swiglu and situ (codes 2 and 4) read a row
    // twice as wide. The launcher rejects unknown codes.
    const int64_t in_width = (act_code == 2 || act_code == 4) ? 2 : 1;
    require_len(x, static_cast<int64_t>(M) * K * in_width, kFn, "x");
    const int64_t q_rows = tiled_output ? (static_cast<int64_t>(M) + 127) / 128 * 128 : M;
    require_len(q, q_rows * K, kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");
    require_packed_contiguous(x, kFn, "x");
    require_packed_contiguous(q, kFn, "q");
    require_packed_contiguous(scales, kFn, "scales");
    // scales is written one float per row, so a row slice of it needs no alignment.
    const nb::ndarray<>* aligned_operands[] = {&x, &q};
    for (const nb::ndarray<>* operand : aligned_operands) {
        if (reinterpret_cast<uintptr_t>(operand->data()) % 8 != 0) {
            throw std::runtime_error(
                std::string(kFn) + ": all operands must be 8-byte aligned");
        }
    }

    void* spill_rotated_ptr = nullptr;
    void* spill_partials_ptr = nullptr;
    if (spill_rotated.has_value()) {
        require_dtype(*spill_rotated, 0, 2, kFn, "spill_rotated");
        require_len(*spill_rotated, static_cast<int64_t>(M) * K, kFn, "spill_rotated");
        if (map_dtype_to_code(spill_rotated->dtype()) != map_dtype_to_code(x.dtype())) {
            throw std::runtime_error(std::string(kFn) + ": spill_rotated dtype must match x");
        }
        require_packed_contiguous(*spill_rotated, kFn, "spill_rotated");
        spill_rotated_ptr = spill_rotated->data();
    }
    if (spill_partials.has_value()) {
        require_dtype(*spill_partials, 0, 0, kFn, "spill_partials");
        require_len(*spill_partials, static_cast<int64_t>(M) * (K / 256), kFn, "spill_partials");
        require_packed_contiguous(*spill_partials, kFn, "spill_partials");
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
                                        tiled_output,
                                        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void quantize_int8_convrot_modulated(
    nb::ndarray<> x, nb::ndarray<> modulation_scale, nb::ndarray<> q,
    nb::ndarray<> scales, int M, int K, int group_size,
    uintptr_t stream_ptr, bool tiled_output = false) {
    constexpr const char* kFn = "quantize_int8_convrot_modulated";
    require_nonneg(M, kFn, "M");
    require_convrot_group(K, group_size, kFn);
    require_dtype(x, 2, 2, kFn, "x");
    require_dtype(modulation_scale, 2, 2, kFn, "modulation_scale");
    require_dtype(q, 4, 4, kFn, "q");
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(modulation_scale, static_cast<int64_t>(K), kFn,
                "modulation_scale");
    const int64_t q_rows = tiled_output ? (static_cast<int64_t>(M) + 127) / 128 * 128 : M;
    require_len(q, q_rows * K, kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");
    require_packed_contiguous(x, kFn, "x");
    require_packed_contiguous(modulation_scale, kFn, "modulation_scale");
    require_packed_contiguous(q, kFn, "q");
    require_packed_contiguous(scales, kFn, "scales");
    const nb::ndarray<>* aligned_operands[] = {
        &x, &modulation_scale, &q, &scales};
    for (const nb::ndarray<>* operand : aligned_operands) {
        if (reinterpret_cast<uintptr_t>(operand->data()) % 8 != 0) {
            throw std::runtime_error(
                std::string(kFn) + ": all operands must be 8-byte aligned");
        }
    }

    launch_quantize_int8_convrot_modulated_kernel(
        x.data(), modulation_scale.data(), q.data(), scales.data(),
        M, K, group_size, tiled_output, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void quantize_int8_convrot_rms_modulated_fused_stats(
    nb::ndarray<> x, nb::ndarray<> norm_weight,
    nb::ndarray<> modulation_scale, nb::ndarray<> q, nb::ndarray<> scales,
    int M, int K, int group_size, float eps, uintptr_t stream_ptr,
    bool tiled_output = false) {
    constexpr const char* kFn =
        "quantize_int8_convrot_rms_modulated_fused_stats";
    require_nonneg(M, kFn, "M");
    require_convrot_group(K, group_size, kFn);
    require_dtype(x, 2, 2, kFn, "x");
    require_dtype(norm_weight, 2, 2, kFn, "norm_weight");
    require_dtype(modulation_scale, 2, 2, kFn, "modulation_scale");
    require_dtype(q, 4, 4, kFn, "q");
    require_len(x, static_cast<int64_t>(M) * K, kFn, "x");
    require_len(norm_weight, K, kFn, "norm_weight");
    require_len(modulation_scale, K, kFn, "modulation_scale");
    const int64_t q_rows = tiled_output ? (static_cast<int64_t>(M) + 127) / 128 * 128 : M;
    require_len(q, q_rows * K, kFn, "q");
    require_scale_len(scales, static_cast<size_t>(M), kFn, "scales");
    require_packed_contiguous(x, kFn, "x");
    require_packed_contiguous(norm_weight, kFn, "norm_weight");
    require_packed_contiguous(modulation_scale, kFn, "modulation_scale");
    require_packed_contiguous(q, kFn, "q");
    require_packed_contiguous(scales, kFn, "scales");
    const nb::ndarray<>* aligned_operands[] = {
        &x, &norm_weight, &modulation_scale, &q, &scales};
    for (const nb::ndarray<>* operand : aligned_operands) {
        if (reinterpret_cast<uintptr_t>(operand->data()) % 8 != 0) {
            throw std::runtime_error(
                std::string(kFn) + ": all operands must be 8-byte aligned");
        }
    }
    launch_quantize_int8_convrot_rms_modulated_fused_stats_kernel(
        x.data(), norm_weight.data(), modulation_scale.data(), q.data(),
        scales.data(), M, K, group_size, eps, tiled_output,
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
// Fused ConvRot + W4A8/W6A8 (and 3/5-bit) requantize from the raw weight [N, K]: packed
// codes [N, K*bits/8], raw e4m3 s_rel [N, K/group_size] and f32 s_channel [N] in one launch.
// codebook is 16 floats at 4 bits, 8 at 3, and ignored at 5/6. The rotation reads 16-byte
// vectors, so the weight has to start 16-byte aligned.
void quantize_wxa8_convrot_fused(nb::ndarray<> weight, nb::ndarray<> codebook,
                                 nb::ndarray<> packed, nb::ndarray<> s_rel,
                                 nb::ndarray<> s_channel, int N, int K, int bits, int group_size,
                                 bool stochastic, uint64_t seed, uintptr_t stream_ptr) {
    constexpr const char* kFn = "quantize_wxa8_convrot_fused";
    require_nonneg(N, kFn, "N");
    require_nonneg(K, kFn, "K");
    const bool codebook_bits = bits == 4 || bits == 3, uniform_bits = bits == 6 || bits == 5;
    if (!((codebook_bits && group_size == 16) ||
          (uniform_bits && (group_size == 16 || group_size == 32 || group_size == 64)))) {
        throw std::runtime_error(std::string(kFn) +
                                 ": bits/group_size must be 4/16, 3/16, 6/{16,32,64} or 5/{16,32,64}");
    }
    if (K % 256 != 0 || K % group_size != 0) {
        throw std::runtime_error(std::string(kFn) +
                                 ": K must be a multiple of 256 and of group_size");
    }
    require_dtype(weight, 1, 2, kFn, "weight");
    require_dtype(packed, 4, 4, kFn, "packed");
    require_dtype(s_rel, 3, 3, kFn, "s_rel");
    require_scale_len(s_channel, static_cast<size_t>(N), kFn, "s_channel");
    if (codebook_bits) {
        require_scale_len(codebook, bits == 4 ? 16 : 8, kFn, "codebook");
    }
    require_len(weight, static_cast<int64_t>(N) * K, kFn, "weight");
    require_len(packed, static_cast<int64_t>(N) * K * bits / 8, kFn, "packed");
    require_len(s_rel, static_cast<int64_t>(N) * (K / group_size), kFn, "s_rel");
    if (reinterpret_cast<uintptr_t>(weight.data()) % 16 != 0) {
        throw std::runtime_error(std::string(kFn) + ": weight must be 16-byte aligned");
    }

    launch_quantize_wxa8_convrot_fused_kernel(
        weight.data(), codebook_bits ? codebook.data() : nullptr, packed.data(), s_rel.data(),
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
    if ((bits != 3 && bits != 4 && bits != 5 && bits != 6) || cols * 8 != static_cast<int64_t>(K) * bits) {
        throw std::runtime_error(std::string(fn) +
                                 ": packed width must be 3K/8, K/2, 5K/8 or 3K/4 (3/4/5/6-bit)");
    }
    const int64_t k_align = bits == 6 ? 32 : 64;
    if (bits != 4 && (K % k_align != 0 || group_size < 16 || group_size % 16 != 0)) {
        throw std::runtime_error(std::string(fn) + ": " + std::to_string(bits) +
                                 "-bit storage needs K % " + std::to_string(k_align) +
                                 " == 0 and group_size a multiple of 16");
    }
    if ((bits == 5 || bits == 6) && has_codebook) {
        throw std::runtime_error(std::string(fn) + ": " + std::to_string(bits) + "-bit storage has no codebook");
    }
    if (bits == 3 && !has_codebook) {
        throw std::runtime_error(std::string(fn) + ": 3-bit storage needs its 8-entry codebook");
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

// x is read with image rows row_stride elements apart, so a row-interleaved view spans
// more storage than its element count; that span is measured from x's own strides.
static void require_row_strided(const nb::ndarray<>& x, int64_t frames, int H, int W, int C,
                                int64_t row_stride, const char* fn) {
    if (row_stride < static_cast<int64_t>(W) * C || row_stride % 8 != 0) {
        throw std::runtime_error(std::string(fn) +
                                 ": row stride must be a multiple of 8 and at least W * C");
    }
    require_len(x, frames * H * W * C, fn, "x");
    const int64_t rows = frames * H;
    if (rows == 0 || W == 0) {
        return;
    }
    int64_t span = 1;
    for (size_t i = 0; i < x.ndim(); ++i) {
        if (x.shape(i) > 1) {
            span += (static_cast<int64_t>(x.shape(i)) - 1) * x.stride(i);
        }
    }
    if (span < (rows - 1) * row_stride + static_cast<int64_t>(W) * C) {
        throw std::runtime_error(std::string(fn) + ": x does not span its rows at row_stride");
    }
}

// Per-frame GroupNorm + SiLU + causal conv padding over NDHWC storage. weight and
// bias absent -> pad only, and the workspace is not read. stats given -> those per-frame
// (mean, rstd) normalize x, which may be a row strip of their frame, and the workspace is
// not read either.
void group_norm_silu_pad3d(nb::ndarray<> x, OptArray weight, OptArray bias, nb::ndarray<> out,
                           OptArray workspace, OptArray stats, int B, int C, int T, int H, int W,
                           int num_groups, float eps, int left, int right, int top, int bottom,
                           int front, bool silu, bool zero_pad, int64_t row_stride,
                           uintptr_t stream_ptr) {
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
    require_row_strided(x, static_cast<int64_t>(B) * T, H, W, C, row_stride, kFn);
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
        if (stats.has_value()) {
            require_dtype(*stats, 0, 0, kFn, "stats");
            require_len(*stats, 2 * static_cast<int64_t>(B) * T * num_groups, kFn, "stats");
        } else {
            if (!workspace.has_value()) {
                throw std::runtime_error(std::string(kFn) + ": the norm needs a workspace");
            }
            require_dtype(*workspace, 0, 0, kFn, "workspace");
            const int64_t chunks = (static_cast<int64_t>(H) * W + 1023) / 1024;
            require_len(*workspace, 2 * static_cast<int64_t>(B) * T * (chunks * C + num_groups),
                        kFn, "workspace");
        }
    }
    const bool own_stats = weight.has_value() && !stats.has_value();
    launch_group_norm_silu_pad3d(x.data(), opt_data(weight), opt_data(bias), out.data(),
                                 own_stats ? workspace->data() : nullptr,
                                 weight.has_value() ? opt_data(stats) : nullptr, B, C, T, H, W,
                                 num_groups, eps, left, right, top, bottom, front, silu, zero_pad,
                                 row_stride, code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Per-frame GroupNorm (mean, rstd) of NDHWC x into stats [B*T*num_groups] float2.
void group_norm_stats3d(nb::ndarray<> x, nb::ndarray<> workspace, nb::ndarray<> stats, int B,
                        int C, int T, int H, int W, int num_groups, float eps, int64_t row_stride,
                        uintptr_t stream_ptr) {
    constexpr const char* kFn = "group_norm_stats3d";
    require_nonneg(B, kFn, "B");
    require_positive(C, kFn, "C");
    require_nonneg(T, kFn, "T");
    require_positive(H, kFn, "H");
    require_positive(W, kFn, "W");
    require_positive(num_groups, kFn, "num_groups");
    const int code = map_dtype_to_code(x.dtype());
    if (code != 1 && code != 2) {
        throw std::runtime_error(std::string(kFn) + ": x must be float16 or bfloat16");
    }
    require_row_strided(x, static_cast<int64_t>(B) * T, H, W, C, row_stride, kFn);
    require_dtype(workspace, 0, 0, kFn, "workspace");
    require_dtype(stats, 0, 0, kFn, "stats");
    const int64_t chunks = (static_cast<int64_t>(H) * W + 1023) / 1024;
    require_len(workspace, 2 * static_cast<int64_t>(B) * T * chunks * C, kFn, "workspace");
    require_len(stats, 2 * static_cast<int64_t>(B) * T * num_groups, kFn, "stats");
    launch_group_norm_stats3d(x.data(), workspace.data(), stats.data(), B, C, T, H, W, num_groups,
                              eps, row_stride, code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Transpose a channels_last_3d [B, C, T, H, W] into an NCDHW-contiguous one.
// The destination's inner dimension is the source's outer one, so a plain copy
// writes one element at a time into a sector it cannot share.
void ndhwc_to_nchw(nb::ndarray<> src, nb::ndarray<> dst, uintptr_t stream_ptr) {
    constexpr const char* kFn = "ndhwc_to_nchw";
    if (src.ndim() != 5 || dst.ndim() != 5) {
        throw std::runtime_error(std::string(kFn) + ": both operands must be 5-D");
    }
    for (int i = 0; i < 5; ++i) {
        if (src.shape(i) != dst.shape(i)) {
            throw std::runtime_error(std::string(kFn) + ": the operands must have the same shape");
        }
    }
    const int code = map_dtype_to_code(src.dtype());
    if (code != 1 && code != 2) {
        throw std::runtime_error(std::string(kFn) + ": only float16 and bfloat16 are supported");
    }
    require_dtype(dst, code, code, kFn, "dst");
    const int64_t b = src.shape(0);
    const int64_t c = src.shape(1);
    const int64_t t = src.shape(2);
    const int64_t h = src.shape(3);
    const int64_t w = src.shape(4);
    if (c % 8 != 0) {
        throw std::runtime_error(std::string(kFn) + ": the channel count must be a multiple of 8");
    }
    if (b > 0 && c > 0 && t > 0 && h > 0 && w > 0) {
        const int order[5] = {1, 4, 3, 2, 0};
        int64_t expected = 1;
        for (int axis : order) {
            if (src.shape(axis) != 1 && src.stride(axis) != expected) {
                throw std::runtime_error(std::string(kFn) + ": src must be channels_last_3d");
            }
            expected *= src.shape(axis);
        }
        require_packed_contiguous(dst, kFn, "dst");
        if (reinterpret_cast<uintptr_t>(src.data()) % 16 != 0) {
            throw std::runtime_error(std::string(kFn) + ": src must be 16-byte aligned");
        }
    }
    launch_ndhwc_to_nchw_transpose(src.data(), dst.data(), b * t, h * w, static_cast<int>(c), t,
                                   code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Element count of a packed (B, T, H, W, heads, HD) operand. The extents are
// caller-supplied, so a wrapped product must not pass the size check.
static int64_t na_numel(std::initializer_list<int> dims, const char* fn) {
    int64_t n = 1;
    for (int d : dims) {
        if (__builtin_mul_overflow(n, static_cast<int64_t>(d), &n)) {
            throw std::invalid_argument(std::string(fn) + ": extents overflow int64");
        }
    }
    return n;
}

// The kernels read every operand off a bare pointer with packed strides they build
// themselves, on q's device.
static void require_na_operand(const nb::ndarray<>& t, const nb::ndarray<>& q, int dtype_code,
                               int64_t need, const char* fn, const char* name) {
    if (t.device_type() != nb::device::rocm::value || t.device_id() != q.device_id()) {
        throw std::runtime_error(std::string(fn) + ": " + name + " must be on q's ROCm device");
    }
    require_dtype(t, dtype_code, dtype_code, fn, name);
    require_packed_contiguous(t, fn, name);
    require_len(t, need, fn, name);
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
    const int64_t need = na_numel({batch, t_size, h_size, w_size, num_heads, head_dim}, kFn);
    require_na_operand(q, q, dtype_code, need, kFn, "q");
    require_na_operand(k, q, dtype_code, need, kFn, "k");
    require_na_operand(v, q, dtype_code, need, kFn, "v");
    require_na_operand(out, q, dtype_code, need, kFn, "out");

    launch_na3d_kernel(q.data(), k.data(), v.data(), out.data(), batch, t_size, h_size, w_size,
                       num_heads, head_dim, kt, kh, kw, causal_t, causal_h, causal_w, scale,
                       dtype_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Window attention over stacked key planes. q is sized by (batch, tq, ..., num_heads) and
// k/v by (batch, tk, ..., kv_heads), the extents the kernel indexes up to.
void window_attention(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> out,
                      int batch, int tq, int tk, int h_size, int w_size, int num_heads,
                      int kv_heads, int head_dim, const std::vector<int>& kh,
                      const std::vector<int>& kw, int temporal_window, int clamp, float scale,
                      int dtype_code, uintptr_t stream_ptr) {
    constexpr const char* kFn = "window_attention";
    require_positive(batch, kFn, "batch");
    require_positive(tq, kFn, "tq");
    require_positive(tk, kFn, "tk");
    require_positive(h_size, kFn, "h_size");
    require_positive(w_size, kFn, "w_size");
    require_positive(num_heads, kFn, "num_heads");
    require_positive(kv_heads, kFn, "kv_heads");
    require_positive(head_dim, kFn, "head_dim");
    require_positive(temporal_window, kFn, "temporal_window");
    if (tq > tk || num_heads % kv_heads != 0) {
        throw std::invalid_argument(std::string(kFn) +
                                    ": needs tq <= tk and kv_heads dividing num_heads");
    }
    if (kh.size() != kw.size() || kh.empty() || kh.size() > 8) {
        throw std::invalid_argument(std::string(kFn) +
                                    ": kh and kw need the same length, 1 to 8 windows");
    }
    if (dtype_code != 1 && dtype_code != 2) {
        throw std::runtime_error(std::string(kFn) + ": q must be float16 or bfloat16");
    }
    const int64_t need_q = na_numel({batch, tq, h_size, w_size, num_heads, head_dim}, kFn);
    const int64_t need_k = na_numel({batch, tk, h_size, w_size, kv_heads, head_dim}, kFn);
    require_na_operand(q, q, dtype_code, need_q, kFn, "q");
    require_na_operand(k, q, dtype_code, need_k, kFn, "k");
    require_na_operand(v, q, dtype_code, need_k, kFn, "v");
    require_na_operand(out, q, dtype_code, need_q, kFn, "out");

    launch_window_attention_kernel(q.data(), k.data(), v.data(), out.data(), batch, tq, tk,
                                   h_size, w_size, num_heads, kv_heads, head_dim, kh.data(),
                                   kw.data(), static_cast<int>(kh.size()), temporal_window,
                                   clamp, scale, dtype_code,
                                   reinterpret_cast<hipStream_t>(stream_ptr));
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

    // V is quantized to int8 and transposed to [B*H*D, padded_K], which is the only
    // packed-V form sage_attend accepts.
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
                        bool igpu, const char* fn) {
    if (output_dtype_code != 1 && output_dtype_code != 2) {
        throw std::runtime_error(std::string(fn) + ": output dtype must be float16 or bfloat16");
    }
    require_dtype(o, output_dtype_code, output_dtype_code, fn, "o");
    require_len(o, static_cast<int64_t>(batch) * q_heads * qo_len * head_dim, fn, "o");
    int64_t o_stride_b;
    int64_t o_stride_h;
    int64_t o_stride_n;
    if (igpu) {
        // The kernels index o by explicit stride, so on the small iGPU it may also
        // be an NHD-packed buffer viewed as [B, H_q, Lq, D]: only those strides make
        // ComfyUI's out.transpose(1, 2).reshape(...) a view instead of a copy.
        if (o.ndim() != 4 || static_cast<int>(o.shape(0)) != batch ||
            static_cast<int>(o.shape(1)) != q_heads || static_cast<int>(o.shape(2)) != qo_len ||
            static_cast<int>(o.shape(3)) != head_dim) {
            throw std::runtime_error(std::string(fn) + ": o must be [B, H_q, Lq, D]");
        }
        if (o.stride(3) != 1) {
            throw std::runtime_error(std::string(fn) +
                                     ": the last dimension of o must be contiguous");
        }
        o_stride_b = o.stride(0);
        o_stride_h = o.stride(1);
        o_stride_n = o.stride(2);
    } else {
        // Fork principle 1: upstream's packed-output check is kept verbatim on every
        // other device, so the relaxation above stays an iGPU-only path.
        require_packed_contiguous(o, fn, "o");
        o_stride_b = q_heads * qo_len * head_dim;
        o_stride_h = qo_len * head_dim;
        o_stride_n = head_dim;
    }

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
    // int8 V is the only PV this backend has. The slower 16-bit-V variant that used
    // to live here had no public API reaching it, so a non-int8 V is refused rather
    // than misread.
    const int v_dtype_code = map_dtype_to_code(v_int8.dtype());
    if (v_dtype_code != 4) {
        throw std::runtime_error(std::string(fn) +
                                 ": packed v must be int8 (dtype code 4), got code " +
                                 std::to_string(v_dtype_code));
    }
    launch_sage_int8_attn(
        q_int8.data(), k_int8.data(), v_int8.data(), o.data(), q_scale.data(),
        k_scale.data(), v_scale.data(), mask_ptr, mask_stride_b, mask_stride_h,
        mask_stride_q, mask_stride_k, mask_dtype_code, cta_k, batch, qo_len, kv_len,
        sage_padded_q(qo_len), q_heads, kv_heads, head_dim, padded_k / kSageKeyGroup,
        static_cast<int64_t>(q_heads) * qo_len * head_dim,
        static_cast<int64_t>(qo_len) * head_dim,
        static_cast<int64_t>(kv_heads) * kv_len * head_dim,
        static_cast<int64_t>(kv_len) * head_dim,
        static_cast<int64_t>(kv_heads) * head_dim * padded_k,
        static_cast<int64_t>(head_dim) * padded_k, padded_k,
        o_stride_b, o_stride_h, o_stride_n, sm_scale, output_dtype_code,
        stream);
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
    sage_check_shapes(q, k, v, kFn);
    sage_check_cta_k(cta_k, kFn);
    const auto stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const bool igpu = comfy_small_igpu(q.device_id());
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

    // Direct fp16/bf16 attention for short keys, skipping the int8 prepass
    // (mirrors the reference library's use_direct thresholds). Only unmasked
    // calls take this path; the direct kernel has no mask handling.
    const int padded_k = sage_padded_k(kv_len, cta_k);
    // fp32 inputs stay on the int8 path (the direct kernel reads 16-bit dtypes),
    // and small self-attention keeps int8 so the prequantized split API stays
    // bitwise equal. The direct kernel is an iGPU extension of the upstream API.
    const bool direct_dtype =
        (input_dtype_code == 1 || input_dtype_code == 2) &&
        (output_dtype_code == 1 || output_dtype_code == 2) &&
        input_dtype_code == output_dtype_code;
    const bool use_direct =
        igpu && !attn_mask.has_value() && direct_dtype &&
        ((head_dim == 64 && kv_len <= 2048 && !(qo_len == kv_len && kv_len <= 1024)) ||
         (head_dim == 128 && kv_len <= 256));
    if (use_direct) {
        // The direct kernel bypasses the int8 prepass, so the operand checks the
        // int8 path runs in sage_quantize/sage_attend are skipped here. Re-run the
        // ones the direct launches depend on: it reinterprets q/k as fp16/bf16 from
        // input_dtype_code, reads 16 adjacent elements and K rows via uint4 (last
        // dim must be contiguous), the transpose writes fp16 over the full V width
        // (buffer must be the 2x-wide small-iGPU layout), and o is written with
        // 16-byte stores.
        // Exact match against input_dtype_code, not "either 16-bit float". The
        // direct launches reinterpret q and k from input_dtype_code, and fp16 and
        // bf16 are both two bytes: a tensor of the wrong one has the right length,
        // so nothing below this line would notice and the kernel would read bf16 bits
        // as fp16. That is reachable from sage_int8_sdpa rather than only from a
        // direct _C.sage_sdpa call -- it derives input_dtype_code from q.dtype alone
        // and never checks that k and v agree -- so q in one 16-bit float and k in the
        // other passes every check here and returns wrong numbers silently.
        //
        // direct_dtype already restricts input_dtype_code to 1 or 2 on this path, so
        // the exact-match form cannot reject a code the direct kernel would have
        // accepted. sage_quantize takes the same form for the int8 path (the require
        // on q there has always been exact), and this is the 16-bit equivalent of it.
        require_dtype(q, input_dtype_code, input_dtype_code, kFn, "q");
        require_dtype(k, input_dtype_code, input_dtype_code, kFn, "k");
        require_dtype(v, input_dtype_code, input_dtype_code, kFn, "v");
        // o is written at output_dtype_code (16-bit, same as the input on the
        // direct path), so validate it against the output argument rather than
        // silently ignoring it.
        require_dtype(o, output_dtype_code, output_dtype_code, kFn, "o");
        // The direct kernel writes o for every Q row and head, so o must have the
        // [B, H_q, Lq, D] extent and enough capacity; sage_attend does the same.
        require_len(o, static_cast<int64_t>(batch) * q_heads * qo_len * head_dim, kFn, "o");
        if (o.ndim() != 4 || static_cast<int>(o.shape(0)) != batch ||
            static_cast<int>(o.shape(1)) != q_heads || static_cast<int>(o.shape(2)) != qo_len ||
            static_cast<int>(o.shape(3)) != head_dim) {
            throw std::runtime_error(std::string(kFn) + ": o must be [B, H_q, Lq, D]");
        }
        if (q.stride(3) != 1 || k.stride(3) != 1 || v.stride(3) != 1 || o.stride(3) != 1) {
            throw std::runtime_error(std::string(kFn) +
                                     ": the last dimension of q, k, v and o must be contiguous");
        }
        // Q, K and O are read or written in global memory with 16-byte
        // accesses, so each base pointer must be 16-byte aligned and every
        // non-singleton leading stride must be a multiple of 8 16-bit elements.
        const auto check_direct_operand = [&](const nb::ndarray<>& t,
                                              const int64_t extents[3], const char* name) {
            if (reinterpret_cast<uintptr_t>(t.data()) % 16 != 0) {
                throw std::runtime_error(std::string(kFn) + ": " + name +
                                         " must be 16-byte aligned");
            }
            for (int axis = 0; axis < 3; ++axis) {
                const int64_t stride = t.stride(axis);
                if (extents[axis] >= 2 && (stride < 0 || stride % 8 != 0)) {
                    throw std::runtime_error(
                        std::string(kFn) + ": " + name +
                        " must have non-negative leading strides that are multiples of 8 elements");
                }
            }
        };
        const int64_t q_extents[3] = {batch, q_heads, qo_len};
        const int64_t k_extents[3] = {batch, kv_heads, kv_len};
        const int64_t o_extents[3] = {batch, q_heads, qo_len};
        check_direct_operand(q, q_extents, "q");
        check_direct_operand(k, k_extents, "k");
        check_direct_operand(o, o_extents, "o");
        require_len(v_int8, static_cast<int64_t>(batch) * kv_heads * head_dim * padded_k * 2,
                    kFn, "v_int8");
        require_dtype(v_int8, 4, 4, kFn, "v_int8");
        require_packed_contiguous(v_int8, kFn, "v_int8");
        if (reinterpret_cast<uintptr_t>(v_int8.data()) % 16 != 0) {
            throw std::runtime_error(std::string(kFn) + ": v_int8 must be 16-byte aligned");
        }
        launch_sage_transpose_v(v.data(), v_int8.data(), batch, kv_heads, kv_len, head_dim,
                                padded_k, v.stride(0), v.stride(1), v.stride(2), input_dtype_code,
                                stream);
        check_hip_launch();
        launch_sage_direct_attn(
            q.data(), k.data(), v_int8.data(), o.data(),
            static_cast<int64_t>(q.stride(0)), static_cast<int64_t>(q.stride(1)),
            static_cast<int64_t>(q.stride(2)), static_cast<int64_t>(k.stride(0)),
            static_cast<int64_t>(k.stride(1)), static_cast<int64_t>(k.stride(2)),
            static_cast<int64_t>(kv_heads) * head_dim * padded_k,
            static_cast<int64_t>(head_dim) * padded_k, padded_k,
            static_cast<int64_t>(o.stride(0)), static_cast<int64_t>(o.stride(1)),
            static_cast<int64_t>(o.stride(2)), batch, qo_len, kv_len, q_heads, kv_heads, head_dim,
            sm_scale, input_dtype_code, stream);
        check_hip_launch();
    } else {
        sage_quantize(q, k, v, q_int8, q_scale, k_int8, k_scale, v_int8, v_scale, anchor_indices,
                      input_dtype_code, cta_k, stream, kFn, &fused_mask);
        check_hip_launch();
        sage_attend(q_int8, k_int8, v_int8, o, q_scale, k_scale, v_scale, attn_mask, batch,
                    q_heads, kv_heads, qo_len, kv_len, head_dim, cta_k, sm_scale,
                    output_dtype_code, stream, igpu, kFn);
    }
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
    if (q_int8.ndim() != 4 || k_int8.ndim() != 4 || o.ndim() != 4 || v_int8.ndim() != 2) {
        throw std::runtime_error(std::string(kFn) +
                                 ": q, k and o must be 4D and packed v must be 2D");
    }
    sage_check_cta_k(cta_k, kFn);
    const bool igpu = comfy_small_igpu(q_int8.device_id());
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
    // sage_attend reads V rows with a padded_k stride, so a row must be padded_k int8
    // elements wide. Element count alone cannot tell a buffer packed against a
    // different cta_k from a correct one, and the kernel would read shifted rows
    // rather than fail. Unconditional on purpose: sage_int8_quantize narrows the
    // iGPU's doubled V scratch back to one width before handing it over, so no
    // device has a legitimate reason to present a wider row.
    {
        const int64_t v_row = static_cast<int64_t>(v_int8.shape(1));
        const int64_t v_padded_k = sage_padded_k(kv_len, cta_k);
        if (v_row != v_padded_k) {
            throw std::runtime_error(std::string(kFn) + ": packed v row width " +
                                     std::to_string(v_int8.shape(1)) +
                                     " does not match cta_k " + std::to_string(cta_k));
        }
    }

    sage_attend(q_int8, k_int8, v_int8, o, q_scale, k_scale, v_scale, attn_mask, batch, q_heads,
                kv_heads, qo_len, kv_len, head_dim, cta_k, sm_scale, output_dtype_code,
                reinterpret_cast<hipStream_t>(stream_ptr), igpu, kFn);
}

// BF16 decode attention. Every extent below is derived from the operands rather
// than taken from the caller, and the kernel indexes with the strides passed
// here, so a mismatch is an out-of-bounds device access. Mirrors the checks in
// the CUDA binding and adds the two the HIP kernel needs: it reads two or four
// elements at a time, and it addresses the output with q's strides.
void flash_attention_decode(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v,
                            nb::ndarray<> kv_lengths, nb::ndarray<> output,
                            nb::ndarray<> softmax_lse, nb::ndarray<> softmax_lse_accum,
                            nb::ndarray<> output_accum, int num_splits, uintptr_t stream_ptr) {
    constexpr const char* kFn = "flash_attention_decode";
    if (q.ndim() != 3 || k.ndim() != 4 || v.ndim() != 4 || output.ndim() != 3 ||
        kv_lengths.ndim() != 1) {
        throw std::runtime_error(std::string(kFn) + ": operand rank mismatch");
    }
    const int batch = static_cast<int>(k.shape(0));
    const int kv_capacity = static_cast<int>(k.shape(1));
    const int heads = static_cast<int>(k.shape(2));
    require_positive(batch, kFn, "batch");
    require_positive(kv_capacity, kFn, "kv_capacity");
    require_positive(heads, kFn, "heads");
    const int query_length = static_cast<int>(q.shape(0)) / batch;
    const int head_dim = static_cast<int>(q.shape(2));
    const int elems_per_load = head_dim == 64 ? 2 : 4;
    require_positive(query_length, kFn, "query_length");
    if (static_cast<int64_t>(q.shape(0)) != static_cast<int64_t>(batch) * query_length ||
        static_cast<int>(q.shape(1)) != heads || (head_dim != 64 && head_dim != 128 && head_dim != 256) ||
        static_cast<int>(k.shape(3)) != head_dim) {
        throw std::runtime_error(std::string(kFn) + ": invalid q/k dimensions");
    }
    if (static_cast<int>(v.shape(0)) != batch || static_cast<int>(v.shape(1)) != kv_capacity ||
        static_cast<int>(v.shape(2)) != heads || static_cast<int>(v.shape(3)) != head_dim) {
        throw std::runtime_error(std::string(kFn) + ": k/v shape mismatch");
    }
    if (output.shape(0) != q.shape(0) || static_cast<int>(output.shape(1)) != heads ||
        static_cast<int>(output.shape(2)) != head_dim ||
        kv_lengths.size() != static_cast<size_t>(batch)) {
        throw std::runtime_error(std::string(kFn) + ": output or length shape mismatch");
    }
    require_dtype(q, 2, 2, kFn, "q");
    require_dtype(k, 2, 2, kFn, "k");
    require_dtype(v, 2, 2, kFn, "v");
    require_dtype(output, 2, 2, kFn, "output");
    if (map_dtype_to_code(kv_lengths.dtype()) != -1 ||
        kv_lengths.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        kv_lengths.dtype().bits != 32) {
        throw std::runtime_error(std::string(kFn) + ": kv_lengths must be int32");
    }

    const size_t lse_size = static_cast<size_t>(batch) * heads * query_length;
    if (softmax_lse.size() != lse_size || num_splits < 1 || num_splits > 32 ||
        (num_splits > 1 &&
         (softmax_lse_accum.size() != lse_size * num_splits ||
          output_accum.size() != lse_size * head_dim * num_splits))) {
        throw std::runtime_error(std::string(kFn) + ": invalid split workspace");
    }
    require_dtype(softmax_lse, 0, 0, kFn, "softmax_lse");
    // The lengths and the split workspace are indexed linearly off their base
    // pointers, so a strided view of the right size is read as though packed.
    require_packed_contiguous(kv_lengths, kFn, "kv_lengths");
    require_packed_contiguous(softmax_lse, kFn, "softmax_lse");
    if (num_splits > 1) {
        require_dtype(softmax_lse_accum, 0, 0, kFn, "softmax_lse_accum");
        require_dtype(output_accum, 0, 0, kFn, "output_accum");
        require_packed_contiguous(softmax_lse_accum, kFn, "softmax_lse_accum");
        require_packed_contiguous(output_accum, kFn, "output_accum");
    }

    if (k.stride(0) != v.stride(0) || k.stride(1) != v.stride(1) || k.stride(2) != v.stride(2) ||
        k.stride(3) != 1 || v.stride(3) != 1 || q.stride(2) != 1 || output.stride(2) != 1) {
        throw std::runtime_error(std::string(kFn) + ": unsupported tensor strides");
    }
    // The kernel writes the output off q's strides, the way the CUDA launcher
    // does. Here that is checked rather than assumed.
    if (output.stride(0) != q.stride(0) || output.stride(1) != q.stride(1)) {
        throw std::runtime_error(std::string(kFn) + ": output strides must match q");
    }
    // Rows are read two or four elements at a time, so every row start has to stay on
    // that boundary.
    const int64_t vectored[] = {q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2)};
    for (int64_t stride : vectored) {
        if (stride % elems_per_load != 0) {
            throw std::runtime_error(std::string(kFn) + ": strides must be a multiple of " +
                                     std::to_string(elems_per_load));
        }
    }
    // A view carries a byte offset, so operands with aligned strides can still
    // begin off the boundary the vector load needs.
    const uintptr_t load_bytes = elems_per_load * sizeof(uint16_t);
    const void* row_starts[] = {q.data(), k.data(), v.data(), output.data()};
    for (const void* base : row_starts) {
        if (reinterpret_cast<uintptr_t>(base) % load_bytes != 0) {
            throw std::runtime_error(std::string(kFn) + ": q, k, v and output must be " +
                                     std::to_string(load_bytes) + "-byte aligned");
        }
    }
    // The launcher takes raw pointers, so anything but ROCm device memory would
    // be dereferenced on the device as though it were. The CUDA binding gets
    // this from its nb::device::cuda operand types; this one takes plain
    // ndarrays and has to ask. Testing for "not kDLCPU" is not enough: pinned
    // host memory reports kDLCUDAHost and is still a host pointer.
    constexpr int kDeviceRocm = nb::device::rocm::value;
    const nb::ndarray<>* operands[] = {&q,      &k,          &v,
                                       &output, &kv_lengths, &softmax_lse};
    for (const nb::ndarray<>* t : operands) {
        if (t->device_type() != kDeviceRocm || t->device_id() != q.device_id()) {
            throw std::runtime_error(std::string(kFn) +
                                     ": every operand must be ROCm device memory on q's device");
        }
    }
    if (num_splits > 1 &&
        (softmax_lse_accum.device_type() != kDeviceRocm ||
         output_accum.device_type() != kDeviceRocm ||
         softmax_lse_accum.device_id() != q.device_id() ||
         output_accum.device_id() != q.device_id())) {
        throw std::runtime_error(std::string(kFn) +
                                 ": split workspace must be ROCm device memory on q's device");
    }

    launch_flash_decode(
        q.data(), k.data(), v.data(), static_cast<const int*>(kv_lengths.data()), output.data(),
        static_cast<float*>(softmax_lse.data()),
        num_splits > 1 ? static_cast<float*>(output_accum.data()) : nullptr,
        num_splits > 1 ? static_cast<float*>(softmax_lse_accum.data()) : nullptr, batch,
        query_length, 1, heads, head_dim, kv_capacity, num_splits, false, 0,
        q.stride(0) * query_length, q.stride(0), 0, q.stride(1), k.stride(0), k.stride(1),
        k.stride(2), q.stride(0) * query_length, q.stride(0), 0, q.stride(1),
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// The head-first GQA entry: q [B, H, S, D] over k/v [B, Hk, capacity, D] into
// output [B, S, H*D] (contiguous), bottom-right causal over kv_lengths[b] slots
// when `causal`. The kernel runs the G*S rows of one kv head together, so K/V
// stream once per kv head.
void flash_attention_decode_gqa(nb::ndarray<> q, nb::ndarray<> k, nb::ndarray<> v,
                                nb::ndarray<> kv_lengths, nb::ndarray<> output,
                                nb::ndarray<> softmax_lse, nb::ndarray<> softmax_lse_accum,
                                nb::ndarray<> output_accum, int num_splits, bool causal,
                                uintptr_t stream_ptr, int window) {
    constexpr const char* kFn = "flash_attention_decode_gqa";
    constexpr int kElemsPerLoad = 4;
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || output.ndim() != 3 ||
        kv_lengths.ndim() != 1) {
        throw std::runtime_error(std::string(kFn) + ": operand rank mismatch");
    }
    const int64_t batch = q.shape(0), heads = q.shape(1), query_length = q.shape(2);
    const int64_t kv_heads = k.shape(1), kv_capacity = k.shape(2);
    if (window < 0 || window > kv_capacity || (window > 0 && causal && window + query_length - 1 > kv_capacity)) {
        throw std::runtime_error("Ring decode requires capacity >= window + query_length - 1");
    }
    const int64_t kHeadDim = q.shape(3);
    if (batch <= 0 || heads <= 0 || query_length <= 0 || query_length > 64 || kv_heads <= 0 ||
        heads % kv_heads != 0 || kv_capacity <= 0 || (kHeadDim != 128 && kHeadDim != 256)) {
        throw std::runtime_error(std::string(kFn) + ": invalid q dimensions");
    }
    if (k.shape(0) != batch || k.shape(3) != kHeadDim || v.shape(0) != batch ||
        v.shape(1) != kv_heads || v.shape(2) != kv_capacity || v.shape(3) != kHeadDim) {
        throw std::runtime_error(std::string(kFn) + ": k/v shape mismatch");
    }
    if (output.shape(0) != batch || output.shape(1) != query_length ||
        output.shape(2) != heads * kHeadDim || kv_lengths.size() != static_cast<size_t>(batch)) {
        throw std::runtime_error(std::string(kFn) + ": output or length shape mismatch");
    }
    require_dtype(q, 2, 2, kFn, "q");
    require_dtype(k, 2, 2, kFn, "k");
    require_dtype(v, 2, 2, kFn, "v");
    require_dtype(output, 2, 2, kFn, "output");
    if (map_dtype_to_code(kv_lengths.dtype()) != -1 ||
        kv_lengths.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        kv_lengths.dtype().bits != 32) {
        throw std::runtime_error(std::string(kFn) + ": kv_lengths must be int32");
    }
    const size_t lse_size = static_cast<size_t>(batch) * heads * query_length;
    if (softmax_lse.size() != lse_size || num_splits < 1 || num_splits > 32 ||
        (num_splits > 1 &&
         (softmax_lse_accum.size() != lse_size * num_splits ||
          output_accum.size() != lse_size * kHeadDim * num_splits))) {
        throw std::runtime_error(std::string(kFn) + ": invalid split workspace");
    }
    require_dtype(softmax_lse, 0, 0, kFn, "softmax_lse");
    require_packed_contiguous(kv_lengths, kFn, "kv_lengths");
    require_packed_contiguous(softmax_lse, kFn, "softmax_lse");
    if (num_splits > 1) {
        require_dtype(softmax_lse_accum, 0, 0, kFn, "softmax_lse_accum");
        require_dtype(output_accum, 0, 0, kFn, "output_accum");
        require_packed_contiguous(softmax_lse_accum, kFn, "softmax_lse_accum");
        require_packed_contiguous(output_accum, kFn, "output_accum");
    }
    if (k.stride(0) != v.stride(0) || k.stride(1) != v.stride(1) || k.stride(2) != v.stride(2) ||
        k.stride(3) != 1 || v.stride(3) != 1 || q.stride(3) != 1 || output.stride(2) != 1 ||
        output.stride(1) != heads * kHeadDim || output.stride(0) != query_length * heads * kHeadDim) {
        throw std::runtime_error(std::string(kFn) + ": unsupported tensor strides");
    }
    const int64_t vectored[] = {q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2)};
    for (int64_t stride : vectored) {
        if (stride % kElemsPerLoad != 0) {
            throw std::runtime_error(std::string(kFn) + ": strides must be a multiple of 4");
        }
    }
    constexpr uintptr_t kLoadBytes = kElemsPerLoad * sizeof(uint16_t);
    const void* row_starts[] = {q.data(), k.data(), v.data(), output.data()};
    for (const void* base : row_starts) {
        if (reinterpret_cast<uintptr_t>(base) % kLoadBytes != 0) {
            throw std::runtime_error(std::string(kFn) + ": q, k, v and output must be 8-byte aligned");
        }
    }
    constexpr int kDeviceRocm = nb::device::rocm::value;
    const nb::ndarray<>* operands[] = {&q, &k, &v, &output, &kv_lengths, &softmax_lse};
    for (const nb::ndarray<>* t : operands) {
        if (t->device_type() != kDeviceRocm || t->device_id() != q.device_id()) {
            throw std::runtime_error(std::string(kFn) +
                                     ": every operand must be ROCm device memory on q's device");
        }
    }
    if (num_splits > 1 &&
        (softmax_lse_accum.device_type() != kDeviceRocm ||
         output_accum.device_type() != kDeviceRocm ||
         softmax_lse_accum.device_id() != q.device_id() ||
         output_accum.device_id() != q.device_id())) {
        throw std::runtime_error(std::string(kFn) +
                                 ": split workspace must be ROCm device memory on q's device");
    }

    // Query head h of kv head kh is kh * groups + g, so the group stride is q's head
    // stride and the kv-head stride is groups of those. Output rows are already
    // [B, S, (Hk, G, D)].
    const int64_t groups = heads / kv_heads;
    launch_flash_decode(
        q.data(), k.data(), v.data(), static_cast<const int*>(kv_lengths.data()), output.data(),
        static_cast<float*>(softmax_lse.data()),
        num_splits > 1 ? static_cast<float*>(output_accum.data()) : nullptr,
        num_splits > 1 ? static_cast<float*>(softmax_lse_accum.data()) : nullptr,
        static_cast<int>(batch), static_cast<int>(groups * query_length),
        static_cast<int>(query_length), static_cast<int>(kv_heads), static_cast<int>(kHeadDim),
        static_cast<int>(kv_capacity), num_splits, causal, window, q.stride(0), q.stride(1), q.stride(2),
        groups * q.stride(1), k.stride(0), k.stride(2), k.stride(1), output.stride(0), kHeadDim,
        output.stride(1), groups * kHeadDim, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

// Verify-tree merge: out [B, S, H*256] and lse [B, H, S] come from a prefix-only
// flash_attention_decode_gqa (causal = false) over the S verify rows; q [B, H, S, 256]
// and k/v [B, Hk, S, 256] are the rows' own rotated query/key/value and mask [S] the
// rows each row must fold in (bit t = row t). merged [B, S, H*256] receives the result.
void flash_attention_decode_tree_merge(nb::ndarray<> out, nb::ndarray<> lse, nb::ndarray<> q,
                                       nb::ndarray<> k, nb::ndarray<> v, nb::ndarray<> mask,
                                       nb::ndarray<> merged, uintptr_t stream_ptr) {
    constexpr const char* kFn = "flash_attention_decode_tree_merge";
    constexpr int64_t kHeadDim = 256;
    if (out.ndim() != 3 || lse.ndim() != 3 || q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 ||
        mask.ndim() != 1 || merged.ndim() != 3) {
        throw std::runtime_error(std::string(kFn) + ": operand rank mismatch");
    }
    const int64_t batch = q.shape(0), heads = q.shape(1), rows = q.shape(2);
    const int64_t kv_heads = k.shape(1);
    if (batch <= 0 || heads <= 0 || rows <= 0 || rows > 16 || kv_heads <= 0 ||
        heads % kv_heads != 0 || q.shape(3) != kHeadDim || k.shape(0) != batch ||
        k.shape(2) != rows || k.shape(3) != kHeadDim || v.shape(0) != batch ||
        v.shape(1) != kv_heads || v.shape(2) != rows || v.shape(3) != kHeadDim ||
        mask.shape(0) != rows) {
        throw std::runtime_error(std::string(kFn) + ": shape mismatch");
    }
    if (out.shape(0) != batch || out.shape(1) != rows || out.shape(2) != heads * kHeadDim ||
        merged.shape(0) != batch || merged.shape(1) != rows ||
        merged.shape(2) != heads * kHeadDim || lse.shape(0) != batch || lse.shape(1) != heads ||
        lse.shape(2) != rows) {
        throw std::runtime_error(std::string(kFn) + ": output or lse shape mismatch");
    }
    require_dtype(q, 2, 2, kFn, "q");
    require_dtype(k, 2, 2, kFn, "k");
    require_dtype(v, 2, 2, kFn, "v");
    require_dtype(out, 2, 2, kFn, "out");
    require_dtype(merged, 2, 2, kFn, "merged");
    require_dtype(lse, 0, 0, kFn, "lse");
    if (map_dtype_to_code(mask.dtype()) != -1 ||
        mask.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        mask.dtype().bits != 32) {
        throw std::runtime_error(std::string(kFn) + ": mask must be int32");
    }
    require_packed_contiguous(mask, kFn, "mask");
    require_packed_contiguous(lse, kFn, "lse");
    if (q.stride(3) != 1 || k.stride(3) != 1 || v.stride(3) != 1 || out.stride(2) != 1 ||
        merged.stride(2) != 1 || out.stride(1) != heads * kHeadDim ||
        merged.stride(1) != heads * kHeadDim) {
        throw std::runtime_error(std::string(kFn) + ": unsupported tensor strides");
    }
    const int64_t vectored[] = {q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1),
                                k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                                out.stride(0), merged.stride(0)};
    for (int64_t stride : vectored) {
        if (stride % 4 != 0) {
            throw std::runtime_error(std::string(kFn) + ": strides must be a multiple of 4");
        }
    }
    constexpr int kDeviceRocm = nb::device::rocm::value;
    const nb::ndarray<>* operands[] = {&out, &lse, &q, &k, &v, &mask, &merged};
    for (const nb::ndarray<>* t : operands) {
        if (t->device_type() != kDeviceRocm || t->device_id() != q.device_id()) {
            throw std::runtime_error(std::string(kFn) +
                                     ": every operand must be ROCm device memory on q's device");
        }
    }
    launch_flash_decode_tree_merge(
        out.data(), static_cast<const float*>(lse.data()), q.data(), k.data(), v.data(),
        static_cast<const int*>(mask.data()), merged.data(), static_cast<int>(batch),
        static_cast<int>(rows), static_cast<int>(heads), static_cast<int>(kv_heads), q.stride(0),
        q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1),
        v.stride(2), out.stride(0), out.stride(1), merged.stride(0), merged.stride(1),
        reinterpret_cast<hipStream_t>(stream_ptr));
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

// Every operand of the DeltaNet kernels is read at one width picked from the
// activation dtype, so a mismatched one is an out-of-bounds device read.
static void require_same_dtype(const nb::ndarray<>& t, int dtype_code, const char* fn,
                               const char* name) {
    if (map_dtype_to_code(t.dtype()) != dtype_code) {
        throw std::runtime_error(std::string(fn) + ": " + name +
                                 " must share the activation dtype");
    }
}

// GatedDeltaNet decode: S <= 8 steps of the delta rule for one (batch, value head)
// per block, with the gate projections, q/k normalization and the gated RMSNorm
// folded in. state is updated in place; snapshots, when given, records it after
// steps 0..S-2 for the speculative-decode rollback.
bool gated_delta_decode_fused(nb::ndarray<> mixed_qkv, nb::ndarray<> x, nb::ndarray<> w_a,
                              nb::ndarray<> w_b, nb::ndarray<> dt_bias, nb::ndarray<> g_decay,
                              nb::ndarray<> state, nb::ndarray<> out, OptArray snapshots,
                              nb::ndarray<> z, nb::ndarray<> norm_w, double eps, int B, int Hv,
                              int Hk, int S, int DK, int DV, int C, int Hd, int key_dim,
                              double scale, uintptr_t stream_ptr) {
    constexpr const char* kFn = "gated_delta_decode_fused";
    require_positive(B, kFn, "B");
    require_positive(Hv, kFn, "Hv");
    require_positive(Hk, kFn, "Hk");
    require_positive(S, kFn, "S");
    require_positive(DK, kFn, "DK");
    require_positive(DV, kFn, "DV");
    require_positive(Hd, kFn, "Hd");
    require_positive(key_dim, kFn, "key_dim");
    if (Hv % Hk != 0 || key_dim != Hk * DK) {
        throw std::runtime_error(std::string(kFn) +
                                 ": Hk must divide Hv and key_dim must be Hk * DK");
    }
    // The kernel splits q, k and v out of one [B, C, S] buffer at fixed offsets.
    if (C < 2 * key_dim + Hv * DV) {
        throw std::runtime_error(std::string(kFn) + ": C is too small for 2 * key_dim + Hv * DV");
    }
    const int dtype_code = map_dtype_to_code(mixed_qkv.dtype());
    require_code(dtype_code, 0, 2, kFn, "activation dtype");
    require_same_dtype(x, dtype_code, kFn, "x");
    require_same_dtype(w_a, dtype_code, kFn, "w_a");
    require_same_dtype(w_b, dtype_code, kFn, "w_b");
    require_same_dtype(out, dtype_code, kFn, "out");
    require_same_dtype(z, dtype_code, kFn, "z");
    require_same_dtype(norm_w, dtype_code, kFn, "norm_w");
    require_len(mixed_qkv, static_cast<int64_t>(B) * C * S, kFn, "mixed_qkv");
    require_len(x, static_cast<int64_t>(B) * S * Hd, kFn, "x");
    require_len(w_a, static_cast<int64_t>(Hv) * Hd, kFn, "w_a");
    require_len(w_b, static_cast<int64_t>(Hv) * Hd, kFn, "w_b");
    require_len(out, static_cast<int64_t>(B) * S * Hv * DV, kFn, "out");
    require_len(z, static_cast<int64_t>(B) * S * Hv * DV, kFn, "z");
    require_len(norm_w, DV, kFn, "norm_w");
    require_scale_len(dt_bias, static_cast<size_t>(Hv), kFn, "dt_bias");
    require_scale_len(g_decay, static_cast<size_t>(Hv), kFn, "g_decay");
    require_scale_len(state, static_cast<size_t>(B) * Hv * DK * DV, kFn, "state");
    // Reject strided buffers before launch: copying mutable state or snapshots
    // would lose the in-place update, and treating a view as packed corrupts it.
    require_packed_contiguous(mixed_qkv, kFn, "mixed_qkv");
    require_packed_contiguous(x, kFn, "x");
    require_packed_contiguous(w_a, kFn, "w_a");
    require_packed_contiguous(w_b, kFn, "w_b");
    require_packed_contiguous(dt_bias, kFn, "dt_bias");
    require_packed_contiguous(g_decay, kFn, "g_decay");
    require_packed_contiguous(state, kFn, "state");
    require_packed_contiguous(out, kFn, "out");
    require_packed_contiguous(z, kFn, "z");
    require_packed_contiguous(norm_w, kFn, "norm_w");
    void* snap_ptr = nullptr;
    if (snapshots.has_value() && S > 1) {
        require_scale_len(*snapshots, static_cast<size_t>(S - 1) * B * Hv * DK * DV, kFn,
                          "snapshots");
        require_packed_contiguous(*snapshots, kFn, "snapshots");
        snap_ptr = snapshots->data();
    }

    const bool used = launch_gated_delta_decode_fused_kernel(
        mixed_qkv.data(), x.data(), w_a.data(), w_b.data(), dt_bias.data(), g_decay.data(),
        state.data(), out.data(), snap_ptr, z.data(), norm_w.data(), static_cast<float>(eps), B,
        Hv, Hk, S, DK, DV, C, Hd, key_dim, static_cast<float>(scale), dtype_code,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return used;
}

// Depthwise causal conv decode step with silu. conv_state is updated in place and
// conv_snaps, when given, records it after steps 0..S-2.
bool deltanet_conv_step(nb::ndarray<> proj, nb::ndarray<> conv_state, nb::ndarray<> conv_w,
                        OptArray conv_b, nb::ndarray<> conv_out, OptArray conv_snaps, int B,
                        int C, int S, int KS, uintptr_t stream_ptr) {
    constexpr const char* kFn = "deltanet_conv_step";
    require_positive(B, kFn, "B");
    require_positive(C, kFn, "C");
    require_positive(S, kFn, "S");
    if (KS < 2) {
        throw std::runtime_error(std::string(kFn) + ": KS must be at least 2");
    }
    const int dtype_code = map_dtype_to_code(proj.dtype());
    require_code(dtype_code, 0, 2, kFn, "activation dtype");
    require_same_dtype(conv_state, dtype_code, kFn, "conv_state");
    require_same_dtype(conv_w, dtype_code, kFn, "conv_w");
    require_same_dtype(conv_out, dtype_code, kFn, "conv_out");
    require_len(proj, static_cast<int64_t>(B) * S * C, kFn, "proj");
    require_len(conv_state, static_cast<int64_t>(B) * C * (KS - 1), kFn, "conv_state");
    require_len(conv_w, static_cast<int64_t>(C) * KS, kFn, "conv_w");
    require_len(conv_out, static_cast<int64_t>(B) * C * S, kFn, "conv_out");
    require_packed_contiguous(proj, kFn, "proj");
    require_packed_contiguous(conv_state, kFn, "conv_state");
    require_packed_contiguous(conv_w, kFn, "conv_w");
    require_packed_contiguous(conv_out, kFn, "conv_out");
    if (conv_b.has_value()) {
        require_same_dtype(*conv_b, dtype_code, kFn, "conv_b");
        require_len(*conv_b, C, kFn, "conv_b");
        require_packed_contiguous(*conv_b, kFn, "conv_b");
    }
    void* snaps = nullptr;
    if (conv_snaps.has_value() && S > 1) {
        require_same_dtype(*conv_snaps, dtype_code, kFn, "conv_snaps");
        require_len(*conv_snaps, static_cast<int64_t>(S - 1) * B * C * (KS - 1), kFn,
                    "conv_snaps");
        require_packed_contiguous(*conv_snaps, kFn, "conv_snaps");
        snaps = conv_snaps->data();
    }

    const bool used = launch_deltanet_conv_step_kernel(
        proj.data(), conv_state.data(), conv_w.data(), opt_data(conv_b), conv_out.data(), snaps,
        B, C, S, KS, dtype_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return used;
}

// ctl is the deferred-decode program {pending, parity, slot[16], parent[16], prog[16]}
// the kernels index directly, so it has to be a packed int32 vector of exactly
// that length.
static constexpr int kDeferredSlots = 16;
static constexpr int kDeferredCtlLen = 2 + 3 * kDeferredSlots;

static void require_deferred_ctl(const nb::ndarray<>& ctl, const char* fn) {
    if (ctl.dtype().code != static_cast<uint8_t>(nb::dlpack::dtype_code::Int) ||
        ctl.dtype().bits != 32 || ctl.ndim() != 1 || ctl.shape(0) != kDeferredCtlLen) {
        throw std::runtime_error(std::string(fn) + ": ctl must be an int32 vector of " +
                                 std::to_string(kDeferredCtlLen) + " elements");
    }
    require_packed_contiguous(ctl, fn, "ctl");
}

// GatedDeltaNet decode with the previous step's accepted tokens replayed from the
// side buffers before the state is committed; the S current rows only produce
// outputs and refill the buffers, run in the per-row commit program in ctl.
bool gated_delta_decode_deferred(nb::ndarray<> x, nb::ndarray<> w_a, nb::ndarray<> w_b,
                                 nb::ndarray<> dt_bias, nb::ndarray<> g_decay,
                                 nb::ndarray<> qkv_buf, nb::ndarray<> gates_buf,
                                 nb::ndarray<> sumsq_buf, nb::ndarray<> ctl, nb::ndarray<> state,
                                 nb::ndarray<> out, nb::ndarray<> z, nb::ndarray<> norm_w,
                                 double eps, int key_dim, int num_key_heads, double scale,
                                 uintptr_t stream_ptr) {
    constexpr const char* kFn = "gated_delta_decode_deferred";
    if (x.ndim() != 3 || w_a.ndim() != 2 || w_b.ndim() != 2 || qkv_buf.ndim() != 4 ||
        gates_buf.ndim() != 5 || sumsq_buf.ndim() != 5 || state.ndim() != 4 || out.ndim() != 4 ||
        z.ndim() != 3 || norm_w.ndim() != 1) {
        throw std::runtime_error(std::string(kFn) + ": unexpected tensor rank");
    }
    const int B = static_cast<int>(x.shape(0)), S = static_cast<int>(x.shape(1)),
              Hd = static_cast<int>(x.shape(2));
    const int C = static_cast<int>(qkv_buf.shape(2));
    const int Hv = static_cast<int>(state.shape(1)), DK = static_cast<int>(state.shape(2)),
              DV = static_cast<int>(state.shape(3));
    const int Hk = num_key_heads;
    require_positive(B, kFn, "B");
    require_positive(S, kFn, "S");
    require_positive(Hd, kFn, "Hd");
    require_positive(Hv, kFn, "Hv");
    require_positive(Hk, kFn, "num_key_heads");
    require_positive(key_dim, kFn, "key_dim");
    if (Hv % Hk != 0 || key_dim != Hk * DK) {
        throw std::runtime_error(std::string(kFn) +
                                 ": num_key_heads must divide Hv and key_dim must be Hk * DK");
    }
    if (C < 2 * key_dim + Hv * DV) {
        throw std::runtime_error(std::string(kFn) + ": C is too small for 2 * key_dim + Hv * DV");
    }
    const int dtype_code = map_dtype_to_code(x.dtype());
    require_code(dtype_code, 0, 2, kFn, "activation dtype");
    require_same_dtype(w_a, dtype_code, kFn, "w_a");
    require_same_dtype(w_b, dtype_code, kFn, "w_b");
    require_same_dtype(qkv_buf, dtype_code, kFn, "qkv_buf");
    require_same_dtype(out, dtype_code, kFn, "out");
    require_same_dtype(z, dtype_code, kFn, "z");
    require_same_dtype(norm_w, dtype_code, kFn, "norm_w");
    if (w_a.shape(0) != Hv || w_a.shape(1) != Hd || w_b.shape(0) != Hv || w_b.shape(1) != Hd ||
        state.shape(0) != B || out.shape(0) != B || out.shape(1) != S || out.shape(2) != Hv ||
        out.shape(3) != DV || z.shape(0) != B || z.shape(1) != S ||
        z.shape(2) != static_cast<size_t>(Hv) * DV || norm_w.shape(0) != DV ||
        qkv_buf.shape(0) != 2 || qkv_buf.shape(1) != B || qkv_buf.shape(3) != kDeferredSlots ||
        gates_buf.shape(0) != 2 || gates_buf.shape(1) != B ||
        gates_buf.shape(2) != kDeferredSlots || gates_buf.shape(3) != Hv ||
        gates_buf.shape(4) != 2 || sumsq_buf.shape(0) != 2 || sumsq_buf.shape(1) != B ||
        sumsq_buf.shape(2) != kDeferredSlots || sumsq_buf.shape(3) != Hk ||
        sumsq_buf.shape(4) != 2) {
        throw std::runtime_error(std::string(kFn) + ": shape mismatch");
    }
    require_scale_len(dt_bias, static_cast<size_t>(Hv), kFn, "dt_bias");
    require_scale_len(g_decay, static_cast<size_t>(Hv), kFn, "g_decay");
    require_scale_len(gates_buf, static_cast<size_t>(2) * B * kDeferredSlots * Hv * 2, kFn,
                      "gates_buf");
    require_scale_len(sumsq_buf, static_cast<size_t>(2) * B * kDeferredSlots * Hk * 2, kFn,
                      "sumsq_buf");
    require_scale_len(state, static_cast<size_t>(B) * Hv * DK * DV, kFn, "state");
    require_deferred_ctl(ctl, kFn);
    require_packed_contiguous(x, kFn, "x");
    require_packed_contiguous(w_a, kFn, "w_a");
    require_packed_contiguous(w_b, kFn, "w_b");
    require_packed_contiguous(dt_bias, kFn, "dt_bias");
    require_packed_contiguous(g_decay, kFn, "g_decay");
    require_packed_contiguous(qkv_buf, kFn, "qkv_buf");
    require_packed_contiguous(gates_buf, kFn, "gates_buf");
    require_packed_contiguous(sumsq_buf, kFn, "sumsq_buf");
    require_packed_contiguous(state, kFn, "state");
    require_packed_contiguous(out, kFn, "out");
    require_packed_contiguous(z, kFn, "z");
    require_packed_contiguous(norm_w, kFn, "norm_w");

    const bool used = launch_gated_delta_decode_deferred_kernel(
        x.data(), w_a.data(), w_b.data(), dt_bias.data(), g_decay.data(), qkv_buf.data(),
        gates_buf.data(), sumsq_buf.data(), ctl.data(), state.data(), out.data(), z.data(),
        norm_w.data(), static_cast<float>(eps), B, Hv, Hk, S, DK, DV, C, Hd, key_dim,
        static_cast<float>(scale), dtype_code, reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return used;
}

// Depthwise causal conv decode step with silu that first commits the previous
// step's accepted window from proj_buf into conv_state, then writes silu(conv) of
// the S current rows into the current side of qkv_buf.
bool deltanet_conv_deferred(nb::ndarray<> proj, nb::ndarray<> proj_buf, nb::ndarray<> conv_state,
                            nb::ndarray<> conv_w, OptArray conv_b, nb::ndarray<> qkv_buf,
                            nb::ndarray<> ctl, uintptr_t stream_ptr) {
    constexpr const char* kFn = "deltanet_conv_deferred";
    if (proj.ndim() != 3 || proj_buf.ndim() != 4 || conv_state.ndim() != 3 || conv_w.ndim() != 2 ||
        qkv_buf.ndim() != 4) {
        throw std::runtime_error(std::string(kFn) + ": unexpected tensor rank");
    }
    const int B = static_cast<int>(proj.shape(0)), S = static_cast<int>(proj.shape(1)),
              C = static_cast<int>(proj.shape(2));
    const int KS = static_cast<int>(conv_w.shape(1));
    require_positive(B, kFn, "B");
    require_positive(S, kFn, "S");
    require_positive(C, kFn, "C");
    if (KS < 2) {
        throw std::runtime_error(std::string(kFn) + ": KS must be at least 2");
    }
    const int dtype_code = map_dtype_to_code(proj.dtype());
    require_code(dtype_code, 0, 2, kFn, "activation dtype");
    require_same_dtype(proj_buf, dtype_code, kFn, "proj_buf");
    require_same_dtype(conv_state, dtype_code, kFn, "conv_state");
    require_same_dtype(conv_w, dtype_code, kFn, "conv_w");
    require_same_dtype(qkv_buf, dtype_code, kFn, "qkv_buf");
    if (conv_state.shape(0) != B || conv_state.shape(1) != C ||
        conv_state.shape(2) != static_cast<size_t>(KS - 1) || conv_w.shape(0) != C ||
        proj_buf.shape(0) != 2 || proj_buf.shape(1) != B || proj_buf.shape(2) != kDeferredSlots ||
        proj_buf.shape(3) != C || qkv_buf.shape(0) != 2 || qkv_buf.shape(1) != B ||
        qkv_buf.shape(2) != C || qkv_buf.shape(3) != kDeferredSlots) {
        throw std::runtime_error(std::string(kFn) + ": shape mismatch");
    }
    require_deferred_ctl(ctl, kFn);
    require_packed_contiguous(proj, kFn, "proj");
    require_packed_contiguous(proj_buf, kFn, "proj_buf");
    require_packed_contiguous(conv_state, kFn, "conv_state");
    require_packed_contiguous(conv_w, kFn, "conv_w");
    require_packed_contiguous(qkv_buf, kFn, "qkv_buf");
    if (conv_b.has_value()) {
        require_same_dtype(*conv_b, dtype_code, kFn, "conv_b");
        require_len(*conv_b, C, kFn, "conv_b");
        require_packed_contiguous(*conv_b, kFn, "conv_b");
    }

    const bool used = launch_deltanet_conv_deferred_kernel(
        proj.data(), proj_buf.data(), conv_state.data(), conv_w.data(), opt_data(conv_b),
        qkv_buf.data(), ctl.data(), B, C, S, KS, dtype_code,
        reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
    return used;
}

void register_int8_decode(nb::module_& m);

// Geometry ops. The buffers are owned by Python; the arrays are device-typed, so a host
// operand is rejected before its pointer reaches a kernel.
using rocm_array = nb::ndarray<nb::device::rocm>;

static constexpr auto kInt = nb::dlpack::dtype_code::Int;
static constexpr auto kUInt = nb::dlpack::dtype_code::UInt;
static constexpr auto kFloat = nb::dlpack::dtype_code::Float;
static constexpr auto kBool = nb::dlpack::dtype_code::Bool;

// Negative, so require_len rejects it, when either factor is negative.
static int64_t extent(int64_t a, int64_t b) { return a < 0 || b < 0 ? -1 : a * b; }

// need bounds what the launch extents determine; a buffer indexed through another buffer's values passes 0,
// and those values are checked in the Python wrappers.
static void require_buf(const rocm_array& a, nb::dlpack::dtype_code code, int bits, int64_t need, const char* fn,
                        const char* name) {
    const nb::ndarray<> t(a);
    if (t.dtype().code != static_cast<uint8_t>(code) || t.dtype().bits != bits) {
        throw std::runtime_error(std::string(fn) + ": " + name + " has the wrong dtype, expected " +
                                 std::to_string(bits) + "-bit");
    }
    require_len(t, need, fn, name);
    if (t.size() != 0) require_packed_contiguous(t, fn, name);  // an empty array's strides mean nothing
}

void delaunay_vote(rocm_array pt_tet, rocm_array pt_prio, int n_pts, rocm_array vote, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_vote";
    require_buf(pt_tet, kInt, 32, n_pts, kFn, "pt_tet");
    require_buf(pt_prio, kInt, 32, n_pts, kFn, "pt_prio");
    require_buf(vote, kInt, 32, 0, kFn, "vote");
    launch_delaunay_vote(pt_tet.data(), pt_prio.data(), n_pts, vote.data(),
                         reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_split(int n_tets, rocm_array vote, rocm_array split_rank, rocm_array prio_to_pt, rocm_array tet_v,
                    rocm_array tet_opp, rocm_array alive, rocm_array pt_tet, rocm_array active, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_split";
    require_buf(vote, kInt, 32, n_tets, kFn, "vote");
    require_buf(split_rank, kInt, 32, n_tets, kFn, "split_rank");
    require_buf(prio_to_pt, kInt, 32, 0, kFn, "prio_to_pt");
    require_buf(tet_v, kInt, 32, extent(4, n_tets), kFn, "tet_v");
    require_buf(tet_opp, kInt, 32, extent(4, n_tets), kFn, "tet_opp");
    require_buf(alive, kUInt, 8, n_tets, kFn, "alive");
    require_buf(pt_tet, kInt, 32, 0, kFn, "pt_tet");
    require_buf(active, kUInt, 8, n_tets, kFn, "active");
    launch_delaunay_split(n_tets, vote.data(), split_rank.data(), prio_to_pt.data(), tet_v.data(), tet_opp.data(),
                          alive.data(), pt_tet.data(), active.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_relocate_split(int n_pts, rocm_array vote, rocm_array split_rank, int base_new, rocm_array tet_v,
                             rocm_array points, rocm_array pt_tet, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_relocate_split";
    require_buf(vote, kInt, 32, 0, kFn, "vote");
    require_buf(split_rank, kInt, 32, 0, kFn, "split_rank");
    require_buf(tet_v, kInt, 32, extent(4, base_new), kFn, "tet_v");
    require_buf(points, kFloat, 64, extent(3, n_pts), kFn, "points");
    require_buf(pt_tet, kInt, 32, n_pts, kFn, "pt_tet");
    launch_delaunay_relocate_split(n_pts, vote.data(), split_rank.data(), base_new, tet_v.data(), points.data(),
                                   pt_tet.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_flip_detect(int n_active, rocm_array active_list, rocm_array active_flag, rocm_array tet_v,
                          rocm_array tet_opp, rocm_array points, rocm_array cand_info, rocm_array cand_n,
                          rocm_array cand_m, rocm_array owner, rocm_array retry, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_flip_detect";
    require_buf(active_list, kInt, 32, n_active, kFn, "active_list");
    require_buf(active_flag, kUInt, 8, 0, kFn, "active_flag");
    require_buf(tet_v, kInt, 32, 0, kFn, "tet_v");
    require_buf(tet_opp, kInt, 32, 0, kFn, "tet_opp");
    require_buf(points, kFloat, 64, 0, kFn, "points");
    require_buf(cand_info, kInt, 32, extent(4, n_active), kFn, "cand_info");
    require_buf(cand_n, kInt, 32, extent(4, n_active), kFn, "cand_n");
    require_buf(cand_m, kInt, 32, extent(4, n_active), kFn, "cand_m");
    require_buf(owner, kInt, 32, 0, kFn, "owner");
    require_buf(retry, kUInt, 8, 0, kFn, "retry");
    launch_delaunay_flip_detect(n_active, active_list.data(), active_flag.data(), tet_v.data(), tet_opp.data(),
                                points.data(), cand_info.data(), cand_n.data(), cand_m.data(), owner.data(),
                                retry.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_flip_decide(int n_cand, rocm_array active_list, rocm_array cand_info, rocm_array cand_n,
                          rocm_array cand_m, rocm_array owner, rocm_array exec, rocm_array active_next,
                          uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_flip_decide";
    require_buf(active_list, kInt, 32, (static_cast<int64_t>(n_cand) + 3) / 4, kFn, "active_list");
    require_buf(cand_info, kInt, 32, n_cand, kFn, "cand_info");
    require_buf(cand_n, kInt, 32, n_cand, kFn, "cand_n");
    require_buf(cand_m, kInt, 32, n_cand, kFn, "cand_m");
    require_buf(owner, kInt, 32, 0, kFn, "owner");
    require_buf(exec, kInt, 32, n_cand, kFn, "exec");
    require_buf(active_next, kUInt, 8, 0, kFn, "active_next");
    launch_delaunay_flip_decide(n_cand, active_list.data(), cand_info.data(), cand_n.data(), cand_m.data(),
                                owner.data(), exec.data(), active_next.data(),
                                reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_flip_execute(int n_cand, rocm_array active_list, rocm_array exec, rocm_array cand_n,
                           rocm_array cand_m, rocm_array slot_rank, rocm_array run_rank, int base_new,
                           rocm_array points, rocm_array tet_v, rocm_array tet_opp, rocm_array alive,
                           rocm_array flipped, rocm_array redirect, rocm_array pend, rocm_array new_tets,
                           rocm_array active_next, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_flip_execute";
    require_buf(active_list, kInt, 32, (static_cast<int64_t>(n_cand) + 3) / 4, kFn, "active_list");
    require_buf(exec, kInt, 32, n_cand, kFn, "exec");
    require_buf(cand_n, kInt, 32, n_cand, kFn, "cand_n");
    require_buf(cand_m, kInt, 32, n_cand, kFn, "cand_m");
    require_buf(slot_rank, kInt, 32, n_cand, kFn, "slot_rank");
    require_buf(run_rank, kInt, 32, n_cand, kFn, "run_rank");
    require_buf(points, kFloat, 64, 0, kFn, "points");
    require_buf(tet_v, kInt, 32, extent(4, base_new), kFn, "tet_v");
    require_buf(tet_opp, kInt, 32, extent(4, base_new), kFn, "tet_opp");
    require_buf(alive, kUInt, 8, base_new, kFn, "alive");
    require_buf(flipped, kInt, 32, base_new, kFn, "flipped");
    require_buf(redirect, kInt, 32, extent(4, base_new), kFn, "redirect");
    require_buf(pend, kUInt, 8, extent(4, base_new), kFn, "pend");
    require_buf(new_tets, kInt, 32, 0, kFn, "new_tets");
    require_buf(active_next, kUInt, 8, base_new, kFn, "active_next");
    launch_delaunay_flip_execute(n_cand, active_list.data(), exec.data(), cand_n.data(), cand_m.data(),
                                 slot_rank.data(), run_rank.data(), base_new, points.data(), tet_v.data(),
                                 tet_opp.data(), alive.data(), flipped.data(), redirect.data(), pend.data(),
                                 new_tets.data(), active_next.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_flip_fixup(int n_run, rocm_array new_tets, rocm_array flipped, rocm_array redirect, rocm_array tet_opp,
                         rocm_array pend, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_flip_fixup";
    require_buf(new_tets, kInt, 32, extent(3, n_run), kFn, "new_tets");
    require_buf(flipped, kInt, 32, 0, kFn, "flipped");
    require_buf(redirect, kInt, 32, 0, kFn, "redirect");
    require_buf(tet_opp, kInt, 32, 0, kFn, "tet_opp");
    require_buf(pend, kUInt, 8, 0, kFn, "pend");
    launch_delaunay_flip_fixup(n_run, new_tets.data(), flipped.data(), redirect.data(), tet_opp.data(), pend.data(),
                               reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_relocate_flip(int n_pts, rocm_array flipped, rocm_array new_tets, rocm_array tet_v, rocm_array points,
                            rocm_array pt_tet, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_relocate_flip";
    require_buf(flipped, kInt, 32, 0, kFn, "flipped");
    require_buf(new_tets, kInt, 32, 0, kFn, "new_tets");
    require_buf(tet_v, kInt, 32, 0, kFn, "tet_v");
    require_buf(points, kFloat, 64, extent(3, n_pts), kFn, "points");
    require_buf(pt_tet, kInt, 32, n_pts, kFn, "pt_tet");
    launch_delaunay_relocate_flip(n_pts, flipped.data(), new_tets.data(), tet_v.data(), points.data(), pt_tet.data(),
                                  reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void delaunay_compact(int n_tets, rocm_array alive, rocm_array new_index, rocm_array tet_v, rocm_array tet_opp,
                      rocm_array out_tets, rocm_array out_nbr, uintptr_t stream_ptr) {
    constexpr const char* kFn = "delaunay_compact";
    require_buf(alive, kUInt, 8, n_tets, kFn, "alive");
    require_buf(new_index, kInt, 32, n_tets, kFn, "new_index");
    require_buf(tet_v, kInt, 32, extent(4, n_tets), kFn, "tet_v");
    require_buf(tet_opp, kInt, 32, extent(4, n_tets), kFn, "tet_opp");
    require_buf(out_tets, kInt, 32, 0, kFn, "out_tets");
    require_buf(out_nbr, kInt, 32, 0, kFn, "out_nbr");
    launch_delaunay_compact(n_tets, alive.data(), new_index.data(), tet_v.data(), tet_opp.data(), out_tets.data(),
                            out_nbr.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void mesh_bvh_build(rocm_array codes, rocm_array tris, int n_leaves, rocm_array child, rocm_array parent,
                    rocm_array visits, rocm_array box, uintptr_t stream_ptr) {
    constexpr const char* kFn = "mesh_bvh_build";
    require_positive(n_leaves, kFn, "n_leaves");
    const int64_t nodes = 2 * static_cast<int64_t>(n_leaves) - 1;
    require_buf(codes, kInt, 64, n_leaves, kFn, "codes");
    require_buf(tris, kFloat, 32, extent(9, n_leaves), kFn, "tris");
    require_buf(child, kInt, 32, extent(2, n_leaves - 1), kFn, "child");
    require_buf(parent, kInt, 32, nodes, kFn, "parent");
    require_buf(visits, kInt, 32, n_leaves - 1, kFn, "visits");
    require_buf(box, kFloat, 32, extent(6, nodes), kFn, "box");
    launch_mesh_bvh_build(codes.data(), tris.data(), n_leaves, child.data(), parent.data(), visits.data(), box.data(),
                          reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void closest_point_on_mesh(rocm_array points, int n_points, rocm_array tris, rocm_array tri_index, int n_leaves,
                           rocm_array child, rocm_array box, float max_dist, rocm_array dist, rocm_array closest,
                           rocm_array face, uintptr_t stream_ptr) {
    constexpr const char* kFn = "closest_point_on_mesh";
    require_positive(n_leaves, kFn, "n_leaves");
    require_buf(points, kFloat, 32, extent(3, n_points), kFn, "points");
    require_buf(tris, kFloat, 32, extent(9, n_leaves), kFn, "tris");
    require_buf(tri_index, kInt, 32, n_leaves, kFn, "tri_index");
    require_buf(child, kInt, 32, extent(2, n_leaves - 1), kFn, "child");
    require_buf(box, kFloat, 32, extent(6, 2 * static_cast<int64_t>(n_leaves) - 1), kFn, "box");
    require_buf(dist, kFloat, 32, n_points, kFn, "dist");
    require_buf(closest, kFloat, 32, extent(3, n_points), kFn, "closest");
    require_buf(face, kInt, 64, n_points, kFn, "face");
    launch_closest_point_on_mesh(points.data(), n_points, tris.data(), tri_index.data(), n_leaves, child.data(),
                                 box.data(), max_dist, dist.data(), closest.data(), face.data(),
                                 reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void closest_hit_on_mesh(rocm_array origins, rocm_array directions, int n_rays, rocm_array tris, rocm_array tri_index,
                         int n_leaves, rocm_array child, rocm_array box, float tmin, float tmax, bool cull_backface,
                         rocm_array t, rocm_array face, uintptr_t stream_ptr) {
    constexpr const char* kFn = "closest_hit_on_mesh";
    require_positive(n_leaves, kFn, "n_leaves");
    require_buf(origins, kFloat, 32, extent(3, n_rays), kFn, "origins");
    require_buf(directions, kFloat, 32, extent(3, n_rays), kFn, "directions");
    require_buf(tris, kFloat, 32, extent(9, n_leaves), kFn, "tris");
    require_buf(tri_index, kInt, 32, n_leaves, kFn, "tri_index");
    require_buf(child, kInt, 32, extent(2, n_leaves - 1), kFn, "child");
    require_buf(box, kFloat, 32, extent(6, 2 * static_cast<int64_t>(n_leaves) - 1), kFn, "box");
    require_buf(t, kFloat, 32, n_rays, kFn, "t");
    require_buf(face, kInt, 64, n_rays, kFn, "face");
    launch_closest_hit_on_mesh(origins.data(), directions.data(), n_rays, tris.data(), tri_index.data(), n_leaves,
                               child.data(), box.data(), tmin, tmax, cull_backface, t.data(), face.data(),
                               reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void connected_components(rocm_array edges, int64_t n_edges, bool edges_int64, int n_nodes, rocm_array parent,
                          rocm_array labels, uintptr_t stream_ptr) {
    constexpr const char* kFn = "connected_components";
    require_buf(edges, kInt, edges_int64 ? 64 : 32, extent(2, n_edges), kFn, "edges");
    require_buf(parent, kInt, 32, n_nodes, kFn, "parent");
    require_buf(labels, kInt, 64, n_nodes, kFn, "labels");
    launch_connected_components(edges.data(), n_edges, edges_int64, n_nodes, parent.data(), labels.data(),
                                reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void edge_collapse_checks(rocm_array verts, rocm_array faces, rocm_array offsets, rocm_array cursor, rocm_array fan,
                          rocm_array edges, rocm_array positions, int n_corners, int n_edges, float cos_threshold,
                          rocm_array flips, rocm_array skinny, rocm_array link_ok, uintptr_t stream_ptr) {
    constexpr const char* kFn = "edge_collapse_checks";
    const int64_t n_verts = static_cast<int64_t>(verts.size() / 3);
    require_buf(verts, kFloat, 32, 0, kFn, "verts");
    require_buf(faces, kInt, 32, n_corners, kFn, "faces");
    require_buf(offsets, kInt, 32, n_verts + 1, kFn, "offsets");
    require_buf(cursor, kInt, 32, n_verts, kFn, "cursor");
    require_buf(fan, kInt, 32, n_corners, kFn, "fan");
    require_buf(edges, kInt, 32, extent(2, n_edges), kFn, "edges");
    require_buf(positions, kFloat, 32, extent(3, n_edges), kFn, "positions");
    require_buf(flips, kInt, 32, n_edges, kFn, "flips");
    require_buf(skinny, kFloat, 32, n_edges, kFn, "skinny");
    require_buf(link_ok, kBool, 8, n_edges, kFn, "link_ok");
    launch_edge_collapse_checks(verts.data(), faces.data(), offsets.data(), cursor.data(), fan.data(), edges.data(),
                                positions.data(), n_corners, n_edges, cos_threshold, flips.data(), skinny.data(),
                                link_ok.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void min_cut_init(int n, int K, rocm_array nbr, rocm_array cap, rocm_array r, rocm_array rev, uintptr_t stream_ptr) {
    constexpr const char* kFn = "min_cut_init";
    require_buf(nbr, kInt, 32, extent(n, K), kFn, "nbr");
    require_buf(cap, kFloat, 32, extent(n, K), kFn, "cap");
    require_buf(r, kFloat, 32, extent(n, K), kFn, "r");
    require_buf(rev, kInt, 8, extent(n, K), kFn, "rev");
    launch_min_cut_init(n, K, nbr.data(), cap.data(), r.data(), rev.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void min_cut_global_relabel(int n, int K, rocm_array nbr, rocm_array rev, rocm_array r, rocm_array rt, float tol, int big,
                            rocm_array h, rocm_array lists, rocm_array counts, uintptr_t stream_ptr) {
    constexpr const char* kFn = "min_cut_global_relabel";
    require_buf(nbr, kInt, 32, extent(n, K), kFn, "nbr");
    require_buf(rev, kInt, 8, extent(n, K), kFn, "rev");
    require_buf(r, kFloat, 32, extent(n, K), kFn, "r");
    require_buf(rt, kFloat, 32, n, kFn, "rt");
    require_buf(h, kInt, 32, n, kFn, "h");
    require_buf(lists, kInt, 32, extent(2, n), kFn, "lists");
    require_buf(counts, kInt, 32, 2, kFn, "counts");
    launch_min_cut_global_relabel(n, K, nbr.data(), rev.data(), r.data(), rt.data(), tol, big, h.data(), lists.data(),
                                  counts.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void min_cut_rebuild_active(int n, rocm_array e, rocm_array h, float tol, int big, rocm_array list, rocm_array count,
                            rocm_array queued, uintptr_t stream_ptr) {
    constexpr const char* kFn = "min_cut_rebuild_active";
    require_buf(e, kFloat, 32, n, kFn, "e");
    require_buf(h, kInt, 32, n, kFn, "h");
    require_buf(list, kInt, 32, n, kFn, "list");
    require_buf(count, kInt, 32, 1, kFn, "count");
    require_buf(queued, kInt, 32, n, kFn, "queued");
    launch_min_cut_rebuild_active(n, e.data(), h.data(), tol, big, list.data(), count.data(), queued.data(),
                                  reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

void min_cut_iterate(int n, int K, rocm_array nbr, rocm_array rev, rocm_array r, rocm_array e, rocm_array rt, rocm_array h,
                     rocm_array inc, rocm_array hn, float tol, int big, rocm_array list, rocm_array count,
                     rocm_array list_out, rocm_array count_out, rocm_array queued, rocm_array active, uintptr_t stream_ptr) {
    constexpr const char* kFn = "min_cut_iterate";
    require_buf(nbr, kInt, 32, extent(n, K), kFn, "nbr");
    require_buf(rev, kInt, 8, extent(n, K), kFn, "rev");
    require_buf(r, kFloat, 32, extent(n, K), kFn, "r");
    require_buf(e, kFloat, 32, n, kFn, "e");
    require_buf(rt, kFloat, 32, n, kFn, "rt");
    require_buf(h, kInt, 32, n, kFn, "h");
    require_buf(inc, kFloat, 32, extent(n, K), kFn, "inc");
    require_buf(hn, kInt, 32, n, kFn, "hn");
    require_buf(list, kInt, 32, n, kFn, "list");
    require_buf(count, kInt, 32, 1, kFn, "count");
    require_buf(list_out, kInt, 32, n, kFn, "list_out");
    require_buf(count_out, kInt, 32, 1, kFn, "count_out");
    require_buf(queued, kInt, 32, n, kFn, "queued");
    require_buf(active, kInt, 32, 1, kFn, "active");
    launch_min_cut_iterate(n, K, nbr.data(), rev.data(), r.data(), e.data(), rt.data(), h.data(), inc.data(), hn.data(),
                           tol, big, list.data(), count.data(), list_out.data(), count_out.data(), queued.data(),
                           active.data(), reinterpret_cast<hipStream_t>(stream_ptr));
    check_hip_launch();
}

NB_MODULE(_C, m) {
    m.doc() = "ComfyKitchen HIP backend native operations (RDNA2-RDNA4, WMMA on gfx11/gfx12)";
    register_int8_decode(m);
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
    m.def("int4_gemm", &int4_gemm);
    m.def("rms_gated_residual_bf16", &rms_gated_residual_bf16);
    m.def("int8_gemm_a_tiled128", &int8_gemm_a_tiled128,
          nb::arg("a"), nb::arg("b"), nb::arg("c"), nb::arg("scale_a"),
          nb::arg("scale_b"), nb::arg("scale_b_stride"), nb::arg("bias"),
          nb::arg("M"), nb::arg("N"), nb::arg("K"), nb::arg("out_code"),
          nb::arg("stream_ptr"), nb::arg("b_tiled") = 0);
    m.def("quantize_nvfp4", &quantize_nvfp4, nb::arg("x"), nb::arg("global_scale"),
          nb::arg("out"), nb::arg("block_scales"), nb::arg("rows"), nb::arg("cols"),
          nb::arg("orig_rows"), nb::arg("orig_cols"), nb::arg("input_dtype_code"),
          nb::arg("hi_first") = true, nb::arg("stream_ptr"));
    m.def("scaled_mm_nvfp4", &scaled_mm_nvfp4, nb::arg("a"), nb::arg("b"), nb::arg("c"),
          nb::arg("block_scale_a"), nb::arg("block_scale_b"), nb::arg("tensor_scale_a"),
          nb::arg("tensor_scale_b"), nb::arg("bias").none(), nb::arg("M"), nb::arg("N"),
          nb::arg("K"), nb::arg("ldc"), nb::arg("out_code"), nb::arg("stream_ptr"));
    m.def("convrot_w4a4_gemm", &convrot_w4a4_gemm);
    m.def("fp16_gemm", &fp16_gemm, nb::arg("a"), nb::arg("b"), nb::arg("d"),
          nb::arg("bias").none(), nb::arg("rscale").none(), nb::arg("resid").none(), nb::arg("M"),
          nb::arg("N"), nb::arg("K"), nb::arg("stream_ptr"));
    m.def("bf16_gemm", &bf16_gemm, nb::arg("a"), nb::arg("b"), nb::arg("d"),
          nb::arg("bias").none(), nb::arg("rscale").none(), nb::arg("resid").none(), nb::arg("M"),
          nb::arg("N"), nb::arg("K"), nb::arg("stream_ptr"));
    m.def("fp16_conv3d", &fp16_conv3d, nb::arg("x"), nb::arg("w"), nb::arg("bias").none(),
          nb::arg("resid").none(), nb::arg("out"), nb::arg("N"), nb::arg("D"), nb::arg("H"),
          nb::arg("W"), nb::arg("C"), nb::arg("K"), nb::arg("T"), nb::arg("R"), nb::arg("S"),
          nb::arg("sd"), nb::arg("sh"), nb::arg("sw"), nb::arg("stream_ptr"), nb::arg("xs_w") = 0,
          nb::arg("xs_h") = 0, nb::arg("xs_d") = 0, nb::arg("xs_n") = 0,
          nb::arg("zero_border") = false);
    m.def("memmove", &memmove_bytes, nb::arg("dst"), nb::arg("src"), nb::arg("flags"),
          nb::arg("stream_ptr"));
    m.def("quantize_int8_rowwise", &quantize_int8_rowwise, nb::arg("x"), nb::arg("q"),
          nb::arg("scales"), nb::arg("M"), nb::arg("K"), nb::arg("stream_ptr"),
          nb::arg("tiled_output") = false);
    m.def("quantize_int8_convrot", &quantize_int8_convrot, nb::arg("x"), nb::arg("q"),
          nb::arg("scales"), nb::arg("spill_rotated").none(), nb::arg("spill_partials").none(),
          nb::arg("M"), nb::arg("K"), nb::arg("group_size"), nb::arg("act_code"),
          nb::arg("stream_ptr"), nb::arg("act_weight") = nb::none(), nb::arg("act_eps") = 0.0f,
          nb::arg("tiled_output") = false);
    m.def("quantize_int8_convrot_modulated", &quantize_int8_convrot_modulated,
          nb::arg("x"), nb::arg("modulation_scale"), nb::arg("q"), nb::arg("scales"),
          nb::arg("M"), nb::arg("K"), nb::arg("group_size"), nb::arg("stream_ptr"),
          nb::arg("tiled_output") = false);
    m.def("quantize_int8_convrot_rms_modulated_fused_stats",
          &quantize_int8_convrot_rms_modulated_fused_stats, nb::arg("x"),
          nb::arg("norm_weight"), nb::arg("modulation_scale"), nb::arg("q"),
          nb::arg("scales"), nb::arg("M"), nb::arg("K"), nb::arg("group_size"),
          nb::arg("eps"), nb::arg("stream_ptr"), nb::arg("tiled_output") = false);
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
    m.def("gated_delta_decode_fused", &gated_delta_decode_fused, nb::arg("mixed_qkv"),
          nb::arg("x"), nb::arg("w_a"), nb::arg("w_b"), nb::arg("dt_bias"), nb::arg("g_decay"),
          nb::arg("state"), nb::arg("out"), nb::arg("snapshots").none(), nb::arg("z"),
          nb::arg("norm_w"), nb::arg("eps"), nb::arg("B"), nb::arg("Hv"), nb::arg("Hk"),
          nb::arg("S"), nb::arg("DK"), nb::arg("DV"), nb::arg("C"), nb::arg("Hd"),
          nb::arg("key_dim"), nb::arg("scale"), nb::arg("stream_ptr"));
    m.def("deltanet_conv_step", &deltanet_conv_step, nb::arg("proj"), nb::arg("conv_state"),
          nb::arg("conv_w"), nb::arg("conv_b").none(), nb::arg("conv_out"),
          nb::arg("conv_snaps").none(), nb::arg("B"), nb::arg("C"), nb::arg("S"), nb::arg("KS"),
          nb::arg("stream_ptr"));
    m.def("gated_delta_decode_deferred", &gated_delta_decode_deferred, nb::arg("x"),
          nb::arg("w_a"), nb::arg("w_b"), nb::arg("dt_bias"), nb::arg("g_decay"),
          nb::arg("qkv_buf"), nb::arg("gates_buf"), nb::arg("sumsq_buf"), nb::arg("ctl"),
          nb::arg("state"), nb::arg("out"), nb::arg("z"), nb::arg("norm_w"), nb::arg("eps"),
          nb::arg("key_dim"), nb::arg("num_key_heads"), nb::arg("scale"), nb::arg("stream_ptr"));
    m.def("deltanet_conv_deferred", &deltanet_conv_deferred, nb::arg("proj"),
          nb::arg("proj_buf"), nb::arg("conv_state"), nb::arg("conv_w"),
          nb::arg("conv_b").none(), nb::arg("qkv_buf"), nb::arg("ctl"), nb::arg("stream_ptr"));
    m.def("na3d", &na3d);
    m.def("window_attention", &window_attention);
    m.def("flash_attention_decode", &flash_attention_decode, nb::arg("q"), nb::arg("k"),
          nb::arg("v"), nb::arg("kv_lengths"), nb::arg("output"), nb::arg("softmax_lse"),
          nb::arg("softmax_lse_accum"), nb::arg("output_accum"), nb::arg("num_splits"),
          nb::arg("stream_ptr"));
    m.def("flash_attention_decode_gqa", &flash_attention_decode_gqa, nb::arg("q"), nb::arg("k"),
          nb::arg("v"), nb::arg("kv_lengths"), nb::arg("output"), nb::arg("softmax_lse"),
          nb::arg("softmax_lse_accum"), nb::arg("output_accum"), nb::arg("num_splits"),
          nb::arg("causal"), nb::arg("stream_ptr"), nb::arg("window") = 0);
    m.def("flash_attention_decode_tree_merge", &flash_attention_decode_tree_merge, nb::arg("out"),
          nb::arg("lse"), nb::arg("q"), nb::arg("k"), nb::arg("v"), nb::arg("mask"),
          nb::arg("merged"), nb::arg("stream_ptr"));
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
    m.def("adaln", &adaln);
    m.def("rms_adaln", &rms_adaln);
    m.def("group_norm_silu_pad3d", &group_norm_silu_pad3d, nb::arg("x"), nb::arg("weight").none(),
          nb::arg("bias").none(), nb::arg("out"), nb::arg("workspace").none(),
          nb::arg("stats").none(), nb::arg("B"), nb::arg("C"), nb::arg("T"), nb::arg("H"),
          nb::arg("W"), nb::arg("num_groups"), nb::arg("eps"), nb::arg("left"), nb::arg("right"),
          nb::arg("top"), nb::arg("bottom"), nb::arg("front"), nb::arg("silu"),
          nb::arg("zero_pad"), nb::arg("row_stride"), nb::arg("stream_ptr"));
    m.def("group_norm_stats3d", &group_norm_stats3d, nb::arg("x"), nb::arg("workspace"),
          nb::arg("stats"), nb::arg("B"), nb::arg("C"), nb::arg("T"), nb::arg("H"), nb::arg("W"),
          nb::arg("num_groups"), nb::arg("eps"), nb::arg("row_stride"), nb::arg("stream_ptr"));
    m.def("ndhwc_to_nchw", &ndhwc_to_nchw, nb::arg("src"), nb::arg("dst"),
          nb::arg("stream_ptr"));
    m.def("apply_rope", &apply_rope);
    m.def("rms_rope", &rms_rope);
    m.def("gemv_awq_w4a16", &gemv_awq_w4a16);
    m.def("svdquant_lora_down", &svdquant_lora_down);
    m.def("svdquant_quantize", &svdquant_quantize);
    m.def("svdquant_gemm", &svdquant_gemm);

    // RDNA2 SageAttention. Registered on every architecture -- outside __GFX10__ the
    // kernels compile to empty bodies -- so this is a no-op on gfx11/gfx12. The
    // gate that keeps it off a non-RDNA2 device is in the Python layer.
    register_gfx103x_ops(m);

    m.def("delaunay_vote", &delaunay_vote, "Delaunay: each tet with uninserted points picks one",
          nb::arg("pt_tet"), nb::arg("pt_prio"), nb::arg("n_pts"), nb::arg("vote"), nb::arg("stream_ptr"));
    m.def("delaunay_split", &delaunay_split, "Delaunay: 1-4 split of the voting tets",
          nb::arg("n_tets"), nb::arg("vote"), nb::arg("split_rank"), nb::arg("prio_to_pt"), nb::arg("tet_v"),
          nb::arg("tet_opp"), nb::arg("alive"), nb::arg("pt_tet"), nb::arg("active"), nb::arg("stream_ptr"));
    m.def("delaunay_relocate_split", &delaunay_relocate_split, "Delaunay: move points of split tets to their child",
          nb::arg("n_pts"), nb::arg("vote"), nb::arg("split_rank"), nb::arg("base_new"), nb::arg("tet_v"),
          nb::arg("points"), nb::arg("pt_tet"), nb::arg("stream_ptr"));
    m.def("delaunay_flip_detect", &delaunay_flip_detect, "Delaunay: find 2-3 / 3-2 flips on changed tets",
          nb::arg("n_active"), nb::arg("active_list"), nb::arg("active_flag"), nb::arg("tet_v"), nb::arg("tet_opp"),
          nb::arg("points"), nb::arg("cand_info"), nb::arg("cand_n"), nb::arg("cand_m"), nb::arg("owner"),
          nb::arg("retry"), nb::arg("stream_ptr"));
    m.def("delaunay_flip_decide", &delaunay_flip_decide, "Delaunay: keep flips that own all their tets",
          nb::arg("n_cand"), nb::arg("active_list"), nb::arg("cand_info"), nb::arg("cand_n"), nb::arg("cand_m"),
          nb::arg("owner"), nb::arg("exec"), nb::arg("active_next"), nb::arg("stream_ptr"));
    m.def("delaunay_flip_execute", &delaunay_flip_execute, "Delaunay: perform the chosen flips",
          nb::arg("n_cand"), nb::arg("active_list"), nb::arg("exec"), nb::arg("cand_n"), nb::arg("cand_m"),
          nb::arg("slot_rank"), nb::arg("run_rank"), nb::arg("base_new"), nb::arg("points"), nb::arg("tet_v"),
          nb::arg("tet_opp"), nb::arg("alive"), nb::arg("flipped"), nb::arg("redirect"), nb::arg("pend"),
          nb::arg("new_tets"), nb::arg("active_next"), nb::arg("stream_ptr"));
    m.def("delaunay_flip_fixup", &delaunay_flip_fixup, "Delaunay: reconnect faces across flips of one pass",
          nb::arg("n_run"), nb::arg("new_tets"), nb::arg("flipped"), nb::arg("redirect"), nb::arg("tet_opp"),
          nb::arg("pend"), nb::arg("stream_ptr"));
    m.def("delaunay_relocate_flip", &delaunay_relocate_flip, "Delaunay: move points of flipped tets",
          nb::arg("n_pts"), nb::arg("flipped"), nb::arg("new_tets"), nb::arg("tet_v"), nb::arg("points"),
          nb::arg("pt_tet"), nb::arg("stream_ptr"));
    m.def("delaunay_compact", &delaunay_compact, "Delaunay: drop dead tets and remap neighbours",
          nb::arg("n_tets"), nb::arg("alive"), nb::arg("new_index"), nb::arg("tet_v"), nb::arg("tet_opp"),
          nb::arg("out_tets"), nb::arg("out_nbr"), nb::arg("stream_ptr"));
    m.def("mesh_bvh_build", &mesh_bvh_build, "Linear BVH over Morton-sorted triangles",
          nb::arg("codes"), nb::arg("tris"), nb::arg("n_leaves"), nb::arg("child"), nb::arg("parent"),
          nb::arg("visits"), nb::arg("box"), nb::arg("stream_ptr"));
    m.def("closest_point_on_mesh", &closest_point_on_mesh, "Closest point on a BVH'd triangle mesh per query",
          nb::arg("points"), nb::arg("n_points"), nb::arg("tris"), nb::arg("tri_index"), nb::arg("n_leaves"),
          nb::arg("child"), nb::arg("box"), nb::arg("max_dist"), nb::arg("dist"), nb::arg("closest"), nb::arg("face"),
          nb::arg("stream_ptr"));
    m.def("closest_hit_on_mesh", &closest_hit_on_mesh, "Nearest ray hit on a BVH'd triangle mesh per ray",
          nb::arg("origins"), nb::arg("directions"), nb::arg("n_rays"), nb::arg("tris"), nb::arg("tri_index"),
          nb::arg("n_leaves"), nb::arg("child"), nb::arg("box"), nb::arg("tmin"), nb::arg("tmax"),
          nb::arg("cull_backface"), nb::arg("t"), nb::arg("face"), nb::arg("stream_ptr"));
    m.def("connected_components", &connected_components, "Union-find connected components of an edge list",
          nb::arg("edges"), nb::arg("n_edges"), nb::arg("edges_int64"), nb::arg("n_nodes"), nb::arg("parent"),
          nb::arg("labels"), nb::arg("stream_ptr"));
    m.def("edge_collapse_checks", &edge_collapse_checks, "Flip / skinny / link checks for candidate edge collapses",
          nb::arg("verts"), nb::arg("faces"), nb::arg("offsets"), nb::arg("cursor"), nb::arg("fan"), nb::arg("edges"),
          nb::arg("positions"), nb::arg("n_corners"), nb::arg("n_edges"), nb::arg("cos_threshold"), nb::arg("flips"),
          nb::arg("skinny"), nb::arg("link_ok"), nb::arg("stream_ptr"));
    m.def("min_cut_init", &min_cut_init, "Residuals and reverse slots for min_cut", nb::arg("n"), nb::arg("K"),
          nb::arg("nbr"), nb::arg("cap"), nb::arg("r"), nb::arg("rev"), nb::arg("stream_ptr"));
    m.def("min_cut_global_relabel", &min_cut_global_relabel, "Heights by BFS from the sink", nb::arg("n"), nb::arg("K"),
          nb::arg("nbr"), nb::arg("rev"), nb::arg("r"), nb::arg("rt"), nb::arg("tol"), nb::arg("big"), nb::arg("h"),
          nb::arg("lists"), nb::arg("counts"), nb::arg("stream_ptr"));
    m.def("min_cut_rebuild_active", &min_cut_rebuild_active, "Active list from scratch", nb::arg("n"), nb::arg("e"),
          nb::arg("h"), nb::arg("tol"), nb::arg("big"), nb::arg("list"), nb::arg("count"), nb::arg("queued"),
          nb::arg("stream_ptr"));
    m.def("min_cut_iterate", &min_cut_iterate, "One push-relabel iteration over the active list", nb::arg("n"),
          nb::arg("K"), nb::arg("nbr"), nb::arg("rev"), nb::arg("r"), nb::arg("e"), nb::arg("rt"), nb::arg("h"),
          nb::arg("inc"), nb::arg("hn"), nb::arg("tol"), nb::arg("big"), nb::arg("list"), nb::arg("count"),
          nb::arg("list_out"), nb::arg("count_out"), nb::arg("queued"), nb::arg("active"), nb::arg("stream_ptr"));
}
