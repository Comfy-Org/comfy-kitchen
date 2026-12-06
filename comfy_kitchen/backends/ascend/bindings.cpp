// SPDX-License-Identifier: Apache-2.0
#include <Python.h>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "w4a4_kernel.h"

#include <climits>
#include <optional>
#include <vector>

namespace {
at::Tensor dma_input(const at::Tensor& t, c10_npu::NPUStream stream) {
    namespace npu = at_npu::native::custom_ops;
    auto data = npu::get_npu_format(t) == ACL_FORMAT_ND ? t : npu::npu_format_cast(t, ACL_FORMAT_ND);
    data = data.contiguous();
    // Even a contiguous view may have a byte offset unsuitable for aligned DMA.
    if (reinterpret_cast<uintptr_t>(data.data_ptr()) % 32 != 0) data = data.clone();
    c10_npu::NPUCachingAllocator::recordStream(data.storage().data_ptr(), stream);
    return data;
}

at::Tensor pack(const at::Tensor& scaled) {
    TORCH_CHECK(scaled.dim() == 2 && scaled.numel() > 0 && scaled.numel() <= INT_MAX && scaled.size(1) % 64 == 0,
                "expected nonempty [M,K] scaled activations with K divisible by 64");
    auto type = scaled.scalar_type();
    TORCH_CHECK(type == at::kFloat || type == at::kHalf || type == at::kBFloat16, "unsupported W4A4 input dtype");
    const auto dtype = type == at::kFloat ? ACL_FLOAT : (type == at::kHalf ? ACL_FLOAT16 : ACL_BF16);
    c10::DeviceGuard guard(scaled.device());
    auto stream = c10_npu::getCurrentNPUStream(scaled.device().index());
    auto input = dma_input(scaled, stream);
    auto out = at::empty({scaled.size(0), scaled.size(1) / 8}, scaled.options().dtype(at::kInt));
    auto raw_stream = stream.stream(false);
    // As in torch-npu's ACLNN launchers, queue addresses on the owning stream.
    // Capturing whole tensors here would pin a denoiser's queued intermediates on the host.
    auto* input_ptr = input.data_ptr();
    auto* out_ptr = out.data_ptr();
    const auto count = static_cast<uint32_t>(input.numel());
    at_npu::native::OpCommand::RunOpApiV2("ConvRotPackSignedInt4", [=]() -> int {
        auto rc = ck_w4_pack(input_ptr, out_ptr, count, dtype, raw_stream);
        TORCH_CHECK(rc == ACL_SUCCESS, "ConvRotPackSignedInt4 launch failed: ", rc);
        return rc;
    });
    return out;
}

std::optional<at::Tensor> packed_mm(const at::Tensor& packed_x, const at::Tensor& weight) {
    TORCH_CHECK(packed_x.dim() == 2 && weight.dim() == 2 && packed_x.scalar_type() == at::kInt
                && (weight.scalar_type() == at::kChar || weight.scalar_type() == at::kByte)
                && packed_x.device() == weight.device(), "invalid packed W4A4 operands");
    const int64_t m = packed_x.size(0), n = weight.size(0), k = packed_x.size(1) * 8;
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && weight.size(1) == k / 2 && k % 64 == 0 && n % 16 == 0
                && m <= INT_MAX / k && n <= INT_MAX / k && m <= INT_MAX / n && k <= INT_MAX / 64,
                "unsupported A2/A3 packed W4A4 dimensions");
    c10::DeviceGuard guard(packed_x.device());
    std::vector<uint32_t> plan((ck_w4_plan_size() + 3) / 4);
    uint64_t workspace_bytes = 0;
    // A host-side tiling decline is safe to retry through the existing INT8 implementation.
    if (!ck_w4_plan(m, n, k, plan.data(), &workspace_bytes)) return std::nullopt;

    auto stream = c10_npu::getCurrentNPUStream(packed_x.device().index());
    auto a = dma_input(packed_x, stream);
    auto w = dma_input(weight, stream);
    auto out = at::empty({m, n}, a.options());
    auto workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, a.options().dtype(at::kByte));
    auto raw_stream = stream.stream(false);
    auto* a_ptr = a.data_ptr();
    auto* w_ptr = w.data_ptr();
    auto* out_ptr = out.data_ptr();
    auto* workspace_ptr = workspace.data_ptr();
    at_npu::native::OpCommand::RunOpApiV2("ConvRotPackedInt4Matmul", [=]() -> int {
        auto rc = ck_w4_launch(a_ptr, w_ptr, out_ptr, workspace_ptr, raw_stream, plan.data());
        TORCH_CHECK(rc == ACL_SUCCESS, "ConvRotPackedInt4Matmul launch failed: ", rc);
        return rc;
    });
    return out;
}
}

TORCH_LIBRARY_FRAGMENT(comfy_kitchen, m) {
    m.def("_ascend_pack_w4a4(Tensor scaled) -> Tensor");
    m.def("_ascend_w4a4_mm(Tensor x, Tensor weight) -> Tensor?");
}
TORCH_LIBRARY_IMPL(comfy_kitchen, PrivateUse1, m) {
    m.impl("_ascend_pack_w4a4", TORCH_FN(pack));
    m.impl("_ascend_w4a4_mm", TORCH_FN(packed_mm));
}
TORCH_LIBRARY_IMPL(comfy_kitchen, Meta, m) {
    m.impl("_ascend_pack_w4a4", [](const at::Tensor& x) {
        return at::empty_symint({x.sym_size(0), x.sym_size(1) / 8}, x.options().dtype(at::kInt));
    });
    m.impl("_ascend_w4a4_mm", [](const at::Tensor& x, const at::Tensor& w) -> std::optional<at::Tensor> {
        return at::empty_symint({x.sym_size(0), w.sym_size(0)}, x.options().dtype(at::kInt));
    });
}

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr};
PyMODINIT_FUNC PyInit__C() { return PyModule_Create(&module); }
