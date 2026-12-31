# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""INT8 ConvRot linear for Apple GPUs with matrix units (M5 and newer).

Same mathematics and rounding as the eager ``int8_linear``, in two kernels: ``quantize`` applies the
input activation, the Hadamard rotation, the row scale and the rounding in one pass over the input;
``product`` multiplies with the stored weight through ``matmul2d`` and writes bfloat16 directly, so the
int32 accumulator is never materialized. Its tiling follows PyTorch's ``int_mm_mpp`` kernel (BSD-3-Clause,
see NOTICE).
"""

from __future__ import annotations

from functools import lru_cache

import torch

GROUP_SIZE = 256
MAX_INPUT_WIDTH = 14336  # quantize keeps one row in the 32 KB of threadgroup memory

_SOURCE = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint TEAM = 8;  // SIMD groups that share one row

// One factor of the rotation: y[i] = (a[0] + a[1] + a[2] + a[3]) / 2 - a[3 - i], along two bits of the index.
inline void rotate_within_lane(thread float *v, uint stride) {
    for (uint base = 0; base < 16; base++) {
        if (base & (3 * stride)) continue;
        float a = v[base], b = v[base + stride], c = v[base + 2 * stride], d = v[base + 3 * stride];
        float half_sum = 0.5f * (a + b + c + d);
        v[base] = half_sum - d;
        v[base + stride] = half_sum - c;
        v[base + 2 * stride] = half_sum - b;
        v[base + 3 * stride] = half_sum - a;
    }
}

inline void rotate_across_lanes(thread float *v, ushort bit) {
    for (uint i = 0; i < 16; i++) {
        float sum = v[i] + simd_shuffle_xor(v[i], ushort(1 << bit));
        sum += simd_shuffle_xor(sum, ushort(2 << bit));
        v[i] = 0.5f * sum - simd_shuffle_xor(v[i], ushort(3 << bit));
    }
}

// One threadgroup per row. A SIMD group rotates two groups of 256 at a time: lane = upper 4 bits, v[] = lower 4 bits.
template <bool SWIGLU>
kernel void quantize(device const bfloat *x [[buffer(0)]], device char *q [[buffer(1)]], device float *row_scale [[buffer(2)]],
                     constant uint &columns [[buffer(3)]],
                     uint2 group [[threadgroup_position_in_grid]], uint team [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat rotated[14336];
    threadgroup float peaks[TEAM];
    const uint row = group.y;
    device const bfloat *in = x + ulong(row) * columns * (SWIGLU ? 2 : 1);
    device char *out = q + ulong(row) * columns;
    float peak = 0;
    for (uint start = team * 512 + lane * 16; start < ((columns + 511) / 512) * 512; start += TEAM * 512) {
        float v[16];
        const bool used = start < columns;
        for (uint i = 0; i < 16; i++) {
            float value = 0;
            if (used) {
                value = float(in[start + i]);
                if (SWIGLU) value = float(bfloat(float(bfloat(value / (1.0f + exp(-value)))) * float(in[columns + start + i])));
            }
            v[i] = value;
        }
        rotate_within_lane(v, 1);
        rotate_within_lane(v, 4);
        rotate_across_lanes(v, 0);
        rotate_across_lanes(v, 2);
        if (used)
            for (uint i = 0; i < 16; i++) {
                rotated[start + i] = bfloat(v[i]);
                peak = max(peak, fabs(float(bfloat(v[i]))));
            }
    }
    peaks[team] = simd_max(peak);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0;
    for (uint i = 0; i < TEAM; i++) peak = max(peak, peaks[i]);
    const float scale = max(peak / 127.0f, 1e-30f);
    if (team == 0 && lane == 0) row_scale[row] = scale;
    const float divisor = float(bfloat(scale));  // comfy_kitchen divides in bfloat16; doing the same gives the same codes
    for (uint start = team * 512 + lane * 16; start < columns; start += TEAM * 512)
        for (uint i = 0; i < 16; i++)
            out[start + i] = char(clamp(rint(float(bfloat(float(rotated[start + i]) / divisor))), -128.0f, 127.0f));
}
template [[host_name("quantize")]] kernel void quantize<false>(device const bfloat *, device char *, device float *, constant uint &, uint2, uint, uint);
template [[host_name("quantize_swiglu")]] kernel void quantize<true>(device const bfloat *, device char *, device float *, constant uint &, uint2, uint, uint);

// One threadgroup per 64 x 128 tile of the result.
kernel void product(device int8_t *q [[buffer(0)]], device int8_t *weight [[buffer(1)]], device const float *row_scale [[buffer(2)]],
                    device const float *weight_scale [[buffer(3)]], device bfloat *out [[buffer(4)]], constant long *size [[buffer(5)]],
                    uint2 tile [[threadgroup_position_in_grid]]) {
    constexpr int R = 64, C = 128;
    constexpr auto shape = matmul2d_descriptor(R, C, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<4>> op;
    using matrix = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    const int rows = size[0], columns = size[1], depth = size[2], row = tile.y * R, column = tile.x * C;
    matrix left(q, dextents<int32_t, 2>(depth, rows)), right(weight, dextents<int32_t, 2>(depth, columns));
    auto sums = op.get_destination_cooperative_tensor<matrix, matrix, int>();
    if (row + R <= rows && column + C <= columns) {
        auto a = left.slice<dynamic_extent, R>(0, row);
        auto b = right.slice<dynamic_extent, C>(0, column);
        op.run(a, b, sums);
    } else {
        auto a = left.slice(0, row);
        auto b = right.slice(0, column);
        op.run(a, b, sums);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sums.get_capacity(); i++) {
        if (!sums.is_valid_element(i)) continue;
        auto at = sums.get_multidimensional_index(i);
        const int r = row + int(at[1]), c = column + int(at[0]);
        if (r < rows && c < columns)
            out[ulong(r) * columns + c] = bfloat(float(sums[i]) * (row_scale[r] * weight_scale[c]));
    }
}
"""


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(_SOURCE)


def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = True,
    convrot_groupsize: int = GROUP_SIZE,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [..., K] ([..., 2K] with swiglu) times the ConvRot weight [N, K]; the call rule rejects what the kernels lack."""
    columns, depth = weight.shape
    rows_in = x.reshape(-1, x.shape[-1]).contiguous()
    rows = rows_in.shape[0]
    metal = _library()

    q = torch.empty((rows, depth), dtype=torch.int8, device=x.device)
    row_scale = torch.empty(rows, dtype=torch.float32, device=x.device)
    quantize = metal.quantize_swiglu if input_act == "swiglu" else metal.quantize
    quantize(rows_in, q, row_scale, depth, threads=(256, rows), group_size=(256, 1))

    scale = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1).expand(columns).contiguous()
    out = torch.empty((rows, columns), dtype=torch.bfloat16, device=x.device)
    metal.product(
        q, weight.contiguous(), row_scale, scale, out, [rows, columns, depth],
        threads=(-(-columns // 128) * 128, -(-rows // 64)), group_size=(128, 1),
    )
    return out.reshape(*x.shape[:-1], columns)
