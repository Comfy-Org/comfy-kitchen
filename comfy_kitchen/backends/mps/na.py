# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``window_attention`` on the neural accelerators of M5-class Apple GPUs.

One simdgroup computes 32 output rows: ``QUERIES`` neighbouring queries of one
frame row times ``HEADS`` query heads that share a key head. Their windows
overlap almost entirely, so the keys are read once, in chunks of up to 64
columns, and columns outside a given query's window are masked. Scores and the
value product go through Metal 4's cooperative ``matmul2d``.

Softmax runs in one pass with a running maximum: when a chunk raises a row's
maximum, the row's partial sum and output are rescaled.
"""

from __future__ import annotations

import functools

import torch

_MAX_CHUNK = 64

_SOURCE = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

@DEFINES@
#define ROWS 32
constant int WINDOW_H[] = {@WINDOW_H@};
constant int WINDOW_W[] = {@WINDOW_W@};
// Weights are stored as exp(score - max + log(1024)) to use more of the fp16 range.
constant float LOG_WEIGHT_SCALE = 6.931471806f;
constant float LOWEST_SCORE = -1e38f;

typedef vec<T, 4> T4;
template <int A, int B> using DeviceMat = tensor<device T, extents<int, A, B>, tensor_inline>;
template <int A, int B> using GroupMat = tensor<threadgroup T, extents<int, A, B>, tensor_inline>;
template <int A, int B> using GroupMatF = tensor<threadgroup float, extents<int, A, B>, tensor_inline>;

typedef matmul2d<matmul2d_descriptor(ROWS, HEAD_DIM, static_cast<int>(dynamic_extent), false, false, true,
                                     matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> ValueOp;

// Attend N key columns of one key row, starting at frame column x_start.
// Columns left of x_min were already attended by an earlier chunk.
template <int N, typename Acc>
inline void attend(thread Acc& acc, threadgroup T* query, threadgroup T* weights, threadgroup float* scores,
                   threadgroup float* rescale, device T* key, device T* value,
                   thread float& row_max, thread float& row_sum,
                   int query_x, int window, int x_start, int x_min, ushort row) {
  const array<int, 2> stride{1, KV_HEADS * HEAD_DIM};
  GroupMat<HEAD_DIM, ROWS> q(query, extents<int, HEAD_DIM, ROWS>());
  DeviceMat<HEAD_DIM, N> k(key, extents<int, HEAD_DIM, N>(), stride);
  DeviceMat<HEAD_DIM, N> v(value, extents<int, HEAD_DIM, N>(), stride);
  GroupMat<N, ROWS> w(weights, extents<int, N, ROWS>());
  GroupMatF<N, ROWS> s(scores, extents<int, N, ROWS>());

  matmul2d<matmul2d_descriptor(ROWS, N, HEAD_DIM, false, true, true, matmul2d_descriptor::mode::multiply),
           execution_simdgroup> score_op;
  score_op.run(q, k, s);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  int lo = query_x - window / 2;
  if (CLAMP) lo = clamp(lo, 0, FRAME_W - window);
  const int hi = lo + window - x_start;
  lo = max(lo, x_min) - x_start;

  threadgroup float4* row_scores = (threadgroup float4*)(scores + row * N);
  threadgroup T4* row_weights = (threadgroup T4*)(weights + row * N);
  // Infinities are undefined under fast math, so excluded columns use a finite
  // value here and get an explicit zero weight below.
  float chunk_max = LOWEST_SCORE;
  for (int j = 0; j < N / 4; j++) {
    const int4 col = j * 4 + int4(0, 1, 2, 3);
    // Scaled here in float: a scaled query could overflow fp16.
    row_scores[j] *= SCALE;
    const float4 s4 = select(float4(LOWEST_SCORE), row_scores[j], col >= lo && col < hi);
    chunk_max = max(chunk_max, max(max(s4.x, s4.y), max(s4.z, s4.w)));
  }

  const float new_max = max(row_max, chunk_max);
  const bool raised = new_max > row_max;
  const float factor = raised ? (row_sum > 0 ? exp(row_max - new_max) : 0.0f) : 1.0f;
  row_max = new_max;
  row_sum *= factor;
  rescale[row] = factor;
  for (int j = 0; j < N / 4; j++) {
    const int4 col = j * 4 + int4(0, 1, 2, 3);
    const float4 weight = exp(min(row_scores[j] - new_max, 0.0f) + LOG_WEIGHT_SCALE);
    const T4 e = T4(select(float4(0), weight, col >= lo && col < hi));
    row_sum += dot(float4(e), float4(1));
    row_weights[j] = e;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_any(raised)) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] *= rescale[acc.get_multidimensional_index(i)[1]];
  }
  ValueOp value_op;
  value_op.run(w, v, acc);
}

kernel void window_attention(device T* out [[buffer(0)]], device T* q [[buffer(1)]],
                             device T* k [[buffer(2)]], device T* v [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]],
                             ushort row [[thread_index_in_simdgroup]]) {
  threadgroup T query[ROWS * HEAD_DIM];
  threadgroup T weights[ROWS * @MAX_CHUNK@];
  threadgroup float scores[ROWS * @MAX_CHUNK@];
  threadgroup float rescale[ROWS];

  const int blocks = (FRAME_W + QUERIES - 1) / QUERIES;
  const int x0 = int(group % blocks) * QUERIES; group /= blocks;
  const int y = group % FRAME_H;                group /= FRAME_H;
  const int head0 = int(group % (NUM_HEADS / HEADS)) * HEADS; group /= NUM_HEADS / HEADS;
  const int t = group % QUERY_PLANES;
  const int b = group / QUERY_PLANES;
  const int kv_head = head0 / (NUM_HEADS / KV_HEADS);

  // Query blocks past the right border repeat the last query; their rows are not written back.
  const int x = x0 + row / HEADS;
  const int query_x = min(x, FRAME_W - 1);
  const long query_row = (((long)b * QUERY_PLANES + t) * FRAME_H + y) * FRAME_W;
  const int head = head0 + row % HEADS;
  {
    device T4* src = (device T4*)(q + ((query_row + query_x) * NUM_HEADS + head) * HEAD_DIM);
    threadgroup T4* dst = (threadgroup T4*)(query + row * HEAD_DIM);
    for (int j = 0; j < HEAD_DIM / 4; j++) dst[j] = src[j];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  ValueOp value_op;
  auto acc = value_op.get_destination_cooperative_tensor<GroupMat<@MAX_CHUNK@, ROWS>, DeviceMat<HEAD_DIM, @MAX_CHUNK@>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
  float row_max = LOWEST_SCORE, row_sum = 0;

  const int last = t + KEY_PLANES - QUERY_PLANES;
  for (int p = max(0, last - TEMPORAL_WINDOW + 1); p <= last; p++) {
    const int wh = WINDOW_H[p], ww = WINDOW_W[p];
    int y_start = y - wh / 2, x_first = x0 - ww / 2;
    if (CLAMP) {
      y_start = clamp(y_start, 0, FRAME_H - wh);
      x_first = clamp(x_first, 0, FRAME_W - ww);
    }
    const int y_end = min(y_start + wh, FRAME_H);
    y_start = max(y_start, 0);
    x_first = max(x_first, 0);
    const long plane = (((long)b * KEY_PLANES + p) * FRAME_H * FRAME_W * KV_HEADS + kv_head) * HEAD_DIM;
    for (int ky = y_start; ky < y_end; ky++) {
      device T* key = k + plane + (long)ky * FRAME_W * KV_HEADS * HEAD_DIM;
      device T* value = v + plane + (long)ky * FRAME_W * KV_HEADS * HEAD_DIM;
#define ATTEND(N, START, X_MIN) \
      attend<N>(acc, query, weights, scores, rescale, key + (START) * KV_HEADS * HEAD_DIM, \
                value + (START) * KV_HEADS * HEAD_DIM, row_max, row_sum, query_x, ww, START, X_MIN, row)
@ATTEND@
    }
  }

  rescale[row] = 1.0f / row_sum;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); i++) {
    const auto index = acc.get_multidimensional_index(i);
    query[index[1] * HEAD_DIM + index[0]] = T(acc[i] * rescale[index[1]]);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (x < FRAME_W) {
    device T4* dst = (device T4*)(out + ((query_row + x) * NUM_HEADS + head) * HEAD_DIM);
    threadgroup T4* src = (threadgroup T4*)(query + row * HEAD_DIM);
    for (int j = 0; j < HEAD_DIM / 4; j++) dst[j] = src[j];
  }
}
"""


def _attend_calls(window: int, queries: int, frame_w: int) -> str:
    """The ``ATTEND`` calls that cover one key row for a block of queries.

    Together the queries of a block reach ``window + queries - 1`` columns.
    ``matmul2d`` needs widths that are multiples of 8, so the cover is rounded
    up and shifted inward; when the frame itself is not a multiple of 8 wide,
    its last columns get an overlapping chunk that skips what is already done.
    """
    reach = min(window + queries - 1, frame_w)
    cover = min((reach + 15) // 16 * 16, frame_w // 8 * 8)
    calls = []
    start = "0" if cover < reach else f"min(x_first, {frame_w - cover})"
    for offset in range(0, cover, _MAX_CHUNK):
        calls.append(f"ATTEND({min(_MAX_CHUNK, cover - offset)}, {start} + {offset}, 0);")
    if cover < reach:
        calls.append(f"ATTEND(8, {frame_w - 8}, {cover});")
    return " ".join(calls)


@functools.lru_cache(maxsize=64)
def _library(dtype: str, defines: tuple, windows_h: tuple, windows_w: tuple):
    values = dict(defines)
    branches = [
        f"      if (ww == {w}) {{ {_attend_calls(w, values['QUERIES'], values['FRAME_W'])} }}"
        for w in sorted(set(windows_w))
    ]
    source = (
        _SOURCE.replace("@DEFINES@", "\n".join(f"#define {k} {v}" for k, v in (("T", dtype), *defines)))
        .replace("@WINDOW_H@", ", ".join(map(str, windows_h)))
        .replace("@WINDOW_W@", ", ".join(map(str, windows_w)))
        .replace("@MAX_CHUNK@", str(_MAX_CHUNK))
        .replace("@ATTEND@", "\n".join(branches))
    )
    return torch.mps.compile_shader(source)


def window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kh: list[int],
    kw: list[int],
    temporal_window: int,
    clamp: bool,
    scale: float | None = None,
) -> torch.Tensor:
    """Window attention over stacked key planes, ``(B, Tq, H, W, NH, HD)``
    queries against ``(B, Tk, H, W, KVH, HD)`` keys."""
    b, tq, h, w, num_heads, head_dim = q.shape
    tk, kv_heads = k.shape[1], k.shape[4]
    if scale is None:
        scale = head_dim**-0.5
    if len(kh) == 1:
        kh, kw = list(kh) * tk, list(kw) * tk
    if clamp:
        kh, kw = [min(x, h) for x in kh], [min(x, w) for x in kw]
    group = num_heads // kv_heads
    heads = next(n for n in (4, 2, 1) if group % n == 0)
    queries = 32 // heads
    defines = {
        "QUERY_PLANES": tq,
        "KEY_PLANES": tk,
        "FRAME_H": h,
        "FRAME_W": w,
        "NUM_HEADS": num_heads,
        "KV_HEADS": kv_heads,
        "HEAD_DIM": head_dim,
        "HEADS": heads,
        "QUERIES": queries,
        "TEMPORAL_WINDOW": min(temporal_window, tk),
        "CLAMP": int(clamp),
        "SCALE": f"{float(scale):.9e}f",
    }
    lib = _library(
        "half" if q.dtype == torch.float16 else "bfloat", tuple(defines.items()), tuple(map(int, kh)), tuple(map(int, kw))
    )
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    groups = (w + queries - 1) // queries * h * (num_heads // heads) * tq * b
    lib.window_attention(
        out, q.contiguous(), k.contiguous(), v.contiguous(), threads=(groups * 32,), group_size=(32,)
    )
    return out
