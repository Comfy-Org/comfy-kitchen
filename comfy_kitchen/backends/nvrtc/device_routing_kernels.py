# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device-resident 256-expert top-8 MoE routing and compaction NVRTC kernels.

Header-free NVRTC module (``0 B`` register spills and ``0 B`` stack frame across
``sm_75``, ``sm_86``, ``sm_89``, and ``sm_120``, zero ``__expf``, zero PDL,
CUDA-Graph capture safe):

- **Device-Resident Top-8 Dynamic Routing & Compaction**
  (``device_route_compact_256``):
  Zero-host-sync device-side top-8 router softmax + 256-slot histogram +
  deterministic slot compaction into ``(topk_weights, expert_offsets,
  expert_ids, gather_tok_idx, tok_row_idx)``. Supports single-tier routing
  (``n_w4 = 256, cap_st = 0``) as well as partitioned two-tier routing
  (``0 <= n_w4 <= 256``), with a single-CTA path for ``M <= 64`` decode and a
  3-stage parallel histogram/scan/scatter path for ``M > 64`` prefill.
"""
from __future__ import annotations

import contextlib
import ctypes

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .runtime import (
    NvrtcModuleRuntime,
    assert_same_cuda_device,
    get_nvrtc_module,
    resolve_cuda_device_index,
)

DEVICE_ROUTING_SRC = r"""
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ void ck_route_softmax_row(
    const float* __restrict__ topk_vals,
    float*       __restrict__ topk_weights,
    int m
) {
    float v[8];
    int any_nan = 0;
    int pos_inf_cnt = 0;
    float mx = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = __ldg(topk_vals + (int64_t)m * 8LL + k);
        v[k] = x;
        if (isnan(x)) {
            any_nan = 1;
        } else {
            if (x > mx) mx = x;
            if (!isfinite(x) && x > 0.0f) pos_inf_cnt++;
        }
    }
    if (any_nan) {
        float qnan = __uint_as_float(0x7FC00000u);
        #pragma unroll
        for (int k = 0; k < 8; ++k) topk_weights[(int64_t)m * 8LL + k] = qnan;
    } else if (pos_inf_cnt > 0) {
        float w_inf = 1.0f / (float)pos_inf_cnt;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_weights[(int64_t)m * 8LL + k] = (!isfinite(v[k]) && v[k] > 0.0f) ? w_inf : 0.0f;
        }
    } else if (!isfinite(mx)) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) topk_weights[(int64_t)m * 8LL + k] = 0.125f;
    } else {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float e = (v[k] == mx) ? 1.0f : expf(v[k] - mx);
            v[k] = e;
            sum += e;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_weights[(int64_t)m * 8LL + k] = (sum > 0.0f) ? (v[k] / sum) : 0.125f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) ck_device_route_compact_256(
    const float*   __restrict__ topk_vals,      // [M, 8] FP32
    const int32_t* __restrict__ topk_idx,       // [M, 8] INT32 (global expert ID 0..255)
    const int32_t* __restrict__ tier_slot,      // [256] INT32 (0..n_w4-1 primary, n_w4..255 secondary)
    float*         __restrict__ topk_weights,   // [M, 8] FP32 normalized softmax weights
    int32_t*       __restrict__ expert_offsets, // [cap_w4 + cap_st + 1]
    int32_t*       __restrict__ expert_ids,     // [cap_w4 + cap_st] partition-local IDs
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ tok_row_idx,    // [M, 8]
    int M, int n_w4, int cap_w4, int cap_st
) {
    const int tid = (int)threadIdx.x;
    __shared__ int32_t sm_cnt[256];
    __shared__ int32_t sm_off[256];

    sm_cnt[tid] = 0;
    sm_off[tid] = -1;
    __syncthreads();

    // 1. Exact per-token softmax normalization over top-8 router logits (NaN / Inf safe)
    for (int m = tid; m < M; m += 256) {
        ck_route_softmax_row(topk_vals, topk_weights, m);
    }

    // 2. Shared-memory histogram over slot order [0..255] + deterministic gather init
    const int T = M * 8;
    for (int i = tid; i < T; i += 256) {
        gather_tok_idx[i] = 0;
        int e = __ldg(topk_idx + i);
        if (e >= 0 && e < 256) {
            int sl = __ldg(tier_slot + e);
            if (sl >= 0 && sl < 256) {
                atomicAdd(&sm_cnt[sl], 1);
            }
        }
    }
    __syncthreads();

    // 3. Deterministic compaction + prefix sums + token-ordered scatter indices
    if (tid == 0) {
        int w4_b = 0;
        int row_acc = 0;
        for (int sl = 0; sl < n_w4; ++sl) {
            int c = sm_cnt[sl];
            if (c > 0 && w4_b < cap_w4) {
                expert_offsets[w4_b] = row_acc;
                expert_ids[w4_b] = sl;
                sm_off[sl] = row_acc;
                row_acc += c;
                w4_b++;
            }
        }
        for (int b = w4_b; b < cap_w4; ++b) {
            expert_offsets[b] = row_acc;
            expert_ids[b] = 0;
        }
        int st_b = 0;
        for (int sl = n_w4; sl < 256; ++sl) {
            int c = sm_cnt[sl];
            if (c > 0 && st_b < cap_st) {
                expert_offsets[cap_w4 + st_b] = row_acc;
                expert_ids[cap_w4 + st_b] = sl - n_w4;
                sm_off[sl] = row_acc;
                row_acc += c;
                st_b++;
            }
        }
        for (int b = st_b; b < cap_st; ++b) {
            expert_offsets[cap_w4 + b] = row_acc;
            expert_ids[cap_w4 + b] = 0;
        }
        expert_offsets[cap_w4 + cap_st] = row_acc;

        for (int i = 0; i < T; ++i) {
            int m = i >> 3;
            int e = __ldg(topk_idx + i);
            int sl = (e >= 0 && e < 256) ? __ldg(tier_slot + e) : -1;
            int r = (sl >= 0 && sl < 256) ? sm_off[sl] : -1;
            if (r >= 0) {
                sm_off[sl] = r + 1;
                gather_tok_idx[r] = m;
                tok_row_idx[i] = r;
            } else {
                tok_row_idx[i] = -1;
            }
        }
    }
}

// Stage 1 (M > 64 prefill): Parallel softmax + per-block 256-slot histogram + gather zero-init
extern "C" __global__ void __launch_bounds__(256, 2) ck_route_prefill_softmax_hist_256(
    const float*   __restrict__ topk_vals,      // [M, 8]
    const int32_t* __restrict__ topk_idx,       // [M, 8]
    const int32_t* __restrict__ tier_slot,      // [256]
    float*         __restrict__ topk_weights,   // [M, 8]
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ block_hist,     // [num_blocks, 256]
    int M, int m_per_blk
) {
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int m0 = blk * m_per_blk;
    const int m1 = (m0 + m_per_blk < M) ? (m0 + m_per_blk) : M;

    __shared__ int32_t sm_cnt[256];
    sm_cnt[tid] = 0;
    __syncthreads();

    for (int m = m0 + tid; m < m1; m += 256) {
        ck_route_softmax_row(topk_vals, topk_weights, m);
    }

    const int i0 = m0 * 8;
    const int i1 = m1 * 8;
    for (int i = i0 + tid; i < i1; i += 256) {
        gather_tok_idx[i] = 0;
        int e = __ldg(topk_idx + i);
        if (e >= 0 && e < 256) {
            int sl = __ldg(tier_slot + e);
            if (sl >= 0 && sl < 256) {
                atomicAdd(&sm_cnt[sl], 1);
            }
        }
    }
    __syncthreads();
    block_hist[(int64_t)blk * 256LL + tid] = sm_cnt[tid];
}

// Stage 2 (M > 64 prefill): Parallel 256-slot exclusive block scan + compaction
extern "C" __global__ void __launch_bounds__(256, 1) ck_route_prefill_scan_compact_256(
    int32_t* __restrict__ block_hist,     // [num_blocks, 256] in: counts, out: exclusive per-block offsets
    int32_t* __restrict__ slot_base,      // [256] out: base row per slot (-1 if inactive)
    int32_t* __restrict__ expert_offsets, // [cap_w4 + cap_st + 1]
    int32_t* __restrict__ expert_ids,     // [cap_w4 + cap_st]
    int num_blocks, int n_w4, int cap_w4, int cap_st
) {
    const int sl = (int)threadIdx.x;
    __shared__ int32_t sm_cnt[256];

    int running = 0;
    for (int b = 0; b < num_blocks; ++b) {
        int64_t idx = (int64_t)b * 256LL + sl;
        int c = block_hist[idx];
        block_hist[idx] = running;
        running += c;
    }
    sm_cnt[sl] = running;
    slot_base[sl] = -1;
    __syncthreads();

    if (sl == 0) {
        int w4_b = 0;
        int row_acc = 0;
        for (int s = 0; s < n_w4; ++s) {
            int c = sm_cnt[s];
            if (c > 0 && w4_b < cap_w4) {
                expert_offsets[w4_b] = row_acc;
                expert_ids[w4_b] = s;
                slot_base[s] = row_acc;
                row_acc += c;
                w4_b++;
            }
        }
        for (int b = w4_b; b < cap_w4; ++b) {
            expert_offsets[b] = row_acc;
            expert_ids[b] = 0;
        }
        int st_b = 0;
        for (int s = n_w4; s < 256; ++s) {
            int c = sm_cnt[s];
            if (c > 0 && st_b < cap_st) {
                expert_offsets[cap_w4 + st_b] = row_acc;
                expert_ids[cap_w4 + st_b] = s - n_w4;
                slot_base[s] = row_acc;
                row_acc += c;
                st_b++;
            }
        }
        for (int b = st_b; b < cap_st; ++b) {
            expert_offsets[cap_w4 + b] = row_acc;
            expert_ids[cap_w4 + b] = 0;
        }
        expert_offsets[cap_w4 + cap_st] = row_acc;
    }
}

// Stage 3 (M > 64 prefill): Parallel per-block deterministic warp-stable scatter
extern "C" __global__ void __launch_bounds__(256, 2) ck_route_prefill_scatter_256(
    const int32_t* __restrict__ topk_idx,       // [M, 8]
    const int32_t* __restrict__ tier_slot,      // [256]
    const int32_t* __restrict__ block_hist,     // [num_blocks, 256] exclusive offsets
    const int32_t* __restrict__ slot_base,      // [256]
    int32_t*       __restrict__ gather_tok_idx, // [M * 8]
    int32_t*       __restrict__ tok_row_idx,    // [M, 8]
    int M, int m_per_blk
) {
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int m0 = blk * m_per_blk;
    const int m1 = (m0 + m_per_blk < M) ? (m0 + m_per_blk) : M;

    __shared__ int32_t sm_off[256];
    int sb = __ldg(slot_base + tid);
    sm_off[tid] = (sb >= 0) ? (sb + __ldg(block_hist + (int64_t)blk * 256LL + tid)) : -1;
    __syncthreads();

    if (tid < 32 && m0 < m1) {
        const int lane = tid;
        const uint32_t lt_mask = (1u << lane) - 1u;
        const int i0 = m0 * 8;
        const int i1 = m1 * 8;
        for (int base = i0; base < i1; base += 32) {
            const int i = base + lane;
            const bool active = (i < i1);
            int sl = -1;
            if (active) {
                int e = __ldg(topk_idx + i);
                if (e >= 0 && e < 256) {
                    int cand = __ldg(tier_slot + e);
                    if (cand >= 0 && cand < 256 && sm_off[cand] >= 0) {
                        sl = cand;
                    }
                }
            }
            uint32_t eq_mask = __match_any_sync(0xFFFFFFFFu, sl);
            int base_r = (active && sl >= 0) ? sm_off[sl] : -1;
            __syncwarp(0xFFFFFFFFu);
            if (active) {
                if (sl >= 0) {
                    int rank = __popc(eq_mask & lt_mask);
                    int r = base_r + rank;
                    gather_tok_idx[r] = i >> 3;
                    tok_row_idx[i] = r;
                    int leader = __ffs(eq_mask) - 1;
                    if (lane == leader) {
                        sm_off[sl] = base_r + __popc(eq_mask);
                    }
                } else {
                    tok_row_idx[i] = -1;
                }
            }
            __syncwarp(0xFFFFFFFFu);
        }
    }
}
"""

DEVICE_ROUTING_KERNELS = (
    "ck_device_route_compact_256",
    "ck_route_prefill_softmax_hist_256",
    "ck_route_prefill_scan_compact_256",
    "ck_route_prefill_scatter_256",
)


def _get_device_routing_runtime(device: torch.device | int | None = None) -> NvrtcModuleRuntime:
    dev_idx = resolve_cuda_device_index(device)
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.device_routing_256.v1",
        DEVICE_ROUTING_SRC,
        DEVICE_ROUTING_KERNELS,
        "device_routing_kernels.cu",
        device=dev_idx,
    )


@contextlib.contextmanager
def _cuda_stream_scope(dev: torch.device, stream_ptr: int | None, *tracked: torch.Tensor | None):
    """Run tensor preparation, scratch allocation, and kernel launch under the owning stream."""
    with torch.cuda.device(dev):
        cur_stream = torch.cuda.current_stream(dev)
        if stream_ptr is None or int(stream_ptr) == int(cur_stream.cuda_stream):
            yield int(cur_stream.cuda_stream)
            return
        ext_stream = torch.cuda.ExternalStream(int(stream_ptr), device=dev)
        for t in tracked:
            if t is not None and t.is_cuda:
                t.record_stream(ext_stream)
        with torch.cuda.stream(ext_stream):
            yield int(stream_ptr)


def _validate_route_compact_args(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int,
    cap_w4: int | None,
    cap_st: int | None,
    topk_weights: torch.Tensor | None,
    expert_offsets: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    gather_tok_idx: torch.Tensor | None,
    tok_row_idx: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if topk_vals.ndim != 2 or int(topk_vals.shape[1]) != 8 or topk_vals.dtype != torch.float32:
        raise ValueError(f"Expected float32 topk_vals [M, 8], got {tuple(topk_vals.shape)} {topk_vals.dtype}")
    m = int(topk_vals.shape[0])
    if topk_idx.shape != (m, 8) or topk_idx.dtype != torch.int32:
        raise ValueError(f"Expected int32 topk_idx {(m, 8)}, got {tuple(topk_idx.shape)} {topk_idx.dtype}")
    if tier_slot.shape != (256,) or tier_slot.dtype != torch.int32:
        raise ValueError(f"Expected int32 tier_slot (256,), got {tuple(tier_slot.shape)} {tier_slot.dtype}")
    n_w4_i = int(n_w4)
    if n_w4_i < 0 or n_w4_i > 256:
        raise ValueError(f"n_w4 must be in [0, 256], got {n_w4_i}")
    req_w4 = min(n_w4_i, m * 8)
    req_st = min(256 - n_w4_i, m * 8)
    cap_w4_i = req_w4 if cap_w4 is None else int(cap_w4)
    cap_st_i = req_st if cap_st is None else int(cap_st)
    if cap_w4_i < req_w4 or cap_w4_i > 256:
        raise ValueError(
            f"Insufficient cap_w4={cap_w4_i} for M={m}, n_w4={n_w4_i}; "
            f"requires cap_w4 in [{req_w4}, 256]"
        )
    if cap_st_i < req_st or cap_st_i > 256:
        raise ValueError(
            f"Insufficient cap_st={cap_st_i} for M={m}, n_w4={n_w4_i}; "
            f"requires cap_st in [{req_st}, 256]"
        )
    total_cap = cap_w4_i + cap_st_i

    if topk_weights is not None and (
        topk_weights.shape != (m, 8) or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous()
    ):
        raise ValueError(
            f"topk_weights must be contiguous float32 {(m, 8)}, got {tuple(topk_weights.shape)} {topk_weights.dtype}"
        )
    if expert_offsets is not None and (
        expert_offsets.shape != (total_cap + 1,)
        or expert_offsets.dtype != torch.int32
        or not expert_offsets.is_contiguous()
    ):
        raise ValueError(
            f"expert_offsets must be contiguous int32 {(total_cap + 1,)}, "
            f"got {tuple(expert_offsets.shape)} {expert_offsets.dtype}"
        )
    if expert_ids is not None and (
        expert_ids.shape != (total_cap,) or expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous()
    ):
        raise ValueError(
            f"expert_ids must be contiguous int32 {(total_cap,)}, got {tuple(expert_ids.shape)} {expert_ids.dtype}"
        )
    if gather_tok_idx is not None and (
        gather_tok_idx.shape != (m * 8,) or gather_tok_idx.dtype != torch.int32 or not gather_tok_idx.is_contiguous()
    ):
        raise ValueError(
            f"gather_tok_idx must be contiguous int32 {(m * 8,)}, "
            f"got {tuple(gather_tok_idx.shape)} {gather_tok_idx.dtype}"
        )
    if tok_row_idx is not None and (
        tok_row_idx.shape != (m, 8) or tok_row_idx.dtype != torch.int32 or not tok_row_idx.is_contiguous()
    ):
        raise ValueError(
            f"tok_row_idx must be contiguous int32 {(m, 8)}, got {tuple(tok_row_idx.shape)} {tok_row_idx.dtype}"
        )
    return m, n_w4_i, cap_w4_i, cap_st_i


def device_route_compact_256_cpu(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int = 256,
    cap_w4: int | None = None,
    cap_st: int | None = None,
    *,
    topk_weights: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    gather_tok_idx: torch.Tensor | None = None,
    tok_row_idx: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference for device-resident 256-expert top-8 routing and compaction."""
    _ = stream_ptr
    m, n_w4_i, cap_w4_i, cap_st_i = _validate_route_compact_args(
        topk_vals,
        topk_idx,
        tier_slot,
        n_w4,
        cap_w4,
        cap_st,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    dev = topk_vals.device
    total_cap = cap_w4_i + cap_st_i
    w_out = topk_weights if topk_weights is not None else torch.empty((m, 8), dtype=torch.float32, device=dev)
    off_out = expert_offsets if expert_offsets is not None else torch.empty((total_cap + 1,), dtype=torch.int32, device=dev)
    eid_out = expert_ids if expert_ids is not None else torch.empty((total_cap,), dtype=torch.int32, device=dev)
    g_out = gather_tok_idx if gather_tok_idx is not None else torch.empty((m * 8,), dtype=torch.int32, device=dev)
    tr_out = tok_row_idx if tok_row_idx is not None else torch.empty((m, 8), dtype=torch.int32, device=dev)

    if m > 0:
        vals_f = topk_vals.float()
        any_nan = torch.isnan(vals_f).any(dim=-1)
        pos_inf = torch.isposinf(vals_f)
        pos_inf_cnt = pos_inf.sum(dim=-1)
        finite_any = torch.isfinite(vals_f).any(dim=-1)
        safe_v = torch.where(torch.isnan(vals_f), torch.full_like(vals_f, float("-inf")), vals_f)
        mx = safe_v.amax(dim=-1, keepdim=True)
        ex = torch.where(vals_f == mx, torch.ones_like(vals_f), torch.exp(vals_f - mx))
        s = ex.sum(dim=-1, keepdim=True)
        w_norm = torch.where(s > 0.0, ex / s.clamp_min(1e-38), torch.full_like(vals_f, 0.125))
        w_pinf = torch.where(pos_inf, 1.0 / pos_inf_cnt.clamp_min(1).float().unsqueeze(-1), torch.zeros_like(vals_f))
        w_res = torch.where(
            any_nan.unsqueeze(-1),
            torch.full_like(vals_f, float("nan")),
            torch.where(
                (pos_inf_cnt > 0).unsqueeze(-1),
                w_pinf,
                torch.where(finite_any.unsqueeze(-1), w_norm, torch.full_like(vals_f, 0.125)),
            ),
        )
        w_out.copy_(w_res)

    slot_list = tier_slot.tolist()
    idx_flat = topk_idx.reshape(-1).tolist()
    cnt = [0] * 256
    for e in idx_flat:
        if 0 <= e < 256:
            sl = slot_list[e]
            if 0 <= sl < 256:
                cnt[sl] += 1

    off_list = [0] * (total_cap + 1)
    eid_list = [0] * total_cap
    sm_off = [-1] * 256
    w4_b = 0
    row_acc = 0
    for sl in range(n_w4_i):
        c = cnt[sl]
        if c > 0 and w4_b < cap_w4_i:
            off_list[w4_b] = row_acc
            eid_list[w4_b] = sl
            sm_off[sl] = row_acc
            row_acc += c
            w4_b += 1
    for b in range(w4_b, cap_w4_i):
        off_list[b] = row_acc
        eid_list[b] = 0

    st_b = 0
    for sl in range(n_w4_i, 256):
        c = cnt[sl]
        if c > 0 and st_b < cap_st_i:
            off_list[cap_w4_i + st_b] = row_acc
            eid_list[cap_w4_i + st_b] = sl - n_w4_i
            sm_off[sl] = row_acc
            row_acc += c
            st_b += 1
    for b in range(st_b, cap_st_i):
        off_list[cap_w4_i + b] = row_acc
        eid_list[cap_w4_i + b] = 0
    off_list[total_cap] = row_acc

    g_list = [0] * (m * 8)
    tr_list = [-1] * (m * 8)
    for i, e in enumerate(idx_flat):
        sl = slot_list[e] if (0 <= e < 256) else -1
        r = sm_off[sl] if (0 <= sl < 256) else -1
        if r >= 0:
            sm_off[sl] = r + 1
            g_list[r] = i >> 3
            tr_list[i] = r

    off_out.copy_(torch.tensor(off_list, dtype=torch.int32, device=dev))
    eid_out.copy_(torch.tensor(eid_list, dtype=torch.int32, device=dev))
    if m > 0:
        g_out.copy_(torch.tensor(g_list, dtype=torch.int32, device=dev))
        tr_out.copy_(torch.tensor(tr_list, dtype=torch.int32, device=dev).reshape(m, 8))
    return w_out, off_out, eid_out, g_out, tr_out


def device_route_compact_256_cuda(
    topk_vals: torch.Tensor,
    topk_idx: torch.Tensor,
    tier_slot: torch.Tensor,
    n_w4: int = 256,
    cap_w4: int | None = None,
    cap_st: int | None = None,
    *,
    topk_weights: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    gather_tok_idx: torch.Tensor | None = None,
    tok_row_idx: torch.Tensor | None = None,
    stream_ptr: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch device-resident 256-expert top-8 routing & compaction (zero host syncs, CUDA-Graph safe)."""
    dev = assert_same_cuda_device(
        topk_vals,
        topk_idx,
        tier_slot,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    m, n_w4_i, cap_w4_i, cap_st_i = _validate_route_compact_args(
        topk_vals,
        topk_idx,
        tier_slot,
        n_w4,
        cap_w4,
        cap_st,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    )
    total_cap = cap_w4_i + cap_st_i

    with _cuda_stream_scope(
        dev,
        stream_ptr,
        topk_vals,
        topk_idx,
        tier_slot,
        topk_weights,
        expert_offsets,
        expert_ids,
        gather_tok_idx,
        tok_row_idx,
    ) as eff_stream:
        tv_c = topk_vals.contiguous()
        ti_c = topk_idx.contiguous()
        ts_c = tier_slot.contiguous()
        if topk_weights is None:
            topk_weights = torch.empty((m, 8), dtype=torch.float32, device=dev)
        if expert_offsets is None:
            expert_offsets = torch.empty((total_cap + 1,), dtype=torch.int32, device=dev)
        if expert_ids is None:
            expert_ids = torch.empty((total_cap,), dtype=torch.int32, device=dev)
        if gather_tok_idx is None:
            gather_tok_idx = torch.empty((m * 8,), dtype=torch.int32, device=dev)
        if tok_row_idx is None:
            tok_row_idx = torch.empty((m, 8), dtype=torch.int32, device=dev)

        rt = _get_device_routing_runtime(dev)
        if m <= 64:
            rt.launch(
                "ck_device_route_compact_256",
                (1, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(tv_c.data_ptr()),
                    ctypes.c_uint64(ti_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(topk_weights.data_ptr()),
                    ctypes.c_uint64(expert_offsets.data_ptr()),
                    ctypes.c_uint64(expert_ids.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(tok_row_idx.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(n_w4_i),
                    ctypes.c_int32(cap_w4_i),
                    ctypes.c_int32(cap_st_i),
                ],
                stream_ptr=eff_stream,
            )
        else:
            num_blocks = min(256, (m + 31) // 32)
            m_per_blk = (m + num_blocks - 1) // num_blocks
            block_hist = torch.empty((num_blocks, 256), dtype=torch.int32, device=dev)
            slot_base = torch.empty((256,), dtype=torch.int32, device=dev)
            rt.launch(
                "ck_route_prefill_softmax_hist_256",
                (num_blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(tv_c.data_ptr()),
                    ctypes.c_uint64(ti_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(topk_weights.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(block_hist.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(m_per_blk),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_route_prefill_scan_compact_256",
                (1, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(block_hist.data_ptr()),
                    ctypes.c_uint64(slot_base.data_ptr()),
                    ctypes.c_uint64(expert_offsets.data_ptr()),
                    ctypes.c_uint64(expert_ids.data_ptr()),
                    ctypes.c_int32(num_blocks),
                    ctypes.c_int32(n_w4_i),
                    ctypes.c_int32(cap_w4_i),
                    ctypes.c_int32(cap_st_i),
                ],
                stream_ptr=eff_stream,
            )
            rt.launch(
                "ck_route_prefill_scatter_256",
                (num_blocks, 1, 1),
                (256, 1, 1),
                [
                    ctypes.c_uint64(ti_c.data_ptr()),
                    ctypes.c_uint64(ts_c.data_ptr()),
                    ctypes.c_uint64(block_hist.data_ptr()),
                    ctypes.c_uint64(slot_base.data_ptr()),
                    ctypes.c_uint64(gather_tok_idx.data_ptr()),
                    ctypes.c_uint64(tok_row_idx.data_ptr()),
                    ctypes.c_int32(m),
                    ctypes.c_int32(m_per_blk),
                ],
                stream_ptr=eff_stream,
            )
    return topk_weights, expert_offsets, expert_ids, gather_tok_idx, tok_row_idx


# ---------------------------------------------------------------------------
# Backend Registration (nvrtc_cuda + nvrtc_cpu)
# ---------------------------------------------------------------------------

_ROUTE_COMPACT_PARAMS = {
    "topk_vals": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=()),
    "topk_idx": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
    "tier_slot": ParamConstraint(dtypes=frozenset({torch.int32}), shape_rules=()),
}

register_nvrtc_op(
    "device_route_compact_256",
    cuda_fn=device_route_compact_256_cuda,
    cpu_fn=device_route_compact_256_cpu,
    cuda_constraints=FunctionConstraints(params=_ROUTE_COMPACT_PARAMS, default_devices={"cuda"}),
    cpu_constraints=FunctionConstraints(params=_ROUTE_COMPACT_PARAMS, default_devices={"cpu"}),
)

__all__ = [
    "DEVICE_ROUTING_KERNELS",
    "DEVICE_ROUTING_SRC",
    "_get_device_routing_runtime",
    "device_route_compact_256_cpu",
    "device_route_compact_256_cuda",
]
