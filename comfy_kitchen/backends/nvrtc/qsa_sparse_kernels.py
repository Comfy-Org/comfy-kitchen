# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape QSA selection and paged GQA decode. The indexer selects complete pools plus a causal tail."""

import ctypes

import torch

from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint

from . import register_nvrtc_op
from .qwen4_decode_glue_kernels import _cuda_stream_scope
from .runtime import assert_same_cuda_device, get_nvrtc_module, resolve_cuda_device_index

QSA_SPARSE_SRC = r"""
typedef unsigned short bf16;
typedef long long i64;
__device__ __forceinline__ float unpack(bf16 x) { return __uint_as_float((unsigned)x << 16); }
__device__ __forceinline__ float warp_sum(float x) {
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

extern "C" __global__ void qsa_scores(
    const bf16* query, const bf16* pools, const int* lengths, float* scores,
    int heads, int dim, int pages, int ratio, int keep, float scale
) {
    int b = blockIdx.y, p = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int n = lengths[b] / ratio;
    if (n <= keep || p >= n || p >= pages) return;
    float score = 0;
    for (int h = 0; h < heads; ++h) {
        float dot = 0;
        for (int d = lane; d < dim; d += 32)
            dot = fmaf(unpack(query[(b * heads + h) * dim + d]),
                       unpack(pools[((i64)b * pages + p) * dim + d]), dot);
        score += fmaxf(0.f, warp_sum(dot));
    }
    if (!lane) scores[b * pages + p] = score * scale;
}

// Nonnegative FP32 scores sort in unsigned bit order. Find the kth key,
// then compact in page order, taking the earliest pages on ties.
extern "C" __global__ void qsa_select(
    const float* scores, const int* lengths, int* ids, int pages, int ratio, int keep
) {
    int b = blockIdx.x, t = threadIdx.x;
    int n = min(pages, max(0, lengths[b] / ratio));
    ids += (i64)b * keep;
    if (n <= keep) {
        for (int j = t; j < keep; j += 256) ids[j] = j < n ? j : -1;
        return;
    }
    scores += (i64)b * pages;
    __shared__ int hist[256], remaining, counts[8], offset;
    __shared__ unsigned key;
    if (!t) { key = 0; remaining = keep; offset = 0; }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        for (int j = t; j < n; j += 256) {
            unsigned bits = __float_as_uint(scores[j]);
            if ((bits & mask) == key) atomicAdd(hist + ((bits >> shift) & 255), 1);
        }
        __syncthreads();
        if (!t) {
            int k = remaining;
            for (int j = 255; j >= 0; --j) {
                if (k <= hist[j]) { key |= (unsigned)j << shift; break; }
                k -= hist[j];
            }
            remaining = k;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    int warp = t >> 5, lane = t & 31;
    unsigned lower = (1u << lane) - 1;
    for (int base = 0; base < n; base += 256) {
        int j = base + t;
        unsigned bits = j < n ? __float_as_uint(scores[j]) : 0;
        unsigned ties = __ballot_sync(0xffffffff, j < n && bits == key);
        if (!lane) counts[warp] = __popc(ties);
        __syncthreads();
        int rank = __popc(ties & lower);
        for (int w = 0; w < warp; ++w) rank += counts[w];
        bool take = j < n && (bits > key || (bits == key && rank < remaining));
        unsigned chosen = __ballot_sync(0xffffffff, take);
        __syncthreads();
        if (!t) for (int w = 0; w < 8; ++w) remaining -= counts[w];
        __syncthreads();
        if (!lane) counts[warp] = __popc(chosen);
        __syncthreads();
        int dst = offset + __popc(chosen & lower);
        for (int w = 0; w < warp; ++w) dst += counts[w];
        if (take) ids[dst] = j;
        __syncthreads();
        if (!t) for (int w = 0; w < 8; ++w) offset += counts[w];
        __syncthreads();
    }
}

__device__ __forceinline__ float read_kv(
    const void* data, const bf16* sink, const float* scales, int bh, int pos,
    int cap, int prefix, int dim, int d
) {
    if (pos < prefix) return unpack(sink[((i64)bh * prefix + pos) * dim + d]);
    i64 row = (i64)bh * cap + pos - prefix;
    if (scales) return ((const signed char*)data)[row * dim + d] * scales[row];
    return unpack(((const bf16*)data)[row * dim + d]);
}

// Each CTA attends 64 selected tokens without materializing gathered K/V.
extern "C" __global__ void __launch_bounds__(256, 4) qsa_chunk(
    const bf16* q, const void* k, const void* v, const bf16* ks, const bf16* vs,
    const float* sk, const float* sv, const int* lengths, const int* ids,
    const int* table, float* partial, int heads, int kv_heads, int dim, int cap, int prefix, int page_size,
    int ratio, int keep, float scale
) {
    int bh = blockIdx.y, b = bh / heads, kv = bh / (heads / kv_heads);
    int t = threadIdx.x, lane = t % 32;
    int n = min(cap + prefix, max(0, lengths[b]));
    int full = n / ratio, selected = ids ? min(full, keep) * ratio : 0;
    int count = min(64, (ids ? selected + n % ratio : n) - (int)blockIdx.x * 64);
    float* out = partial + ((i64)bh * gridDim.x + blockIdx.x) * (dim + 2);
    if (count <= 0) {
        if (!t) { out[0] = -3.402823466e38f; out[1] = 0; }
        return;
    }
    __shared__ int pos[64];
    __shared__ float weights[64], maximum;
    if (t < count) {
        int i = blockIdx.x * 64 + t;
        int token = i < selected ? ids[b * keep + i / ratio] * ratio + i % ratio
                                 : (ids ? full * ratio + i - selected : i);
        if (table && token >= prefix) {
            int tail = token - prefix, pages = cap / page_size;
            int page = table[b * pages + tail / page_size];
            token = (unsigned)page < (unsigned)pages ? prefix + page * page_size + tail % page_size : -1;
        }
        pos[t] = token;
    }
    __syncthreads();
    for (int j = t / 32; j < count; j += 8) {
        if (pos[j] < 0) {
            if (!lane) weights[j] = -3.402823466e38f;
            continue;
        }
        float dot = 0;
        for (int d = lane; d < dim; d += 32)
            dot = fmaf(unpack(q[bh * dim + d]), read_kv(k, ks, sk, kv, pos[j], cap, prefix, dim, d), dot);
        dot = warp_sum(dot);
        if (!lane) weights[j] = dot * scale;
    }
    __syncthreads();
    if (t < 32) {
        float m = lane < count ? weights[lane] : -3.402823466e38f;
        if (lane + 32 < count) m = fmaxf(m, weights[lane + 32]);
        for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
        if (!lane) maximum = m;
    }
    __syncthreads();
    if (t < count) weights[t] = pos[t] < 0 ? 0.f : expf(weights[t] - maximum);
    __syncthreads();
    if (t < 32) {
        float l = lane < count ? weights[lane] : 0;
        if (lane + 32 < count) l += weights[lane + 32];
        l = warp_sum(l);
        if (!lane) { out[0] = maximum; out[1] = l; }
    }
    for (int d = t; d < dim; d += 256) {
        float a = 0;
        for (int j = 0; j < count; ++j)
            if (pos[j] >= 0) a = fmaf(weights[j], read_kv(v, vs, sv, kv, pos[j], cap, prefix, dim, d), a);
        out[2 + d] = a;
    }
}

extern "C" __global__ void qsa_merge(const float* partial, bf16* out, int dim, int chunks) {
    int bh = blockIdx.x;
    partial += (i64)bh * chunks * (dim + 2);
    for (int d = threadIdx.x; d < dim; d += 256) {
        float m = -3.402823466e38f, a = 0, l = 0;
        for (int i = 0; i < chunks; ++i) m = fmaxf(m, partial[i * (dim + 2)]);
        for (int i = 0; i < chunks; ++i) {
            const float* p = partial + i * (dim + 2);
            if (!p[1]) continue;
            float w = expf(p[0] - m);
            l = fmaf(w, p[1], l);
            a = fmaf(w, p[2 + d], a);
        }
        unsigned u = __float_as_uint(l > 0 ? a / l : 0);
        out[bh * dim + d] = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    }
}
"""
QSA_SPARSE_KERNELS = ("qsa_scores", "qsa_select", "qsa_chunk", "qsa_merge")


def _runtime(device):
    return get_nvrtc_module(
        "comfy_kitchen.nvrtc.qsa_sparse.v1",
        QSA_SPARSE_SRC,
        QSA_SPARSE_KERNELS,
        "qsa_sparse_kernels.cu",
        device=resolve_cuda_device_index(device),
    )


def _args(tensors, *ints):
    return [ctypes.c_uint64(x.data_ptr() if x is not None else 0) for x in tensors] + [
        ctypes.c_int32(i) for i in ints
    ]


def qsa_select_cpu(scores, seq_lens, ratio, keep):
    pages = scores.shape[1]
    valid = torch.arange(pages, device=scores.device)[None, :] < (seq_lens[:, None] // ratio)
    order = scores.masked_fill(~valid, -torch.inf).argsort(descending=True, stable=True)[:, :keep]
    ordered = order.masked_fill(~valid.gather(1, order), pages).sort().values
    return ordered.masked_fill(ordered == pages, -1).int()


def qsa_select_cuda(scores, seq_lens, ratio, keep, *, stream_ptr=None):
    """Select complete pools from nonnegative FP32 indexer scores."""
    dev = assert_same_cuda_device(scores, seq_lens)
    rows, pages = scores.shape
    if (
        scores.dtype != torch.float32
        or not 0 < keep <= pages
        or ratio < 1
        or seq_lens.shape != (rows,)
        or seq_lens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected FP32 scores, one length per query and a valid page budget")
    with _cuda_stream_scope(dev, stream_ptr, scores, seq_lens) as stream:
        ids = torch.empty((rows, keep), dtype=torch.int32, device=dev)
        lengths = seq_lens.int().contiguous()
        scores = scores.contiguous()
        _runtime(dev).launch(
            "qsa_select",
            (rows, 1, 1),
            (256, 1, 1),
            _args((scores, lengths, ids), pages, ratio, keep),
            stream_ptr=stream,
        )
        return ids


def qsa_sparse_decode_cpu(
    q,
    key,
    value,
    index_q,
    pools,
    seq_lens,
    ratio,
    budget,
    *,
    k_sink=None,
    v_sink=None,
    k_scale=None,
    v_scale=None,
    page_table=None,
    page_size=1,
):
    b, heads, _, dim = q.shape
    if page_table is not None:

        def reorder(x):
            blocks = x.unflatten(2, (-1, page_size)).transpose(1, 2)
            ordered = blocks[torch.arange(b)[:, None], page_table.clamp_min(0).long()]
            return ordered.transpose(1, 2).flatten(2, 3)

        key, value = reorder(key), reorder(value)
        if k_scale is not None:
            k_scale, v_scale = reorder(k_scale), reorder(v_scale)
    if k_scale is not None:
        key = torch.cat((k_sink, key.float() * k_scale.unsqueeze(-1)), dim=2)
        value = torch.cat((v_sink, value.float() * v_scale.unsqueeze(-1)), dim=2)
    n = seq_lens.clamp(0, key.shape[2]).long()
    if pools is None:
        ids = torch.arange(key.shape[2]).expand(b, -1)
        ratio = 1
    else:
        dots = torch.einsum("bhd,bpd->bhp", index_q.float(), pools.float())
        scores = dots.relu().sum(1) * (pools.shape[-1] ** -0.5)
        ids = qsa_select_cpu(scores, n, ratio, min(budget // ratio, pools.shape[1])).long()
    pos = (ids.unsqueeze(-1) * ratio + torch.arange(ratio)).flatten(1)
    tail = n[:, None] // ratio * ratio + torch.arange(ratio - 1)
    pos = torch.cat((pos, tail), 1)
    valid = (pos >= 0) & (pos < n[:, None])
    if page_table is not None:
        present = (page_table >= 0).repeat_interleave(page_size, 1)
        if k_sink is not None:
            present = torch.nn.functional.pad(present, (k_sink.shape[2], 0), value=True)
        valid &= present.gather(1, pos.masked_fill(~valid, 0))
    idx = pos.masked_fill(~valid, 0)[:, None, :, None].expand(-1, key.shape[1], -1, dim)
    k, v = (x.gather(2, idx).float() for x in (key, value))
    groups = heads // key.shape[1]
    logits = q.float() @ k.repeat_interleave(groups, 1).transpose(-1, -2) * (dim**-0.5)
    weights = logits.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1).nan_to_num()
    return (weights @ v.repeat_interleave(groups, 1)).reshape(b, 1, heads * dim).to(q.dtype)


def qsa_sparse_decode_cuda(
    q,
    key,
    value,
    index_q,
    pools,
    seq_lens,
    ratio,
    budget,
    *,
    k_sink=None,
    v_sink=None,
    k_scale=None,
    v_scale=None,
    page_table=None,
    page_size=1,
    stream_ptr=None,
):
    """Decode [B,H,1,D] against per-slot KV storage.

    Optional INT32 page_table[B, pages] maps logical pages to physical pages
    within a slot, excluding the BF16 sink. Negative entries mask absent pages.
    """
    tensors = (q, key, value, index_q, pools, seq_lens, k_sink, v_sink, k_scale, v_scale)
    dev = assert_same_cuda_device(*tensors, page_table)
    b, heads, steps, dim = q.shape
    kv_heads, cap = key.shape[1:3]
    if (
        not 1 <= b <= 16
        or steps != 1
        or not kv_heads
        or not heads
        or heads % kv_heads
        or dim < 1
        or q.dtype != torch.bfloat16
        or seq_lens.shape != (b,)
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or key.shape != (b, kv_heads, cap, dim)
        or value.shape != key.shape
        or value.dtype != key.dtype
        or not key.is_contiguous()
        or not value.is_contiguous()
    ):
        raise ValueError("Expected one BF16 query and one contiguous KV cache per slot")
    if page_table is not None and (
        page_size < 1
        or cap % page_size
        or page_table.shape != (b, cap // page_size)
        or page_table.dtype != torch.int32
        or not page_table.is_contiguous()
    ):
        raise ValueError("Expected contiguous INT32 page table covering the KV tail")
    prefix = 0
    if key.dtype == torch.int8:
        if any(t is None for t in tensors[6:]):
            raise ValueError("INT8 KV requires sink tensors and scales")
        prefix = k_sink.shape[2]
        if any(
            t.shape != (b, kv_heads, prefix, dim) or t.dtype != q.dtype or not t.is_contiguous()
            for t in (k_sink, v_sink)
        ) or any(
            t.shape != key.shape[:-1] or t.dtype != torch.float32 or not t.is_contiguous()
            for t in (k_scale, v_scale)
        ):
            raise ValueError("Invalid BF16 sink or INT8 scales")
    elif key.dtype != q.dtype or any(t is not None for t in tensors[6:]):
        raise ValueError("Expected BF16 or scaled INT8 KV")
    if cap + prefix == 0:
        raise ValueError("Expected nonempty KV storage")
    with _cuda_stream_scope(dev, stream_ptr, *tensors, page_table) as stream:
        rt = _runtime(dev)
        lengths = seq_lens.int().contiguous()
        q = q.contiguous()
        if pools is None:
            ratio = 1
            keep = cap + prefix
            ids = None
        else:
            pages, width = pools.shape[1:]
            if (
                ratio < 1
                or budget < ratio
                or pages != max(1, (cap + prefix) // ratio)
                or pools.shape[0] != b
                or not pools.is_contiguous()
                or pools.dtype != q.dtype
                or index_q is None
                or index_q.ndim != 3
                or index_q.shape[0] != b
                or index_q.shape[-1] != width
                or index_q.dtype != q.dtype
                or width < 1
            ):
                raise ValueError("Invalid indexer geometry or budget")
            keep = min(pages, budget // ratio)
            index_q = index_q.contiguous()
            scores = torch.empty((b, pages), device=dev, dtype=torch.float32)
            rt.launch(
                "qsa_scores",
                ((pages + 3) // 4, b, 1),
                (128, 1, 1),
                [
                    *_args(
                        (index_q, pools, lengths, scores),
                        index_q.shape[1],
                        width,
                        pages,
                        ratio,
                        keep,
                    ),
                    ctypes.c_float(width ** (-0.5)),
                ],
                stream_ptr=stream,
            )
            ids = qsa_select_cuda(scores, lengths, ratio, keep, stream_ptr=stream)
        chunks = (min(cap + prefix, keep * ratio + ratio - 1) + 63) // 64
        partial = torch.empty((b * heads, chunks, dim + 2), device=dev, dtype=torch.float32)
        out = q.new_empty((b, 1, heads * dim))
        rt.launch(
            "qsa_chunk",
            (chunks, b * heads, 1),
            (256, 1, 1),
            [
                *_args(
                    (
                        q,
                        key,
                        value,
                        k_sink,
                        v_sink,
                        k_scale,
                        v_scale,
                        lengths,
                        ids,
                        page_table,
                        partial,
                    ),
                    heads,
                    kv_heads,
                    dim,
                    cap,
                    prefix,
                    page_size,
                    ratio,
                    keep,
                ),
                ctypes.c_float(dim ** (-0.5)),
            ],
            stream_ptr=stream,
        )
        rt.launch(
            "qsa_merge",
            (b * heads, 1, 1),
            (256, 1, 1),
            _args((partial, out), dim, chunks),
            stream_ptr=stream,
        )
        return out


for _name, _cuda, _cpu, _param, _dtype in (
    ("qsa_select", qsa_select_cuda, qsa_select_cpu, "scores", torch.float32),
    ("qsa_sparse_decode", qsa_sparse_decode_cuda, qsa_sparse_decode_cpu, "q", torch.bfloat16),
):
    _params = {_param: ParamConstraint(dtypes=frozenset({_dtype}))}
    register_nvrtc_op(
        _name,
        cuda_fn=_cuda,
        cpu_fn=_cpu,
        cuda_constraints=FunctionConstraints(params=_params, default_devices={"cuda"}),
        cpu_constraints=FunctionConstraints(params=_params, default_devices={"cpu"}),
    )
