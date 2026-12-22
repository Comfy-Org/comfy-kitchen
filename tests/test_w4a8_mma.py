# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed W4A8 tensor-core decode (M <= 16, one or two 8-token MMA beats) against the unpacked
chunked route on the same int8 grid."""

import dataclasses

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda as cuda_backend
from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8
from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor
from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook, unpack_w4a8_mma_weight
from tests.conftest import requires_cuda_backend

pytestmark = [
    requires_cuda_backend,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
                       reason="packed W4A8 MMA requires sm_80+"),
]


@pytest.mark.parametrize("m", [8, 16, 32])
@pytest.mark.parametrize("packed", [False, True])
def test_wide_linear_integer_reference(m, packed, monkeypatch):
    n, k = 128, 25600
    qdata, s_rel, s_channel, cb, mma = _packed_weight(n, k)
    limit = cuda_backend._max_dynamic_shared_memory_per_block(qdata)
    monkeypatch.setattr(cuda_backend, "_max_dynamic_shared_memory_per_block", lambda x: min(limit, 96 * 1024))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if packed:
        got = cuda_backend.w4a8_packed_linear(x, mma, s_rel[:0], s_channel, cb)
    else:
        got = cuda_backend.w4a8_int8_linear(x, qdata, s_rel, s_channel, cb, group_size=16)
    xq, xs = cuda_backend.quantize_int8_convrot_staged(x, 256)
    bits = qdata.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(1).long()
    wi = (cb[codes] * s_rel.float().repeat_interleave(16, dim=1)).round().clamp(-127, 127).to(torch.int8)
    padded = torch.nn.functional.pad(xq, (0, 0, 0, max(0, 32 - m)))
    expected = (torch._int_mm(padded, wi.t())[:m].float() * xs * s_channel).to(torch.bfloat16)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "k,bits,group_size,convrot_groupsize",
    [
        (25600, 4, 16, 256),
        (25600, 3, 16, 256),
        (25600, 4, 256, 256),
        (25600, 4, 16, 64),
        (33280, 4, 16, 256),
        (33280, 3, 16, 256),
    ],
)
@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("non_chunked", [False, True])
def test_wide_k_sm89_w4a8_int8_linear_parity(
    k, bits, group_size, convrot_groupsize, m, non_chunked, monkeypatch
):
    """Live CUDA parity test for sm_89 101 KB SMEM cap across wide-K W4A8/W3A8 shapes."""
    torch.manual_seed(k + bits * 10 + m)
    n = 128
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    qdata, s_rel, s_channel, correction, cb = eager_w4a8.quantize_w4a8_int8_weight(
        w, group_size=group_size, convrot_groupsize=convrot_groupsize, bits=bits,
    )
    assert correction is None
    if non_chunked:
        # Exercise w4a8_int8_linear's non-chunked branch (fp16 scales skip chunked GEMM).
        s_rel = s_rel.to(torch.float16)
    limit = cuda_backend._max_dynamic_shared_memory_per_block(qdata)
    monkeypatch.setattr(cuda_backend, "_max_dynamic_shared_memory_per_block", lambda x: min(limit, 101_376))

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    got = cuda_backend.w4a8_int8_linear(
        x, qdata, s_rel, s_channel, codebook=cb,
        group_size=group_size, convrot_groupsize=convrot_groupsize,
    )
    xq, xs = cuda_backend.quantize_int8_convrot_staged(x, convrot_groupsize)
    wi = cuda_backend._dequant_int4_grouped_to_int8(qdata, s_rel, cb, group_size)
    padded = torch.nn.functional.pad(xq, (0, 0, 0, max(0, 32 - m)))
    expected = (torch._int_mm(padded, wi.t())[:m].float() * xs * s_channel).to(torch.bfloat16)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # Direct quantizer helpers must also route cleanly to staged at wide K on sm_89.
    xq_direct, xs_direct = cuda_backend.quantize_int8_rowwise_convrot(x, convrot_groupsize)
    assert torch.equal(xq_direct, xq)
    assert torch.equal(xs_direct, xs)
    if convrot_groupsize == 256:
        xq_64, xs_64 = cuda_backend.quantize_int8_rowwise_convrot64(x, 256)
        assert torch.equal(xq_64, xq)
        assert torch.equal(xs_64, xs)


def _packed_weight(n, k, seed=0, bits=4):
    torch.manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    qdata, s_rel, s_channel, correction, cb = eager_w4a8.quantize_w4a8_int8_weight(w, bits=bits)
    assert correction is None
    packed = torch.cat((qdata.flatten(), s_rel.view(torch.int8).flatten()))
    cuda_backend.pack_w4a8_mma_weight_(packed, s_rel)
    return qdata, s_rel, s_channel, cb, packed


def _resident_group(specs, seed=0):
    """Canonical weights resident in one span like Core lays them out: per weight its
    codes, a 1024-byte gap, scales, channel scales, codebook, then 1024 padding bytes.
    The span starts with 256 foreign bytes and sits between canaries in ``buf``."""
    torch.manual_seed(seed)
    tensors, offsets, cursor = [], [], 256

    def take(nbytes):
        nonlocal cursor
        offset = (cursor + 255) // 256 * 256
        cursor = offset + nbytes
        return offset

    for n, k, bits in specs:
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        qdata, s_rel, s_channel, _, cb = eager_w4a8.quantize_w4a8_int8_weight(w, bits=bits)
        cb = None if cb is None else cb.to("cuda", torch.float32)
        tensors.append((qdata, s_rel, s_channel, cb))
        q_offset = take(qdata.nbytes)
        cursor += 1024
        offsets.append((q_offset, take(s_rel.nbytes), take(s_channel.nbytes), cb is not None and take(cb.nbytes)))
        cursor += 1024
    buf = torch.full((64 + cursor + 128,), 73, dtype=torch.uint8, device="cuda")
    span = buf[64:64 + cursor]
    span.copy_(torch.randint(0, 256, (cursor,), dtype=torch.uint8, device="cuda"))

    def put(t, offset):
        view = span[offset:offset + t.nbytes].view(t.dtype).view(t.shape)
        return view.copy_(t)

    members, refs = [], []
    for (n, k, _), (q, s, c, cb), (oq, os_, oc, ocb) in zip(specs, tensors, offsets, strict=True):
        params = AsymW4A8Int8Layout.Params(
            scale=s, s_channel=c, codebook=cb, orig_dtype=torch.bfloat16, orig_shape=(n, k),
        )
        refs.append(QuantizedTensor(q, "AsymW4A8Int8Layout", params))
        resident = dataclasses.replace(
            params, scale=put(s, os_), s_channel=put(c, oc), codebook=None if cb is None else put(cb, ocb),
        )
        members.append(QuantizedTensor(put(q, oq), "AsymW4A8Int8Layout", resident))
    return buf, span, members, refs


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("custom", [False, True])
def test_raw_packed_codebook_matches_canonical_across_backends(bits, custom):
    q, s, c, cb, packed = _packed_weight(64, 1024, bits=bits)
    table = cb * 0.5 if custom else None
    params = AsymW4A8Int8Layout.Params(scale=s.new_empty(0), s_channel=c, orig_shape=(64, 1024),
                                       orig_dtype=torch.bfloat16, mma_packed=True, codebook=table)
    weight = QuantizedTensor(packed, "AsymW4A8Int8Layout", params)
    ref_weight = ck.dequantize_w4a8_int8_weight(q, s, c, table if custom else cb)
    assert torch.equal(weight.dequantize(), ref_weight)
    x = torch.randn(9, 1024, device="cuda", dtype=torch.bfloat16)
    for backend in ("eager", "cuda"):
        with ck.use_backend(backend):
            for m in (1, 9):
                ref = ck.w4a8_int8_linear(x[:m], q, s, c, table if custom else cb, out_dtype=torch.float32)
                got = ck.w4a8_int8_linear(x[:m], packed, s.new_empty(0), c, table,
                                          mma_packed=True, out_dtype=torch.float32)
                torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("custom", [False, True])
def test_raw_packed_decode_graph_with_cuda_default_device(custom):
    q, s, c, cb, packed = _packed_weight(64, 1024)
    x = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
    empty = s.new_empty(0)
    with torch.device("cuda"):
        def linear():
            return ck.w4a8_int8_linear(x, packed, empty, c, cb if custom else None,
                                       mma_packed=True, out_dtype=torch.float32)

        linear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = linear()
        if custom:
            cb.mul_(0.5)
        graph.replay()
        ref = ck.w4a8_int8_linear(x, q, s, c, cb, out_dtype=torch.float32)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_repack_preserves_custom_codebook_in_resident_storage():
    q, s, c, cb, _ = _packed_weight(64, 1024)
    storage = torch.cat((q.flatten().view(torch.uint8), (cb * 0.5).view(torch.uint8), s.flatten().view(torch.uint8)))
    params = AsymW4A8Int8Layout.Params(
        scale=storage[-s.nbytes:].view(s.dtype).view_as(s), s_channel=c,
        codebook=storage[q.nbytes:q.nbytes + cb.nbytes].view(cb.dtype),
        orig_dtype=torch.bfloat16, orig_shape=(64, 1024),
    )
    weight = QuantizedTensor(storage[:q.nbytes].view(q.dtype).view_as(q), "AsymW4A8Int8Layout", params)
    before = storage.clone()
    assert weight.optimize_for_gemv(storage) is weight
    assert torch.equal(storage, before)


def test_six_bit_unpack_workspace():
    n, k = 1024, 2048
    packed = torch.zeros(n * k * 13 // 16, device="cuda", dtype=torch.int8)
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    unpack_w4a8_mma_weight(packed, n, k)
    # Allow five int32 temporaries per weight. Expanding byte gathers to int64
    # previously more than doubled the peak on this path.
    assert torch.cuda.max_memory_allocated() - allocated <= 5 * 4 * n * k


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="packed W4A8 MMA decode needs sm_90+ (cluster quantizer)",
)
class TestW4A8PackedMMA:
    # (n, k) covering each native split: 8 records (K = 1280, 40 records = 5 splits)
    # and 16 records (K % 512 == 0, single and multi-split).
    @pytest.mark.parametrize(("n", "k"), [(4096, 4096), (320, 1280), (17408, 2560), (16384, 512)])
    @pytest.mark.parametrize("m", [1, 7, 8, 9, 15, 16])
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_matches_unpacked_route(self, n, k, m, bias, bits, seed):
        qdata, s_rel, s_channel, cb, packed = _packed_weight(n, k, bits=bits)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, device="cuda", dtype=torch.float32) if bias else None
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        got = ck.w4a8_int8_linear(x, packed, empty, s_channel, bias=b, mma_packed=True)
        ref = ck.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb, bias=b)
        assert got.shape == (m, n)
        # same int8 grid and int32 accumulation; the only difference is fp32 epilogue order
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=1e-2)

    @pytest.mark.parametrize("k", [1280, 5120, 17408])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_packed_chunked_gemm_integer_reference(self, k, bits, seed):
        # Two full chunks and a tail, full-range asymmetric codes, and every finite
        # nonnegative FP8 scale encoding. Keep the integer sum exactly representable
        # in FP32 so layout mistakes cannot hide behind output tolerances.
        n, m, chunk = 272, 9, 128
        codes = torch.randint(0, 1 << bits, (n, k), device="cuda", dtype=torch.int32)
        qdata = eager_w4a8._pack_codes(codes, bits)
        s_rel = (torch.arange(n * k // 16, device="cuda") % 127).to(torch.uint8).view(torch.float8_e4m3fn).view(n, k // 16)
        cb = default_w4a8_codebook(16 if bits == 4 else 8).cuda() if bits in (3, 4) else None
        levels = cb[codes.long()] if cb is not None else codes.float() - (1 << (bits - 1))
        decoded = (levels * s_rel.float().repeat_interleave(16, dim=1)).round().clamp(-127, 127)
        xq = torch.randint(-3, 4, (m, k), device="cuda", dtype=torch.int8)
        expected = xq.double() @ decoded.double().t()
        packed = torch.cat((qdata.flatten(), s_rel.view(torch.int8).flatten()))
        cuda_backend.pack_w4a8_mma_weight_(packed, s_rel)
        original = packed.clone()
        workspace = torch.empty(chunk, k, device="cuda", dtype=torch.int8)
        out = torch.empty(m, n, device="cuda", dtype=torch.float32)
        wrap = cuda_backend._wrap_for_dlpack
        assert cuda_backend._C.w4a8_codebook_gemm_chunked(
            wrap(xq), wrap(packed), wrap(torch.empty(0, device="cuda", dtype=torch.uint8)),
            wrap(cb) if cb is not None else None,
            wrap(torch.ones(n, device="cuda")), wrap(torch.ones(m, device="cuda")), None,
            wrap(workspace), wrap(out), 16, chunk, 0, torch.cuda.current_stream().cuda_stream, True,
        )
        assert torch.equal(out.double(), expected)
        assert torch.equal(workspace[:n % chunk], decoded[-(n % chunk):].to(torch.int8))
        assert torch.equal(packed, original)

    @pytest.mark.parametrize("m", [1, 7, 9, 16])
    @pytest.mark.parametrize("bias", [False, True])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_fused_residual_matches_addcmul(self, m, bias, bits, seed):
        # The epilogue's residual + scale * linear must be bit-identical to the unfused
        # addcmul on the same bf16-rounded linear; a scale of exactly 1 must reduce
        # to torch.add(residual, linear).
        n, k = 4096, 4096
        _, _, s_channel, cb, packed = _packed_weight(n, k, bits=bits)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, device="cuda", dtype=torch.float32) if bias else None
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
        scale = torch.rand(n, device="cuda", dtype=torch.bfloat16) + 0.5
        linear = ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, bias=b, mma_packed=True)
        got = ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, bias=b, mma_packed=True,
                                            residual=residual, residual_scale=scale)
        assert torch.equal(got, torch.addcmul(residual, linear, scale))
        ones = torch.ones(n, device="cuda", dtype=torch.bfloat16)
        got = ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, bias=b, mma_packed=True,
                                            residual=residual, residual_scale=ones)
        assert torch.equal(got, residual + linear)
        # the prefill-shaped (unfused) route applies the same contract
        big = torch.randn(33, k, device="cuda", dtype=torch.bfloat16)
        big_res = torch.randn(33, n, device="cuda", dtype=torch.bfloat16)
        linear = ck.w4a8_int8_linear(big, packed, empty, s_channel, codebook=cb, bias=b, mma_packed=True)
        got = ck.w4a8_int8_linear(big, packed, empty, s_channel, codebook=cb, bias=b, mma_packed=True,
                                            residual=big_res, residual_scale=scale)
        assert torch.equal(got, torch.addcmul(big_res, linear, scale))

    @pytest.mark.parametrize("m", [1, 5, 8, 9, 16])
    @pytest.mark.parametrize("act", ["rms_norm", "swiglu"])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_fused_activation_matches_eager(self, m, act, bits, seed):
        k = 4096
        _, _, s_channel, _, packed = _packed_weight(4096, k, seed=1, bits=bits)
        x = torch.randn(m, k * (2 if act == "swiglu" else 1), device="cuda", dtype=torch.bfloat16) * 3.0
        w = torch.randn(k, device="cuda", dtype=torch.bfloat16)
        eps = 1e-6
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        activated = (torch.nn.functional.silu(x[:, :k]) * x[:, k:] if act == "swiglu"
                     else torch.nn.functional.rms_norm(x, (k,), weight=w, eps=eps))
        expected = ck.w4a8_int8_linear(activated, packed, empty, s_channel, mma_packed=True)
        got = ck.w4a8_int8_linear(x, packed, empty, s_channel, mma_packed=True,
                                           input_act=act, input_act_weight=w, input_act_eps=eps)
        assert torch.equal(got, expected)

    @pytest.mark.parametrize("bits", [3, 4])
    def test_prefill_without_codebook_decodes_the_frozen_table(self, bits, seed):
        # A prefill-shaped call (M>16, chunk decode) without a codebook must
        # read the same frozen table as the small-M stream.
        n, k = 4096, 4096
        _, _, s_channel, cb, packed = _packed_weight(n, k, bits=bits)
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        for m in (1, 9, 17):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            got = ck.w4a8_int8_linear(x, packed, empty, s_channel, mma_packed=True)
            ref = ck.w4a8_int8_linear(x, packed, empty, s_channel, codebook=cb, mma_packed=True)
            assert torch.equal(got, ref), m

    @pytest.mark.parametrize("m", [7, 8, 9, 15, 16])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_rows_are_independent(self, m, bits, seed):
        n, k = 4096, 4096
        _, _, s_channel, _, packed = _packed_weight(n, k, bits=bits)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        full = ck.w4a8_int8_linear(x, packed, empty, s_channel, mma_packed=True)
        for r in range(m):
            single = ck.w4a8_int8_linear(x[r:r + 1], packed, empty, s_channel, mma_packed=True)
            assert torch.equal(full[r], single[0]), f"row {r}"

    def test_concurrent_graphs_match_serial(self, seed):
        # Capture on the same stream, then replay independently: neither graph may use
        # another invocation's split-K sums or arrival counters, even for identical N.
        n, k = 4096, 4096
        _, _, s_channel, _, packed = _packed_weight(n, k)
        inputs = [torch.randn(m, k, device="cuda", dtype=torch.bfloat16) for m in (8, 16)]
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)

        def linear(x):
            return ck.w4a8_int8_linear(x, packed, empty, s_channel, mma_packed=True)

        expected = [linear(x) for x in inputs]
        torch.cuda.synchronize()
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        outputs = []
        capture_stream = torch.cuda.Stream()
        for graph, x in zip(graphs, inputs, strict=False):
            with torch.cuda.graph(graph, stream=capture_stream):
                outputs.append(linear(x))
        torch.cuda.synchronize()
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for _ in range(16):
            for stream, graph in zip(streams, graphs, strict=False):
                with torch.cuda.stream(stream):
                    graph.replay()
            torch.cuda.synchronize()
            for got, ref in zip(outputs, expected, strict=False):
                assert torch.equal(got, ref)

    @pytest.mark.parametrize("bits", [3, 4])
    def test_first_decode_under_graph_capture(self, bits, monkeypatch, seed):
        # Prefill takes the chunked path, so the first MMA decode can be the captured one:
        # packing must already have built the decode table (its host copy fails in capture).
        monkeypatch.setattr(cuda_backend, "_W4A8_DECODE_LUTS", {})
        cuda_backend._w4a8_fixed_decode_lut.cache_clear()
        _, _, s_channel, _, packed = _packed_weight(1024, 4096, bits=bits)
        x = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16)
        empty = torch.empty(0, device="cuda", dtype=torch.float8_e4m3fn)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = ck.w4a8_int8_linear(x, packed, empty, s_channel, mma_packed=True)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ck.w4a8_int8_linear(x, packed, empty, s_channel, mma_packed=True))

    @pytest.mark.parametrize("m", [1, 8, 16, 33])
    def test_custom_codebook_resident_mma_preserves_integer_grid(self, m, seed):
        n, k = 272, 1280
        codes = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32)
        codebook = torch.linspace(-1, 1, 16, device="cuda").pow(3)
        qdata = eager_w4a8._pack_codes(codes, 4)
        scales = torch.randint(1, 127, (n, k // 16), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        channel = torch.rand(n, device="cuda") * 0.01
        storage = torch.cat((qdata.view(torch.uint8).flatten(), scales.view(torch.uint8).flatten()))
        params = AsymW4A8Int8Layout.Params(
            scale=storage[qdata.nbytes:].view(scales.dtype).view_as(scales),
            s_channel=channel, codebook=codebook, orig_dtype=torch.bfloat16, orig_shape=(n, k),
        )
        resident = QuantizedTensor(storage[:qdata.nbytes].view(qdata.dtype).view_as(qdata), "AsymW4A8Int8Layout", params)
        packed = resident.optimize_for_gemv(storage)
        assert packed.params.decode_lut is not None
        assert packed.params.mma_packed
        decoded = (codebook[codes.long()] * scales.float().repeat_interleave(16, dim=1)).round().clamp(-127, 127)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        xq, xs = cuda_backend.quantize_int8_rowwise_convrot(x, 256)
        expected = ((xq.double() @ decoded.double().t()).float() * xs * channel).to(x.dtype)
        got = torch.nn.functional.linear(x, packed)
        assert torch.equal(got, expected)
        canonical = ck.w4a8_int8_linear(x, qdata, scales, channel, codebook=codebook)
        assert torch.equal(got, canonical)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = torch.nn.functional.linear(x, packed)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, got)
        portable = eager_w4a8.w4a8_packed_linear(
            x, packed._qdata, packed.params.scale, channel, codebook=codebook,
            decode_lut=packed.params.decode_lut,
        )
        portable_reference = eager_w4a8.w4a8_int8_linear(x, qdata, scales, channel, codebook=codebook)
        assert torch.equal(portable, portable_reference)

    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_gemv_optimization_roundtrip(self, bits, seed):
        # Kitchen packs a resident canonical weight in place of its qdata + s_rel
        # bytes; the layout still computes the same linear for decode and prefill rows,
        # refuses to serialize the packed form, and leaves non-streaming shapes alone.
        n, k = 4096, 4096
        qdata, s_rel, s_channel, cb, _ = _packed_weight(n, k, bits=bits)
        assert (cb is None) == (bits in (5, 6))
        params = AsymW4A8Int8Layout.Params(
            scale=s_rel, s_channel=s_channel, codebook=cb,
            orig_dtype=torch.bfloat16, orig_shape=(n, k),
        )
        prefix, gap, suffix = 64, 1024, 128
        storage = torch.full((prefix + qdata.nbytes + gap + s_rel.nbytes + suffix,), 73, dtype=torch.uint8, device="cuda")
        resident_q = storage[prefix:prefix + qdata.nbytes].view(torch.int8).view_as(qdata)
        resident_s = storage[-suffix - s_rel.nbytes:-suffix].view(s_rel.dtype).view_as(s_rel)
        resident_q.copy_(qdata)
        resident_s.copy_(s_rel)
        resident = QuantizedTensor(resident_q, "AsymW4A8Int8Layout", dataclasses.replace(params, scale=resident_s))
        weight = resident.optimize_for_gemv(storage)
        assert weight.data_ptr() == resident_q.data_ptr()
        assert weight.params.mma_packed and weight.params.scale.numel() == 0
        assert weight._qdata.nbytes == qdata.nbytes + s_rel.nbytes
        assert weight.optimize_for_gemv(storage) is weight
        assert torch.all(storage[:prefix] == 73) and torch.all(storage[-suffix:] == 73)
        with pytest.raises(ValueError):
            weight.state_dict()
        saved = AsymW4A8Int8Layout.state_dict_tensors(qdata, params)
        assert saved[""] is qdata and saved["_s_rel"] is s_rel

        reference = QuantizedTensor(qdata, "AsymW4A8Int8Layout", params)
        for m in (1, 8, 9, 33, 512):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            got = torch.nn.functional.linear(x, weight)
            ref = torch.nn.functional.linear(x, reference)
            torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=1e-2)
        assert torch.equal(weight.dequantize(), reference.dequantize())

        odd = AsymW4A8Int8Layout.Params(
            scale=s_rel[:4088], s_channel=s_channel[:4088], codebook=cb,
            orig_dtype=torch.bfloat16, orig_shape=(4088, k),
        )
        odd_weight = QuantizedTensor(qdata[:4088], "AsymW4A8Int8Layout", odd)
        assert odd_weight.optimize_for_gemv(storage) is odd_weight

    @pytest.mark.parametrize("bits", [3, 4])
    def test_repack_decodes_through_the_weights_own_codebook(self, bits, seed):
        # A file's own (e.g. GPTQ) table must take the packed path and the stream must
        # decode through it, not the frozen one; eager unpack reads the same codebook.
        n, k = 272, 1280
        qdata, s_rel, s_channel, cb, _ = _packed_weight(n, k, bits=bits)
        custom = (cb * torch.linspace(0.85, 1.0, cb.numel(), device="cuda")).contiguous()
        xs = {m: torch.randn(m, k, device="cuda", dtype=torch.bfloat16) for m in (1, 8, 9)}
        first = []
        weights = []
        for table in (cb, custom):
            params = AsymW4A8Int8Layout.Params(
                scale=s_rel, s_channel=s_channel, codebook=table,
                orig_dtype=torch.bfloat16, orig_shape=(n, k),
            )
            storage = torch.empty(qdata.nbytes + s_rel.nbytes + table.nbytes, dtype=torch.uint8, device="cuda")
            resident_q = storage[:qdata.nbytes].view(torch.int8).view_as(qdata)
            resident_s = storage[qdata.nbytes:qdata.nbytes + s_rel.nbytes].view(s_rel.dtype).view_as(s_rel)
            resident_cb = storage[-table.nbytes:].view(table.dtype).view_as(table)
            resident_q.copy_(qdata)
            resident_s.copy_(s_rel)
            resident_cb.copy_(table)
            resident = QuantizedTensor(resident_q, "AsymW4A8Int8Layout",
                                       dataclasses.replace(params, scale=resident_s, codebook=resident_cb))
            weight = resident.optimize_for_gemv(storage)
            assert weight.params.mma_packed and tuple(weight.params.decode_lut.shape) == (256, table.numel())
            assert weight.params.codebook is resident_cb
            weights.append(weight)
            reference = QuantizedTensor(qdata, "AsymW4A8Int8Layout", params)
            for m, x in xs.items():
                got = torch.nn.functional.linear(x, weight)
                ref = torch.nn.functional.linear(x, reference)
                torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=1e-2)
                if m == 1:
                    first.append(got)
            assert torch.equal(weight.dequantize(), reference.dequantize())
        assert not torch.equal(first[0], first[1])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = torch.nn.functional.linear(xs[1], weights[0])
        original_codebook = cb.clone()
        weights[0].copy_(weights[1])
        graph.replay()
        assert torch.equal(output, first[1])
        assert torch.equal(cb, original_codebook)

    @pytest.mark.parametrize(("bits", "levels"), [(4, 8), (3, 16), (5, 16), (6, 8)])
    def test_repack_leaves_a_codebook_of_the_wrong_width_alone(self, bits, levels, seed):
        # The codebook length is checked against the code width before the in-place pack:
        # a mismatched weight stays canonical instead of being rewritten and then rejected.
        n, k = 272, 1280
        qdata, s_rel, s_channel, _, _ = _packed_weight(n, k, bits=bits)
        storage = torch.empty(qdata.nbytes + s_rel.nbytes, dtype=torch.uint8, device="cuda")
        resident_q = storage[:qdata.nbytes].view(torch.int8).view_as(qdata)
        resident_s = storage[qdata.nbytes:].view(s_rel.dtype).view_as(s_rel)
        resident_q.copy_(qdata)
        resident_s.copy_(s_rel)
        before = storage.clone()
        params = AsymW4A8Int8Layout.Params(
            scale=resident_s, s_channel=s_channel, codebook=default_w4a8_codebook(levels).cuda(),
            orig_dtype=torch.bfloat16, orig_shape=(n, k),
        )
        weight = QuantizedTensor(resident_q, "AsymW4A8Int8Layout", params)
        assert weight.optimize_for_gemv(storage) is weight
        assert torch.equal(storage, before)

    def test_copy_rebinds_the_shared_decode_table(self):
        # equal codebooks share one cached decode table, so copy_ must not write through it
        shared, other = torch.zeros(256, 16, dtype=torch.int8), torch.ones(256, 16, dtype=torch.int8)
        dst, src = (AsymW4A8Int8Layout.Params(
            scale=torch.empty(0), s_channel=torch.ones(16), codebook=default_w4a8_codebook(16),
            orig_dtype=torch.bfloat16, orig_shape=(16, 256), mma_packed=True, decode_lut=lut,
        ) for lut in (shared, other))
        dst.copy_from(src)
        assert dst.decode_lut is other and not shared.any()
        dst.copy_from(dst)
        assert dst.decode_lut is other

    @pytest.mark.parametrize(("n", "k"), [(16, 256), (272, 1280), (17408, 5120), (5120, 17408)])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_inplace_pack_roundtrip_and_stream_order(self, n, k, bits, seed):
        # Full-range codes/scales exercise every bit, including W6's high plane.
        # Cover asymmetric projection shapes and a single slab. Independent
        # streams must not share scratch or overwrite adjacent gathered tensors.
        q = torch.randint(-128, 128, (n, k * bits // 8), device="cuda", dtype=torch.int8)
        scales = torch.randint(0, 256, (n, k // 16), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        params = AsymW4A8Int8Layout.Params(
            scale=scales, s_channel=torch.ones(n, device="cuda"),
            codebook=default_w4a8_codebook(16 if bits == 4 else 8) if bits in (3, 4) else None,
            orig_dtype=torch.bfloat16, orig_shape=(n, k),
        )
        streams, results = [torch.cuda.Stream(), torch.cuda.Stream()], []
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                storage = torch.full((64 + q.nbytes + 1024 + scales.nbytes + 128,), 73, device="cuda", dtype=torch.uint8)
                resident_q = storage[64:64 + q.nbytes].view(q.dtype).view_as(q)
                resident_s = storage[-128 - scales.nbytes:-128].view(scales.dtype).view_as(scales)
                resident_q.copy_(q)
                resident_s.copy_(scales)
                weight = QuantizedTensor(resident_q, "AsymW4A8Int8Layout", dataclasses.replace(params, scale=resident_s))
                if not results:
                    torch.cuda.reset_peak_memory_stats()
                    allocated = torch.cuda.memory_allocated()
                packed = weight.optimize_for_gemv(storage)
                if not results:
                    # No full-weight temporary: saved scales plus the bottom 2 * bits slabs.
                    assert torch.cuda.max_memory_allocated() - allocated <= scales.nbytes + 4 * k * bits * bits + 1024
                results.append((storage, packed))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for storage, packed in results:
            assert packed.data_ptr() == storage.data_ptr() + 64
            unpacked_q, unpacked_scales = unpack_w4a8_mma_weight(packed._qdata, n, k)
            assert torch.equal(unpacked_q, q)
            assert torch.equal(unpacked_scales.view(torch.uint8), scales.view(torch.uint8))
            assert torch.all(storage[:64] == 73) and torch.all(storage[-128:] == 73)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="resident MMA relayout needs sm_80+",
)
class TestResidentRelayout:
    @pytest.mark.parametrize("gaps", [(0, 0), (64, 2048), (300000, 16)])
    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_segments_pack_in_place(self, bits, gaps, seed):
        k, rows = 512, (48, 16, 160)
        slab = 2 * k * bits
        q = [torch.randint(-128, 128, (n, k * bits // 8), device="cuda", dtype=torch.int8) for n in rows]
        s = [torch.randint(0, 256, (n, k // 16), device="cuda", dtype=torch.uint8) for n in rows]
        offsets, cursor = [], 0
        for n, gap in zip(rows, (0, *gaps), strict=True):
            cursor += gap
            offsets.append(cursor)
            cursor += n * slab // 16
        records = sum(rows) * k * (2 * bits + 1) // 16
        storage = torch.full((64 + max(cursor, records) + 128,), 73, device="cuda", dtype=torch.uint8)
        qdata = []
        for offset, codes in zip(offsets, q, strict=True):
            qdata.append(storage[64 + offset:64 + offset + codes.nbytes].view(torch.int8).view_as(codes).copy_(codes))
        packed = cuda_backend.pack_w4a8_mma_weights_(storage, qdata, [t.view(torch.float8_e4m3fn) for t in s])
        assert packed.data_ptr() == storage.data_ptr() + 64 and packed.numel() == records
        unpacked_q, unpacked_s = unpack_w4a8_mma_weight(packed, sum(rows), k)
        assert torch.equal(unpacked_q, torch.cat(q))
        assert torch.equal(unpacked_s.view(torch.uint8), torch.cat(s))
        assert torch.all(storage[:64] == 73) and torch.all(storage[-128:] == 73)

    @pytest.mark.parametrize("bits", [3, 4, 5, 6])
    def test_relayout_group_roundtrip(self, bits, seed):
        k, rows = 1024, (64, 256, 48)
        buf, span, members, refs = _resident_group([(n, k, bits) for n in rows])
        head = span[:256].clone()
        xs = [torch.randn(m, k, device="cuda", dtype=torch.bfloat16) for m in (1, 8, 9)]
        expected = [[torch.nn.functional.linear(x, ref) for ref in refs] for x in xs]
        start = members[0]._qdata.data_ptr()
        scale_bytes = sum(ref._params.scale.nbytes for ref in refs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        combined, views = ck.try_relayout_weights(tuple(members), span)
        assert torch.cuda.max_memory_allocated() - allocated <= scale_bytes + 3 * 4 * k * bits * bits + (64 << 10)

        assert combined._qdata.data_ptr() == start and combined.shape == (sum(rows), k)
        assert combined.params.mma_packed and len(views) == len(refs)
        for t in (combined._qdata, combined.params.s_channel, combined.params.codebook):
            if t is not None:
                assert span.data_ptr() <= t.data_ptr() and t.data_ptr() + t.nbytes <= span.data_ptr() + span.nbytes
        assert torch.equal(span[:256], head)
        assert torch.all(buf[:64] == 73) and torch.all(buf[-128:] == 73)
        q, s = unpack_w4a8_mma_weight(combined._qdata, sum(rows), k)
        assert torch.equal(q, torch.cat([ref._qdata for ref in refs]))
        assert torch.equal(s.view(torch.uint8), torch.cat([ref._params.scale for ref in refs]).view(torch.uint8))
        assert torch.equal(combined.params.s_channel, torch.cat([ref._params.s_channel for ref in refs]))
        if bits in (3, 4):
            assert torch.equal(combined.params.codebook.cpu(), refs[0]._params.codebook.cpu())
        else:
            assert combined.params.codebook is None
        row = 0
        for view, ref in zip(views, refs, strict=True):
            n = ref.shape[0]
            assert view.shape == ref.shape and view.params.codebook is combined.params.codebook
            assert view._qdata.data_ptr() == start + row * k * (2 * bits + 1) // 16
            q, s = unpack_w4a8_mma_weight(view._qdata, n, k)
            assert torch.equal(q, ref._qdata)
            assert torch.equal(s.view(torch.uint8), ref._params.scale.view(torch.uint8))
            assert torch.equal(view.params.s_channel, ref._params.s_channel)
            assert torch.equal(view.dequantize(), ref.dequantize())
            row += n

        for x, refs_out in zip(xs, expected, strict=True):
            got_combined = torch.nn.functional.linear(x, combined)
            row = 0
            for view, ref_out in zip(views, refs_out, strict=True):
                got = torch.nn.functional.linear(x, view)
                torch.testing.assert_close(got.float(), ref_out.float(), atol=2e-2, rtol=1e-2)
                torch.testing.assert_close(got_combined[:, row:row + got.shape[1]].float(), got.float(), atol=2e-2, rtol=1e-2)
                row += got.shape[1]

        x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)

        def decode():
            return [torch.nn.functional.linear(x, w) for w in (combined, *views)]

        decode()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = decode()
        for _ in range(3):
            x.copy_(torch.randn_like(x))
            graph.replay()
            for got, ref in zip(outputs, decode(), strict=True):
                assert torch.equal(got, ref)

    def test_relayout_rejects_without_writing(self, seed):
        k = 512
        buf, span, members, _ = _resident_group([(64, k, 4), (32, k, 4), (32, k, 6), (32, 256, 4)])
        a, b, w6, narrow = members
        before = buf.clone()
        p = b.params
        odd = QuantizedTensor(b._qdata[:24], "AsymW4A8Int8Layout", dataclasses.replace(
            p, scale=p.scale[:24], s_channel=p.s_channel[:24], orig_shape=(24, k)))
        other_codebook = QuantizedTensor(b._qdata, "AsymW4A8Int8Layout", dataclasses.replace(p, codebook=p.codebook * 1.01))
        packed = QuantizedTensor(b._qdata, "AsymW4A8Int8Layout", dataclasses.replace(
            p, scale=p.scale.new_empty(0), mma_packed=True))
        transposed = b.t()
        for group in ((a, w6), (w6, a), (a, narrow), (a, odd), (a, other_codebook), (a, packed),
                      (a, transposed), (a, b._qdata), ()):
            assert ck.try_relayout_weights(group, span) is NotImplemented
        offset = a._qdata.data_ptr() - span.data_ptr()
        assert ck.try_relayout_weights((a,), span[offset:offset + a._qdata.nbytes]) is NotImplemented
        with pytest.raises(ValueError):
            ck.try_relayout_weights((b, a), span)
        with pytest.raises(ValueError):
            ck.try_relayout_weights((a, b), span[:offset + a._qdata.nbytes])
        torch.cuda.synchronize()
        assert torch.equal(buf, before)


@pytest.mark.parametrize("act", ["rms_norm", "swiglu", "situ"])
@pytest.mark.parametrize("bits", [3, 4, 5, 6])
def test_prefill_fused_activation_matches_eager(act, bits, seed):
    """M >= 512 quantizes with the 64-lane ConvRot kernel, which fuses the activation."""
    m, n, k = 600, 512, 4096
    qdata, s_rel, s_channel, cb, _ = _packed_weight(n, k, seed=1, bits=bits)
    x = torch.randn(m, k * (1 if act == "rms_norm" else 2), device="cuda", dtype=torch.bfloat16) * 3.0
    w = torch.randn(k, device="cuda", dtype=torch.bfloat16)
    if act == "rms_norm":
        activated = torch.nn.functional.rms_norm(x, (k,), weight=w, eps=1e-6)
    elif act == "swiglu":
        activated = torch.nn.functional.silu(x[:, :k]) * x[:, k:]
    else:
        hidden, gate = x.chunk(2, dim=-1)
        activated = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(hidden / 25.0))
    eager = ck.w4a8_int8_linear(activated, qdata, s_rel, s_channel, codebook=cb)
    fused = ck.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb,
                                input_act=act, input_act_weight=w, input_act_eps=1e-6)
    # the kernel evaluates the activation in fp32, eager rounds it to bf16 first
    assert ((fused.float() - eager.float()).norm() / eager.float().norm()).item() < 0.03


@pytest.mark.parametrize("m", [1, 9])
def test_canonical_residual_matches_addcmul(m, seed):
    # the canonical layout's decode GEMV and prefill routes apply the residual after the linear
    n, k = 4096, 4096
    qdata, s_rel, s_channel, cb, _ = _packed_weight(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    scale = torch.rand(n, device="cuda", dtype=torch.bfloat16) + 0.5
    linear = ck.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb)
    got = ck.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb,
                                        residual=residual, residual_scale=scale)
    assert torch.equal(got, torch.addcmul(residual, linear, scale))
