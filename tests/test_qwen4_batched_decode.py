# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from comfy_kitchen import kv_int8_dequantize, kv_int8_quantize
from comfy_kitchen.backends.nvrtc import qsa_sparse_kernels as sparse
from comfy_kitchen.backends.nvrtc import qwen4_decode_glue_kernels as glue
from comfy_kitchen.backends.nvrtc import w8a8_g32_dense_kernels as dense
from comfy_kitchen.backends.nvrtc.nvfp4_moe_kernels import quant_act_k128_i8_cpu
from comfy_kitchen.backends.nvrtc.runtime import static_audit_nvrtc_source


@pytest.mark.parametrize("m", [1, 4, 5, 6, 7, 8, 12, 16])
def test_g32_integer_group_reference(m):
    torch.manual_seed(m)
    x = torch.randn(m, 33, 32) * torch.linspace(0, 2, 33)[None, :, None]
    packed, scales = dense.quant_act_g32_i8_cpu(x.flatten(1))
    weights = tuple(
        torch.randn(n, 33, 32) * torch.linspace(0.2, 0.01, 33)[None, :, None] for n in (9, 3, 7)
    )
    quant = [dense.quantize_weights_g32_i8(w.flatten(1)) for w in weights]
    qw, amax, _ = zip(*quant, strict=True)
    biases = tuple(torch.randn(w.shape[0]) for w in weights)
    outputs = dense.w8a8_g32_dp4a_dense_prequant_multi_cpu(
        packed, scales, qw, amax, biases, torch.float32
    )
    x_int = packed.view(torch.int8).int().view_as(x)
    for y, w, ws, bias in zip(outputs, qw, amax, biases, strict=True):
        expected = bias.expand(m, -1).clone()
        for g in range(33):
            dots = x_int[:, g] @ w.int()[:, g * 32 : (g + 1) * 32].T
            expected += dots.float() * (scales[:, g : g + 1] * ws[:, g].float())
        assert (y - expected).abs().max() < 1e-4
        direct = dense.w8a8_g32_dp4a_dense_cpu(x.flatten(1), w, ws, bias)
        torch.testing.assert_close(direct, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("m", [6, 8, 16])
def test_wide_hc_and_routing(m):
    torch.manual_seed(m)
    x = torch.randn(m, 4, 2048, dtype=torch.bfloat16)
    norm = torch.randn(4, 2048) * 0.03
    down = (torch.randn(260, 8192) * 0.01).bfloat16()
    up = (torch.randn(8192, 256) * 0.01).bfloat16()
    mixed, inject = glue.qwen4_hc_pre_mix_bf16_cpu(x, norm, down, up)
    xn = torch.nn.functional.rms_norm(x.float(), (2048,), eps=1e-6).mul(norm + 1).bfloat16()
    low, inj = (xn.flatten(1).float() @ down.float().T / 4).split((256, 4), -1)
    gate = (torch.nn.functional.silu(low).bfloat16().float() @ up.float().T).bfloat16().view_as(x)
    expected = (xn.float() * gate.float().sigmoid()).mean(1).bfloat16()
    torch.testing.assert_close(mixed, expected)
    torch.testing.assert_close(inject, inj)
    result = glue.qwen4_hc_post_combine_bf16_cpu(x, mixed, inject)
    torch.testing.assert_close(
        result,
        (
            x.float() + mixed[:, None].float() * (2 * inj.sigmoid()).bfloat16()[:, :, None]
        ).bfloat16(),
    )

    routes = torch.randperm(m * 8, dtype=torch.int32) // 8
    packed = quant_act_k128_i8_cpu(mixed)
    gathered = glue.qwen4_moe_gather_k128_cpu(*packed, routes)
    duplicated = quant_act_k128_i8_cpu(mixed.index_select(0, routes))
    for before, after, ref in zip(packed, gathered, duplicated, strict=True):
        assert before.numel() * 8 == ref.numel()
        assert torch.equal(after, ref)


def test_small_row_launch_geometry(monkeypatch):
    # Exercise the CUDA wrappers with CPU storage and a recording launcher.
    rt = Mock()
    for mod, name in (
        (glue, "_get_qwen4_decode_glue_runtime"),
        (dense, "_get_w8a8_g32_dense_runtime"),
    ):
        monkeypatch.setattr(mod, name, lambda dev: rt)
        monkeypatch.setattr(mod, "assert_same_cuda_device", lambda *args: torch.device("cpu"))
        monkeypatch.setattr(mod, "_cuda_stream_scope", lambda *args: nullcontext(0))
    for m in range(2, 17):
        x = torch.empty(m, 2048, dtype=torch.bfloat16)
        w = torch.empty(8, 2048, dtype=torch.int8)
        ws = torch.empty(8, 64, dtype=torch.float16)
        packed, scales = torch.empty(m, 512, dtype=torch.int32), torch.empty(m, 64)
        dense.w8a8_g32_dp4a_dense_cuda(x, w, ws, x_i8x4=packed, x_sc=scales)
        dense.w8a8_g32_dp4a_dense_prequant_multi_cuda(packed, scales, (w, w), (ws, ws))
        for n in (256, 2048):
            glue.qwen4_bf16_linear_smallm_cuda(x, x.new_empty((n, 2048)))
        assert rt.launch.call_count == 4
        for call in rt.launch.call_args_list:
            name, grid = call.args[:2]
            assert "smallm" in name
            tiles = grid[1]
            sizes = [(i + 1) * m // tiles - i * m // tiles for i in range(tiles)]
            assert min(sizes) >= 2 and max(sizes) <= 5 and sum(sizes) == m
        rt.reset_mock()
        glue.qwen4_hc_pre_mix_bf16_cuda(
            x.new_empty((m, 4, 2048)),
            x.new_empty(2048),
            x.new_empty((256, 8192)),
            x.new_empty((8192, 256)),
        )
        assert rt.launch.call_count == 2
        assert all("splitc" in c.args[0] for c in rt.launch.call_args_list)
        rt.reset_mock()


@pytest.mark.parametrize("length", [512, 2047, 2049, 4096, 4099])
def test_sparse_dense_mask_parity(length):
    torch.manual_seed(length)
    q = torch.randn(1, 4, 1, 32)
    k, v = torch.randn(2, 1, 2, length, 32)
    iq = torch.randn(1, 4, 16)
    pools = torch.randn(1, length // 4, 16)
    scores = ((iq[0] @ pools[0].T).relu().sum(0) / 4).tolist()
    pages = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:512]
    mask = torch.zeros(length, dtype=torch.bool)
    for page in pages:
        mask[page * 4 : page * 4 + 4] = True
    mask[len(scores) * 4 :] = True
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask[None], enable_gqa=True
    )
    out = sparse.qsa_sparse_decode_cpu(q, k, v, iq, pools, torch.tensor([length]), 4, 2048)
    torch.testing.assert_close(out, expected.reshape_as(out), atol=1e-5, rtol=1e-5)


def test_sparse_page_ties_and_mixed_lengths():
    assert static_audit_nvrtc_source(sparse.QSA_SPARSE_SRC)["clean"]
    scores = torch.tensor([[1, 5, 5, 5, 7, 1], [0, 0, 1, 2, 9, 8]], dtype=torch.float32)
    ids = sparse.qsa_select_cpu(scores, torch.tensor([24, 9]), 4, 3)
    assert ids.tolist() == [[1, 2, 4], [0, 1, -1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("quantized", [False, True])
def test_sparse_graph_replay(quantized):
    torch.manual_seed(91)
    b = 16
    args = [
        torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
        for shape in [
            (b, 4, 1, 256),
            (b, 2, 4096, 256),
            (b, 2, 4096, 256),
            (b, 4, 128),
            (b, 1025 if quantized else 1024, 128),
        ]
    ]
    extras = {
        "page_table": torch.stack(
            [torch.randperm(64, device="cuda", dtype=torch.int32) for _ in range(b)]
        ),
        "page_size": 64,
    }
    if quantized:
        for i, name in enumerate(("k", "v"), start=1):
            extras[name + "_sink"] = args[i][:, :, :5].contiguous()
            extras[name + "_scale"] = torch.full(args[i].shape[:-1], 1 / 32, device="cuda")
            args[i] = (args[i] * 32).round().clamp(-127, 127).to(torch.int8)
    lengths = torch.full((b,), 512, dtype=torch.int32, device="cuda")
    sparse.qsa_sparse_decode_cuda(*args, lengths, 4, 2048, **extras)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = sparse.qsa_sparse_decode_cuda(*args, lengths, 4, 2048, **extras)
    for step in (0, 1):
        lengths.copy_(torch.tensor([512, 2047, 2049, 4096] * 4, device="cuda").roll(step))
        graph.replay()
        cpu_extras = {
            name: value.cpu() if torch.is_tensor(value) else value for name, value in extras.items()
        }
        ref = sparse.qsa_sparse_decode_cpu(
            *(t.cpu() for t in args), lengths.cpu(), 4, 2048, **cpu_extras
        )
        torch.testing.assert_close(result.cpu(), ref, atol=0.002, rtol=0.01)


@pytest.mark.parametrize("quantized", [False, True])
def test_sparse_physical_page_table(quantized):
    torch.manual_seed(12)
    b, size, pages = 4, 8, 9
    q = torch.randn(b, 4, 1, 32)
    k, v = torch.randn(2, b, 2, pages * size, 32)
    extras = {}
    prefix = 5 if quantized else 0
    if quantized:
        extras["k_sink"], extras["v_sink"] = torch.randn(2, b, 2, prefix, 32)
        extras["k_scale"], extras["v_scale"] = torch.rand(2, b, 2, pages * size) * 0.01
        k, v = (x.mul(30).round().clamp(-127, 127).to(torch.int8) for x in (k, v))
    table = torch.stack([torch.randperm(pages) for _ in range(b)]).int()
    iq = torch.randn(b, 4, 16)
    pool = torch.randn(b, (pages * size + prefix) // 4, 16)
    lengths = torch.tensor([2, 13, 54, 72 + prefix])
    ref = sparse.qsa_sparse_decode_cpu(q, k, v, iq, pool, lengths, 4, 32, **extras)

    def place(x):
        y = torch.empty_like(x)
        for slot in range(b):
            for i, dest in enumerate(table[slot].tolist()):
                y[slot, :, dest * size : (dest + 1) * size] = x[slot, :, i * size : (i + 1) * size]
        return y

    if quantized:
        extras["k_scale"], extras["v_scale"] = place(extras["k_scale"]), place(extras["v_scale"])
    result = sparse.qsa_sparse_decode_cpu(
        q, place(k), place(v), iq, pool, lengths, 4, 32, page_table=table, page_size=size, **extras
    )
    torch.testing.assert_close(result, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel parity requires CUDA")
@pytest.mark.parametrize("m", [6, 7, 8, 12, 16])
def test_wide_cuda_projections_and_mix(m):
    torch.manual_seed(m)
    x = torch.randn(m, 2048, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda")
    router = glue.qwen4_bf16_linear_smallm_cuda(x, w)
    assert torch.equal(
        router, torch.cat([glue.qwen4_bf16_linear_smallm_cuda(row[None], w) for row in x])
    )
    weights, scales = [], []
    for n in (256, 128, 64):
        quant, scale, _ = dense.quantize_weights_g32_i8(w[:n].float().cpu() * 0.02)
        weights.append(quant.cuda())
        scales.append(scale.cuda())
    packed, xs = dense.quant_act_g32_i8_cuda(x)
    multi = dense.w8a8_g32_dp4a_dense_prequant_multi_cuda(
        packed, xs, weights, scales, out_dtype=torch.float32
    )
    for actual, weight, scale in zip(multi, weights, scales, strict=True):
        expected = dense.w8a8_g32_dp4a_dense_prequant_cpu(
            packed.cpu(), xs.cpu(), weight.cpu(), scale.cpu(), out_dtype=torch.float32
        )
        assert (actual.cpu() - expected).abs().max() < 1e-4
        assert torch.equal(
            actual, dense.w8a8_g32_dp4a_dense_cuda(x, weight, scale, out_dtype=torch.float32)
        )
    hc = torch.randn(m, 4, 2048, dtype=torch.bfloat16, device="cuda")
    args = (
        x[0],
        torch.randn(260, 8192, device=x.device, dtype=x.dtype) * 0.01,
        torch.randn(8192, 256, device=x.device, dtype=x.dtype) * 0.01,
    )
    mix, inject = glue.qwen4_hc_pre_mix_bf16_cuda(hc, *args)
    for i in range(m):
        row, inj = glue.qwen4_hc_pre_mix_bf16_cuda(hc[i : i + 1], *args)
        assert torch.equal(row[0], mix[i])
        assert torch.equal(inj[0], inject[i])
    codes, scales = quant_act_k128_i8_cpu(x.cpu())
    routes = torch.randperm(m * 8, dtype=torch.int32) // 8
    actual = glue.qwen4_moe_gather_k128_cuda(codes.cuda(), scales.cuda(), routes.cuda())
    for y, ref in zip(actual, quant_act_k128_i8_cpu(x.cpu()[routes]), strict=True):
        assert torch.equal(y.cpu(), ref)


def test_group64_kv_roundtrip():
    rows = torch.zeros(2, 3, 128)
    rows[:, 1, 0:4] = torch.tensor([float("inf"), float("-inf"), float("nan"), 65504])
    rows[:, 1, 64:] = torch.arange(64) * 0.25
    q, scales = kv_int8_quantize(rows)
    assert scales.shape == (2, 3, 2) and scales.dtype == torch.float16
    assert q.dtype == torch.int8 and q[0, 1, :4].tolist() == [127, -127, 0, 127]
    out = kv_int8_dequantize(q, scales, out_dtype=torch.float16)
    assert out.isfinite().all() and out[:, 0].count_nonzero() == 0
    torch.testing.assert_close(out[:, 1, 64:].float(), rows[:, 1, 64:], atol=0.07, rtol=0)
