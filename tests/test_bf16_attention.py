# SPDX-License-Identifier: Apache-2.0
"""Exact BF16 attention (HIP, gfx11 WMMA) for 128- and 256-wide heads against FP32."""

import pytest
import torch

import comfy_kitchen as ck

_READY = torch.cuda.is_available() and ck.bf16_attention_is_available()
requires_kernel = pytest.mark.skipif(
    not _READY, reason="requires the HIP extension on a gfx11 (RDNA3/3.5) device")

head_dims = pytest.mark.parametrize("D", ck.BF16_ATTENTION_HEAD_DIMS)


def _reference(q, k, v, scale=None):
    """FP32 softmax attention with repeat_interleave GQA, [B, H, Lq, D]."""
    group = q.shape[1] // k.shape[1]
    k = k.float().repeat_interleave(group, dim=1)
    v = v.float().repeat_interleave(group, dim=1)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    p = torch.softmax(q.float() @ k.transpose(-1, -2) * scale, dim=-1)
    return p @ v


def _rel_l2(actual, expected):
    return (torch.linalg.vector_norm(actual.float() - expected)
            / torch.linalg.vector_norm(expected)).item()


def _randn(*shape, scale=1.0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, generator=g, device="cuda") * scale).to(torch.bfloat16)


def _check(out, q, k, v, scale=None):
    ref = _reference(q, k, v, scale)
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    # bf16 output and bf16 probabilities: SDPA's own error against FP32 is ~2e-3 here.
    assert _rel_l2(out, ref) < 4e-3
    assert (out.float() - ref).abs().max().item() < 4e-2


def test_availability_is_bool():
    assert isinstance(ck.bf16_attention_is_available(), bool)
    assert ck.bf16_attention_is_available(torch.device("cpu")) is False


def test_head_dims():
    assert tuple(ck.BF16_ATTENTION_HEAD_DIMS) == (128, 256)


@requires_kernel
@head_dims
@pytest.mark.parametrize(("batch", "heads", "kv_heads", "q_len", "kv_len"), [
    (1, 2, 2, 1, 1),
    (1, 2, 2, 7, 7),
    (1, 3, 3, 64, 64),
    (1, 2, 2, 65, 33),
    (1, 2, 2, 129, 47),      # a 128-query block plus one row
    (2, 4, 4, 100, 300),
    (1, 6, 2, 257, 129),     # GQA, ragged tiles on both sides
    (2, 9, 3, 517, 223),     # head skew wraps across batches and a partial fifth block
    (1, 8, 1, 77, 1000),     # MQA, cross-attention shape
    (1, 18, 18, 1088, 1088),
])
def test_matches_fp32_reference(D, batch, heads, kv_heads, q_len, kv_len):
    q = _randn(batch, heads, q_len, D, scale=1.5, seed=1)
    k = _randn(batch, kv_heads, kv_len, D, scale=1.5, seed=2)
    v = _randn(batch, kv_heads, kv_len, D, seed=3)
    _check(ck.bf16_attention(q, k, v), q, k, v)


@requires_kernel
@pytest.mark.parametrize("length", [7800, 24576])
def test_long_token_major_kv_matches_packed(length):
    q = _randn(1, 2, 8192, 128, seed=3)
    kv = _randn(1, length, 8, 128, seed=4)
    k, v = (kv[:, :, i:i+2].transpose(1, 2) for i in (0, 2))
    expected = ck.bf16_attention(q, k.contiguous(), v.contiguous())
    out = torch.empty_like(expected.transpose(1, 2))
    assert torch.equal(ck.bf16_attention(q, k, v, out=out), expected)


@requires_kernel
def test_gqa_value_from_a_wide_projection_matches_packed():
    """Head-major K beside a GQA V read out of a wide fused projection: the long-key
    case the wrapper packs V for (each V head serves several query heads)."""
    from comfy_kitchen.backends import hip

    length, heads, kv_heads = 12288, 4, 1
    q = _randn(1, heads, length, 128, seed=5)
    k = _randn(1, kv_heads, length, 128, seed=6)
    v = _randn(1, length, 36, 128, seed=7)[:, :, 30:30 + kv_heads].transpose(1, 2)
    assert v.stride(2) >= 4096
    packed = []
    real = hip._pack_bf16_heads
    try:
        hip._pack_bf16_heads = lambda t: packed.append(t.shape) or real(t)
        out = ck.bf16_attention(q, k, v)
    finally:
        hip._pack_bf16_heads = real
    if hip._gfx_arch(q.device) == "gfx1151":
        assert packed == [v.shape]
    assert torch.equal(out, ck.bf16_attention(q, k, v.contiguous()))


@requires_kernel
def test_pack_heads_partial_group_and_fused_pitch():
    from comfy_kitchen.backends import hip

    src = _randn(1, 73, 3, 19, 128)[:, :, 2].transpose(1, 2)
    packed = hip._pack_bf16_heads(src)
    assert packed.is_contiguous() and torch.equal(packed, src)
    with pytest.raises(RuntimeError, match="contiguous"):
        hip._C.pack_bf16_heads(hip._dl(src), hip._dl(src), hip._stream(src))


@requires_kernel
@head_dims
def test_output_is_token_major_view(D):
    q = _randn(2, 3, 50, D, seed=4)
    k = _randn(2, 3, 70, D, seed=5)
    v = _randn(2, 3, 70, D, seed=6)
    out = ck.bf16_attention(q, k, v)
    assert out.shape == (2, 3, 50, D)
    assert out.transpose(1, 2).is_contiguous()


@requires_kernel
@head_dims
def test_strided_fused_projection_in_place(D):
    """q/k/v as views of one [B, L, 3*H*D] projection: read in place, same answer."""
    batch, heads, length = 1, 4, 300
    qkv = _randn(batch, length, 3 * heads * D, seed=7)
    q, k, v = qkv.view(batch, length, 3, heads, D).permute(2, 0, 3, 1, 4)
    out = ck.bf16_attention(q, k, v)
    _check(out, q, k, v)
    torch.testing.assert_close(out, ck.bf16_attention(q.contiguous(), k.contiguous(),
                                                      v.contiguous()), rtol=0, atol=0)


@requires_kernel
@head_dims
def test_packed_value_projection_in_place(D):
    """L-major q/k beside v as the transpose of its packed [B, L, H*D] projection."""
    batch, heads, length = 2, 3, 200
    q = _randn(batch, heads, length, D, seed=23)
    k = _randn(batch, heads, length, D, seed=24)
    v = _randn(batch, length, heads * D, seed=25).view(batch, length, heads, D).transpose(1, 2)
    out = ck.bf16_attention(q, k, v)
    _check(out, q, k, v)
    torch.testing.assert_close(out, ck.bf16_attention(q, k, v.contiguous()), rtol=0, atol=0)


@requires_kernel
@head_dims
def test_misaligned_operand_is_copied(D):
    base = _randn(1, 2, 40 * D + 4, seed=8)
    q = base[..., 4:].view(1, 2, 40, D)          # 8-byte offset: not 16-byte aligned
    k = _randn(1, 2, 40, D, seed=9)
    v = _randn(1, 2, 40, D, seed=10)
    _check(ck.bf16_attention(q, k, v), q, k, v)


@requires_kernel
@head_dims
def test_key_prefix_crop_and_custom_scale(D):
    q = _randn(1, 2, 96, D, seed=11)
    k_full = _randn(1, 2, 128, D, seed=12)
    v_full = _randn(1, 2, 128, D, seed=13)
    k, v = k_full[..., :90, :], v_full[..., :90, :]
    _check(ck.bf16_attention(q, k, v, scale=0.03), q, k, v, scale=0.03)


@requires_kernel
@head_dims
def test_large_logits_stay_finite(D):
    q = _randn(1, 2, 128, D, scale=8.0, seed=14)
    k = _randn(1, 2, 160, D, scale=8.0, seed=15)
    v = _randn(1, 2, 160, D, seed=16)
    out = ck.bf16_attention(q, k, v)
    assert torch.isfinite(out).all()
    _check(out, q, k, v)


@requires_kernel
def test_batch_beyond_one_grid():
    """batch * heads past the 65535 grid rows goes out in slices: every slice is written."""
    D, batch, heads, length = 128, 4100, 16, 3
    q = _randn(batch, heads, length, D, seed=26)
    k = _randn(batch, heads, length, D, seed=27)
    v = _randn(batch, heads, length, D, seed=28)
    _check(ck.bf16_attention(q, k, v), q, k, v)


@requires_kernel
@head_dims
@pytest.mark.parametrize("dynamic", [False, True])
def test_compiles_without_graph_break(D, dynamic):
    q = _randn(1, 2, 80, D, seed=17)
    k = _randn(1, 2, 80, D, seed=18)
    v = _randn(1, 2, 80, D, seed=19)

    def fn(q, k, v):
        out = ck.bf16_attention(q * 1.0, k, v)
        return out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1) + 0

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic)
    torch.testing.assert_close(compiled(q, k, v), fn(q, k, v), rtol=0, atol=0)


@requires_kernel
@pytest.mark.parametrize("bad", ["dtype", "head_dim", "mixed_dims", "heads", "scale",
                                 "empty_keys"])
def test_rejects_unsupported_inputs(bad):
    D = 256
    q = _randn(1, 4, 16, D, seed=20)
    k = _randn(1, 4, 16, D, seed=21)
    v = _randn(1, 4, 16, D, seed=22)
    kwargs = {}
    if bad == "dtype":
        q = q.half()
    elif bad == "head_dim":
        q, k, v = q[..., :64], k[..., :64], v[..., :64]
    elif bad == "mixed_dims":
        q, k = q[..., :128], k[..., :128]
    elif bad == "heads":
        k, v = k[:, :3], v[:, :3]
    elif bad == "scale":
        kwargs["scale"] = -1.0
    elif bad == "empty_keys":
        k, v = k[..., :0, :], v[..., :0, :]
    with pytest.raises(ValueError):
        ck.bf16_attention(q, k, v, **kwargs)


@requires_kernel
@head_dims
def test_out_buffer_written_in_place(D):
    q, k, v = (_randn(1, 4, 96, D, seed=s) for s in (1, 2, 3))
    expected = ck.bf16_attention(q, k, v)
    out = torch.empty(1, 96, 4, D, device="cuda", dtype=torch.bfloat16)
    got = ck.bf16_attention(q, k, v, out=out)
    assert got.data_ptr() == out.data_ptr() and got.shape == expected.shape
    assert torch.equal(got, expected)


@requires_kernel
@head_dims
def test_out_token_slices_assemble_without_concatenation(D):
    """Segments of one sequence written into slices of the joint [B, N, H*D] output."""
    heads, n, split = 2, 160, 40
    q, k, v = (_randn(1, heads, n, D, seed=s) for s in (4, 5, 6))
    joint = torch.full((1, n, heads * D), float("nan"), device="cuda", dtype=torch.bfloat16)
    for start, end in ((0, split), (split, n)):
        view = joint[:, start:end].view(1, end - start, heads, D)
        ck.bf16_attention(q[:, :, start:end], k[:, :, :end], v[:, :, :end], out=view)
    for start, end in ((0, split), (split, n)):
        ref = ck.bf16_attention(q[:, :, start:end], k[:, :, :end], v[:, :, :end])
        assert torch.equal(joint[:, start:end], ref.transpose(1, 2).reshape(1, end - start, -1))


@requires_kernel
def test_out_buffer_the_kernel_cannot_address_is_copied_into():
    D = 128
    q, k, v = (_randn(1, 2, 64, D, seed=s) for s in (7, 8, 9))
    expected = ck.bf16_attention(q, k, v)
    flat = torch.zeros(64 * 2 * D + 1, device="cuda", dtype=torch.bfloat16)
    out = flat[1:].view(1, 64, 2, D)  # 2-byte offset: not 16-byte aligned
    got = ck.bf16_attention(q, k, v, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(got, expected) and flat[0].item() == 0


@requires_kernel
@pytest.mark.parametrize("bad", ["shape", "dtype"])
def test_out_buffer_is_validated(bad):
    q, k, v = (_randn(1, 2, 32, 128, seed=s) for s in (1, 2, 3))
    shape, dtype = (1, 32, 2, 128), torch.bfloat16
    if bad == "shape":
        shape = (1, 2, 32, 128)
    else:
        dtype = torch.float16
    with pytest.raises(ValueError):
        ck.bf16_attention(q, k, v, out=torch.empty(shape, device="cuda", dtype=dtype))


@requires_kernel
def test_out_buffer_compiles_without_graph_break():
    D, heads, n, split = 128, 2, 96, 32
    q, k, v = (_randn(1, heads, n, D, seed=s) for s in (11, 12, 13))

    def segments(q, k, v):
        joint = q.new_empty(1, n, heads * D)
        for start, end in ((0, split), (split, n)):
            ck.bf16_attention(q[:, :, start:end], k[:, :, :end], v[:, :, :end],
                              out=joint[:, start:end].view(1, end - start, heads, D))
        return joint

    torch._dynamo.reset()
    compiled = torch.compile(segments, fullgraph=True)
    assert torch.equal(compiled(q, k, v), segments(q, k, v))
