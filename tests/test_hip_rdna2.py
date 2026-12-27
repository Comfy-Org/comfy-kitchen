"""Correctness and numerical parity tests for the native RDNA2 (gfx1030-gfx1036) HIP backend.

All mathematical references use exact FP64/INT64 arithmetic so they never depend on
hipBLASLt / torch._int_mm (which lacks gfx1030 kernels on ROCm).
"""
import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8
from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation

DEV = "cuda"


def _rdna2_available() -> bool:
    if not registry.is_available("hip"):
        return False
    from comfy_kitchen.backends import hip as hip_backend

    return hip_backend._is_rdna2_dot()


pytestmark = pytest.mark.skipif(not _rdna2_available(), reason="requires RDNA2 HIP backend")


def _exact_int8_gemm_ref(a_i8, b_i8, sa, sb, bias, out_dtype):
    """Exact FP64 reference matching (acc * sa[row]) * sb[col] + bias."""
    acc = (a_i8.to(torch.float64) @ b_i8.to(torch.float64).t()).to(torch.float32)
    sb_row = sb.reshape(1, -1) if sb.numel() > 1 else sb.reshape(1, 1)
    y = (acc * sa.reshape(-1, 1)) * sb_row
    if bias is not None:
        y = y + bias.float().reshape(1, -1)
    return y.to(out_dtype)


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 16, 16),
        (1, 256, 512),
        (3, 137, 256),
        (7, 512, 1024),
        (8, 256, 2064),
        (9, 64, 64),
        (17, 137, 80),
        (63, 65, 128),
        (64, 512, 2064),
        (127, 129, 256),
        (128, 256, 4096),
        (257, 137, 1024),
        (512, 512, 4112),
        (1024, 1024, 4096),
    ],
)
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rdna2_int8_gemm_exact(m, n, k, per_channel, with_bias, out_dtype):
    from comfy_kitchen.backends import hip as hip_backend

    torch.manual_seed(m * 31 + n * 17 + k)
    a = torch.randint(-127, 128, (m, k), device=DEV, dtype=torch.int8)
    b = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    sa = (torch.rand(m, device=DEV, dtype=torch.float32) * 0.05 + 1e-3).contiguous()
    sb = (
        (torch.rand(n, device=DEV, dtype=torch.float32) * 0.05 + 1e-3).contiguous()
        if per_channel
        else torch.tensor([0.02], device=DEV, dtype=torch.float32)
    )
    bias = torch.randn(n, device=DEV, dtype=out_dtype) if with_bias else None

    out = torch.empty((m, n), device=DEV, dtype=out_dtype)
    hip_backend._C.int8_gemm(
        hip_backend._dl(a),
        hip_backend._dl(b),
        hip_backend._dl(out),
        hip_backend._dl(sa),
        hip_backend._dl(sb),
        1 if per_channel else 0,
        None if bias is None else hip_backend._dl(bias),
        m,
        n,
        k,
        DTYPE_TO_CODE[out_dtype],
        hip_backend._stream(a),
    )

    ref = _exact_int8_gemm_ref(a, b, sa, sb, bias, out_dtype)
    if out_dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("group_size", [16, 64, 256, 1024, 4096])
@pytest.mark.parametrize("m", [1, 17, 128])
def test_rdna2_int8_linear_convrot_group_sizes(group_size, m):
    torch.manual_seed(group_size + m)
    k = max(group_size, 256)
    n = 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    wq = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    ws = torch.rand(n, 1, device=DEV, dtype=torch.float32) * 0.02
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out = ck.int8_linear(
            x, wq, ws.reshape(-1), bias, torch.bfloat16,
            convrot=True, convrot_groupsize=group_size,
        )

    h = _build_hadamard(group_size, device=DEV, dtype=torch.float32)
    x_rot = _rotate_activation(x.float(), h, group_size).to(torch.bfloat16)
    abs_max = x_rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-10)
    xs = abs_max / 127.0
    xq = (x_rot.float() / xs).round().clamp(-127, 127).to(torch.int8)
    ref = _exact_int8_gemm_ref(xq, wq, xs.squeeze(-1), ws.reshape(-1), bias, torch.bfloat16)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.04 * max(scale, 1e-3)


@pytest.mark.parametrize(("m", "k"), [(1, 25600), (64, 16384), (128, 25600)])
def test_rdna2_int8_convrot_large_k_and_spill(m, k):
    """Covers Krea2 (K=16384) and Qwen3-VL-32B (K=25600 spill)."""
    torch.manual_seed(k + m)
    n = 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    wq = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    ws = torch.rand(n, device=DEV, dtype=torch.float32) * 0.01

    with ck.use_backend("hip"):
        out = ck.int8_linear(x, wq, ws, None, torch.bfloat16, convrot=True, convrot_groupsize=256)

    h = _build_hadamard(256, device=DEV, dtype=torch.float32)
    x_rot = _rotate_activation(x.float(), h, 256).to(torch.bfloat16)
    xs = x_rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-10) / 127.0
    xq = (x_rot.float() / xs).round().clamp(-127, 127).to(torch.int8)
    ref = _exact_int8_gemm_ref(xq, wq, xs.squeeze(-1), ws, None, torch.bfloat16)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.04 * max(scale, 1e-3)


@pytest.mark.parametrize("input_act", [None, "gelu_tanh", "swiglu", "rms_norm"])
def test_rdna2_int8_linear_input_acts_and_residual(input_act):
    torch.manual_seed(123)
    m, n, k = 129, 256, 512
    x_in = torch.randn(m, k * (2 if input_act == "swiglu" else 1), device=DEV, dtype=torch.bfloat16)
    wq = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    ws = torch.rand(n, device=DEV, dtype=torch.float32) * 0.01
    act_w = (torch.rand(k, device=DEV, dtype=torch.bfloat16) + 0.5) if input_act == "rms_norm" else None
    resid = torch.randn(m, n, device=DEV, dtype=torch.bfloat16)
    rscale = torch.rand(n, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out = ck.int8_linear(
            x_in, wq, ws, None, torch.bfloat16, convrot=True, convrot_groupsize=256,
            input_act=input_act, input_act_weight=act_w, input_act_eps=1e-5,
            residual=resid, residual_scale=rscale,
        )
    assert out.shape == (m, n)
    assert torch.isfinite(out).all()

    # Independent activation -> rotation -> quantization -> FP64 GEMM -> residual reference
    xf = x_in.float()
    if input_act == "gelu_tanh":
        x_act = torch.nn.functional.gelu(xf, approximate="tanh")
    elif input_act == "swiglu":
        a_part, b_part = xf.chunk(2, dim=-1)
        x_act = torch.nn.functional.silu(a_part) * b_part
    elif input_act == "rms_norm":
        x_act = torch.nn.functional.rms_norm(xf, (k,), act_w.float(), 1e-5)
    else:
        x_act = xf
    h = _build_hadamard(256, device=DEV, dtype=torch.float32)
    x_rot = _rotate_activation(x_act, h, 256).to(torch.bfloat16)
    xs = x_rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-10) / 127.0
    xq = (x_rot.float() / xs).round().clamp(-127, 127).to(torch.int8)
    gemm_ref = _exact_int8_gemm_ref(xq, wq, xs.squeeze(-1), ws, None, torch.bfloat16)
    ref = (resid.float() + rscale.float().reshape(1, -1) * gemm_ref.float()).to(torch.bfloat16)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.04 * max(scale, 1e-3)


@pytest.mark.parametrize(("m", "n"), [(1, 16), (9, 16), (129, 128)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_rdna2_empty_k_contraction(m, n, with_bias):
    """Empty contractions (K=0) must produce bias (or zero) without UB in tiled kernels."""
    from comfy_kitchen.backends import hip as hip_backend

    torch.manual_seed(m * 7 + n)
    sa = torch.ones(m, device=DEV, dtype=torch.float32)
    sb = torch.ones(n, device=DEV, dtype=torch.float32)
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) if with_bias else None
    expected = bias.unsqueeze(0).expand(m, n) if with_bias else torch.zeros((m, n), device=DEV, dtype=torch.bfloat16)

    a_i8 = torch.empty((m, 0), device=DEV, dtype=torch.int8)
    b_i8 = torch.empty((n, 0), device=DEV, dtype=torch.int8)
    out_i8 = torch.full((m, n), float("nan"), device=DEV, dtype=torch.bfloat16)
    hip_backend._C.int8_gemm(
        hip_backend._dl(a_i8), hip_backend._dl(b_i8), hip_backend._dl(out_i8),
        hip_backend._dl(sa), hip_backend._dl(sb), 1,
        None if bias is None else hip_backend._dl(bias),
        m, n, 0, DTYPE_TO_CODE[torch.bfloat16], hip_backend._stream(out_i8),
    )
    assert torch.equal(out_i8, expected)

    out_i4 = torch.full((m, n), float("nan"), device=DEV, dtype=torch.bfloat16)
    hip_backend._C.convrot_w4a4_gemm(
        hip_backend._dl(a_i8), hip_backend._dl(b_i8), hip_backend._dl(out_i4),
        hip_backend._dl(sa), hip_backend._dl(sb),
        None if bias is None else hip_backend._dl(bias),
        m, n, 0, DTYPE_TO_CODE[torch.bfloat16], hip_backend._stream(out_i4),
    )
    assert torch.equal(out_i4, expected)


def test_rdna2_int8_convrot_oversized_lds_fallback_and_group_allowlist():
    """Oversized LDS (K=32768, G=64) uses portable Hadamard fallback; invalid G raises."""
    torch.manual_seed(77)
    m, n, k = 16, 64, 32768
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    wq = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    ws = torch.rand(n, device=DEV, dtype=torch.float32) * 0.01

    with ck.use_backend("hip"):
        out = ck.int8_linear(x, wq, ws, None, torch.bfloat16, convrot=True, convrot_groupsize=64)
    h = _build_hadamard(64, device=DEV, dtype=torch.float32)
    x_rot = _rotate_activation(x.float(), h, 64).to(torch.bfloat16)
    xs = x_rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-10) / 127.0
    xq = (x_rot.float() / xs).round().clamp(-127, 127).to(torch.int8)
    ref = _exact_int8_gemm_ref(xq, wq, xs.squeeze(-1), ws, None, torch.bfloat16)
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.04 * max(scale, 1e-3)

    with pytest.raises(ValueError, match="ConvRot group size"), ck.use_backend("hip"):
        ck.int8_linear(
            x[:, :1024].contiguous(), wq[:, :1024].contiguous(), ws, None,
            torch.bfloat16, convrot=True, convrot_groupsize=512,
        )


@pytest.mark.parametrize(("m", "n", "unaligned_chunk", "aligned_chunk"), [
    (129, 256, 127, 128),    # exercises gemm_rdna2_64x64_kernel
    (1024, 1536, 767, 768),  # exercises gemm_rdna2_128x128_kernel
])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rdna2_w4a8_unaligned_chunk_cols_store(
    monkeypatch, m, n, unaligned_chunk, aligned_chunk, out_dtype,
):
    """Unaligned W4A8 chunk width (non-multiple-of-4) must not fault vector stores."""
    from comfy_kitchen.backends import hip as hip_backend

    torch.manual_seed(91)
    k = 256
    x = torch.randn(m, k, device=DEV, dtype=out_dtype)
    w = torch.randn(n, k, device=DEV, dtype=out_dtype)
    bias = torch.randn(n, device=DEV, dtype=out_dtype)
    qdata, s_rel, s_ch, corr, cb = ck.quantize_w4a8_int8_weight(
        w, group_size=16, convrot_groupsize=256, bits=4,
    )

    seen_chunks = []
    monkeypatch.setattr(
        hip_backend,
        "_w4a8_chunk_cols",
        lambda _m, _n, _k, _dev: seen_chunks.append(unaligned_chunk) or unaligned_chunk,
    )
    with ck.use_backend("hip"):
        out_unaligned = ck.w4a8_int8_linear(
            x, qdata, s_rel, s_ch, codebook=cb, correction=corr, bias=bias,
            group_size=16, convrot_groupsize=256, out_dtype=out_dtype,
        )
    assert seen_chunks == [unaligned_chunk]

    monkeypatch.setattr(
        hip_backend, "_w4a8_chunk_cols", lambda _m, _n, _k, _dev: aligned_chunk,
    )
    with ck.use_backend("hip"):
        out_aligned = ck.w4a8_int8_linear(
            x, qdata, s_rel, s_ch, codebook=cb, correction=corr, bias=bias,
            group_size=16, convrot_groupsize=256, out_dtype=out_dtype,
        )
    assert torch.equal(out_unaligned, out_aligned)


@pytest.mark.parametrize("bits", [3, 4, 5, 6])
@pytest.mark.parametrize("m", [1, 4, 8, 9, 129])
def test_rdna2_wxa8_int8_linear_all_bit_widths(bits, m):
    torch.manual_seed(bits * 100 + m)
    n, k = 256, 512
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    qdata, s_rel, s_ch, corr, cb = ck.quantize_w4a8_int8_weight(
        w, group_size=16, convrot_groupsize=256, bits=bits,
    )
    with ck.use_backend("hip"):
        out = ck.w4a8_int8_linear(
            x, qdata, s_rel, s_ch, codebook=cb, correction=corr, bias=bias,
            group_size=16, convrot_groupsize=256, out_dtype=torch.bfloat16,
        )

    # Exact mathematical reference using eager INT4/INT6 -> INT8 unpack + exact FP64 matmul
    w_i8 = eager_w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, cb, 16)
    h = _build_hadamard(256, device=DEV, dtype=torch.float32)
    x_rot = _rotate_activation(x.float(), h, 256).to(torch.bfloat16)
    xs = x_rot.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-10) / 127.0
    xq = (x_rot.float() / xs).round().clamp(-127, 127).to(torch.int8)
    ref = _exact_int8_gemm_ref(xq, w_i8, xs.squeeze(-1), s_ch, bias, torch.bfloat16)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.04 * max(scale, 1e-3)


@pytest.mark.parametrize(("m", "n", "k"), [(1, 128, 256), (7, 256, 512), (65, 137, 256), (256, 256, 512)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_rdna2_convrot_w4a4_sdot8_exact(m, n, k, with_bias):
    """Verifies signed 4-bit nibble v_dot8_i32_i4 across negative and positive nibbles."""
    from comfy_kitchen.backends import hip as hip_backend

    torch.manual_seed(m * 13 + n * 7 + k)
    # Build packed signed int4 in [-7, +7] directly to exercise negative sign extension
    a_unp = torch.randint(-7, 8, (m, k), device=DEV, dtype=torch.int8)
    b_unp = torch.randint(-7, 8, (n, k), device=DEV, dtype=torch.int8)
    a_pk = ((a_unp[:, 0::2].to(torch.int32) & 0xF) | ((a_unp[:, 1::2].to(torch.int32) & 0xF) << 4)).to(torch.int8).contiguous()
    b_pk = ((b_unp[:, 0::2].to(torch.int32) & 0xF) | ((b_unp[:, 1::2].to(torch.int32) & 0xF) << 4)).to(torch.int8).contiguous()
    sa = (torch.rand(m, device=DEV, dtype=torch.float32) * 0.1 + 1e-3).contiguous()
    sb = (torch.rand(n, device=DEV, dtype=torch.float32) * 0.1 + 1e-3).contiguous()
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) if with_bias else None

    out = torch.empty((m, n), device=DEV, dtype=torch.bfloat16)
    hip_backend._C.convrot_w4a4_gemm(
        hip_backend._dl(a_pk),
        hip_backend._dl(b_pk),
        hip_backend._dl(out),
        hip_backend._dl(sa),
        hip_backend._dl(sb),
        None if bias is None else hip_backend._dl(bias),
        m,
        n,
        k,
        DTYPE_TO_CODE[torch.bfloat16],
        hip_backend._stream(a_pk),
    )

    ref = _exact_int8_gemm_ref(a_unp, b_unp, sa, sb, bias, torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
