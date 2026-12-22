"""Correctness tests for the HIP backend.

Skipped unless the backend registered, which requires an RDNA2/3/4 device and the
compiled extension. The GEMM tests need matrix cores on top of that, so they are
skipped on RDNA2, which has none; see needs_wmma.
"""
import dataclasses

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends.eager import w4a8_int8 as eager_w4a8
from comfy_kitchen.backends.eager.convrot_w4a4 import _unpack_int4_row_major
from comfy_kitchen.backends.eager.group_norm_pad3d import group_norm_silu_pad3d as _eager_group_norm
from comfy_kitchen.backends.eager.quantization import (
    quantize_and_rotate_rowwise as eager_quantize_and_rotate_rowwise,
)
from comfy_kitchen.backends.eager.quantization import (
    rotate_int8_convrot_weight as eager_rotate_int8_convrot_weight,
)
from comfy_kitchen.constraints import validate_function_call
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor, TensorWiseINT8Layout
from comfy_kitchen.tensor.int8_utils import _build_hadamard

from .conftest import skip_unless_gfx12_wmma


def _unavailable_reason() -> str | None:
    """None when the backend is usable, else the registry's reason for withdrawing it.

    Reporting it keeps a broken build from reading as unsupported hardware.
    """
    if registry.is_available("hip"):
        return None
    reason = registry.list_backends().get("hip", {}).get("unavailable_reason")
    return reason or "HIP backend not available"


_UNAVAILABLE = _unavailable_reason()

pytestmark = pytest.mark.skipif(_UNAVAILABLE is not None, reason=_UNAVAILABLE or "")


def _has_wmma() -> bool:
    # Only the backend's absence should read as "no WMMA"; a registered backend
    # that raises here is a real failure and must surface rather than turn every
    # needs_wmma test into a green skip.
    if not registry.is_available("hip"):
        return False
    from comfy_kitchen.backends import hip as hip_backend

    return hip_backend.has_wmma()


HAS_WMMA = _has_wmma()

# The GEMMs compile on RDNA2 but trap: it has no matrix cores, and the backend
# does not advertise them there. An absent backend reports why instead.
needs_wmma = pytest.mark.skipif(
    not HAS_WMMA, reason=_UNAVAILABLE or "GEMM kernels need matrix cores (RDNA3/RDNA4)"
)

DEV = "cuda"


@pytest.fixture
def hip():
    from comfy_kitchen.backends import hip as hip_backend

    return hip_backend


# Covers each tile path on 16-48 WGP parts: GEMV (M <= 8), skinny (M or N <= 64),
# and 64x64/128x128 at both K depths including both deep-K warp grids. K=2064/4112
# are multiples of 16 but not of BKB=128, to hit its K tail.
GEMM_SHAPES = [
    (1, 256, 256),
    (8, 512, 256),
    (17, 256, 512),
    (64, 512, 2064),
    (128, 512, 256),
    (256, 48, 512),
    (300, 300, 2064),
    (333, 1152, 1152),
    (512, 256, 1024),
    (512, 512, 4112),
    (1024, 512, 4112),
    (1024, 1024, 4112),
    (1024, 2048, 512),
    (2048, 2048, 4112),
]


@pytest.mark.parametrize(("m", "n", "k"), GEMM_SHAPES)
@pytest.mark.parametrize("bias", [False, True])
@needs_wmma
def test_scaled_mm_fp8_matches_reference(hip, m, n, k, bias):
    torch.manual_seed(0)
    a = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    sa = (a.abs().max() / 448).float()
    sb = (b.abs().max() / 448).float()
    aq = (a / sa).to(torch.float8_e4m3fn)
    bq = (b / sb).to(torch.float8_e4m3fn)
    bias_t = torch.randn(n, device=DEV, dtype=torch.bfloat16) if bias else None

    out = hip.scaled_mm_fp8(aq, bq.t(), sa, sb, bias_t, torch.bfloat16)

    ref = (aq.float() * sa) @ (bq.float() * sb).t()
    if bias:
        ref += bias_t.float()

    assert out.shape == (m, n)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(("m", "n", "k"), [*GEMM_SHAPES, (257, 137, 1024)])
@pytest.mark.parametrize("per_channel", [False, True])
@needs_wmma
def test_int8_linear_matches_eager(m, n, k, per_channel):
    torch.manual_seed(0)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)

    wq, ws = ck.quantize_int8_rowwise(w)
    ws = ws.reshape(-1) if per_channel else ws.reshape(-1)[:1]
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out = ck.int8_linear(x, wq, ws, bias, torch.bfloat16)
    with ck.use_backend("eager"):
        ref = ck.int8_linear(x, wq, ws, bias, torch.bfloat16)

    assert out.shape == (m, n)
    # Both paths quantize x per row and differ only in the rounding of the
    # activation quantizer, so compare with an int8-sized tolerance.
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale


@needs_wmma
def test_int8_linear_convrot_matches_eager():
    torch.manual_seed(0)
    m, n, k = 256, 512, 512
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(w)

    with ck.use_backend("hip"):
        out = ck.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16, convrot=True,
                             convrot_groupsize=256)
    with ck.use_backend("eager"):
        ref = ck.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16, convrot=True,
                             convrot_groupsize=256)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale


@needs_wmma
@pytest.mark.parametrize(("m", "k"), [(64, 3840), (64, 10240), (64, 32768), (513, 32768)])
def test_int8_linear_convrot_large_k_matches_eager(m, k):
    """G=256 INT8 convrot: fused (3840, 10240), global spill (32768) vs eager."""
    torch.manual_seed(k)
    n = 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(w)

    with ck.use_backend("hip"):
        out = ck.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16, convrot=True,
                             convrot_groupsize=256)
    with ck.use_backend("eager"):
        ref = ck.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16, convrot=True,
                             convrot_groupsize=256)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale


@needs_wmma
@pytest.mark.parametrize(("m", "k"), [(9, 3840), (511, 10240), (512, 10240), (513, 10240),
                                       (129, 12288), (129, 14336), (3073, 14336)])
def test_gfx12_swiglu_preserves_float_intermediates(hip, m, k):
    skip_unless_gfx12_wmma()

    n = 128
    gate = torch.full((m, k), 0.5, device=DEV, dtype=torch.bfloat16)
    up = torch.full_like(gate, 0.75)
    weight = torch.zeros((n, k), device=DEV, dtype=torch.int8)
    weight[:, 0] = 1
    weight_scale = torch.ones(n, device=DEV, dtype=torch.float32)

    with ck.use_backend("hip"):
        output = ck.int8_linear(
            torch.cat((gate, up), dim=-1), weight, weight_scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256, input_act="swiglu",
        )

    # Regular Hadamard rows sum to one, so a constant row is unchanged by
    # rotation. The unit projection recovers its BF16-rounded value exactly.
    # round_bf16(silu(0.5) * 0.75) = 0.2333984375; rounding SiLU first gives
    # 0.232421875 instead. This distinguishes fused from eager arithmetic.
    assert torch.equal(output, torch.full_like(output, 0.2333984375))


@needs_wmma
def test_int8_convrot_linear_is_independent_of_zero_padding(hip):
    skip_unless_gfx12_wmma()
    torch.manual_seed(414)
    m, n, k = 129, 128, 5376
    x = (torch.randn(m, k, device=DEV) *
         torch.logspace(-5, 5, k, device=DEV)).bfloat16()
    weight = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    scales = torch.rand(n, device=DEV)

    with ck.use_backend("hip"):
        expected = ck.int8_linear(x, weight, scales, out_dtype=torch.float32, convrot=True)
        # A whole zero Hadamard group changes neither rotation nor row maxima.
        # This width changes the quantizer's unrolled-loop tail on Windows HIP.
        padded = ck.int8_linear(
            torch.nn.functional.pad(x, (0, 768)),
            torch.nn.functional.pad(weight, (0, 768)),
            scales, out_dtype=torch.float32, convrot=True,
        )
        # Narrowing the output also switches tiled/row-major activation storage.
        narrow = ck.int8_linear(
            x, weight[:64], scales[:64], out_dtype=torch.float32, convrot=True,
        )

    assert torch.equal(expected, padded)
    assert torch.equal(expected[:, :64], narrow)


@needs_wmma
@pytest.mark.parametrize("input_act", [None, "gelu_tanh", "swiglu"])
@pytest.mark.parametrize("k", [3840, 10240, 14336])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_int8_convrot_linear_is_row_independent(hip, input_act, k, out_dtype, with_bias):
    skip_unless_gfx12_wmma()
    torch.manual_seed(414)
    m, n = 1153, 128
    width = k * (2 if input_act == "swiglu" else 1)
    x = (torch.randn(m, width, device=DEV) *
         torch.logspace(-3, 3, width, device=DEV)).bfloat16()
    weight = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    scales = torch.rand(n, device=DEV)
    bias = torch.randn(n, device=DEV) if with_bias else None

    with ck.use_backend("hip"):
        def linear(rows):
            return ck.int8_linear(
                rows, weight, scales, bias, out_dtype, convrot=True,
                convrot_groupsize=256, input_act=input_act,
            )

        whole = linear(x)
        # Both dispatch sides, plus an absent or partial second dual-M tile.
        split = torch.cat((linear(x[:1023]), linear(x[1023:])))
        boundary = linear(x[:1024])
        tail = linear(x[:1025])

    assert torch.equal(whole, split)
    assert torch.equal(whole[:1024], boundary)
    assert torch.equal(whole[:1025], tail)


@needs_wmma
def test_gfx12_modulated_qkv_is_exact(hip):
    skip_unless_gfx12_wmma()

    torch.manual_seed(34)
    m, n, k = 64, 11520, 3840
    x = torch.randn((1, m, k), device=DEV, dtype=torch.bfloat16)
    modulation_scale = (
        torch.randn((1, k), device=DEV, dtype=torch.bfloat16) * 0.25
    )
    weight = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    weight_scale = torch.rand(n, device=DEV, dtype=torch.float32) + 0.25

    with ck.use_backend("hip"):
        reference = ck.int8_linear(
            x * (1.0 + modulation_scale.unsqueeze(1)),
            weight, weight_scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256,
        )
        candidate = ck.int8_linear_modulated(
            x, modulation_scale, weight, weight_scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256,
        )

    assert torch.equal(candidate, reference)


def _convrot_int8_weight(n: int, k: int) -> QuantizedTensor:
    return QuantizedTensor.from_float(
        torch.randn(n, k, device=DEV, dtype=torch.bfloat16),
        "TensorWiseINT8Layout", per_channel=True, convrot=True,
        convrot_groupsize=256,
    )


def _snapshot_weights(weights):
    return [
        (w._qdata.data_ptr(), w._qdata.clone(), w._params.scale.clone())
        for w in weights
    ]


def _assert_weights_untouched(weights, snapshot):
    """Dynamic VRAM owns weight storage: fused ops must read it in place."""
    for weight, (ptr, qdata, scale) in zip(weights, snapshot, strict=True):
        assert weight._qdata.data_ptr() == ptr
        assert torch.equal(weight._qdata, qdata)
        assert torch.equal(weight._params.scale, scale)


def _modulated_rms(x, norm_weight, eps, modulation_scale):
    normalized = torch.nn.functional.rms_norm(
        x, (x.shape[-1],), norm_weight, eps
    )
    return normalized * (1.0 + modulation_scale.unsqueeze(1))


@needs_wmma
def test_gfx12_fused_rms_modulated_matches_unfused(hip):
    skip_unless_gfx12_wmma()

    torch.manual_seed(36)
    m, n, k = 256, 3840, 3840
    eps = 1.0e-6
    x = torch.randn((1, m, k), device=DEV, dtype=torch.bfloat16)
    norm_weight = torch.rand(k, device=DEV, dtype=torch.bfloat16) + 0.5
    modulation_scale = (
        torch.randn((1, k), device=DEV, dtype=torch.bfloat16) * 0.25
    )
    weight = _convrot_int8_weight(n, k)
    qdata, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    snapshot = _snapshot_weights([weight])

    with torch.inference_mode(), ck.use_backend("hip"):
        reference = ck.int8_linear(
            _modulated_rms(x, norm_weight, eps, modulation_scale),
            qdata, scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256,
        )
        candidate = TensorWiseINT8Layout.fused_rms_modulated(
            x, weight, None, norm_weight, eps, modulation_scale
        )

    assert candidate is not NotImplemented
    assert torch.equal(candidate, reference)
    _assert_weights_untouched([weight], snapshot)


@pytest.mark.parametrize(
    ("rows", "width"),
    [(160, 3840), (4096, 3840), (97, 3072)],
)
def test_rms_gated_residual_is_exact(hip, rows, width):
    torch.manual_seed(8404 + rows + width)
    activation = torch.randn(
        (1, rows, width), device=DEV, dtype=torch.bfloat16)
    residual = torch.randn_like(activation)
    norm_weight = torch.randn(width, device=DEV, dtype=torch.bfloat16)
    gate = torch.tanh(torch.randn(
        (1, 1, width), device=DEV, dtype=torch.bfloat16))
    eps = 1.0e-5
    reference = residual + gate * torch.nn.functional.rms_norm(
        activation, (width,), norm_weight, eps)

    with ck.use_backend("hip"):
        candidate = ck.rms_gated_residual(
            activation, norm_weight, residual, gate, eps)

    assert torch.equal(candidate, reference)


@pytest.mark.parametrize(("m", "n"), [(160, 3840), (512, 3840), (512, 11520)])
@needs_wmma
def test_gfx12_int8_gemm_is_exact(hip, m, n):
    skip_unless_gfx12_wmma()

    torch.manual_seed(2)
    k = 3840
    a = torch.randint(-127, 128, (m, k), device=DEV, dtype=torch.int8)
    b = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    scale_a = torch.rand(m, device=DEV, dtype=torch.float32) + 0.25
    scale_b = torch.rand(n, device=DEV, dtype=torch.float32) + 0.25
    candidate = torch.empty((m, n), device=DEV, dtype=torch.bfloat16)
    stream = hip._stream(a)
    hip._C.int8_gemm(
        hip._dl(a), hip._dl(b), hip._dl(candidate), hip._dl(scale_a),
        hip._dl(scale_b), 1, None, m, n, k,
        hip.DTYPE_TO_CODE[torch.bfloat16], stream,
    )
    torch.cuda.synchronize()
    reference = (
        ck.mm_int8(a, b.t().contiguous()).float()
        * scale_a[:, None]
        * scale_b[None, :]
    ).to(torch.bfloat16)
    assert torch.equal(candidate, reference)


@needs_wmma
# 257 rows: single-M kernel. The other two reach the gfx12 large-M kernel on a
# 32-WGP device (200 and 288 blocks of 256x256): a 76-row M tail, a 16-column N
# tail and the minimum two K-blocks, then full tiles only with 16 K-blocks, so
# the per-block K-walk rotation wraps.
@pytest.mark.parametrize(("m", "n", "k"), [(257, 256, 1024), (1100, 10000, 128), (2304, 8192, 1024)])
def test_int8_generic_tiled_a_is_exact(hip, m, n, k):
    """Physical A tiling is a dimensional contract, not a model shape."""
    torch.manual_seed(211)
    x = torch.randn((m, k), device=DEV, dtype=torch.bfloat16)
    b = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    scale_b = torch.rand(n, device=DEV, dtype=torch.float32) + 0.25
    padded_m = (m + 127) // 128 * 128
    padded_x = torch.nn.functional.pad(x, (0, 0, 0, padded_m - m))
    row_a, padded_scale_a = hip._rotate_quant_int8(padded_x, 64 if k < 256 else 256)
    tiled_scale_a = padded_scale_a[:m]
    tiled_a = (
        row_a.reshape(padded_m // 128, 128, k // 128, 128)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    row_a = (
        tiled_a.reshape(padded_m // 128, k // 128, 128, 128)
        .permute(0, 2, 1, 3)
        .reshape(padded_m, k)[:m]
        .contiguous()
    )

    reference = torch.empty((m, n), device=DEV, dtype=torch.bfloat16)
    row_major = torch.empty_like(reference)
    stream = hip._stream(x)
    hip._C.int8_gemm(
        hip._dl(row_a), hip._dl(b), hip._dl(reference), hip._dl(tiled_scale_a),
        hip._dl(scale_b), 1, None, m, n, k,
        hip.DTYPE_TO_CODE[torch.bfloat16], stream,
    )
    hip._C.int8_gemm_a_tiled128(
        hip._dl(tiled_a), hip._dl(b), hip._dl(row_major),
        hip._dl(tiled_scale_a), hip._dl(scale_b), 1, None, m, n, k,
        hip.DTYPE_TO_CODE[torch.bfloat16], stream,
    )
    torch.cuda.synchronize()

    assert torch.equal(row_major, reference)

    if n % 256 == 0 and hip._has_nonduplicated_wmma():
        # B in the large-M kernel's [N/256][K/64][256][64] order, taken by every M,
        # with and without a bias column.
        tiled_b = b.reshape(n // 256, 256, k // 64, 64).permute(0, 2, 1, 3).contiguous()
        bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)
        for bias_arg in (None, bias):
            hip._C.int8_gemm(
                hip._dl(row_a), hip._dl(b), hip._dl(reference), hip._dl(tiled_scale_a),
                hip._dl(scale_b), 1, None if bias_arg is None else hip._dl(bias_arg), m, n, k,
                hip.DTYPE_TO_CODE[torch.bfloat16], stream,
            )
            hip._C.int8_gemm_a_tiled128(
                hip._dl(tiled_a), hip._dl(tiled_b), hip._dl(row_major),
                hip._dl(tiled_scale_a), hip._dl(scale_b), 1, None if bias_arg is None else hip._dl(bias_arg), m, n, k,
                hip.DTYPE_TO_CODE[torch.bfloat16], stream, 1,
            )
            torch.cuda.synchronize()
            assert torch.equal(row_major, reference)


def test_int8_gemm_optimization_roundtrip():
    # A resident per-channel INT8 weight is reordered in place inside its byte buffer;
    # the layout computes the same linear for every M (the big-tile kernel takes the
    # GEMV rows too), dequantizes to the same values, refuses to serialize the
    # tiled form, and leaves ineligible shapes alone.
    skip_unless_gfx12_wmma()
    torch.manual_seed(5)
    n, k = 1024, 1792
    weight = QuantizedTensor.from_float(
        torch.randn(n, k, device=DEV, dtype=torch.bfloat16), "TensorWiseINT8Layout",
        per_channel=True, convrot=True)
    qdata, params = weight._qdata, weight._params
    prefix, suffix = 64, 128
    storage = torch.full((prefix + qdata.nbytes + suffix,), 73, dtype=torch.uint8, device=DEV)
    resident_q = storage[prefix:prefix + qdata.nbytes].view(torch.int8).view_as(qdata)
    resident_q.copy_(qdata)
    resident = QuantizedTensor(resident_q, "TensorWiseINT8Layout", params)
    tiled = resident.optimize_for_gemm(storage)
    assert tiled.data_ptr() == resident_q.data_ptr() and tiled.params.tiled
    assert tiled.optimize_for_gemm(storage) is tiled
    assert torch.all(storage[:prefix] == 73) and torch.all(storage[-suffix:] == 73)
    assert not torch.equal(tiled._qdata, qdata)
    assert torch.equal(tiled.dequantize(), weight.dequantize())
    with pytest.raises(ValueError):
        tiled.state_dict()
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)
    for m in (1, 8, 300, 1024):
        x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
        assert torch.equal(torch.nn.functional.linear(x, tiled), torch.nn.functional.linear(x, weight))
        assert torch.equal(torch.nn.functional.linear(x, tiled, bias), torch.nn.functional.linear(x, weight, bias))
        assert torch.equal(tiled.linear_input_act(x), weight.linear_input_act(x))
    # A dtype mismatch decomposes linear into t()+mm, which untiles a copy and
    # takes the row-major kernel: slower, same result.
    assert torch.equal(torch.nn.functional.linear(x.half(), tiled), torch.nn.functional.linear(x.half(), weight))

    odd = QuantizedTensor(resident_q[:n - 256 + 16], "TensorWiseINT8Layout",
                          dataclasses.replace(params, scale=params.scale[:n - 256 + 16], orig_shape=(n - 256 + 16, k)))
    assert odd.optimize_for_gemm(storage) is odd


def _offset_copy(t: torch.Tensor) -> torch.Tensor:
    """A contiguous copy of ``t`` deliberately based off a 16-byte boundary."""
    flat = t.reshape(-1)
    storage = torch.empty(flat.numel() + 16, dtype=t.dtype, device=t.device)
    view = storage[1:1 + flat.numel()].view_as(t)
    view.copy_(t)
    assert view.is_contiguous() and view.data_ptr() % 16 != 0
    return view


@needs_wmma
@pytest.mark.parametrize("m", [4, 256], ids=["gemv", "wmma"])
def test_int8_linear_realigns_an_offset_weight(m):
    """A contiguous weight can still start off a 16-byte boundary.

    contiguous() is a no-op on such a slice, and the row loads are uint4, so the
    operand has to be moved to a fresh allocation first.
    """
    torch.manual_seed(0)
    n, k = 64, 256
    aligned = torch.randint(-127, 127, (n, k), dtype=torch.int8, device=DEV)
    offset = _offset_copy(aligned)

    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    ws = torch.full((n,), 0.01, dtype=torch.float32, device=DEV)

    with ck.use_backend("hip"):
        out_aligned = ck.int8_linear(x, aligned, ws, None, torch.bfloat16)
        out_offset = ck.int8_linear(x, offset, ws, None, torch.bfloat16)
    assert torch.equal(out_offset, out_aligned)


@needs_wmma
@pytest.mark.parametrize("m", [4, 256], ids=["gemv", "wmma"])
def test_scaled_mm_fp8_realigns_offset_operands(hip, m):
    """Same trap on the fp8 entry, where both operands come straight from the caller."""
    torch.manual_seed(0)
    n, k = 64, 256
    a = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    sa = (a.abs().max() / 448).float()
    sb = (b.abs().max() / 448).float()
    aq = (a / sa).to(torch.float8_e4m3fn)
    bq = (b / sb).to(torch.float8_e4m3fn)

    ref = hip.scaled_mm_fp8(aq, bq.t(), sa, sb, None, torch.bfloat16)
    got = hip.scaled_mm_fp8(
        _offset_copy(aq), _offset_copy(bq).t(), sa, sb, None, torch.bfloat16
    )
    assert torch.equal(got, ref)


def _gelu_tanh(x):
    return torch.nn.functional.gelu(x, approximate="tanh")


# One shape per route: only the fused ConvRot quantizer absorbs the activation.
@needs_wmma
@pytest.mark.parametrize(
    ("tag", "shape", "kwargs"),
    [
        ("fused convrot", (256, 1024), {"convrot": True, "convrot_groupsize": 256}),
        ("no convrot", (256, 1024), {"convrot": False}),
        ("K not a multiple of the group", (256, 512 + 16), {"convrot": False}),
        ("m == 1", (1, 1024), {"convrot": True, "convrot_groupsize": 256}),
    ],
)
def test_int8_linear_input_act_matches_the_eager_chain(tag, shape, kwargs):
    """int8_linear(x, input_act=a) == int8_linear(a(x)) on every route."""
    torch.manual_seed(0)
    m, k = shape
    n = 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(w)
    ws = ws.reshape(-1)

    with ck.use_backend("hip"):
        ref = ck.int8_linear(_gelu_tanh(x), wq, ws, None, torch.bfloat16, **kwargs)
        out = ck.int8_linear(x, wq, ws, None, torch.bfloat16,
                             input_act="gelu_tanh", **kwargs)

    # An elementwise tolerance is meaningless for an int8 GEMM: one LSB in the
    # quantized activation shifts the whole accumulated sum.
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale, tag


def _swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def _situ(x):
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


_GATED_ACTS = {"swiglu": _swiglu, "situ": _situ}


def _gated_input(act, m, k, dtype):
    """situ adds extremes that overflow expf in both caps and the sigmoid."""
    h = torch.randn(m, 2 * k, device=DEV, dtype=dtype)
    if act == "swiglu":
        return h * 2.0
    h[:, :k] *= 60.0
    h[:, k:] *= 8.0
    flat = h.view(-1)
    flat[::1021] = 2000.0
    flat[511::1021] = -2000.0
    return h


# Shapes give the activated width K; the input row is 2 * K.
@needs_wmma
@pytest.mark.parametrize("act", ["swiglu", "situ"])
@pytest.mark.parametrize(
    ("tag", "shape", "kwargs"),
    [
        ("fused convrot", (256, 1024), {"convrot": True, "convrot_groupsize": 256}),
        ("convrot G=64", (256, 1024), {"convrot": True, "convrot_groupsize": 64}),
        ("convrot G=16", (256, 1024), {"convrot": True, "convrot_groupsize": 16}),
        ("global spill", (64, 32768), {"convrot": True, "convrot_groupsize": 256}),
        ("no convrot", (256, 1024), {"convrot": False}),
        ("m == 1", (1, 1024), {"convrot": True, "convrot_groupsize": 256}),
    ],
)
def test_int8_linear_gated_act_matches_the_eager_chain(act, tag, shape, kwargs):
    """int8_linear(x, input_act=act) == int8_linear(act(x)) on every route."""
    torch.manual_seed(0)
    m, k = shape
    n = 256
    fn = _GATED_ACTS[act]
    x = _gated_input(act, m, k, torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(w)
    ws = ws.reshape(-1)

    with ck.use_backend("hip"):
        ref = ck.int8_linear(fn(x), wq, ws, None, torch.bfloat16, **kwargs)
        out = ck.int8_linear(x, wq, ws, None, torch.bfloat16,
                             input_act=act, **kwargs)

    assert out.shape == (m, n), tag
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale, tag


@needs_wmma
@pytest.mark.parametrize("act", ["swiglu", "situ"])
def test_int8_linear_gated_act_rejects_an_odd_width(hip, act):
    """The kernels stride rows by 2 * K, so a 2 * K + 1 row would read across rows."""
    k = 1024
    x = torch.randn(4, 2 * k + 1, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(torch.randn(256, k, device=DEV, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="even input width"):
        hip.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16,
                        convrot=True, convrot_groupsize=256, input_act=act)


@needs_wmma
@pytest.mark.parametrize("act", ["swiglu", "situ"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [16, 64, 256])
@pytest.mark.parametrize("near_zero", [False, True])
def test_gated_act_quantizer_is_at_least_as_accurate_as_the_chain(
        hip, act, dtype, group, near_zero):
    """Fusing the activation must not lose accuracy against materializing it first.
    near_zero catches cancellation near the origin, which the row scale exposes."""
    torch.manual_seed(0)
    m, k = 512, 1024
    fn = _GATED_ACTS[act]
    x = _gated_input(act, m, k, dtype)
    if near_zero:
        x = x * 1e-6

    activated = fn(x.double())
    mat = _build_hadamard(group, device=x.device, dtype=torch.float64)
    rotated = (activated.reshape(-1, k // group, group) @ mat).reshape(-1, k)
    scale = (rotated.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-30)
    exact = (rotated / scale).round().clamp(-128, 127)

    chain_q, _ = hip._rotate_quant_int8(fn(x).contiguous(), group)
    fused_q, fused_s = hip._rotate_quant_int8(x, group, act)

    err_chain = (chain_q.double() - exact).abs().mean().item()
    err_fused = (fused_q.double() - exact).abs().mean().item()
    assert err_fused <= max(err_chain * 1.05, 1e-4), (
        f"fused ({err_fused:.6f}) less accurate than chain ({err_chain:.6f})"
    )
    assert fused_q.shape == (m, k)
    assert fused_s.shape == (m,)


def _rms_norm(x, w, eps=1e-5):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=w.to(x.dtype), eps=eps)


# rms_norm is folded only into the fused G=256 kernel; the spill and G=64 routes
# apply it eagerly, so each route is pinned to the one it is meant to take.
@needs_wmma
@pytest.mark.parametrize(
    ("tag", "shape", "kwargs", "fused"),
    [
        ("fused convrot", (256, 1024), {"convrot": True, "convrot_groupsize": 256}, True),
        ("m == 1", (1, 1024), {"convrot": True, "convrot_groupsize": 256}, True),
        ("global spill", (64, 32768), {"convrot": True, "convrot_groupsize": 256}, False),
        ("group 64", (256, 1024), {"convrot": True, "convrot_groupsize": 64}, False),
        ("no convrot", (256, 1024), {"convrot": False}, False),
    ],
)
def test_int8_linear_rms_norm_matches_the_eager_chain(hip, tag, shape, kwargs, fused):
    torch.manual_seed(0)
    m, k = shape
    n = 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    nw = torch.randn(k, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(torch.randn(n, k, device=DEV, dtype=torch.bfloat16))
    ws = ws.reshape(-1)
    assert hip._fused_rms_norm_ok(
        x, kwargs["convrot"], kwargs.get("convrot_groupsize", 256)) == fused, tag

    with ck.use_backend("hip"):
        ref = ck.int8_linear(_rms_norm(x, nw), wq, ws, None, torch.bfloat16, **kwargs)
        out = ck.int8_linear(x, wq, ws, None, torch.bfloat16, input_act="rms_norm",
                             input_act_weight=nw, input_act_eps=1e-5, **kwargs)

    assert out.shape == (m, n), tag
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale, tag


@needs_wmma
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("m", "k"), [(512, 256), (37, 2048), (1, 4096), (256, 8192)])
def test_rms_norm_quantizer_is_at_least_as_accurate_as_the_chain(hip, dtype, m, k):
    torch.manual_seed(0)
    group = 256
    x = torch.randn(m, k, device=DEV, dtype=dtype) * 2.0
    nw = torch.randn(k, device=DEV, dtype=dtype)

    xd, wd = x.double(), nw.double()
    normed = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-5) * wd
    mat = _build_hadamard(group, device=x.device, dtype=torch.float64)
    rotated = (normed.reshape(-1, k // group, group) @ mat).reshape(-1, k)
    scale = (rotated.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-30)
    exact = (rotated / scale).round().clamp(-128, 127)

    chain_q, _ = hip._rotate_quant_int8(_rms_norm(x, nw).contiguous(), group)
    fused_q, fused_s = hip._rotate_quant_int8(x, group, "rms_norm", nw, 1e-5)

    err_chain = (chain_q.double() - exact).abs().mean().item()
    err_fused = (fused_q.double() - exact).abs().mean().item()
    assert err_fused <= max(err_chain * 1.05, 1e-4), (
        f"fused ({err_fused:.6f}) less accurate than chain ({err_chain:.6f})"
    )
    assert fused_s.shape == (m,)


@needs_wmma
def test_int8_linear_rms_norm_requires_a_weight():
    x = torch.randn(4, 1024, device=DEV, dtype=torch.bfloat16)
    wq = torch.randint(-127, 127, (256, 1024), dtype=torch.int8, device=DEV)
    ws = torch.tensor(0.01, device=DEV)
    with ck.use_backend("hip"), pytest.raises(ValueError, match="rms_norm"):
        ck.int8_linear(x, wq, ws, None, torch.bfloat16, convrot=True, input_act="rms_norm")


def _gn_inputs(b, c, t, h, w, dtype, affine=True):
    x = (torch.randn(b, c, t, h, w, device=DEV, dtype=dtype) * 3 + 0.5).contiguous(
        memory_format=torch.channels_last_3d)
    if not affine:
        return x, None, None
    return (x, torch.randn(c, device=DEV, dtype=dtype) * 0.5 + 1,
            torch.randn(c, device=DEV, dtype=dtype) * 0.2)


def _no_eager_group_norm(monkeypatch):
    """The shapes below are all ones the kernel serves; an eager fallback would pass
    against an eager reference without testing anything."""
    from comfy_kitchen.backends import hip as hip_backend

    def _fail(*args, **kwargs):
        raise AssertionError("group_norm_silu_pad3d fell back to eager")

    monkeypatch.setattr(hip_backend._eager, "group_norm_silu_pad3d", _fail)


# Batch and frames > 1, H*W over one 1024-row statistics chunk, C/8 from 1 to 256.
@pytest.mark.parametrize(
    ("b", "c", "t", "h", "w", "groups", "pad"),
    [
        (1, 128, 3, 40, 56, 32, (1, 1, 1, 1, 2)),
        (2, 256, 2, 33, 17, 32, (1, 1, 1, 1, 2)),
        (1, 512, 2, 9, 9, 32, (0, 1, 0, 1, 2)),
        (1, 8, 1, 16, 16, 1, (1, 1, 1, 1, 0)),
        (1, 2048, 1, 6, 5, 32, (1, 1, 1, 1, 1)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("silu", [True, False])
def test_group_norm_silu_pad3d_matches_eager(hip, monkeypatch, b, c, t, h, w, groups, pad, dtype,
                                             silu):
    torch.manual_seed(0)
    x, weight, bias = _gn_inputs(b, c, t, h, w, dtype)
    ref = _eager_group_norm(x, weight, bias, groups, 1e-6, list(pad), silu)
    _no_eager_group_norm(monkeypatch)
    got = hip.group_norm_silu_pad3d(x, weight, bias, groups, 1e-6, list(pad), silu)

    assert got.shape == ref.shape and got.dtype == dtype
    assert got.is_contiguous(memory_format=torch.channels_last_3d)
    rel = ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    assert rel < 5 * torch.finfo(dtype).eps
    if pad[4]:
        assert torch.all(got[:, :, :pad[4]] == 0)


@pytest.mark.parametrize("silu", [True, False])
def test_group_norm_silu_pad3d_pad_only(hip, monkeypatch, silu):
    """Without the norm the kernel is a reflect copy plus an optional SiLU; the copy
    is exact, and the SiLU is evaluated in fp32 instead of fp16."""
    torch.manual_seed(0)
    x, _, _ = _gn_inputs(2, 128, 3, 31, 29, torch.float16, affine=False)
    ref = _eager_group_norm(x, None, None, 1, 0.0, [0, 1, 0, 1, 2], silu)
    _no_eager_group_norm(monkeypatch)
    got = hip.group_norm_silu_pad3d(x, None, None, 1, 0.0, [0, 1, 0, 1, 2], silu)
    if silu:
        rel = ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        assert rel < 5 * torch.finfo(torch.float16).eps
    else:
        assert torch.equal(got, ref)


def test_group_norm_silu_pad3d_fp32_affine_and_ncdhw_input(hip, monkeypatch):
    torch.manual_seed(0)
    x, weight, bias = _gn_inputs(1, 128, 2, 12, 12, torch.float16)
    x = x.contiguous()
    ref = _eager_group_norm(x, weight, bias, 32, 1e-6, [1, 1, 1, 1, 2], True)
    _no_eager_group_norm(monkeypatch)
    got = hip.group_norm_silu_pad3d(x, weight.float(), bias.float(), 32, 1e-6, [1, 1, 1, 1, 2], True)
    assert got.dtype == torch.float16
    rel = ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    assert rel < 5 * torch.finfo(torch.float16).eps


@pytest.mark.parametrize("case", ["channels", "misaligned", "groups"])
def test_group_norm_silu_pad3d_declined_shapes_fall_back(hip, case):
    torch.manual_seed(0)
    if case == "channels":
        x, weight, bias = _gn_inputs(1, 2056, 1, 4, 4, torch.float16)
        groups = 8
    elif case == "groups":
        x, weight, bias = _gn_inputs(1, 2048, 1, 4, 4, torch.float16)
        groups = 2048
    else:
        n = 128 * 2 * 12 * 12
        base = torch.randn(n + 4, dtype=torch.float16, device=DEV)
        x = base[4:4 + n].view(1, 2, 12, 12, 128).permute(0, 4, 1, 2, 3)
        assert x.data_ptr() % 16 and x.is_contiguous(memory_format=torch.channels_last_3d)
        weight = bias = None
        groups = 1
    ref = _eager_group_norm(x, weight, bias, groups, 1e-6, [1, 1, 1, 1, 2], True)
    got = hip.group_norm_silu_pad3d(x, weight, bias, groups, 1e-6, [1, 1, 1, 1, 2], True)
    assert torch.equal(got, ref)


def _rel_err(got, ref) -> float:
    got, ref = got.float(), ref.float()
    return ((got - ref).abs().max() / ref.abs().max().clamp(min=1e-9)).item()


def _fp16_shape_served(hip, m, n, k) -> bool:
    """Mirror fp16_shape_served() in backends/hip/ops/gemm_fp16.hip.

    The envelope is architecture-dependent: only the small iGPU keeps the
    shallow-K and huge-M shapes on WMMA (the vendor GEMM loses there). RDNA2 has
    no WMMA tile at all, so it declines everything. Every other GPU keeps
    upstream's envelope and hands those shapes to the vendor GEMM.
    """
    if k % 8 != 0 or n % 8 != 0:
        return False
    if (hip._gfx_arch() or "").startswith("gfx103"):
        return False
    if hip._is_small_igpu():
        return True
    return k > 4096 and m <= 8192


def _served_fp16_linear(hip, monkeypatch):
    """Fail the test if fp16_linear falls back to torch's linear."""
    served = []
    real = hip._C.fp16_gemm

    def _spy(*args, **kwargs):
        ok = real(*args, **kwargs)
        served.append(ok)
        return ok

    monkeypatch.setattr(hip._C, "fp16_gemm", _spy)
    return served


# The kernel serves deep K only (the envelope comment in gemm_fp16.hip); these
# shapes cover the tile paths it reaches and a shape it declines.
@needs_wmma
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1797, 2048, 8192),
        (512, 512, 8192),
        (37, 264, 6144),
        (1797, 6144, 2048),
        (1797, 6140, 2048),
    ],
)
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("with_residual", [True, False])
def test_fp16_linear_matches_fp32_reference(hip, monkeypatch, m, n, k, with_bias,
                                             with_residual):
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=torch.float16, device=DEV)
    w = torch.randn(n, k, dtype=torch.float16, device=DEV) * 0.02
    b = torch.randn(n, dtype=torch.float16, device=DEV) if with_bias else None
    r = torch.randn(m, n, dtype=torch.float16, device=DEV) if with_residual else None
    rs = torch.randn(n, dtype=torch.float16, device=DEV) if with_residual else None
    calls = _served_fp16_linear(hip, monkeypatch)

    got = hip.fp16_linear(x, w, b, r, rs)
    ref = torch.nn.functional.linear(x.float(), w.float(), None if b is None else b.float())
    if with_residual:
        ref = r.float() + rs.float() * ref

    assert calls == [_fp16_shape_served(hip, m, n, k)]
    assert got.dtype == torch.float16 and got.shape == (m, n)
    # fp32 accumulation: only the fp16 operands and the stored result are rounded
    assert _rel_err(got, ref) < 5e-3


@needs_wmma
def test_fp16_linear_3d_input(hip):
    torch.manual_seed(0)
    x = torch.randn(2, 512, 8192, dtype=torch.float16, device=DEV)
    w = torch.randn(1024, 8192, dtype=torch.float16, device=DEV) * 0.02
    b = torch.randn(1024, dtype=torch.float16, device=DEV)
    r = torch.randn(2, 512, 1024, dtype=torch.float16, device=DEV)
    rs = torch.randn(1024, dtype=torch.float16, device=DEV)
    got = hip.fp16_linear(x, w, b, r, rs)
    ref = torch.addcmul(r.float(), torch.nn.functional.linear(x.float(), w.float(), b.float()),
                        rs.float())
    assert got.shape == (2, 512, 1024)
    assert _rel_err(got, ref) < 5e-3


@needs_wmma
@pytest.mark.parametrize("case", ["unaligned_k", "misaligned_input", "bf16"])
def test_fp16_linear_unservable_inputs_fall_back(hip, case):
    torch.manual_seed(0)
    dtype = torch.bfloat16 if case == "bf16" else torch.float16
    if case == "unaligned_k":
        x = torch.randn(64, 8196, dtype=dtype, device=DEV)
    elif case == "misaligned_input":
        x = _offset_copy(torch.randn(64, 8192, dtype=dtype, device=DEV))
    else:
        x = torch.randn(64, 8192, dtype=dtype, device=DEV)
    w = torch.randn(96, x.shape[1], dtype=dtype, device=DEV) * 0.02
    got = hip.fp16_linear(x, w, None)
    torch.cuda.synchronize()
    assert torch.equal(got, torch.nn.functional.linear(x, w, None))


@needs_wmma
def test_fp16_linear_offset_vectors_and_scale_requirement(hip):
    torch.manual_seed(0)
    m, k, n = 512, 8192, 512
    x = torch.randn(m, k, dtype=torch.float16, device=DEV)
    w = torch.randn(n, k, dtype=torch.float16, device=DEV) * 0.02
    b = torch.randn(n, dtype=torch.float16, device=DEV)
    r = torch.randn(m, n, dtype=torch.float16, device=DEV)
    rs = torch.randn(n, dtype=torch.float16, device=DEV)
    ref = hip.fp16_linear(x, w, b, r, rs)
    got = hip.fp16_linear(x, w, _offset_copy(b), _offset_copy(r), _offset_copy(rs))
    torch.cuda.synchronize()
    assert torch.equal(got, ref)
    with pytest.raises(ValueError, match="residual"):
        hip.fp16_linear(x, w, b, residual=r)


def _conv_inputs(c, k, d, h, w, ksize, with_bias=True, with_residual=False, stride=(1, 1, 1),
                 dtype=torch.float16):
    cl = torch.channels_last_3d
    x = torch.randn(1, c, d, h, w, dtype=dtype, device=DEV).contiguous(memory_format=cl)
    weight = (torch.randn(k, c, *ksize, dtype=dtype, device=DEV) * 0.02).contiguous(
        memory_format=cl)
    bias = torch.randn(k, dtype=dtype, device=DEV) if with_bias else None
    residual = None
    if with_residual:
        oshape = (1, k, (d - ksize[0]) // stride[0] + 1, (h - ksize[1]) // stride[1] + 1,
                  (w - ksize[2]) // stride[2] + 1)
        residual = torch.randn(oshape, dtype=dtype, device=DEV).contiguous(memory_format=cl)
    return x, weight, bias, residual


def _conv_ref(x, weight, bias, residual, stride):
    out = torch.nn.functional.conv3d(x.float(), weight.float(),
                                     None if bias is None else bias.float(), stride=stride)
    return out if residual is None else out + residual.float()


# The CUDA suite's served shapes: 3x3x3 at 128 and 256 channels, the strided
# downsample, the 1x1x1 shortcut, the deep small stage and the padded pixel input.
@needs_wmma
@pytest.mark.parametrize(
    ("c", "k", "d", "h", "w", "ksize", "stride"),
    [
        (128, 128, 5, 130, 130, (3, 3, 3), (1, 1, 1)),
        (256, 256, 5, 130, 130, (3, 3, 3), (1, 1, 1)),
        (128, 128, 9, 129, 129, (3, 3, 3), (1, 2, 2)),
        (128, 256, 5, 128, 128, (1, 1, 1), (1, 1, 1)),
        (512, 512, 7, 18, 18, (3, 3, 3), (1, 1, 1)),
        (3, 128, 5, 130, 130, (3, 3, 3), (1, 1, 1)),
    ],
)
@pytest.mark.parametrize(("with_bias", "with_residual"), [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp16_conv3d_matches_fp32_reference(hip, c, k, d, h, w, ksize, stride, with_bias,
                                            with_residual, dtype):
    torch.manual_seed(0)
    x, weight, bias, residual = _conv_inputs(c, k, d, h, w, ksize, with_bias, with_residual, stride,
                                             dtype)
    got = hip._wmma_fp16_conv3d(x, weight, bias, residual, list(stride))
    assert got is not None, "the kernel declined a shape it should serve"
    assert got.is_contiguous(memory_format=torch.channels_last_3d)
    assert _rel_err(got, _conv_ref(x, weight, bias, residual, stride)) < 5e-3


# The zero border reads a border of zeros on the spatial dims instead of asking
# the caller to pad: a VAE decoder's convolution wants that, and padding it
# means copying the whole activation into a padded buffer, which is a much
# slower scattered write. The border is (R-1)/2 and (S-1)/2 at stride one, so
# the output is the input's spatial size; the depth stays the caller's.
@needs_wmma
@pytest.mark.parametrize(
    ("c", "k", "d", "h", "w", "ksize"),
    [
        (128, 128, 1, 64, 64, (1, 3, 3)),
        (64, 32, 1, 33, 17, (1, 3, 3)),  # odd spatial sizes
        (32, 16, 1, 8, 8, (1, 3, 3)),
        (128, 256, 5, 18, 18, (1, 3, 3)),  # a real depth, unpadded
    ],
)
@pytest.mark.parametrize("with_bias", [True, False])
def test_fp16_conv3d_zero_border_matches_padded_reference(hip, c, k, d, h, w, ksize, with_bias):
    torch.manual_seed(0)
    x, weight, bias, _ = _conv_inputs(c, k, d, h, w, ksize, with_bias)
    got = hip._wmma_fp16_conv3d(x, weight, bias, None, [1, 1, 1], zero_border=True)
    assert got is not None, "the kernel declined a zero-border shape it should serve"
    assert tuple(got.shape) == (1, k, d, h, w)
    r, s = ksize[1], ksize[2]
    xp = torch.nn.functional.pad(x.float(), (s // 2, s // 2, r // 2, r // 2, 0, 0))
    ref = _conv_ref(xp, weight, bias, None, (1, 1, 1))
    assert _rel_err(got, ref) < 5e-3


@needs_wmma
def test_fp16_conv3d_zero_border_default_off(hip):
    # The existing callers pad themselves, so the default call must not shift
    # a single row the way the border flag does.
    torch.manual_seed(0)
    x, weight, bias, _ = _conv_inputs(128, 128, 5, 130, 130, (3, 3, 3))
    got = hip._wmma_fp16_conv3d(x, weight, bias, None, [1, 1, 1])
    assert got is not None
    assert _rel_err(got, _conv_ref(x, weight, bias, None, (1, 1, 1))) < 5e-3


@needs_wmma
def test_fp16_conv3d_rejects_mixed_dtypes(hip):
    x, weight, bias, residual = _conv_inputs(128, 128, 5, 130, 130, (3, 3, 3), with_residual=True,
                                             dtype=torch.bfloat16)
    assert hip._wmma_fp16_conv3d(x, weight.half(), bias, residual, [1, 1, 1]) is None
    assert hip._wmma_fp16_conv3d(x, weight, bias.half(), residual, [1, 1, 1]) is None
    assert hip._wmma_fp16_conv3d(x, weight, bias, residual.half(), [1, 1, 1]) is None
    with pytest.raises(ValueError, match="x's dtype"):
        hip._wmma_fp16_conv3d(x, weight, bias, residual, [1, 1, 1], out=residual.half())


@needs_wmma
def test_fp16_conv3d_declines_like_cuda(hip):
    torch.manual_seed(0)
    # a token launch, and a deep (C*T*R*S > 16384) launch large enough to fill the device
    for shape in [(64, 64, 3, 6, 6), (640, 640, 5, 66, 66)]:
        x, weight, bias, residual = _conv_inputs(*shape, (3, 3, 3), with_residual=True)
        # The small iGPU serves both: MIOpen has no optimized kernel for the
        # grouped case, so the framework's conv it would fall back to is much
        # slower, and the VAE's own convolutions are the small launches the
        # envelope drops.
        if not hip._is_small_igpu():
            assert hip._wmma_fp16_conv3d(x, weight, bias, residual, [1, 1, 1]) is None
        got = hip.fp16_conv3d(x, weight, bias, residual, [1, 1, 1])
        assert _rel_err(got, _conv_ref(x, weight, bias, residual, (1, 1, 1))) < 5e-3
    # a residual that does not match the output shape
    x, weight, bias, residual = _conv_inputs(128, 128, 5, 130, 130, (3, 3, 3), with_residual=True)
    assert hip._wmma_fp16_conv3d(x, weight, bias, residual[:, :64], [1, 1, 1]) is None


@needs_wmma
def test_fp16_epilogue_operands_follow_the_input_device(hip):
    """bias and residual are read off raw pointers on x's stream, so host-side ones
    must be moved rather than dereferenced as device memory."""
    torch.manual_seed(0)
    x = torch.randn(512, 8192, dtype=torch.float16, device=DEV)
    w = torch.randn(512, 8192, dtype=torch.float16, device=DEV) * 0.02
    r = torch.randn(512, 512, dtype=torch.float16)
    rs = torch.randn(512, dtype=torch.float16)
    ref = hip.fp16_linear(x, w, None, r.to(DEV), rs.to(DEV))
    got = hip.fp16_linear(x, w, None, r, rs)
    torch.cuda.synchronize()
    assert torch.equal(got, ref)

    # a shape the kernel declines takes the fallback, which must accept them too
    x = torch.randn(64, 2048, dtype=torch.float16, device=DEV)
    w = torch.randn(64, 2048, dtype=torch.float16, device=DEV) * 0.02
    b = torch.randn(64, dtype=torch.float16)
    r = torch.randn(64, 64, dtype=torch.float16)
    rs = torch.randn(64, dtype=torch.float16)
    ref = hip.fp16_linear(x, w, b.to(DEV), r.to(DEV), rs.to(DEV))
    assert torch.equal(hip.fp16_linear(x, w, b, r, rs), ref)

    # a misaligned input is unsupported before any operand is prepared
    x = _offset_copy(torch.randn(64, 8192, dtype=torch.float16, device=DEV))
    w = torch.randn(64, 8192, dtype=torch.float16, device=DEV) * 0.02
    ref = hip.fp16_linear(x, w, b.to(DEV), r.to(DEV), rs.to(DEV))
    assert torch.equal(hip.fp16_linear(x, w, b, r, rs), ref)

    # served, then declined (a token launch)
    for shape in [(128, 128, 5, 130, 130), (64, 64, 3, 6, 6)]:
        xc, wc, bc, rc = _conv_inputs(*shape, (3, 3, 3), with_residual=True)
        ref = hip.fp16_conv3d(xc, wc, bc, rc, [1, 1, 1])
        got = hip.fp16_conv3d(xc, wc, bc.cpu(), rc.cpu(), [1, 1, 1])
        torch.cuda.synchronize()
        assert torch.equal(got, ref)


def test_group_norm_silu_pad3d_pad_only_ignores_bias(hip, monkeypatch):
    torch.manual_seed(0)
    x, _, _ = _gn_inputs(1, 128, 2, 12, 12, torch.float16, affine=False)
    bias = torch.randn(128, dtype=torch.float16, device=DEV)
    ref = _eager_group_norm(x, None, bias, 1, 0.0, [1, 1, 1, 1, 2], True)
    _no_eager_group_norm(monkeypatch)
    got = hip.group_norm_silu_pad3d(x, None, bias, 1, 0.0, [1, 1, 1, 1, 2], True)
    assert torch.equal(got, hip.group_norm_silu_pad3d(x, None, None, 1, 0.0, [1, 1, 1, 1, 2], True))
    rel = ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    assert rel < 5 * torch.finfo(torch.float16).eps


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom", "front"])
def test_group_norm_silu_pad3d_binding_rejects_negative_padding(hip, side):
    """The extents are checked before they size the output buffer: a negative pad
    of -W makes a zero-length out look long enough."""
    x = torch.randn(1, 8, 2, 4, 4, dtype=torch.float16, device=DEV).contiguous(
        memory_format=torch.channels_last_3d)
    out = torch.empty(0, dtype=torch.float16, device=DEV)
    pads = dict.fromkeys(("left", "right", "top", "bottom", "front"), 0)
    pads[side] = -2 if side == "front" else -4
    with pytest.raises(RuntimeError, match=f"{side} must be non-negative"):
        hip._C.group_norm_silu_pad3d(
            hip._dl(x), None, None, hip._dl(out), None, None, 1, 8, 2, 4, 4, 1, 0.0,
            pads["left"], pads["right"], pads["top"], pads["bottom"], pads["front"], False, False,
            32, hip._stream(x))


@needs_wmma
def test_fp16_conv3d_bad_stride_is_reported_by_torch(hip):
    x, weight, bias, _ = _conv_inputs(16, 16, 4, 10, 10, (3, 3, 3))
    with pytest.raises(RuntimeError):
        hip.fp16_conv3d(x, weight, bias, None, [0, 1, 1])
    out = torch.empty((1, 16, 2, 8, 8), dtype=torch.float16, device=DEV)
    with pytest.raises(RuntimeError):
        hip.fp16_conv3d_out(x, weight, bias, None, [0, 1, 1], out)


@needs_wmma
def test_fp16_conv3d_deep_large_launch_is_served(hip):
    """512 channels x 27 taps, the depth CUDA's gate admits; HIP accumulates in fp32."""
    torch.manual_seed(0)
    x, weight, bias, residual = _conv_inputs(512, 512, 4, 66, 130, (3, 3, 3), with_residual=True)
    got = hip._wmma_fp16_conv3d(x, weight, bias, residual, [1, 1, 1])
    assert got is not None
    assert _rel_err(got, _conv_ref(x, weight, bias, residual, (1, 1, 1))) < 5e-3


@needs_wmma
def test_fp16_conv3d_input_windows_match_packed(hip):
    """Row and frame windows of x are read in place and are bit-identical to the packed run."""
    torch.manual_seed(0)
    x, weight, bias, _ = _conv_inputs(128, 128, 6, 130, 258, (3, 3, 3))
    full = hip._wmma_fp16_conv3d(x, weight, bias, None, [1, 1, 1])
    for h0, h1 in ((0, 64), (64, 128)):  # the input window carries the 2-row halo
        view = x[:, :, :, h0:h1 + 2, :]
        assert not view.is_contiguous(memory_format=torch.channels_last_3d)
        assert hip._ndhwc_strides(view) is not None
        tile = hip._wmma_fp16_conv3d(view, weight, bias, None, [1, 1, 1])
        assert tile is not None and torch.equal(tile, full[:, :, :, h0:h1, :])
    # a batch of two, so the batch stride is applied
    x2 = torch.cat([x, x.flip(2)]).contiguous(memory_format=torch.channels_last_3d)
    ref = hip._wmma_fp16_conv3d(x2[:, :, :, :66].contiguous(memory_format=torch.channels_last_3d),
                                weight, bias, None, [1, 1, 1])
    got = hip._wmma_fp16_conv3d(x2[:, :, :, :66], weight, bias, None, [1, 1, 1])
    assert got is not None and torch.equal(got, ref)


@needs_wmma
def test_fp16_conv3d_broadcast_row_input(hip):
    """A zero H stride is the kernel's packed marker, so an expanded view must be copied rather
    than indexed as if it held H rows."""
    torch.manual_seed(0)
    x, weight, bias, _ = _conv_inputs(128, 128, 6, 1, 258, (3, 3, 3))
    view = x.expand(-1, -1, -1, 130, -1)
    assert view.stride()[3] == 0
    assert hip._ndhwc_strides(view) is None
    got = hip._wmma_fp16_conv3d(view, weight, bias, None, [1, 1, 1])
    ref = hip._wmma_fp16_conv3d(view.contiguous(memory_format=torch.channels_last_3d), weight,
                                bias, None, [1, 1, 1])
    assert got is not None and torch.equal(got, ref)


@needs_wmma
def test_fp16_conv3d_frame_window_out(hip):
    torch.manual_seed(0)
    x, weight, bias, _ = _conv_inputs(128, 128, 6, 66, 130, (3, 3, 3))
    full = hip._wmma_fp16_conv3d(x, weight, bias, None, [1, 1, 1])
    out = torch.zeros_like(full).contiguous(memory_format=torch.channels_last_3d)
    for z0, z1 in ((0, 2), (2, 4)):
        window = out[:, :, z0:z1]
        got = hip._wmma_fp16_conv3d(x[:, :, z0:z1 + 2], weight, bias, None, [1, 1, 1], out=window)
        assert got is not None and got.data_ptr() == window.data_ptr()
    assert torch.equal(out, full)
    buf = torch.empty_like(full)
    hip.fp16_conv3d_out(x, weight, bias, None, [1, 1, 1], buf)
    assert torch.equal(buf, full)


@needs_wmma
def test_fp16_conv3d_out_the_kernel_cannot_index(hip):
    """A row window of out, or a frame window across two batches, cannot be written as the
    packed matrix the epilogue stores, so the kernel declines and the op copies into it
    without touching the rest of the buffer."""
    torch.manual_seed(0)
    x, weight, bias, _ = _conv_inputs(128, 128, 4, 34, 130, (3, 3, 3))
    full = hip.fp16_conv3d(x, weight, bias, None, [1, 1, 1])
    out = torch.full_like(full, 7.0).contiguous(memory_format=torch.channels_last_3d)
    window = out[:, :, :, :16, :]
    assert hip._wmma_fp16_conv3d(x[:, :, :, :18, :], weight, bias, None, [1, 1, 1],
                                 out=window) is None
    hip.fp16_conv3d_out(x[:, :, :, :18, :], weight, bias, None, [1, 1, 1], window)
    assert torch.equal(window, full[:, :, :, :16, :])
    assert bool((out[:, :, :, 16:] == 7.0).all())

    cl = torch.channels_last_3d
    x = torch.randn(2, 128, 6, 66, 130, dtype=torch.float16, device=DEV).contiguous(memory_format=cl)
    big = torch.full((2, 128, 4, 64, 128), 7.0, dtype=torch.float16, device=DEV).contiguous(
        memory_format=cl)
    window = big[:, :, 0:2]
    assert hip._wmma_fp16_conv3d(x[:, :, 0:4], weight, None, None, [1, 1, 1], out=window) is None
    hip.fp16_conv3d_out(x[:, :, 0:4], weight, None, None, [1, 1, 1], window)
    assert _rel_err(window, _conv_ref(x[:, :, 0:4], weight, None, None, (1, 1, 1))) < 5e-3
    assert bool((big[:, :, 2:] == 7.0).all())

    with pytest.raises(ValueError, match="out must be"):
        hip._wmma_fp16_conv3d(x, weight, None, None, [1, 1, 1], out=window)


@needs_wmma
def test_fp16_conv3d_binding_rejects_out_of_range_strides(hip):
    x, weight, _, _ = _conv_inputs(16, 16, 4, 10, 10, (3, 3, 3))
    out = torch.empty((1, 16, 2, 8, 8), dtype=torch.float16, device=DEV)
    with pytest.raises(RuntimeError, match="stride out of range"):
        hip._C.fp16_conv3d(hip._dl(x), hip._dl(weight), None, None, hip._dl(out),
                           1, 4, 10, 10, 16, 16, 3, 3, 3, 1, 1, 1, hip._stream(x),
                           16, 160, 2**31, 0)


@pytest.mark.parametrize(
    ("b", "c", "t", "h", "w", "pad"),
    [
        (1, 128, 3, 40, 56, (1, 1, 1, 1, 2)),
        (2, 256, 2, 33, 17, (1, 1, 1, 1, 2)),
        (1, 512, 2, 9, 9, (0, 1, 0, 1, 2)),
        (1, 64, 2, 8, 8, (1, 1, 1, 1, 0)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_group_norm_silu_pad3d_zero_pad_matches_eager(hip, monkeypatch, b, c, t, h, w, pad, dtype):
    torch.manual_seed(0)
    x, weight, bias = _gn_inputs(b, c, t, h, w, dtype)
    ref = _eager_group_norm(x, weight, bias, 32, 1e-6, list(pad), True, True)
    _no_eager_group_norm(monkeypatch)
    got = hip.group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, list(pad), True, True)
    assert got.shape == ref.shape and got.is_contiguous(memory_format=torch.channels_last_3d)
    assert _rel_err(got, ref) < 5 * torch.finfo(dtype).eps
    left, right, top, bottom, _ = pad
    interior = got[:, :, :, top:got.shape[3] - bottom, left:got.shape[4] - right]
    assert torch.count_nonzero(got).item() == torch.count_nonzero(interior).item()


def test_group_norm_silu_pad3d_zero_pad_wider_than_input(hip, monkeypatch):
    """A zero border reads nothing, so it may exceed the input where reflection cannot."""
    torch.manual_seed(0)
    _no_eager_group_norm(monkeypatch)
    for shape, pad in (((1, 32, 3, 7, 5), (2, 1, 1, 2, 2)), ((1, 32, 1, 2, 2), (3, 3, 3, 3, 0))):
        x = torch.randn(shape, dtype=torch.float16, device=DEV).contiguous(
            memory_format=torch.channels_last_3d)
        got = hip.group_norm_silu_pad3d(x, None, None, 1, 0.0, list(pad), False, True)
        left, right, top, bottom, front = pad
        ref = torch.nn.functional.pad(x, (left, right, top, bottom, front, 0))
        assert torch.equal(got, ref)


def test_group_norm_silu_pad3d_zero_pad_empty_frame(hip):
    """An empty frame has no rows to normalize but still a zero border to write."""
    x = torch.randn(1, 64, 2, 0, 4, dtype=torch.float16, device=DEV).contiguous(
        memory_format=torch.channels_last_3d)
    out = torch.full((1, 64, 2, 2, 6), 7.0, dtype=torch.float16, device=DEV).contiguous(
        memory_format=torch.channels_last_3d)
    hip.group_norm_silu_pad3d(x, None, None, 1, 0.0, [1, 1, 1, 1, 0], False, True, out=out)
    assert torch.count_nonzero(out).item() == 0


def test_group_norm_silu_pad3d_out_overlapping_input(hip):
    """Frames are written in no particular order, so an out that shares memory with x must
    not be written in place: frame 2 below is both read and written."""
    torch.manual_seed(0)
    buf, weight, bias = _gn_inputs(1, 128, 5, 40, 56, torch.float16)
    x = buf[:, :, 0:3]
    ref = hip.group_norm_silu_pad3d(x.clone(memory_format=torch.channels_last_3d), weight, bias,
                                    32, 1e-6, [0, 0, 0, 0, 0], True)
    hip.group_norm_silu_pad3d_out(x, weight, bias, 32, 1e-6, [0, 0, 0, 0, 0], True, False,
                                  buf[:, :, 2:5])
    assert torch.equal(buf[:, :, 2:5], ref)


@needs_wmma
def test_fp16_conv3d_out_overlapping_input_is_declined(hip):
    """Blocks read input rows other blocks may already have written, so an out laid over x
    takes the copy path."""
    torch.manual_seed(0)
    x, weight, _, _ = _conv_inputs(128, 128, 6, 66, 130, (3, 3, 3))
    ref = hip._wmma_fp16_conv3d(x.clone(memory_format=torch.channels_last_3d), weight, None,
                                None, [1, 1, 1])
    out = torch.as_strided(x, ref.shape, ref.stride(), x.storage_offset())
    assert hip._wmma_fp16_conv3d(x, weight, None, None, [1, 1, 1], out=out) is None
    hip.fp16_conv3d_out(x, weight, None, None, [1, 1, 1], out)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("case", ["larger", "dtype", "device"])
def test_group_norm_silu_pad3d_out_contract(hip, case):
    """A direct backend call gets the same out checks as the public op: a larger packed out
    would pass the binding's length check, and a host out would reach the kernel."""
    x, weight, bias = _gn_inputs(1, 128, 2, 16, 16, torch.float16)
    shape = (1, 128, 2, 18, 18)
    out = {
        "larger": torch.empty((1, 128, 3, 18, 18), dtype=torch.float16, device=DEV),
        "dtype": torch.empty(shape, dtype=torch.bfloat16, device=DEV),
        "device": torch.empty(shape, dtype=torch.float16),
    }[case].contiguous(memory_format=torch.channels_last_3d)
    with pytest.raises(ValueError, match="out must be"):
        hip.group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, [1, 1, 1, 1, 0], True, True, out=out)


def test_group_norm_silu_pad3d_out(hip, monkeypatch):
    """A packed out and a frame-offset view of a longer buffer are written in place."""
    torch.manual_seed(0)
    x, weight, bias = _gn_inputs(1, 128, 3, 40, 56, torch.float16)
    pad = [1, 1, 1, 1, 0]
    _no_eager_group_norm(monkeypatch)
    ref = hip.group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, pad, True, True)
    out = torch.empty_like(ref)
    assert hip.group_norm_silu_pad3d(x, weight, bias, 32, 1e-6, pad, True, True,
                                     out=out).data_ptr() == out.data_ptr()
    assert torch.equal(out, ref)
    buf = torch.full((1, 128, 5, 42, 58), 7.0, dtype=torch.float16, device=DEV).contiguous(
        memory_format=torch.channels_last_3d)
    hip.group_norm_silu_pad3d_out(x, weight, bias, 32, 1e-6, pad, True, True, buf[:, :, 2:])
    assert torch.equal(buf[:, :, 2:], ref) and bool((buf[:, :, :2] == 7.0).all())
    # a row window cannot be indexed by the kernel and is copied into
    buf = torch.full((1, 128, 3, 50, 58), 7.0, dtype=torch.float16, device=DEV).contiguous(
        memory_format=torch.channels_last_3d)
    hip.group_norm_silu_pad3d_out(x, weight, bias, 32, 1e-6, pad, True, True, buf[:, :, :, 4:46])
    assert torch.equal(buf[:, :, :, 4:46], ref) and bool((buf[:, :, :, :4] == 7.0).all())


@needs_wmma
def test_int8_linear_input_act_none_is_the_identity():
    """None and "none" must be bit-identical to omitting the argument."""
    torch.manual_seed(0)
    x = torch.randn(128, 1024, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(256, 1024, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(w)
    ws = ws.reshape(-1)

    with ck.use_backend("hip"):
        outs = [
            ck.int8_linear(x, wq, ws, None, torch.bfloat16, convrot=True,
                           convrot_groupsize=256, **extra)
            for extra in ({}, {"input_act": None}, {"input_act": "none"})
        ]
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(outs[0], outs[2])


@needs_wmma
@pytest.mark.parametrize("convrot", [False, True])
def test_int8_linear_rejects_an_unknown_input_act(convrot):
    """Every route must reject the same way, before it picks a quantizer."""
    x = torch.randn(128, 1024, device=DEV, dtype=torch.bfloat16)
    wq = torch.randint(-127, 127, (256, 1024), dtype=torch.int8, device=DEV)
    ws = torch.full((256,), 0.01, dtype=torch.float32, device=DEV)

    with ck.use_backend("hip"), pytest.raises(ValueError, match="unsupported input_act"):
        ck.int8_linear(x, wq, ws, None, torch.bfloat16, input_act="silu",
                       convrot=convrot, convrot_groupsize=256)


def test_convrot_quantizer_folds_the_activation_in(hip):
    """Folding gelu into the rotation must not be worse than gelu-then-rotate.

    It is normally better: the eager chain rounds gelu's output back to the input
    dtype before the quantizer sees it, while the fold stays in fp32 throughout.
    """
    torch.manual_seed(0)
    group = 256
    x = torch.randn(512, 1024, device=DEV, dtype=torch.bfloat16) * 2.0
    h = _build_hadamard(group, device=DEV, dtype=torch.bfloat16)

    # fp64 truth, nothing rounded in between. The fused kernel synthesizes this
    # same regular Hadamard from radix-4 butterflies.
    xd = x.double()
    gd = 0.5 * xd * (1 + torch.tanh(0.7978845608028654 * (xd + 0.044715 * xd**3)))
    mat = _build_hadamard(group, device=DEV, dtype=torch.float64)
    rot = (gd.reshape(-1, x.shape[-1] // group, group) @ mat).reshape_as(gd)
    truth = (rot / (rot.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-30)).round()

    chain_q, _ = hip.quantize_and_rotate_rowwise(_gelu_tanh(x).contiguous(), h, group)
    fused_q, fused_s = hip._rotate_quant_int8(x, group, "gelu_tanh")

    err_chain = (chain_q.double() - truth).abs().mean().item()
    err_fused = (fused_q.double() - truth).abs().mean().item()
    assert err_fused <= max(err_chain * 1.05, 1e-4), (err_fused, err_chain)
    assert fused_q.shape == x.shape
    assert fused_s.shape == (x.shape[0],)


@pytest.mark.parametrize("group_size", [16, 256])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_convrot_int8_preserves_input_dtype_precision(hip, dtype, group_size):
    """The fused row buffer must round to the input dtype before absmax, like legacy."""
    k = group_size if group_size == 256 else group_size * 4
    idx1 = group_size if group_size == 16 else group_size // 4
    norm = (1.0 / float(group_size)) ** 0.5
    x = torch.zeros(2, k, device=DEV, dtype=dtype)
    x[0, 0] = 1.001
    x[1, idx1] = 3.141
    h = _build_hadamard(group_size, device=DEV, dtype=dtype)

    q_hip, scales_hip = hip.quantize_and_rotate_rowwise(x, h, group_size)
    q_eager, scales_eager = eager_quantize_and_rotate_rowwise(x, h, group_size)

    values = torch.stack((x[0, 0], x[1, idx1]))
    expected_rowmax = (values.float() * norm).to(dtype).float().abs()
    torch.testing.assert_close(scales_hip.reshape(-1) * 127.0, expected_rowmax, rtol=1e-6, atol=0)
    torch.testing.assert_close(scales_hip, scales_eager, rtol=1e-6, atol=0)
    assert (q_hip.int() - q_eager.int()).abs().max().item() <= 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_convrot_int4_preserves_input_dtype_precision(hip, dtype):
    """The W4A4 quantizer shares the dtype-correct fused rotation buffer."""
    group = 16
    weight = torch.zeros(2, 64, device=DEV, dtype=dtype)
    weight[0, 0] = 1.001
    weight[1, 16] = 3.141

    q_hip, scales_hip = hip.quantize_convrot_w4a4_weight(weight, group)
    with ck.use_backend("eager"):
        q_eager, scales_eager = ck.quantize_convrot_w4a4_weight(weight, group)

    assert torch.equal(q_hip, q_eager)
    values = torch.stack((weight[0, 0], weight[1, 16]))
    expected_rowmax = (values.float() * 0.25).to(dtype).float().abs()
    torch.testing.assert_close(scales_hip * 7.0, expected_rowmax, rtol=1e-6, atol=0)
    torch.testing.assert_close(scales_hip, scales_eager, rtol=2e-3, atol=0)


@pytest.mark.parametrize("group_size", [16, 64, 256])
def test_convrot_w4a4_weight_quant_close_to_eager(hip, group_size):
    """The fused rotation runs in fp32; eager rotates in the weight dtype.

    Codes may therefore differ by one level, but no more.
    """
    torch.manual_seed(0)

    w = torch.randn(256, 1024, device=DEV, dtype=torch.bfloat16)

    qw_h, ws_h = hip.quantize_convrot_w4a4_weight(w, group_size)
    with ck.use_backend("eager"):
        qw_e, ws_e = ck.quantize_convrot_w4a4_weight(w, group_size)

    assert qw_h.shape == qw_e.shape
    codes_h = _unpack_int4_row_major(qw_h).int()
    codes_e = _unpack_int4_row_major(qw_e).int()

    delta = (codes_h - codes_e).abs()
    assert delta.max().item() <= 1
    assert (delta > 0).float().mean().item() < 0.02

    torch.testing.assert_close(ws_h, ws_e, rtol=1e-2, atol=0)


@pytest.mark.parametrize(("m", "n", "k"), [(128, 512, 512), (512, 256, 1024), (333, 512, 512)])
@needs_wmma
def test_convrot_w4a4_linear_matches_eager(hip, m, n, k):
    torch.manual_seed(0)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)

    qw, ws = hip.quantize_convrot_w4a4_weight(w, 256)
    out = hip.convrot_w4a4_linear(x, qw, ws, None, 256)

    with ck.use_backend("eager"):
        qw_e, ws_e = ck.quantize_convrot_w4a4_weight(w, 256)
        ref = ck.convrot_w4a4_linear(x, qw_e, ws_e, None, 256)

    assert out.shape == (m, n)
    # W4A4 has 15 levels per operand, so agreement is coarse: this asserts the
    # kernel computes the same function, not that it rounds identically.
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.25 * scale


def test_convrot_w4a4_roundtrip(hip):
    torch.manual_seed(0)
    w = torch.randn(128, 512, device=DEV, dtype=torch.bfloat16)

    qw, ws = hip.quantize_convrot_w4a4_weight(w, 256)
    deq = hip.dequantize_convrot_w4a4_weight(qw, ws, 256, output_dtype=torch.float32)

    assert deq.shape == w.shape
    rel = (deq - w.float()).norm() / w.float().norm()
    assert rel < 0.2  # int4 weight fidelity


# ---------------------------------------------------------------------------
# Grouped W4A8 over the INT8 GEMM
# ---------------------------------------------------------------------------

def _quantize_w4a8(n, k, **kwargs):
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16) * 0.02
    return w, eager_w4a8.quantize_w4a8_int8_weight(w, **kwargs)


@pytest.mark.parametrize("group_size", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("scale_dtype", [torch.float8_e4m3fn, torch.float32])
@pytest.mark.parametrize("codebook", [False, True])
def test_w4a8_int4_decode_is_bit_exact(hip, group_size, scale_dtype, codebook):
    """The decode rounds one value at a time, so it must agree with eager exactly."""
    torch.manual_seed(0)
    _, (qdata, s_rel, _, _, cb) = _quantize_w4a8(
        128, 512, group_size=group_size, scale_dtype=scale_dtype, codebook=codebook
    )

    out = hip._dequant_int4_grouped_to_int8(qdata, s_rel, cb, group_size)
    ref = eager_w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, cb, group_size)

    assert out.shape == ref.shape and out.dtype == torch.int8
    assert torch.equal(out, ref)


@pytest.mark.parametrize("symmetric", [True, False])
def test_w4a8_dequantize_weight_matches_eager(hip, symmetric):
    torch.manual_seed(0)
    w, (qdata, s_rel, s_channel, correction, cb) = _quantize_w4a8(
        128, 512, symmetric=symmetric, codebook=symmetric
    )
    kwargs = {"codebook": cb, "correction": correction, "output_dtype": torch.bfloat16}

    out = hip.dequantize_w4a8_int8_weight(qdata, s_rel, s_channel, **kwargs)
    ref = eager_w4a8.dequantize_w4a8_int8_weight(qdata, s_rel, s_channel, **kwargs)

    torch.testing.assert_close(out.float(), ref.float(), rtol=0, atol=0)
    rel = (out.float() - w.float()).norm() / w.float().norm()
    assert rel < 0.2  # int4 weight fidelity


@pytest.mark.parametrize(("m", "n", "k"), [(1, 256, 512), (17, 512, 256), (256, 1024, 512)])
@pytest.mark.parametrize("bias", [False, True])
@needs_wmma
def test_w4a8_linear_matches_eager(hip, m, n, k, bias):
    torch.manual_seed(0)
    _, (qdata, s_rel, s_channel, correction, cb) = _quantize_w4a8(n, k)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    bias_t = torch.randn(n, device=DEV, dtype=torch.bfloat16) if bias else None
    kwargs = {
        "codebook": cb,
        "correction": correction,
        "bias": bias_t,
        "out_dtype": torch.bfloat16,
    }

    out = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, **kwargs)
    ref = eager_w4a8.w4a8_int8_linear(x, qdata, s_rel, s_channel, **kwargs)

    assert out.shape == (m, n)
    # Both decode the weight identically and differ only in how the activation
    # quantizer rounds, so compare with an int8-sized tolerance.
    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale


@pytest.mark.parametrize(("n", "chunk_cols"), [(1024, 256), (1280, 512), (1152, 384)])
@pytest.mark.parametrize("m", [4, 192], ids=["gemv", "wmma"])
@needs_wmma
def test_w4a8_linear_chunking_does_not_change_the_result(hip, monkeypatch, n, chunk_cols, m):
    """Each chunk writes an N-column slice of the output through ldc, so a chunk
    boundary (including a short trailing one) must not disturb its neighbours."""
    torch.manual_seed(0)
    k = 512
    _, (qdata, s_rel, s_channel, _, cb) = _quantize_w4a8(n, k)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    monkeypatch.setattr(hip, "_w4a8_chunk_cols", lambda *_: n)
    one_pass = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb, bias=bias)
    monkeypatch.setattr(hip, "_w4a8_chunk_cols", lambda *_: chunk_cols)
    chunked = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb, bias=bias)

    assert chunked.shape == (m, n)
    assert torch.equal(chunked, one_pass)


@pytest.mark.parametrize("act", ["gelu_tanh", "rms_norm", "swiglu", "situ"])
@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("m", [1, 9, 600], ids=["gemv", "small", "prefill"])
@needs_wmma
def test_w4a8_linear_fuses_the_input_act(hip, monkeypatch, act, bits, m):
    """The ConvRot quantizer applies the activation on every row count, so the
    eager activation must never run."""
    torch.manual_seed(0)
    n, k = 512, 4096
    _, (qdata, s_rel, s_channel, _, cb) = _quantize_w4a8(n, k, bits=bits)
    w = torch.randn(k, device=DEV, dtype=torch.bfloat16)
    if act in _GATED_ACTS:
        x = _gated_input(act, m, k, torch.bfloat16)
        activated = _GATED_ACTS[act](x)
    else:
        x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16) * 3.0
        activated = (torch.nn.functional.rms_norm(x, (k,), weight=w, eps=1e-6)
                     if act == "rms_norm" else torch.nn.functional.gelu(x, approximate="tanh"))

    ref = hip.w4a8_int8_linear(activated, qdata, s_rel, s_channel, codebook=cb)

    def eager_act(x, input_act, *args):
        assert input_act in (None, "none"), input_act
        return x

    monkeypatch.setattr(hip, "_apply_input_act", eager_act)
    out = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb,
                               input_act=act, input_act_weight=w, input_act_eps=1e-6)

    assert out.shape == (m, n)
    # the kernel evaluates the activation in fp32, the reference rounds it to bf16 first
    assert ((out.float() - ref.float()).norm() / ref.float().norm()).item() < 0.03


@pytest.mark.parametrize(("m", "n", "k", "group_size"),
                         [(1, 256, 512, 16), (3, 768, 1024, 16), (8, 512, 2048, 32),
                          (2, 384, 2048, 128), (1, 512, 1104, 16)])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@needs_wmma
def test_w4a8_decode_gemv_matches_the_chunked_path(hip, monkeypatch, m, n, k, group_size, bias,
                                                   out_dtype):
    """The GEMV decodes the weight in registers instead of through the INT8
    workspace, but lands on the same int8 grid and runs the same epilogue, so the
    two paths have to agree bit for bit rather than merely closely.

    K=1104 leaves a half-row that is not 16-byte aligned, which is the only case
    that reaches the GEMV's one-vector-per-lane loop."""
    torch.manual_seed(0)
    convrot = 256 if k % 256 == 0 else 16
    _, (qdata, s_rel, s_channel, _, cb) = _quantize_w4a8(
        n, k, group_size=group_size, convrot_groupsize=convrot
    )
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    bias_t = torch.randn(n, device=DEV, dtype=out_dtype) if bias else None
    kwargs = {
        "codebook": cb,
        "bias": bias_t,
        "group_size": group_size,
        "convrot_groupsize": convrot,
        "out_dtype": out_dtype,
    }

    # A launcher that declined would leave both calls on the chunked path, where
    # the comparison below passes without the GEMV having run at all.
    taken = []
    launch = hip._C.w4a8_codebook_gemv

    def record(*args):
        taken.append(launch(*args))
        return taken[-1]

    monkeypatch.setattr(hip._C, "w4a8_codebook_gemv", record)

    got = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, **kwargs)
    assert taken == [True]
    monkeypatch.setattr(hip, "_W4A8_GEMV_MAX_ROWS", 0)
    chunked = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, **kwargs)

    assert got.shape == (m, n)
    assert torch.equal(got, chunked)


@needs_wmma
def test_w4a8_decode_gemv_declines_what_it_cannot_take(hip):
    """The launcher answers for its own envelope so the caller never has to predict
    it, and a decline has to leave the output alone rather than half-write it."""
    n, k = 256, 512
    torch.manual_seed(0)

    def call(m, group_size):
        _, (qdata, s_rel, s_channel, _, cb) = _quantize_w4a8(n, k, group_size=group_size)
        cb_arg = cb.to(device=DEV, dtype=torch.float32).reshape(-1).contiguous()
        s_channel_arg = s_channel.to(device=DEV, dtype=torch.float32).reshape(-1).contiguous()
        xq = torch.zeros(m, k, device=DEV, dtype=torch.int8)
        xs = torch.ones(m, device=DEV, dtype=torch.float32)
        out = torch.full((m, n), float("nan"), device=DEV, dtype=torch.bfloat16)
        used = hip._C.w4a8_codebook_gemv(
            hip._dl(xq), hip._dl(qdata), hip._dl(s_rel.view(torch.uint8)), hip._dl(cb_arg),
            hip._dl(s_channel_arg), hip._dl(xs), None, hip._dl(out),
            m, n, k, group_size, hip.DTYPE_TO_CODE[torch.bfloat16], 0,
        )
        return used, out

    used, out = call(hip._W4A8_GEMV_MAX_ROWS, 16)
    assert used and not out.isnan().any()
    # One row past the accumulator array, and a group finer than one 16-column vector.
    for m, group_size in ((hip._W4A8_GEMV_MAX_ROWS + 1, 16), (1, 8)):
        used, out = call(m, group_size)
        assert not used
        assert out.isnan().all()


def test_w4a8_chunk_cols_stays_within_its_bounds(hip):
    n, k, dev = 12288, 3072, torch.device(DEV, torch.cuda.current_device())
    cols = hip._w4a8_chunk_cols(1, n, k, dev)
    assert cols < n
    assert cols % 128 == 0
    assert hip._W4A8_MIN_CHUNK_COLS <= cols <= hip._W4A8_MAX_CHUNK_COLS
    # Enough rows that the GEMM, not the decode, sets the cost.
    assert hip._w4a8_chunk_cols(hip._W4A8_CHUNK_MAX_ROWS + 1, n, k, dev) == n
    # A weight no wider than one chunk is decoded in one pass either way.
    assert hip._w4a8_chunk_cols(1, cols // 2, k, dev) == cols // 2
    # A deep K keeps the floor rather than shrinking the GEMM's N grid, and a
    # shallow one keeps the cap rather than widening a chunk pointlessly.
    assert hip._w4a8_chunk_cols(1, n, 1 << 20, dev) == hip._W4A8_MIN_CHUNK_COLS
    assert hip._w4a8_chunk_cols(1, 1 << 20, 16, dev) == hip._W4A8_MAX_CHUNK_COLS


@pytest.mark.parametrize("m", [4, 192], ids=["gemv", "wmma"])
@needs_wmma
def test_w4a8_realigns_an_offset_qdata(hip, m):
    """The decode reads packed weights as uint2, so qdata has to start aligned;
    contiguous() is a no-op on a slice that does not."""
    torch.manual_seed(0)
    n, k = 256, 512
    _, (qdata, s_rel, s_channel, _, cb) = _quantize_w4a8(n, k)
    offset = _offset_copy(qdata)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)

    assert torch.equal(
        hip._dequant_int4_grouped_to_int8(offset, s_rel, cb, 16),
        hip._dequant_int4_grouped_to_int8(qdata, s_rel, cb, 16),
    )
    assert torch.equal(
        hip.w4a8_int8_linear(x, offset, s_rel, s_channel, codebook=cb),
        hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=cb),
    )


@needs_wmma
def test_w4a8_consumes_a_row_chunked_quantize(hip):
    """The shared packer rotates and packs in row chunks and pins one codebook across
    them. HIP owns no part of that, so what it must keep proving is that it decodes
    whatever comes out, including a table reused across a requantize."""
    torch.manual_seed(0)
    k = 2048
    n = eager_w4a8._QUANT_ROW_ELEM_BUDGET // k + 512  # over the packer's row budget
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16) * 0.02
    qdata, s_rel, _, _, cb = eager_w4a8.quantize_w4a8_int8_weight(w)
    assert cb is not None

    assert torch.equal(
        hip._dequant_int4_grouped_to_int8(qdata, s_rel, cb, 16),
        eager_w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, cb, 16),
    )

    # A LoRA-style reload pins the earlier table instead of choosing a new one.
    updated = w + torch.randn_like(w) * 0.002
    packed = eager_w4a8.quantize_w4a8_int8_weight(updated, codebook_tensor=cb)
    x = torch.randn(64, k, device=DEV, dtype=torch.bfloat16)
    out = hip.w4a8_int8_linear(x, packed[0], packed[1], packed[2], codebook=packed[4])
    ref = eager_w4a8.w4a8_int8_linear(x, packed[0], packed[1], packed[2], codebook=packed[4])

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale


# ---------------------------------------------------------------------------
# Fused W4A8 / W6A8 requantize
# ---------------------------------------------------------------------------

_W6_KWARGS = {"bits": 6, "codebook": False, "scale_search": False}


def _requant_inputs(n, k, dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    w = torch.randn(n, k, device=DEV, dtype=dtype) * 0.02
    cb = eager_w4a8._decide_codebook(w, eager_rotate_int8_convrot_weight, 16, 256)
    return w, cb


def _requires_fused_requant(hip, w, group_size=16):
    """The wrapper falls back to the eager packer when the device's LDS budget declines
    this K, which would leave a test exercising eager under the kernel's name."""
    assert hip._requant_supported(w.shape[1], group_size, w.device, w.dtype)


def _assert_same_packed(out, ref):
    """Bit equality across the packed tuple, reaching the fp8 scales through uint8."""
    for got, want in zip(out, ref, strict=True):
        if want is None:
            assert got is None
        elif want.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        else:
            assert torch.equal(got, want)


def _assert_requant_close(out, ref, w, group_size):
    """The kernel repeats eager's arithmetic, division for division, so it has to
    reproduce eager's scales and codes, not merely land near them.

    One thing it cannot reproduce, and it is rounding order rather than arithmetic:
    the summation order of eager's group reductions, which is torch's, not a
    sequential accumulate. That moves an ALS group scale by an ulp, and an ulp is
    visible only where the scale sat on an e4m3 rounding boundary -- so a handful of
    groups shift one e4m3 code, and the int8 levels of those groups move with it.
    Anything wider than that is a real divergence.

    eager's ConvRot is a second such source, but it is the *reference* that is the
    less accurate side there, so it gets its own bound rather than being folded into
    this one -- see ``_assert_requant_close_up_to_eager_convrot``.
    """
    torch.testing.assert_close(out[2], ref[2], rtol=1e-5, atol=0)
    _assert_requant_codes_and_decode(out, ref, w, group_size)


# kernel-vs-eager s_channel bounds for the ConvRot comparison below.
_EAGER_CONVROT_MAX_REL = 2e-4
_EAGER_CONVROT_MAX_FRACTION = 0.05


def _assert_requant_close_up_to_eager_convrot(out, ref, w, group_size, dtype):
    """Same contract, against a reference whose ConvRot is the less accurate side.

    eager rotates a weight by multiplying it by the Hadamard matrix through torch,
    which tiles the 256-term sum; the kernel runs the same transform as an FHT in
    registers. The two are the same sum in a different order, so on an element that
    sits exactly on a weight-dtype rounding boundary they land an ulp apart -- and
    because a 6-bit group's ALS scale weights one element's rounding error by
    ``|q| / sum(q^2)``, a single such ulp reaches ~1e-4 of s_channel, well past the
    rtol=1e-5 above.

    Which side is right is not a matter of opinion, and this asserts it rather than
    assuming it: across dtype, group_size and shape combinations the kernel's
    s_channel sits far inside rtol=1e-5 of an exactly accumulated rotation, while
    against eager's own rotation it differs by up to the bound below. The
    exact-rotation result is the reason the bound exists at all, since it is what
    makes eager the side carrying the error.

    Both bounds are asserted rather than one replacing the other. The envelope alone
    would tolerate a kernel that had quietly got worse by the same order, so
    ``test_w6a8_fused_quantize_matches_eager`` additionally re-runs the comparison
    against an exactly rotated reference under the original rtol=1e-5. That is what
    keeps this from being a loosened bound in disguise: the strict contract is
    enforced in the same test, against the reference that is actually correct.
    """
    delta = (out[2].float() - ref[2].float()).abs()
    differing = int((delta > 0).sum())
    if differing:
        rel = (delta / ref[2].float().abs().clamp(min=1e-30)).max().item()
        # The known bound, with a little room for shapes not covered. Rounded up
        # so the assertion reads as "this is the known bound" rather than as a
        # tolerance fitted to the worst case observed.
        assert rel <= _EAGER_CONVROT_MAX_REL, (
            f"group_size={group_size} {dtype}: s_channel differs from eager's by "
            f"{rel:.3e} relative, above the known {_EAGER_CONVROT_MAX_REL:.3e} bound "
            f"from eager's own ConvRot rounding ({differing}/{out[2].numel()} elements)"
        )
        assert differing <= max(8, out[2].numel() * _EAGER_CONVROT_MAX_FRACTION), (
            f"group_size={group_size} {dtype}: {differing} of {out[2].numel()} "
            f"s_channel elements differ from eager, above the known "
            f"{_EAGER_CONVROT_MAX_FRACTION:.2%}"
        )
    _assert_requant_codes_and_decode(out, ref, w, group_size)


def _assert_requant_codes_and_decode(out, ref, w, group_size):
    """The parts of the contract that hold regardless of which reference is used:
    the e4m3 scales, the requantized int8 grid, and faithfulness to the weight.
    """
    srel_delta = (out[1].view(torch.uint8).int() - ref[1].view(torch.uint8).int()).abs()
    assert srel_delta.max() <= 1
    assert srel_delta.count_nonzero() <= max(8, srel_delta.numel() // 1000)

    grid = eager_w4a8._dequant_int4_grouped_to_int8(ref[0], ref[1], ref[4], group_size)
    grid_out = eager_w4a8._dequant_int4_grouped_to_int8(out[0], out[1], out[4], group_size)
    assert (grid_out != grid).count_nonzero() <= max(8, grid.numel() // 1000)
    assert out[3] is None and ref[3] is None

    # ...and the decode is no less faithful to the weight than eager's.
    def rel(packed):
        decoded = ck.dequantize_w4a8_int8_weight(
            packed[0], packed[1], packed[2], packed[4], None, group_size, 256, torch.float32
        )
        return ((decoded - w.float()).norm() / w.float().norm()).item()

    assert rel(out) <= rel(ref) * 1.001


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("n", "k"), [(64, 256), (33, 512), (128, 1024), (96, 4096), (16, 16640)])
def test_w4a8_fused_quantize_matches_eager(hip, dtype, n, k):
    w, cb = _requant_inputs(n, k, dtype)
    _requires_fused_requant(hip, w)
    ref = eager_w4a8.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    out = hip.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    _assert_requant_close(out, ref, w, 16)


def _exactly_rotated(weight, group_size):
    """Eager's ConvRot with the sum accumulated exactly, then rounded once.

    Drop-in for ``rotate_int8_convrot_weight``: same layout, same dtype, same single
    rounding at the end -- only the 256-term accumulation is exact rather than
    torch's tiled fp32 one.

    Used as the reference that *is* correct, so the W6A8 test can enforce upstream's
    own rtol=1e-5 against something. See
    ``_assert_requant_close_up_to_eager_convrot`` for the measurement that says which
    of the two rotations is the accurate one.
    """
    h = _build_hadamard(group_size, device=weight.device, dtype=weight.dtype)
    rows, cols = weight.shape
    grouped = weight.reshape(rows, cols // group_size, group_size)
    return torch.matmul(grouped.double(), h.t().double()).to(weight.dtype).reshape(rows, cols)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [16, 32, 64])
@pytest.mark.parametrize(("n", "k"), [(64, 256), (33, 512), (384, 1024), (40, 16640)])
def test_w6a8_fused_quantize_matches_eager(hip, dtype, group_size, n, k, monkeypatch):
    """40x16640 bf16 holds a group whose first ALS step divides exactly onto a .5 tie.
    A reciprocal-multiply there rounds the other way and moves the whole row's
    s_channel by about 1%, so the shape pins the correctly rounded division.

    The reference is eager, unmodified -- upstream's contract, kept. What differs from
    a naive run of that contract is one bound, on s_channel, and only because eager's
    ConvRot is the less accurate of the two: see
    ``_assert_requant_close_up_to_eager_convrot`` for the measurement and the reason.

    The second half of the test re-runs the comparison against an exactly rotated
    reference under upstream's original rtol=1e-5, so the envelope above cannot be
    used to hide a kernel that got worse by a comparable amount.
    """
    w, _ = _requant_inputs(n, k, dtype)
    _requires_fused_requant(hip, w, group_size)

    ref = eager_w4a8.quantize_w4a8_int8_weight(w, group_size, **_W6_KWARGS)
    out = hip.quantize_w4a8_int8_weight(w, group_size, **_W6_KWARGS)
    assert out[4] is None and out[0].shape == ref[0].shape
    _assert_requant_close_up_to_eager_convrot(out, ref, w, group_size, dtype)

    # ...and under the exact reference, at upstream's own rtol. Patched only across the
    # ref call: the fused kernel path never reaches eager's rotation, and the patch is
    # undone so the shape below cannot be blamed on it if that ever changes.
    monkeypatch.setattr(eager_w4a8, "rotate_int8_convrot_weight", _exactly_rotated)
    ref_exact = eager_w4a8.quantize_w4a8_int8_weight(w, group_size, **_W6_KWARGS)
    monkeypatch.undo()
    _assert_requant_close(out, ref_exact, w, group_size)


@pytest.mark.parametrize(("bits", "group_size"), [(4, 16), (6, 32)])
def test_wxa8_fused_quantize_rotates_in_the_kernel(hip, bits, group_size, monkeypatch):
    """The point of the fused kernel is that no rotated copy of the weight is
    materialized, so the eager rotation must not run once the codebook is pinned."""
    w, cb = _requant_inputs(64, 1024)
    _requires_fused_requant(hip, w, group_size)

    def _refuse(*_args, **_kwargs):
        raise AssertionError("eager rotation ran on the fused path")

    monkeypatch.setattr(hip._eager, "rotate_int8_convrot_weight", _refuse)
    kwargs = {"codebook_tensor": cb} if bits == 4 else _W6_KWARGS
    hip.quantize_w4a8_int8_weight(w, group_size, **kwargs)


@pytest.mark.parametrize(
    ("tag", "dtype", "kwargs"),
    [
        ("asymmetric", torch.bfloat16, {"symmetric": False}),
        ("uniform", torch.bfloat16, {"codebook": False}),
        ("fp32_scale", torch.bfloat16, {"scale_dtype": torch.float32}),
        ("group_size_32", torch.bfloat16, {"group_size": 32}),
        ("w6_scale_search", torch.bfloat16, {"bits": 6, "codebook": False}),
        ("w6_fp32_scale", torch.bfloat16, {**_W6_KWARGS, "scale_dtype": torch.float32}),
        ("w6_fp32_weight", torch.float32, _W6_KWARGS),
    ],
)
def test_wxa8_fused_quantize_declines_off_the_default_layout(hip, tag, dtype, kwargs, monkeypatch):
    """The kernels implement the layouts CUDA's do. Everything else has to reach the
    shared packer unchanged, not a near-miss fast path.

    The kernel entries are stubbed rather than inferred from output equality: the
    paths agree to an ulp, so equality alone would keep passing if a gate ever let
    one of these layouts through.
    """
    w, _ = _requant_inputs(64, 512, dtype)
    kwargs = {"convrot_groupsize": 256, **kwargs}

    def _refuse(*_args, **_kwargs):
        raise AssertionError(f"kernel path taken for {tag}")

    monkeypatch.setattr(hip, "_fused_quantize_wxa8", _refuse)
    monkeypatch.setattr(hip, "_quantize_w4a8_staged", _refuse)
    ref = eager_w4a8.quantize_w4a8_int8_weight(w, **kwargs)
    out = hip.quantize_w4a8_int8_weight(w, **kwargs)

    _assert_same_packed(out, ref)


def _refuse_path(name):
    def _refuse(*_args, **_kwargs):
        raise AssertionError(f"{name} path taken")

    return _refuse


def _shrink_fused_lds(hip, monkeypatch):
    monkeypatch.setattr(hip, "_wxa8_requant_max_k", {})
    monkeypatch.setattr(hip._C, "wxa8_requant_max_k", lambda group_size: 256)


def test_wxa8_fused_quantize_declines_a_row_wider_than_lds(hip, monkeypatch):
    """The rotated row and the group scales sit in LDS, so K is bounded per device.
    Past the budget the wrapper must hand the row to the staged kernel instead of
    launching something that cannot fit.

    Declining the budget and consulting it are two claims: the fused entry is
    stubbed so the second one is asserted rather than inferred from a shape the two
    paths happen to agree on.
    """
    w, cb = _requant_inputs(8, 512)
    _shrink_fused_lds(hip, monkeypatch)
    assert not hip._requant_supported(512, 16, w.device, w.dtype)

    monkeypatch.setattr(hip, "_fused_quantize_wxa8", _refuse_path("fused"))
    monkeypatch.setattr(hip, "_quantize_w4a8_chunked", _refuse_path("eager"))
    ref = eager_w4a8.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    out = hip.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    _assert_requant_close(out, ref, w, 16)


@pytest.mark.parametrize(
    ("dtype", "k"),
    [
        (torch.float32, 1024),
        (torch.float32, 51200),
        (torch.float32, 188160),
        (torch.float16, 188160),
        (torch.bfloat16, 188160),
    ],
)
def test_w4a8_staged_quantize_matches_eager(hip, dtype, k, monkeypatch):
    """fp32 weights and rows too wide for the fused LDS row take the staged kernel.
    The weights are strided and the row budget forces several blocks with a short
    last one, so each block has to land in its own output slice."""
    torch.manual_seed(0)
    w = (torch.randn(5, 2 * k, device=DEV, dtype=dtype) * 0.02)[:, ::2]
    cb = eager_w4a8._decide_codebook(w, eager_rotate_int8_convrot_weight, 16, 256)
    monkeypatch.setattr(hip, "_QUANT_ROW_ELEM_BUDGET", 2 * k)
    monkeypatch.setattr(hip, "_fused_quantize_wxa8", _refuse_path("fused"))
    monkeypatch.setattr(hip, "_quantize_w4a8_chunked", _refuse_path("eager"))
    ref = eager_w4a8.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    out = hip.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    _assert_requant_close(out, ref, w, 16)


@pytest.mark.parametrize("unavailable", ["binding", "lds"])
def test_w4a8_staged_quantize_falls_back_to_eager(hip, unavailable, monkeypatch):
    """Without the staged kernel, or past its K limit, the eager packer still runs."""
    w, cb = _requant_inputs(8, 512)
    _shrink_fused_lds(hip, monkeypatch)
    if unavailable == "binding":
        monkeypatch.setattr(hip, "_W4A8_STAGED_QUANT", False)
    else:
        monkeypatch.setattr(hip, "_W4A8_STAGED_MAX_K", 0)
    monkeypatch.setattr(hip, "_quantize_w4a8_staged", _refuse_path("staged"))
    ref = eager_w4a8.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    out = hip.quantize_w4a8_int8_weight(w, 16, convrot_groupsize=256, codebook_tensor=cb)
    _assert_same_packed(out, ref)


def test_w4a8_staged_quantize_stochastic_rounding_is_seeded(hip, monkeypatch):
    w, cb = _requant_inputs(128, 512, torch.float32)
    monkeypatch.setattr(hip, "_QUANT_ROW_ELEM_BUDGET", 50 * 512)
    monkeypatch.setattr(hip, "_quantize_w4a8_chunked", _refuse_path("eager"))
    kwargs = {"convrot_groupsize": 256, "codebook_tensor": cb}
    a = hip.quantize_w4a8_int8_weight(w, 16, stochastic_rounding=7, **kwargs)[0]
    b = hip.quantize_w4a8_int8_weight(w, 16, stochastic_rounding=7, **kwargs)[0]
    c = hip.quantize_w4a8_int8_weight(w, 16, stochastic_rounding=8, **kwargs)[0]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


@pytest.mark.parametrize("stochastic_rounding", [0, 5])
@pytest.mark.parametrize(("dtype", "k"), [(torch.float32, 1024), (torch.bfloat16, 188160)])
def test_w4a8_staged_quantize_is_graph_capturable(hip, dtype, k, stochastic_rounding, monkeypatch):
    torch.manual_seed(0)
    w = torch.randn(5, k, device=DEV, dtype=dtype) * 0.02
    cb = eager_w4a8._decide_codebook(w, eager_rotate_int8_convrot_weight, 16, 256)
    monkeypatch.setattr(hip, "_QUANT_ROW_ELEM_BUDGET", 2 * k)
    monkeypatch.setattr(hip, "_quantize_w4a8_chunked", _refuse_path("eager"))
    kwargs = {
        "convrot_groupsize": 256,
        "codebook_tensor": cb,
        "stochastic_rounding": stochastic_rounding,
    }
    expected = hip.quantize_w4a8_int8_weight(w, 16, **kwargs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        hip.quantize_w4a8_int8_weight(w, 16, **kwargs)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = hip.quantize_w4a8_int8_weight(w, 16, **kwargs)
    graph.replay()
    torch.cuda.synchronize()
    _assert_same_packed(captured, expected)


def test_wxa8_fused_quantize_realigns_an_offset_weight(hip):
    """The rotation reads 16-byte vectors, so a weight that starts off that alignment
    has to be realigned rather than read misaligned."""
    w, cb = _requant_inputs(64, 1024)
    backing = torch.empty(w.numel() + 1, device=DEV, dtype=w.dtype)
    offset = backing[1:].view_as(w)
    offset.copy_(w)
    assert offset.data_ptr() % 16 != 0

    kwargs = {"convrot_groupsize": 256, "codebook_tensor": cb}
    _assert_same_packed(
        hip.quantize_w4a8_int8_weight(offset, 16, **kwargs),
        hip.quantize_w4a8_int8_weight(w, 16, **kwargs),
    )


@pytest.mark.parametrize(("bits", "group_size"), [(4, 16), (6, 32)])
def test_wxa8_fused_quantize_stochastic_rounding_is_seeded(hip, bits, group_size):
    """A seed has to reproduce, and two seeds have to disagree, or the draw is not
    doing the job it was added for."""
    w, cb = _requant_inputs(128, 512)
    _requires_fused_requant(hip, w, group_size)
    kwargs = {"codebook_tensor": cb} if bits == 4 else _W6_KWARGS
    a = hip.quantize_w4a8_int8_weight(w, group_size, stochastic_rounding=7, **kwargs)[0]
    b = hip.quantize_w4a8_int8_weight(w, group_size, stochastic_rounding=7, **kwargs)[0]
    c = hip.quantize_w4a8_int8_weight(w, group_size, stochastic_rounding=8, **kwargs)[0]

    assert torch.equal(a, b)
    assert not torch.equal(a, c)


@pytest.mark.parametrize(("bits", "group_size"), [(4, 16), (6, 32)])
def test_wxa8_fused_quantize_stochastic_rounding_is_unbiased(hip, bits, group_size):
    """Round-to-nearest carries a fixed per-weight bias: the same weight always lands
    on the same code, so a merged delta smaller than the quantization step rounds away
    every time. The seeded draw is unbiased instead, so averaging decodes over seeds
    closes on the original weight where a single nearest decode cannot."""
    w, cb = _requant_inputs(128, 512)
    _requires_fused_requant(hip, w, group_size)
    kwargs = {"codebook_tensor": cb} if bits == 4 else _W6_KWARGS
    reference = w.float()

    def decode(packed):
        return ck.dequantize_w4a8_int8_weight(
            packed[0], packed[1], packed[2], packed[4], None, group_size, 256, torch.float32
        )

    def rel(decoded):
        return ((decoded - reference).norm() / reference.norm()).item()

    nearest = decode(hip.quantize_w4a8_int8_weight(w, group_size, **kwargs))
    draws = torch.zeros_like(reference)
    seeds = 32
    for seed in range(1, seeds + 1):
        draws += decode(
            hip.quantize_w4a8_int8_weight(w, group_size, stochastic_rounding=seed, **kwargs)
        )

    assert rel(draws / seeds) < 0.6 * rel(nearest)


def test_w6a8_requantize_from_float_uses_the_fused_kernel(hip, monkeypatch):
    """ComfyUI's LoRA path requantizes through the layout, which turns the scale search
    off; that is the call the 6-bit kernel exists for, so it must reach it."""
    w, _ = _requant_inputs(384, 1024)
    qt = QuantizedTensor.from_float(w, "AsymW4A8Int8Layout", bits=6, group_size=32)
    calls = []
    fused = hip._fused_quantize_wxa8
    monkeypatch.setattr(
        hip, "_fused_quantize_wxa8", lambda *a, **k: calls.append(a[1]) or fused(*a, **k)
    )
    rq = qt.requantize_from_float(w)
    assert calls == [6]
    decoded = rq.dequantize().float()
    assert ((decoded - w.float()).norm() / w.float().norm()).item() < 0.03


@needs_wmma
def test_w4a8_linear_asymmetric_matches_eager(hip):
    """The zero-point correction has no INT8 epilogue; that layout runs off the
    dequantized weight, which the eager path does too."""
    torch.manual_seed(0)
    _, (qdata, s_rel, s_channel, correction, cb) = _quantize_w4a8(
        128, 512, symmetric=False, codebook=False
    )
    assert correction is not None
    x = torch.randn(64, 512, device=DEV, dtype=torch.bfloat16)
    kwargs = {"codebook": cb, "correction": correction, "out_dtype": torch.bfloat16}

    out = hip.w4a8_int8_linear(x, qdata, s_rel, s_channel, **kwargs)
    ref = eager_w4a8.w4a8_int8_linear(x, qdata, s_rel, s_channel, **kwargs)

    torch.testing.assert_close(out.float(), ref.float(), rtol=0, atol=0)


@needs_wmma
def test_w4a8_linear_dispatches_to_hip():
    torch.manual_seed(0)
    w = torch.randn(256, 512, device=DEV, dtype=torch.bfloat16) * 0.02
    qdata, params = AsymW4A8Int8Layout.quantize(w)
    x = torch.randn(32, 512, device=DEV, dtype=torch.bfloat16)

    impl = registry.get_implementation(
        "w4a8_int8_linear",
        kwargs={
            "x": x,
            "qdata": qdata,
            "s_rel": params.scale,
            "s_channel": params.s_channel,
            "codebook": params.codebook,
            "correction": params.correction,
            "bias": None,
            "group_size": params.group_size,
            "convrot_groupsize": params.convrot_groupsize,
            "out_dtype": torch.bfloat16,
        },
    )
    assert impl.__module__ == "comfy_kitchen.backends.hip"

    out = torch.nn.functional.linear(x, QuantizedTensor(qdata, "AsymW4A8Int8Layout", params))
    rel = (out.float() - (x @ w.t()).float()).norm() / (x @ w.t()).float().norm()
    assert out.shape == (32, 256)
    assert rel < 0.2


# 0 and 3 are caught by the positivity and divisibility checks. 2 and 12 divide
# their K and only the vector layout rejects them: 2 is under the four scales a
# vector loads, 12 neither divides 16 nor is a multiple of it.
@pytest.mark.parametrize(("group_size", "k"), [(0, 256), (3, 256), (2, 256), (12, 48)])
def test_w4a8_decode_launcher_rejects_an_unsupported_group_size(hip, group_size, k):
    """Each vector loads four group scales, so the wrappers only reach the kernel
    with a group of 4, 8, 16 or a multiple of 16; guard the C++ callers too."""
    qdata = torch.zeros(8, k // 2, dtype=torch.int8, device=DEV)
    s_rel = torch.ones(8, k // max(group_size, 1), dtype=torch.float32, device=DEV)
    out = torch.zeros(8, k, dtype=torch.int8, device=DEV)

    with pytest.raises(RuntimeError, match="group_size"):
        hip._C.dequant_int4_grouped_to_int8(
            hip._dl(qdata), hip._dl(s_rel), 0, None, hip._dl(out), 8, k, group_size,
            hip._stream(qdata),
        )


def _random_w6a8(n, k, group_size, scale_dtype):
    """Arbitrary 6-bit storage: every code and high-plane bit pattern, not only the
    ones a quantizer happens to emit."""
    qdata = torch.randint(-128, 128, (n, k * 3 // 4), dtype=torch.int8, device=DEV)
    s_rel = (torch.rand(n, k // group_size, device=DEV) * 3.5 + 0.25).to(scale_dtype)
    return qdata, s_rel


# K=96 and 1056 give 3K/4-byte rows that are 8- but not 16-byte aligned.
@pytest.mark.parametrize(("k", "group_size"), [(512, 16), (512, 32), (1024, 64), (96, 32),
                                               (1056, 16)])
@pytest.mark.parametrize("scale_dtype", [torch.float8_e4m3fn, torch.float32])
def test_w6a8_decode_is_bit_exact(hip, k, group_size, scale_dtype):
    torch.manual_seed(0)
    qdata, s_rel = _random_w6a8(96, k, group_size, scale_dtype)

    out = hip._dequant_int4_grouped_to_int8(qdata, s_rel, None, group_size)
    ref = eager_w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, None, group_size)

    assert out.shape == (96, k) and out.dtype == torch.int8
    assert torch.equal(out, ref)


# K=512 takes the GEMV's paired 16-byte loads, K=1056 its one-vector fallback.
@pytest.mark.parametrize(("k", "convrot"), [(512, 256), (1056, 16)])
@pytest.mark.parametrize("m", [1, 8, 192, 600])
@pytest.mark.parametrize("scale_dtype", [torch.float8_e4m3fn, torch.float32])
@needs_wmma
def test_w6a8_linear_matches_int8_linear_on_the_decoded_weight(hip, monkeypatch, k, convrot, m,
                                                               scale_dtype):
    """Every W6A8 route decodes to the same int8 grid and runs the same activation
    quantizer and epilogue as int8_linear, so the result has to be bit-identical to
    int8_linear on the eagerly decoded weight."""
    torch.manual_seed(0)
    n = 384
    _, (qdata, s_rel, s_channel, correction, cb) = _quantize_w4a8(
        n, k, bits=6, convrot_groupsize=convrot, scale_dtype=scale_dtype
    )
    assert qdata.shape == (n, k * 3 // 4) and cb is None and correction is None
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    taken = []
    launch = hip._C.w4a8_codebook_gemv

    def record(*args):
        taken.append(launch(*args))
        return taken[-1]

    monkeypatch.setattr(hip._C, "w4a8_codebook_gemv", record)
    monkeypatch.setattr(hip, "_w4a8_chunk_cols", lambda *_: 128)
    got = hip.w4a8_int8_linear(
        x, qdata, s_rel, s_channel, bias=bias, convrot_groupsize=convrot
    )
    int8_weight = eager_w4a8._dequant_int4_grouped_to_int8(qdata, s_rel, None, 16)
    ref = hip.int8_linear(x, int8_weight, s_channel, bias, torch.bfloat16, True, convrot)

    gemv = m <= hip._W4A8_GEMV_MAX_ROWS and scale_dtype == torch.float8_e4m3fn
    assert taken == ([True] if gemv else [])
    assert torch.equal(got, ref)


@pytest.mark.parametrize(
    ("cols", "group_size", "codebook", "match"),
    [(7 * 512 // 8, 16, False, "packed width"),   # 7-bit: no such storage (3K/8 is 3-bit)
     (3 * 512 // 4, 8, False, "6-bit storage needs"),
     (3 * 512 // 4, 16, True, "no codebook")],
    ids=["width", "group", "codebook"],
)
def test_w6a8_bindings_reject_what_the_layout_cannot_hold(hip, cols, group_size, codebook,
                                                          match):
    n, k = 8, 512
    qdata = torch.zeros(n, cols, dtype=torch.int8, device=DEV)
    s_rel = torch.ones(n, k // group_size, dtype=torch.float32, device=DEV)
    out = torch.zeros(n, k, dtype=torch.int8, device=DEV)
    cb = torch.zeros(16, dtype=torch.float32, device=DEV) if codebook else None

    with pytest.raises(RuntimeError, match=match):
        hip._C.dequant_int4_grouped_to_int8(
            hip._dl(qdata), hip._dl(s_rel), 0, None if cb is None else hip._dl(cb),
            hip._dl(out), n, k, group_size, hip._stream(qdata),
        )


@needs_wmma
def test_w6a8_layout_linear_dispatches_to_hip():
    torch.manual_seed(0)
    w = torch.randn(256, 512, device=DEV, dtype=torch.bfloat16) * 0.02
    qt = QuantizedTensor.from_float(w, "AsymW4A8Int8Layout", bits=6)
    assert qt._qdata.shape == (256, 384)
    x = torch.randn(32, 512, device=DEV, dtype=torch.bfloat16)
    params = qt._params

    impl = registry.get_implementation(
        "w4a8_int8_linear",
        kwargs={
            "x": x,
            "qdata": qt._qdata,
            "s_rel": params.scale,
            "s_channel": params.s_channel,
            "codebook": params.codebook,
            "correction": params.correction,
            "bias": None,
            "group_size": params.group_size,
            "convrot_groupsize": params.convrot_groupsize,
            "out_dtype": torch.bfloat16,
        },
    )
    assert impl.__module__ == "comfy_kitchen.backends.hip"

    out = torch.nn.functional.linear(x, qt)
    ref = (x @ w.t()).float()
    assert out.shape == (32, 256)
    assert (out.float() - ref).norm() / ref.norm() < 0.04


def test_quantize_int8_rowwise_matches_eager():
    torch.manual_seed(0)
    x = torch.randn(64, 512, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        q, s = ck.quantize_int8_rowwise(x)
    with ck.use_backend("eager"):
        qe, se = ck.quantize_int8_rowwise(x)

    torch.testing.assert_close(s.float(), se.float(), rtol=1e-2, atol=0)
    assert (q.int() - qe.int()).abs().max().item() <= 1


def test_quantize_int8_tensorwise_matches_eager():
    torch.manual_seed(0)
    x = torch.randn(64, 512, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        q, s = ck.quantize_int8_tensorwise(x)
    with ck.use_backend("eager"):
        qe, se = ck.quantize_int8_tensorwise(x)

    torch.testing.assert_close(s.float().reshape(()), se.float().reshape(()), rtol=1e-2, atol=0)
    assert (q.int() - qe.int()).abs().max().item() <= 1


@pytest.mark.parametrize(
    ("scale_kind", "scale_shape"),
    [
        ("scalar", ()),
        ("elementwise", (3, 4, 32)),
        ("rowwise", (3, 4, 1)),
    ],
)
@pytest.mark.parametrize(
    ("output_dtype_code", "output_dtype"),
    [(0, torch.float32), (1, torch.float16), (2, torch.bfloat16)],
)
def test_dequantize_int8_simple_dtype_matches_eager(
    hip, scale_kind, scale_shape, output_dtype_code, output_dtype
):
    torch.manual_seed(0)
    q = torch.randint(-128, 128, (3, 4, 32), dtype=torch.int8, device=DEV)
    scale = torch.rand(scale_shape, dtype=torch.bfloat16, device=DEV) * 0.02

    out = hip.dequantize_int8_simple_dtype(q, scale, output_dtype_code)
    ref = (q.float() * scale).to(output_dtype)

    assert out.dtype == output_dtype
    assert torch.equal(out, ref), scale_kind


@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize("scale_kind", ["scalar", "rowwise"])
@pytest.mark.parametrize(
    ("output_dtype_code", "output_dtype"),
    [(0, torch.float32), (1, torch.float16), (2, torch.bfloat16)],
)
def test_dequantize_int8_convrot_weight_dtype_matches_eager(
    hip, group_size, scale_kind, output_dtype_code, output_dtype
):
    torch.manual_seed(0)
    q = torch.randint(
        -128, 128, (7, group_size * 2), dtype=torch.int8, device=DEV
    )
    scale_shape = () if scale_kind == "scalar" else (7, 1)
    scale = torch.rand(scale_shape, dtype=torch.float16, device=DEV) * 0.02

    out = hip.dequantize_int8_convrot_weight_dtype(
        q, scale, group_size, output_dtype_code
    )
    with ck.use_backend("eager"):
        ref = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
            q, scale, group_size, output_dtype_code
        )

    assert out.dtype == output_dtype
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-4, atol=2e-4)


def test_int8_dtype_dequant_custom_ops_do_not_fall_back_to_eager(hip, monkeypatch):
    def unexpected_eager(*args, **kwargs):
        raise AssertionError("supported INT8 dequantization fell back to eager")

    monkeypatch.setattr(
        hip._eager, "dequantize_int8_simple_dtype", unexpected_eager
    )
    monkeypatch.setattr(
        hip._eager, "dequantize_int8_convrot_weight_dtype", unexpected_eager
    )

    q = torch.randint(-128, 128, (5, 256), dtype=torch.int8, device=DEV)
    scale = torch.rand(5, 1, dtype=torch.float32, device=DEV) * 0.02
    with ck.use_backend("hip"):
        simple = torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(q, scale, 2)
        convrot = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
            q, scale, 256, 2
        )

    assert simple.shape == q.shape
    assert convrot.shape == q.shape
    torch.cuda.synchronize()


def test_int8_dtype_dequant_empty_inputs_do_not_launch_zero_grids(hip):
    q = torch.empty(0, 256, dtype=torch.int8, device=DEV)
    scale = torch.empty(0, 1, dtype=torch.float32, device=DEV)

    simple = hip.dequantize_int8_simple_dtype(q, scale, 2)
    convrot = hip.dequantize_int8_convrot_weight_dtype(q, scale, 256, 2)

    assert simple.shape == q.shape
    assert convrot.shape == q.shape
    torch.cuda.synchronize()


def test_nvfp4_native_binding_checks_output_layout(hip):
    qx = torch.zeros(16, 8, device=DEV, dtype=torch.uint8)
    scale = torch.ones(1, device=DEV)
    sx = torch.zeros(128, 4, device=DEV, dtype=torch.uint8)
    storage = torch.empty(16 * 16 + 1, device=DEV, dtype=torch.float32)
    for output, message in (
        (storage[:-1].view(16, 16).T, "contiguous"),
        (storage[1:].view(16, 16), "aligned"),
    ):
        with pytest.raises(RuntimeError, match=message):
            hip._C.dequantize_nvfp4(
                hip._dl(qx), hip._dl(scale), hip._dl(sx), hip._dl(output),
                hip.DTYPE_TO_CODE[output.dtype], True, hip._stream(qx),
            )


def test_fp8_quantize_dequantize_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(128, 256, device=DEV, dtype=torch.bfloat16)
    scale = (x.abs().max() / 448).float()

    with ck.use_backend("hip"):
        q = ck.quantize_per_tensor_fp8(x, scale)
        deq = ck.dequantize_per_tensor_fp8(q, scale, torch.bfloat16)

    assert q.dtype == torch.float8_e4m3fn
    rel = (deq.float() - x.float()).norm() / x.float().norm()
    assert rel < 0.1


@pytest.mark.parametrize(
    ("shape", "mshape"),
    [((2, 4096, 3072), (2, 1, 3072)), ((4, 256, 1152), (4, 1, 1152)), ((8, 128), (8, 128))],
)
def test_adaln_matches_eager(shape, mshape):
    torch.manual_seed(0)
    x = torch.randn(*shape, device=DEV, dtype=torch.bfloat16)
    scale = torch.randn(*mshape, device=DEV, dtype=torch.bfloat16)
    shift = torch.randn(*mshape, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out = ck.adaln(x, scale, shift)
    with ck.use_backend("eager"):
        ref = ck.adaln(x, scale, shift)

    # Both results are bf16 and round apart by roughly a ULP regardless of
    # correctness, so comparing them to each other measures only that rounding.
    # Score both against an fp32 reference and require the kernel to be no worse
    # than eager; it reduces in fp32 throughout.
    xf = x.float()
    truth = torch.nn.functional.layer_norm(xf, xf.shape[-1:], eps=1e-6)
    truth = truth * (1 + scale.float()) + shift.float()

    err_hip = (out.float() - truth).norm() / truth.norm()
    err_eager = (ref.float() - truth).norm() / truth.norm()

    assert err_hip < 1e-2
    assert err_hip <= err_eager * 1.1


@pytest.mark.parametrize(
    ("shape", "mshape"),
    [((2, 4096, 3072), (2, 1, 3072)), ((4, 256, 1152), (4, 1, 1152)), ((8, 128), (8, 128))],
)
def test_rms_adaln_matches_eager(shape, mshape):
    """Same kernel as adaln with the mean pinned to zero. Scored the same way."""
    torch.manual_seed(0)
    x = torch.randn(*shape, device=DEV, dtype=torch.bfloat16)
    scale = torch.randn(*mshape, device=DEV, dtype=torch.bfloat16)
    shift = torch.randn(*mshape, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out = ck.rms_adaln(x, scale, shift)
    with ck.use_backend("eager"):
        ref = ck.rms_adaln(x, scale, shift)

    xf = x.float()
    truth = torch.nn.functional.rms_norm(xf, xf.shape[-1:], eps=1e-6)
    truth = truth * (1 + scale.float()) + shift.float()

    err_hip = (out.float() - truth).norm() / truth.norm()
    err_eager = (ref.float() - truth).norm() / truth.norm()

    assert err_hip < 1e-2
    assert err_hip <= err_eager * 1.1


def test_rms_adaln_is_not_adaln(hip):
    """A non-zero-mean row separates the two statistics.

    An rms_adaln silently running the LayerNorm path would pass every
    tolerance test above on zero-mean random input.
    """
    torch.manual_seed(0)
    x = torch.randn(2, 32, 256, device=DEV, dtype=torch.float32) + 5.0
    zero = torch.zeros(2, 1, 256, device=DEV, dtype=torch.float32)

    rms = hip.rms_adaln(x, zero, zero, 1e-6)
    ln = hip.adaln(x, zero, zero, 1e-6)

    assert not torch.allclose(rms, ln, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        rms, torch.nn.functional.rms_norm(x, x.shape[-1:], eps=1e-6), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("split_half", [False, True])
@pytest.mark.parametrize("freqs_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rope_matches_eager(split_half, freqs_dtype):
    """The kernel rotates in fp32 and rounds like eager, which evaluates in the
    freqs dtype, so a narrow freqs dtype has to come out bit-identical. Loose
    tolerances hid a folded round_fp16 that left the fp16 path a rounding short."""
    torch.manual_seed(0)
    batch, heads, seq, dim = 2, 8, 128, 64
    xq = torch.randn(batch, heads, seq, dim, device=DEV, dtype=torch.bfloat16)
    xk = torch.randn(batch, heads, seq, dim, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 1, seq, dim // 2, 2, 2, device=DEV, dtype=freqs_dtype)

    pair = ck.apply_rope_split_half if split_half else ck.apply_rope
    with ck.use_backend("hip"):
        q, k = pair(xq, xk, freqs)
    with ck.use_backend("eager"):
        qr, kr = pair(xq, xk, freqs)

    if freqs_dtype is torch.float32:
        # -ffast-math contracts the split-half add into an fma, one rounding fewer
        # than eager's separate products; immaterial at fp32 width
        torch.testing.assert_close(q.float(), qr.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(k.float(), kr.float(), rtol=2e-2, atol=2e-2)
    else:
        assert torch.equal(q, qr)
        assert torch.equal(k, kr)


# (in-place name, functional sibling, takes a q/k pair, takes a norm weight)
INPLACE_ROPE_OPS = [
    ("apply_rope_", "apply_rope", True, False),
    ("apply_rope1_", "apply_rope1", False, False),
    ("apply_rope_split_half_", "apply_rope_split_half", True, False),
    ("apply_rope_split_half1_", "apply_rope_split_half1", False, False),
    ("rms_rope_", "rms_rope", True, True),
    ("rms_rope1_", "rms_rope1", False, True),
    ("rms_rope_split_half_", "rms_rope_split_half", True, True),
    ("rms_rope_split_half1_", "rms_rope_split_half1", False, True),
]


@pytest.mark.parametrize(
    ("inplace_name", "functional_name", "paired", "has_scale"),
    INPLACE_ROPE_OPS,
    ids=[case[0] for case in INPLACE_ROPE_OPS],
)
def test_rope_inplace_rotates_a_strided_view_where_it_lies(
    hip, inplace_name, functional_name, paired, has_scale
):
    """The in-place entries write through the caller's view, not a copy.

    The result must land on the original storage with the original strides, and
    match the functional path bit for bit.
    """
    torch.manual_seed(0)
    seq, dim = 3, 64
    # A last-dim stride of 2 is exactly what the functional path would copy away.
    q = torch.randn(2, 4, seq, dim * 2, device=DEV, dtype=torch.float16)[..., ::2]
    k = torch.randn(2, 4, seq, dim * 2, device=DEV, dtype=torch.float16)[..., ::2]
    freqs = torch.randn(1, 1, seq, dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = (torch.randn(dim, device=DEV, dtype=torch.float32),) if has_scale else ()

    functional = getattr(hip, functional_name)
    inplace = getattr(hip, inplace_name)
    operands = (q, k) if paired else (q,)
    expected = functional(*(t.clone() for t in operands), freqs, *scale)
    expected = expected if paired else (expected,)

    pointers = tuple(t.data_ptr() for t in operands)
    strides = tuple(t.stride() for t in operands)
    result = inplace(*operands, freqs, *scale)
    result = result if paired else (result,)

    assert tuple(t.data_ptr() for t in result) == pointers
    assert tuple(t.stride() for t in result) == strides
    for got, want in zip(result, expected, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    "inplace_name", [case[0] for case in INPLACE_ROPE_OPS if not case[2]]
)
def test_rope_inplace_rejects_autograd(hip, inplace_name):
    """In-place is inference-only; a grad-tracking operand must raise."""
    x = torch.randn(1, 1, 1, 64, device=DEV, dtype=torch.float16, requires_grad=True)
    freqs = torch.randn(1, 1, 1, 32, 2, 2, device=DEV, dtype=torch.float32)
    extra = (
        (torch.randn(64, device=DEV, dtype=torch.float32),)
        if inplace_name.startswith("rms_")
        else ()
    )

    with pytest.raises(RuntimeError, match="inference-only"):
        getattr(hip, inplace_name)(x, freqs, *extra)


@pytest.mark.parametrize("split_half", [False, True])
def test_rope_inplace_splits_a_pair_the_kernel_cannot_share(hip, split_half):
    """One stride set covers both operands, so a mismatched pair goes one at a
    time. Out of place they would be densified into agreement instead."""
    torch.manual_seed(0)
    seq, dim = 5, 64
    q = torch.randn(2, 4, seq, dim, device=DEV, dtype=torch.float16)
    k = torch.randn(2, 4, seq, dim * 2, device=DEV, dtype=torch.float16)[..., ::2]
    assert hip._effective_strides(q) != hip._effective_strides(k)
    freqs = torch.randn(1, 1, seq, dim // 2, 2, 2, device=DEV, dtype=torch.float32)

    one = hip.apply_rope_split_half1 if split_half else hip.apply_rope1
    pair_ = hip.apply_rope_split_half_ if split_half else hip.apply_rope_
    expected = (one(q.clone(), freqs), one(k.clone(), freqs))

    pointers = (q.data_ptr(), k.data_ptr())
    out_q, out_k = pair_(q, k, freqs)

    assert (out_q.data_ptr(), out_k.data_ptr()) == pointers
    assert torch.equal(out_q, expected[0])
    assert torch.equal(out_k, expected[1])


# BHND puts the sequence on axis 2 and BNHD on axis 1; head_dim covers the pair
# count landing above, on and below the block width.
RMS_ROPE_LAYOUTS = [
    ((2, 8, 128, 128), (1, 1, 128, 64, 2, 2)),   # BHND, pairs == block
    ((2, 128, 8, 64), (1, 128, 1, 32, 2, 2)),    # BNHD, pairs < block
    ((1, 3, 11, 160), (1, 1, 11, 80, 2, 2)),     # head_dim neither 64 nor 128
]


@pytest.mark.parametrize("split_half", [False, True])
@pytest.mark.parametrize("freqs_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("shape", "freqs_shape"), RMS_ROPE_LAYOUTS, ids=["BHND", "BNHD", "D160"])
def test_rms_rope_matches_eager(split_half, freqs_dtype, shape, freqs_shape):
    torch.manual_seed(0)
    head_dim = shape[-1]
    q = torch.randn(shape, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(shape, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(freqs_shape, device=DEV, dtype=freqs_dtype)
    q_scale = torch.randn(head_dim, device=DEV, dtype=torch.float32)
    k_scale = torch.randn(head_dim, device=DEV, dtype=torch.float32)

    pair = ck.rms_rope_split_half if split_half else ck.rms_rope
    one = ck.rms_rope_split_half1 if split_half else ck.rms_rope1
    with ck.use_backend("hip"):
        out_q, out_k = pair(q, k, freqs, q_scale, k_scale)
        out_one = one(q, freqs, q_scale)
    with ck.use_backend("eager"):
        ref_q, ref_k = pair(q, k, freqs, q_scale, k_scale)

    torch.testing.assert_close(out_q.float(), ref_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)
    # The fused and single-tensor entries are the same launch with k dropped.
    assert torch.equal(out_one, out_q)


def test_rms_rope_static_bf16_types_matches_eager(hip):
    torch.manual_seed(1)
    shape = (2, 8, 128, 128)
    q = torch.randn(shape, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(shape, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(
        (1, 1, 128, 64, 2, 2), device=DEV, dtype=torch.float32
    )
    q_scale = torch.randn(128, device=DEV, dtype=torch.bfloat16)
    k_scale = torch.randn(128, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out_q, out_k = ck.rms_rope(q, k, freqs, q_scale, k_scale)
    with ck.use_backend("eager"):
        ref_q, ref_k = ck.rms_rope(q, k, freqs, q_scale, k_scale)

    torch.testing.assert_close(out_q.float(), ref_q.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_k.float(), ref_k.float(), rtol=2e-2, atol=2e-2)


def _partial_rotary_reference(x, freqs, scale, epsilon, rot_dim):
    """Norm over the full head_dim, split-half rotation over the first rot_dim."""
    x_float = x.float()
    rrms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + epsilon)
    x_norm = (x_float * rrms * scale.float()).to(x.dtype).float()
    half = rot_dim // 2
    x1, x2 = x_norm[..., :half], x_norm[..., half:rot_dim]
    f = freqs.float()
    o1 = f[..., 0, 0] * x1 + f[..., 0, 1] * x2
    o2 = f[..., 1, 0] * x1 + f[..., 1, 1] * x2
    return torch.cat([o1, o2, x_norm[..., rot_dim:]], dim=-1).to(x.dtype)


@pytest.mark.parametrize("rot_dim", [32, 64, 96])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_rms_rope_partial_rotary(hip, rot_dim, dtype):
    """rot_dim rotates a head-dim prefix; the tail is normalized but not rotated."""
    torch.manual_seed(0)
    s, h, d = 333, 8, 128
    q = torch.randn(1, s, h, d, device=DEV, dtype=dtype)
    k = torch.randn(1, s, h, d, device=DEV, dtype=dtype)
    freqs = torch.randn(1, s, 1, rot_dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    q_scale = torch.randn(d, device=DEV, dtype=torch.float32)
    k_scale = torch.randn(d, device=DEV, dtype=torch.float32)

    out_q, out_k = hip.rms_rope_split_half(q, k, freqs, q_scale, k_scale, rot_dim=rot_dim)

    for out, x, scale in ((out_q, q, q_scale), (out_k, k, k_scale)):
        ref = _partial_rotary_reference(x, freqs, scale, 1e-6, rot_dim)
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_rms_rope_partial_rotary_with_an_odd_tail(hip, monkeypatch):
    """Only the rotated prefix has to be even. A 65-wide row with rot_dim=64 leaves
    one norm-only element, which the kernel handles, so it must not go to eager."""
    monkeypatch.setattr(
        hip._eager, "rms_rope_split_half",
        lambda *a, **kw: pytest.fail("an odd head_dim with an even rot_dim fell back"),
    )
    torch.manual_seed(0)
    s, h, d, rot_dim = 64, 4, 65, 64
    q = torch.randn(1, s, h, d, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, s, h, d, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, s, 1, rot_dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(d, device=DEV, dtype=torch.float32)

    out_q, out_k = hip.rms_rope_split_half(q, k, freqs, scale, scale, rot_dim=rot_dim)

    for out, x in ((out_q, q), (out_k, k)):
        ref = _partial_rotary_reference(x, freqs, scale, 1e-6, rot_dim)
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_rms_rope_full_rot_dim_matches_the_default(hip):
    """rot_dim == head_dim must be bit-identical to omitting it."""
    torch.manual_seed(0)
    s, h, d = 128, 4, 64
    q = torch.randn(1, s, h, d, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, s, h, d, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, s, 1, d // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(d, device=DEV, dtype=torch.float32)

    full = hip.rms_rope_split_half(q, k, freqs, scale, scale, rot_dim=d)
    default = hip.rms_rope_split_half(q, k, freqs, scale, scale)

    assert torch.equal(full[0], default[0])
    assert torch.equal(full[1], default[1])


def test_rms_rope_partial_rotary_in_place_on_a_qkv_slice(hip):
    """The MiniMax layout: q and k are strided slices of one packed projection."""
    torch.manual_seed(0)
    s, h, d, rot_dim = 96, 6, 128, 96
    qkv = torch.randn(s, 3 * h * d, device=DEV, dtype=torch.bfloat16)
    qkv_ref = qkv.clone()
    freqs = torch.randn(1, s, 1, rot_dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(d, device=DEV, dtype=torch.float32)

    q, k, v = (t.view(1, s, h, d) for t in qkv.split(h * d, dim=-1))
    q_ref, k_ref, v_ref = (t.view(1, s, h, d) for t in qkv_ref.split(h * d, dim=-1))

    hip.rms_rope_split_half_(q, k, freqs, scale, scale, rot_dim=rot_dim)
    expect_q, expect_k = hip.rms_rope_split_half(
        q_ref, k_ref, freqs, scale, scale, rot_dim=rot_dim)

    assert torch.equal(q, expect_q)
    assert torch.equal(k, expect_k)
    assert torch.equal(v, v_ref), "v must not be touched by in-place q/k rope"


@pytest.mark.parametrize("rot_dim", [33, 66], ids=["odd", "over head_dim"])
def test_rms_rope_rejects_an_unusable_rot_dim(hip, rot_dim):
    """The rotation pairs (i, i + rot_dim/2) inside head_dim, so an odd prefix or
    one wider than the row has no kernel."""
    q = torch.randn(1, 8, 2, 64, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 2, 64, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 8, 1, rot_dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(64, device=DEV, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="rot_dim"):
        hip.rms_rope_split_half(q, k, freqs, scale, scale, rot_dim=rot_dim)


def test_rms_rope_forwards_rot_dim_to_the_eager_fallback(hip, monkeypatch):
    """A weight the kernel cannot index goes back to eager, which must still be
    told the rotation is partial: dropping rot_dim there rotates the whole row."""
    q = torch.randn(1, 8, 2, 64, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 2, 64, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 8, 1, 24, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(1, 64, device=DEV, dtype=torch.float32)  # 2D: no kernel

    seen = {}
    monkeypatch.setattr(
        hip._eager, "rms_rope_split_half",
        lambda *a, **kw: seen.update(kw) or (torch.zeros_like(q), torch.zeros_like(k)),
    )
    hip.rms_rope_split_half(q, k, freqs, scale, scale, rot_dim=48)

    assert seen.get("rot_dim") == 48, "eager fallback lost rot_dim"


def test_rms_rope_partial_rotary_with_mismatched_q_k_heads(hip):
    """GQA splits the pair into two single-tensor launches; both need rot_dim."""
    torch.manual_seed(0)
    s, d, rot_dim = 65, 128, 96
    q = torch.randn(1, s, 8, d, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(1, s, 2, d, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, s, 1, rot_dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    q_scale = torch.randn(d, device=DEV, dtype=torch.float32)
    k_scale = torch.randn(d, device=DEV, dtype=torch.float32)

    out_q, out_k = hip.rms_rope_split_half(q, k, freqs, q_scale, k_scale, rot_dim=rot_dim)

    for out, x, scale in ((out_q, q, q_scale), (out_k, k, k_scale)):
        ref = _partial_rotary_reference(x, freqs, scale, 1e-6, rot_dim)
        torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("split_half", [False, True])
def test_rms_rope_reads_a_qkv_slice_in_place(hip, split_half):
    """A q/k pair sliced out of a packed qkv must match the copy bit for bit."""
    torch.manual_seed(0)
    b, s, h, d = 2, 96, 6, 128
    qkv = torch.randn(b, s, 3, h, d, device=DEV, dtype=torch.bfloat16)
    q, k, _ = qkv.unbind(dim=2)
    assert not q.is_contiguous()
    freqs = torch.randn(b, s, 1, d // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(d, device=DEV, dtype=torch.bfloat16)

    fn = hip.rms_rope_split_half if split_half else hip.rms_rope
    out_q, out_k = fn(q, k, freqs, scale, scale)
    ref_q, ref_k = fn(q.contiguous(), k.contiguous(), freqs, scale, scale)

    assert out_q.is_contiguous() and out_k.is_contiguous()
    assert torch.equal(out_q, ref_q)
    assert torch.equal(out_k, ref_k)


def test_rms_rope_takes_non_contiguous_freqs(hip):
    """freqs is indexed through its own strides, so a sliced table needs no copy."""
    torch.manual_seed(0)
    b, s, h, d = 2, 64, 4, 64
    x = torch.randn(b, s, h, d, device=DEV, dtype=torch.bfloat16)
    table = torch.randn(b, 4 * s, 1, d // 2, 2, 2, device=DEV, dtype=torch.float32)
    freqs = table[:, :s]
    assert not freqs.is_contiguous()
    scale = torch.randn(d, device=DEV, dtype=torch.bfloat16)

    assert torch.equal(
        hip.rms_rope1(x, freqs, scale), hip.rms_rope1(x, freqs.contiguous(), scale)
    )


def test_rms_rope_copies_when_q_and_k_disagree_on_layout(hip):
    """One stride set covers both inputs, so a mixed pair has to be normalized first."""
    torch.manual_seed(0)
    b, s, h, d = 1, 64, 4, 64
    q = torch.randn(b, s, 3, h, d, device=DEV, dtype=torch.bfloat16).unbind(dim=2)[0]
    k = torch.randn(b, s, h, d, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(b, s, 1, d // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(d, device=DEV, dtype=torch.bfloat16)

    out_q, out_k = hip.rms_rope(q, k, freqs, scale, scale)

    torch.testing.assert_close(out_q.float(), hip.rms_rope1(q, freqs, scale).float())
    torch.testing.assert_close(out_k.float(), hip.rms_rope1(k, freqs, scale).float())


def test_rms_rope_splits_mismatched_operands(hip):
    """One dtype code covers both inputs and one more both weights."""
    q = torch.randn(2, 4, 64, 64, device=DEV, dtype=torch.bfloat16)
    k = q.to(torch.float16)
    freqs = torch.randn(1, 1, 64, 32, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(64, device=DEV, dtype=torch.float32)

    out_q, out_k = hip.rms_rope(q, k, freqs, scale)

    assert out_q.dtype == torch.bfloat16
    assert out_k.dtype == torch.float16
    torch.testing.assert_close(out_q.float(), hip.rms_rope1(q, freqs, scale).float())
    torch.testing.assert_close(out_k.float(), hip.rms_rope1(k, freqs, scale).float())


def test_rms_rope_hands_back_a_weight_it_cannot_index(hip, monkeypatch):
    """The kernel reads one weight entry per head_dim; eager broadcasts anything else."""
    q = torch.randn(2, 4, 64, 64, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 1, 64, 32, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.randn(1, 64, device=DEV, dtype=torch.float32)

    called = []
    monkeypatch.setattr(
        hip._eager, "rms_rope1", lambda *a, **kw: called.append(a) or torch.zeros_like(q)
    )
    hip.rms_rope1(q, freqs, scale)

    assert called, "a 2D weight has no kernel and must go back to eager"


def test_rms_rope_rejects_a_short_weight(hip):
    """The kernel indexes the weight up to head_dim off a raw pointer."""
    q = torch.randn(2, 4, 64, 64, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 1, 64, 32, 2, 2, device=DEV, dtype=torch.float32)
    q_out = torch.empty_like(q)

    with pytest.raises(RuntimeError, match="q_scale"):
        hip._C.rms_rope(
            q.__dlpack__(stream=-1), None, freqs.__dlpack__(stream=-1),
            torch.randn(32, device=DEV).__dlpack__(stream=-1), None,
            q_out.__dlpack__(stream=-1), None,
            1e-6, False, torch.cuda.current_stream(q.device).cuda_stream, 0,
        )


def test_operands_that_require_grad_are_exportable(hip):
    """Weights arrive as nn.Parameter, and neither no_grad nor inference_mode
    clears requires_grad, which __dlpack__ refuses."""
    torch.manual_seed(0)
    d = 64
    x = torch.randn(1, 4, 8, d, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 1, 8, d // 2, 2, 2, device=DEV, dtype=torch.float32)
    scale = torch.nn.Parameter(torch.randn(d, device=DEV, dtype=torch.bfloat16))
    assert scale.requires_grad

    with torch.inference_mode():
        out = hip.rms_rope1(x, freqs, scale)
    torch.testing.assert_close(out.float(), hip.rms_rope1(x, freqs, scale.detach()).float())


@needs_wmma
def test_bias_that_requires_grad_is_exportable(hip):
    """The same export path carries every epilogue bias."""
    torch.manual_seed(0)
    m, n, k = 32, 128, 128
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randint(-8, 8, (n, k), dtype=torch.int8, device=DEV)
    w_scale = torch.rand(n, device=DEV, dtype=torch.float32) * 0.01
    bias = torch.nn.Parameter(torch.randn(n, device=DEV, dtype=torch.bfloat16))

    with torch.inference_mode():
        out = hip.int8_linear(x, w, w_scale, bias)
    torch.testing.assert_close(
        out.float(), hip.int8_linear(x, w, w_scale, bias.detach()).float()
    )


@pytest.mark.parametrize(("m", "n", "k"), [(1, 512, 512), (8, 1024, 1024), (64, 1152, 1152)])
def test_gemv_awq_w4a16_matches_eager(m, n, k):
    torch.manual_seed(0)
    g = 64
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    qw = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEV).view(torch.int8)
    ws = torch.randn(k // g, n, device=DEV, dtype=torch.bfloat16).abs() * 0.01
    wz = torch.randn(k // g, n, device=DEV, dtype=torch.bfloat16) * 0.01
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    with ck.use_backend("hip"):
        out = ck.gemv_awq_w4a16(x, qw, ws, wz, bias, g)
    with ck.use_backend("eager"):
        ref = ck.gemv_awq_w4a16(x, qw, ws, wz, bias, g)

    assert out.shape == (m, n)
    # Identical dequant math on both sides; only the accumulation order differs.
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 1e-2


@pytest.mark.parametrize("act_unsigned", [False, True])
@pytest.mark.parametrize(("m", "n", "k", "r"), [(256, 1024, 1024, 32), (333, 512, 512, 16)])
@needs_wmma
def test_svdquant_w4a4_beats_eager_against_fp32_truth(m, n, k, r, act_unsigned):
    """HIP quantizes in fp32 where eager quantizes in bf16, so the two do not
    match bitwise. Score both against an fp32 simulation of the same W4A4 math
    and require HIP to be no worse.
    """
    torch.manual_seed(0)
    from comfy_kitchen.backends.eager.svdquant import (
        _unpack_int4_row_major,
        _unpack_uint4_row_major,
    )

    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    if act_unsigned:
        x = x.abs()  # the caller pre-shifts for the unsigned path
    smooth = torch.rand(k, device=DEV, dtype=torch.bfloat16) + 0.5
    lora_down = torch.randn(k, r, device=DEV, dtype=torch.bfloat16) * 0.05
    lora_up = torch.randn(n, r, device=DEV, dtype=torch.bfloat16) * 0.05
    wgt = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEV).view(torch.int8)
    wscales = torch.randn(k // 64, n, device=DEV, dtype=torch.bfloat16).abs() * 0.02
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16)

    qmax = 15.0 if act_unsigned else 7.0
    qmin = 0.0 if act_unsigned else -7.0

    xs = x.float() / smooth.float()
    groups = xs.view(m, k // 64, 64)
    scales = groups.abs().amax(-1).clamp(min=1e-10) / qmax
    q_true = (groups / scales.unsqueeze(-1)).round().clamp(qmin, qmax)
    act_fp = (q_true * scales.unsqueeze(-1)).view(m, k)

    w_int = _unpack_int4_row_major(wgt).float().view(n, k // 64, 64)
    w_fp = (w_int * wscales.t().float().unsqueeze(-1)).view(n, k)

    truth = act_fp @ w_fp.t()
    truth += (x.float() @ lora_down.float()) @ lora_up.float().t()
    truth += bias.float()

    with ck.use_backend("hip"):
        q, asc, la = ck.quantize_svdquant_w4a4(x, smooth, lora_down, 256, act_unsigned)
        out = ck.scaled_mm_svdquant_w4a4(q, wgt, asc, wscales, la, lora_up, bias, act_unsigned)
    with ck.use_backend("eager"):
        qe, asce, lae = ck.quantize_svdquant_w4a4(x, smooth, lora_down, 256, act_unsigned)
        ref = ck.scaled_mm_svdquant_w4a4(qe, wgt, asce, wscales, lae, lora_up, bias, act_unsigned)

    assert q.shape == qe.shape
    assert asc.shape == asce.shape

    err_hip = (out[:m].float() - truth).norm() / truth.norm()
    err_eager = (ref[:m].float() - truth).norm() / truth.norm()

    assert err_hip < 2e-2
    assert err_hip <= err_eager * 1.1

    # Activation codes must land on the fp32 grid to within one level; a larger
    # deviation indicates the group scaling or the packing is wrong.
    unpack = _unpack_uint4_row_major if act_unsigned else _unpack_int4_row_major
    codes = unpack(q[:m]).int()
    assert (codes - q_true.view(m, k).int()).abs().max() <= 1


@needs_wmma
def test_no_hipblaslt_on_the_quantized_paths(monkeypatch):
    """The quantized paths must not reach hipBLASLt or fall back to a plain matmul.

    torch._scaled_mm and torch._int_mm are the entry points that route to hipBLASLt,
    and an eager fallback would reach BLAS through torch.matmul/mm/bmm. Trap all of
    them so a silent fall-through cannot pass with an empty record.
    """
    from comfy_kitchen.tensor import QuantizedTensor

    called = []

    def trap(name):
        # Recording and raising: the raise names the entry point at the moment it
        # is reached, and the record still fails the assertion below if a caller
        # swallows the exception and falls back.
        def fn(*args, **kwargs):
            called.append(name)
            raise AssertionError(f"quantized path reached torch.{name}")

        return fn

    monkeypatch.setattr(torch, "_scaled_mm", trap("_scaled_mm"))
    monkeypatch.setattr(torch, "_int_mm", trap("_int_mm"))
    monkeypatch.setattr(torch, "matmul", trap("matmul"))
    monkeypatch.setattr(torch, "mm", trap("mm"))
    monkeypatch.setattr(torch, "bmm", trap("bmm"))
    if hasattr(torch.nn.functional, "scaled_mm"):
        monkeypatch.setattr(torch.nn.functional, "scaled_mm", trap("F.scaled_mm"))

    torch.manual_seed(0)
    x = torch.randn(512, 1024, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(2048, 1024, device=DEV, dtype=torch.bfloat16)

    # fp8 linear via QuantizedTensor
    xq = QuantizedTensor.from_float(x, "TensorCoreFP8Layout")
    wq = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")
    out = torch.nn.functional.linear(xq, wq)
    assert out.shape == (512, 2048)

    # int8 linear
    w8, ws = ck.quantize_int8_rowwise(w)
    ck.int8_linear(x, w8, ws.reshape(-1), None, torch.bfloat16)

    # int4 ConvRot
    from comfy_kitchen.backends import hip as hip_backend

    qw, wsc = hip_backend.quantize_convrot_w4a4_weight(w, 256)
    hip_backend.convrot_w4a4_linear(x, qw, wsc, None, 256)

    # AWQ W4A16 and SVDQuant W4A4 reach BLAS through eager's torch.matmul
    qawq = torch.randint(0, 256, (2048, 512), dtype=torch.uint8, device=DEV).view(torch.int8)
    sc = torch.ones(1024 // 64, 2048, device=DEV, dtype=torch.bfloat16)
    ck.gemv_awq_w4a16(x, qawq, sc, sc, None, 64)

    smooth = torch.ones(1024, device=DEV, dtype=torch.bfloat16)
    ld = torch.randn(1024, 32, device=DEV, dtype=torch.bfloat16) * 0.05
    lu = torch.randn(2048, 32, device=DEV, dtype=torch.bfloat16) * 0.05
    q, asc, la = ck.quantize_svdquant_w4a4(x, smooth, ld)
    ck.scaled_mm_svdquant_w4a4(q, qawq, asc, sc, la, lu, None)

    assert called == [], f"quantized path fell through to hipBLASLt: {called}"


def test_hip_registers_on_this_device():
    """The backend registered for whatever supported AMD device is running the suite."""
    from comfy_kitchen.backends import hip as hip_backend

    arch = hip_backend._gfx_arch()
    assert arch in hip_backend._ARCH_SUPPORTED
    assert hip_backend.is_available()
    # has_wmma() is the intersection over every visible device, while arch names
    # only this one; derive the expectation from the same device set. The GEMM
    # tests below skip without it.
    arches = hip_backend._visible_gfx_arches()
    assert hip_backend.has_wmma() == hip_backend._has_wmma(arches)


# The kernels are compiled with -ffast-math, under which isnan() folds to false
# and the finite clamps drop a NaN operand. These pin the encoding of the values
# that exercise those paths.
FP8_EDGE_VALUES = [
    float("nan"), -float("nan"), float("inf"), -float("inf"),
    1e30, -1e30, 448.0, -448.0, 0.0, -0.0, 1.0, 1e-9,
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("out_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_quantize_edge_values_match_eager(dtype, out_dtype):
    x = torch.tensor(FP8_EDGE_VALUES, device=DEV, dtype=dtype)
    scale = torch.tensor(1.0, device=DEV)

    with ck.use_backend("hip"):
        q = ck.quantize_per_tensor_fp8(x, scale, out_dtype)
    with ck.use_backend("eager"):
        ref = ck.quantize_per_tensor_fp8(x, scale, out_dtype)

    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_stochastic_rounding_fp8_edge_values_match_eager(dtype):
    x = torch.tensor(FP8_EDGE_VALUES, device=DEV, dtype=dtype)
    rng = torch.randint(0, 256, (x.numel(),), dtype=torch.uint8, device=DEV)

    with ck.use_backend("hip"):
        q = ck.stochastic_rounding_fp8(x.clone(), rng.clone(), torch.float8_e4m3fn)
    with ck.use_backend("eager"):
        ref = ck.stochastic_rounding_fp8(x.clone(), rng.clone(), torch.float8_e4m3fn)

    finite = ~torch.isnan(x.float())
    assert torch.equal(q.view(torch.uint8)[finite], ref.view(torch.uint8)[finite])
    # eager drops the sign of a NaN here while the kernel keeps it; both are NaN.
    assert torch.isnan(q.float()[~finite]).all()


@pytest.mark.parametrize("out_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("numel", [15, 16, 17, 1 << 20])
def test_stochastic_rounding_fp8_vector_and_scalar_paths_agree(hip, dtype, numel, out_dtype):
    """An offset view runs the scalar fallback, which must give the same bits as
    the vectorized path. The sizes straddle kVecElems to cover the chunk tail, and
    the two fp8 formats take different constants through the rounding."""
    torch.manual_seed(numel)
    x = torch.randn(numel, device=DEV, dtype=dtype) * 10
    rng = torch.randint(0, 256, (numel,), dtype=torch.uint8, device=DEV)

    aligned = hip.stochastic_rounding_fp8(x.clone(), rng.clone(), out_dtype)
    offset = hip.stochastic_rounding_fp8(_offset_copy(x), _offset_copy(rng), out_dtype)

    assert x.data_ptr() % 16 == 0 and rng.data_ptr() % 16 == 0
    assert torch.equal(aligned.view(torch.uint8), offset.view(torch.uint8))


# A zero-length dimension makes the grid zero-dimensional, which HIP rejects with
# hipErrorInvalidConfiguration rather than treating as a no-op.
@needs_wmma
def test_empty_inputs_do_not_launch_zero_grids(hip):
    k, n = 128, 64
    empty = torch.empty(0, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16) / 8
    scale = torch.tensor(1.0, device=DEV)

    assert hip.quantize_per_tensor_fp8(empty, scale).shape == (0, k)
    assert hip.quantize_int8_rowwise(empty)[0].shape == (0, k)
    assert hip.quantize_int8_tensorwise(empty)[0].shape == (0, k)
    assert hip.scaled_mm_fp8(
        empty.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn).t(),
        scale, scale, None, torch.bfloat16,
    ).shape == (0, n)
    assert hip.int8_linear(empty, *hip.quantize_int8_rowwise(w)).shape == (0, n)

    cw, cs = hip.quantize_convrot_w4a4_weight(w, 64)
    assert hip.convrot_w4a4_linear(empty, cw, cs, None, 64).shape == (0, n)

    adaln_mod = torch.randn(1, k, device=DEV, dtype=torch.bfloat16)
    assert hip.adaln(empty, adaln_mod, adaln_mod).shape == (0, k)
    torch.cuda.synchronize()


@needs_wmma
def test_scaled_mm_v2_declines_a_bias_it_cannot_index():
    """The epilogue indexes bias[col] with one dtype code; anything else falls back."""
    from comfy_kitchen.scaled_mm_v2 import ScalingType, SwizzleType, _hip_fp8_gemm

    a = (torch.randn(64, 128, device=DEV) / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(128, 128, device=DEV) / 8).to(torch.float8_e4m3fn)
    scale = torch.tensor(1.0, device=DEV)
    tw, no = ScalingType.TensorWise, SwizzleType.NO_SWIZZLE

    def routes_to_hip(bias):
        out = _hip_fp8_gemm(a, b, scale, scale, bias, torch.bfloat16, tw, tw, no, no)
        return out is not None

    assert routes_to_hip(None)
    assert routes_to_hip(torch.randn(128, device=DEV, dtype=torch.bfloat16))
    assert not routes_to_hip(torch.randn(8, device=DEV, dtype=torch.bfloat16))
    assert not routes_to_hip(torch.randn(1, 128, device=DEV, dtype=torch.bfloat16))
    assert not routes_to_hip(torch.randn(128, device=DEV, dtype=torch.float64))


def test_rope_binding_rejects_mismatched_operands(hip):
    """The kernel addresses xk and both outputs with xq's strides and dtype code, and
    writes xk_out whenever xk is present."""
    xq = torch.randn(2, 4, 64, 64, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(1, 1, 64, 32, 2, 2, device=DEV, dtype=torch.float32)
    xq_out = torch.empty_like(xq)
    xk = torch.empty_like(xq)
    xk_out = torch.empty_like(xq)
    dl, stream = hip._dl, hip._stream(xq)

    def call(xk_a, xq_out_a, xk_out_a):
        hip._C.apply_rope(
            dl(xq), None if xk_a is None else dl(xk_a), dl(freqs),
            dl(xq_out_a), None if xk_out_a is None else dl(xk_out_a), False, stream,
        )

    with pytest.raises(RuntimeError, match="together or not at all"):
        call(xk, xq_out, None)
    with pytest.raises(RuntimeError, match="together or not at all"):
        call(None, xq_out, xk_out)
    with pytest.raises(RuntimeError, match="the input's dtype"):
        call(xk.to(torch.float16), xq_out, xk_out)
    with pytest.raises(RuntimeError, match="the input's shape"):
        call(None, torch.empty(2, 4, 64, 32, device=DEV, dtype=torch.bfloat16), None)

    call(xk, xq_out, xk_out)
    torch.cuda.synchronize()


@needs_wmma
def test_convrot_rejects_k_not_divisible_by_the_group(hip):
    """The kernel rotates K/G groups but reads back all K, so a partial group
    would quantize uninitialized LDS."""
    x = torch.randn(4, 192, device=DEV, dtype=torch.bfloat16)
    q = torch.zeros(4, 96, dtype=torch.int8, device=DEV)
    scales = torch.zeros(4, dtype=torch.float32, device=DEV)

    with pytest.raises(RuntimeError, match="divisible"):
        hip._C.convrot_quant_int4(
            hip._dl(x), hip._dl(q), hip._dl(scales), 4, 192, 256, hip._stream(x)
        )

    # The wrapper declines rather than reaching the kernel; a divisible K still runs.
    with pytest.raises(ValueError, match="divisible"):
        hip.quantize_and_rotate_rowwise(x, torch.eye(256, device=DEV, dtype=torch.bfloat16), 256)
    qw, ws = hip.quantize_convrot_w4a4_weight(
        torch.randn(64, 192, device=DEV, dtype=torch.bfloat16), 64
    )
    assert torch.isfinite(hip.convrot_w4a4_linear(x, qw, ws, None, 64)).all()


@needs_wmma
def test_bias_shape_is_validated(hip):
    """The epilogue indexes bias[col], so a mis-shaped bias reads out of bounds."""
    x = torch.randn(8, 128, device=DEV, dtype=torch.bfloat16)
    wq, ws = hip.quantize_int8_rowwise(torch.randn(64, 128, device=DEV, dtype=torch.bfloat16))

    for bad in (torch.randn(32, device=DEV), torch.randn(1, 64, device=DEV)):
        with pytest.raises(ValueError, match="bias must be 1D"):
            hip.int8_linear(x, wq, ws.reshape(-1), bad.bfloat16(), torch.bfloat16)

    # A bias on another device is moved to the launch device, not passed as-is.
    out = hip.int8_linear(x, wq, ws.reshape(-1), torch.randn(64).bfloat16(), torch.bfloat16)
    assert out.shape == (8, 64)


@needs_wmma
def test_exported_gemms_reject_unaligned_k(hip):
    """The tile loader and the small-M GEMV read a row 16 bytes at a time, so an
    unaligned K reads past the end of it. The registry constraints enforce this for
    dispatched calls; the exported helpers are reachable directly."""
    scale = torch.tensor(1.0, device=DEV)

    a = (torch.randn(4, 24, device=DEV) / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(32, 24, device=DEV) / 8).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="divisible by 16"):
        hip.scaled_mm_fp8(a, b.t(), scale, scale, None, torch.bfloat16)

    x = torch.randn(4, 24, device=DEV, dtype=torch.bfloat16)
    wq, ws = hip.quantize_int8_rowwise(torch.randn(32, 24, device=DEV, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="divisible by 16"):
        hip.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16)

    # int4 packs two per byte, so the packed row needs K/2 to be a whole 16-byte chunk.
    xc = torch.randn(4, 48, device=DEV, dtype=torch.bfloat16)
    qw = torch.zeros(32, 24, dtype=torch.int8, device=DEV)
    with pytest.raises(ValueError, match="divisible by 32"):
        hip.convrot_w4a4_linear(xc, qw, torch.ones(32, device=DEV), None, 16)

    # The native launcher refuses too, so a C++ caller cannot slip past.
    out = torch.empty(4, 32, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(RuntimeError, match="multiple of 16"):
        hip._C.scaled_mm_fp8(
            hip._dl(a.view(torch.uint8)), hip._dl(b.contiguous().view(torch.uint8)),
            hip._dl(out), hip._dl(torch.ones(1, device=DEV)), hip._dl(torch.ones(1, device=DEV)),
            None, 4, 32, 24, 2, hip._stream(a),
        )


def test_fp8_scale_must_be_a_single_element(hip):
    """The kernels read one float off a raw pointer on the launch stream."""
    x = torch.randn(64, device=DEV, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="single per-tensor scale"):
        hip.quantize_per_tensor_fp8(x, torch.ones(2, device=DEV))

    # A scale on another device is moved to the launch device, not passed as-is.
    assert hip.quantize_per_tensor_fp8(x, torch.tensor(1.0)).shape == (64,)


@needs_wmma
def test_svdquant_rejects_partial_scale_group(hip):
    """One scale per 64-element group: a partial trailing group has no scale."""
    act = torch.zeros(64, 48, dtype=torch.int8, device=DEV)  # K = 96, not a multiple of 64
    wgt = torch.zeros(32, 48, dtype=torch.int8, device=DEV)
    ascales = torch.ones(1, 64, device=DEV, dtype=torch.bfloat16)
    wscales = torch.ones(1, 32, device=DEV, dtype=torch.bfloat16)
    lora_act = torch.zeros(64, 8, device=DEV, dtype=torch.float32)
    lora_up = torch.zeros(32, 8, device=DEV, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="not divisible by group_size"):
        hip.scaled_mm_svdquant_w4a4(act, wgt, ascales, wscales, lora_act, lora_up)


@needs_wmma
def test_scaled_mm_fp8_validates_bias(hip):
    """scaled_mm_fp8 is public, so it enforces the same bias contract as the rest."""
    a = (torch.randn(64, 128, device=DEV) / 8).to(torch.float8_e4m3fn)
    b = (torch.randn(128, 128, device=DEV) / 8).to(torch.float8_e4m3fn)
    scale = torch.tensor(1.0, device=DEV)

    for bad in (
        torch.randn(8, device=DEV, dtype=torch.bfloat16),
        torch.randn(1, 128, device=DEV, dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="bias must be 1D"):
            hip.scaled_mm_fp8(a, b.t(), scale, scale, bad, torch.bfloat16)

    with pytest.raises(ValueError, match="bias dtype"):
        hip.scaled_mm_fp8(
            a, b.t(), scale, scale, torch.randn(128, device=DEV, dtype=torch.float64),
            torch.bfloat16,
        )

    # A bias on another device is moved to the launch device, not passed as-is.
    out = hip.scaled_mm_fp8(
        a, b.t(), scale, scale, torch.randn(128, dtype=torch.bfloat16), torch.bfloat16
    )
    assert out.shape == (64, 128)


def test_gemv_awq_validates_its_memory_contract(hip):
    """The inner loop decodes eight weights at a time and rescales the chunk once."""
    k, n, g = 128, 64, 64
    x = torch.randn(1, k, device=DEV, dtype=torch.bfloat16)
    qw = torch.randint(-8, 8, (n, k // 2), device=DEV, dtype=torch.int8)
    ws = torch.randn(k // g, n, device=DEV, dtype=torch.bfloat16).abs() + 0.1
    wz = torch.zeros(k // g, n, device=DEV, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="multiple of 8"):
        hip.gemv_awq_w4a16(x, qw, ws, wz, None, 12)
    with pytest.raises(ValueError, match="wscales must have shape"):
        hip.gemv_awq_w4a16(x, qw, ws.reshape(-1), wz, None, g)
    with pytest.raises(ValueError, match="bias must be 1D"):
        hip.gemv_awq_w4a16(x, qw, ws, wz, torch.randn(8, device=DEV, dtype=torch.bfloat16), g)

    assert hip.gemv_awq_w4a16(x, qw, ws, wz, None, g).shape == (1, n)


@needs_wmma
def test_svdquant_validates_its_operands(hip):
    """The kernels get M, N, K and R but no tensor bounds of their own."""
    m, k, n, r = 64, 256, 128, 16
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    smooth = torch.randn(k, device=DEV, dtype=torch.bfloat16).abs() + 0.1
    lora_down = torch.randn(k, r, device=DEV, dtype=torch.bfloat16) / 8
    lora_up = torch.randn(n, r, device=DEV, dtype=torch.bfloat16) / 8
    wgt = torch.randint(-8, 8, (n, k // 2), device=DEV, dtype=torch.int8)
    wscales = torch.randn(k // 64, n, device=DEV, dtype=torch.bfloat16).abs() + 0.1

    with pytest.raises(ValueError, match="smooth must have shape"):
        hip.quantize_svdquant_w4a4(x, smooth[:32], lora_down)
    with pytest.raises(ValueError, match="lora_down must have shape"):
        hip.quantize_svdquant_w4a4(x, smooth, lora_down[:64])
    with pytest.raises(ValueError, match="lora_x must have shape"):
        hip.quantize_svdquant_w4a4(x, smooth, lora_down, lora_x=x[:8])

    q, ascales, lora_act = hip.quantize_svdquant_w4a4(x, smooth, lora_down)
    with pytest.raises(ValueError, match="wscales must have shape"):
        hip.scaled_mm_svdquant_w4a4(q, wgt, ascales, wscales.reshape(-1), lora_act, lora_up)
    with pytest.raises(ValueError, match="lora_up must have shape"):
        hip.scaled_mm_svdquant_w4a4(q, wgt, ascales, wscales, lora_act, lora_up[:8])

    out = hip.scaled_mm_svdquant_w4a4(q, wgt, ascales, wscales, lora_act, lora_up)
    assert torch.isfinite(out).all()


def test_stochastic_rounding_rejects_non_contiguous_rng(hip):
    """The kernel writes the result into rng, which a copy would silently discard."""
    x = torch.randn(8, 16, device=DEV, dtype=torch.bfloat16)
    rng = torch.randint(0, 256, (8, 32), dtype=torch.uint8, device=DEV)[:, ::2]

    with pytest.raises(ValueError, match="contiguous"):
        hip.stochastic_rounding_fp8(x, rng, torch.float8_e4m3fn)

    rng = torch.randint(0, 256, (8, 16), dtype=torch.uint8, device=DEV)
    out = hip.stochastic_rounding_fp8(x, rng, torch.float8_e4m3fn)
    assert out.data_ptr() == rng.data_ptr()


def test_fp8_nan_survives_dequantize(hip):
    """pack_fp8 emits the NaN encoding, so unpack_fp8 has to decode it back."""
    x = torch.tensor([float("nan"), 1.0, -448.0, 0.0], device=DEV, dtype=torch.float32)
    scale = torch.tensor(1.0, device=DEV)

    q = hip.quantize_per_tensor_fp8(x, scale)
    deq = hip.dequantize_per_tensor_fp8(q, scale, torch.float32)

    assert deq[0].isnan()
    torch.testing.assert_close(deq[1:], x[1:])


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e4])
def test_adaln_variance_survives_a_large_row_offset(hip, offset):
    """E[x^2] - mean^2 cancels catastrophically once the offset dwarfs the spread."""
    torch.manual_seed(0)
    x = torch.randn(4, 2048, device=DEV, dtype=torch.float32) + offset
    zeros = torch.zeros(4, 2048, device=DEV, dtype=torch.float32)

    out = hip.adaln(x, zeros, zeros)

    xf = x.double()
    ref = (xf - xf.mean(-1, keepdim=True)) * (
        xf.var(-1, unbiased=False, keepdim=True) + 1e-6
    ).rsqrt()
    assert (out.double() - ref).abs().max().item() < 1e-2


# K % 128 == 64 leaves the last tile's second group entirely in the padding, and
# its scales do not exist.
@pytest.mark.parametrize("k", [192, 320, 576, 1088])
@needs_wmma
def test_svdquant_tail_group_stays_in_bounds(hip, k):
    torch.manual_seed(0)
    m, n, r = 64, 128, 16
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    smooth = torch.randn(k, device=DEV, dtype=torch.bfloat16).abs() + 0.1
    lora_down = torch.randn(k, r, device=DEV, dtype=torch.bfloat16) / 8
    lora_up = torch.randn(n, r, device=DEV, dtype=torch.bfloat16) / 8
    wq = torch.randint(-8, 8, (n, k // 2), device=DEV, dtype=torch.int8)
    wscales = torch.randn(k // 64, n, device=DEV, dtype=torch.bfloat16).abs() + 0.1

    q, ascales, lora_act = hip.quantize_svdquant_w4a4(x, smooth, lora_down, pad_size=256)
    out = hip.scaled_mm_svdquant_w4a4(q, wq, ascales, wscales, lora_act, lora_up)
    torch.cuda.synchronize()

    assert out.shape[1] == n
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("split_half", [False, True])
def test_rope_reads_a_permuted_qkv_in_place(hip, split_half):
    """A q/k pair permuted out of a packed qkv must match the copy bit for bit."""
    torch.manual_seed(0)
    b, seq, heads, dim = 2, 96, 6, 128
    qkv = torch.randn(b, seq, 3 * heads * dim, device=DEV, dtype=torch.bfloat16)
    xq, xk, _ = qkv.view(b, seq, 3, heads, dim).permute(2, 0, 3, 1, 4)
    assert not xq.is_contiguous() and xq.stride() == xk.stride()
    freqs = torch.randn(1, 1, seq, dim // 2, 2, 2, device=DEV, dtype=torch.float32)

    pair = hip.apply_rope_split_half if split_half else hip.apply_rope
    out_q, out_k = pair(xq, xk, freqs)
    ref_q, ref_k = pair(xq.contiguous(), xk.contiguous(), freqs)

    assert out_q.is_contiguous() and out_k.is_contiguous()
    assert torch.equal(out_q, ref_q)
    assert torch.equal(out_k, ref_k)


def test_rope_takes_non_contiguous_freqs(hip):
    """freqs is indexed through its own strides, so a sliced table needs no copy."""
    torch.manual_seed(0)
    b, seq, heads, dim = 2, 64, 4, 64
    x = torch.randn(b, heads, seq, dim, device=DEV, dtype=torch.bfloat16)
    table = torch.randn(b, 1, 4 * seq, dim // 2, 2, 2, device=DEV, dtype=torch.float32)
    freqs = table[:, :, :seq]
    assert not freqs.is_contiguous()

    assert torch.equal(
        hip.apply_rope1(x, freqs), hip.apply_rope1(x, freqs.contiguous())
    )


def test_rope_copies_a_row_that_is_not_dense(hip):
    """A last axis with a stride would scatter every load, so it is made contiguous."""
    torch.manual_seed(0)
    b, seq, heads, dim = 1, 64, 4, 64
    x = torch.randn(b, heads, dim, seq, device=DEV, dtype=torch.bfloat16).transpose(-1, -2)
    assert x.stride(-1) != 1
    freqs = torch.randn(1, 1, seq, dim // 2, 2, 2, device=DEV, dtype=torch.float32)

    out = hip.apply_rope1(x, freqs)

    assert out.is_contiguous()
    torch.testing.assert_close(out.float(), hip.apply_rope1(x.contiguous(), freqs).float())


def test_rope_splits_mismatched_xk_dtype(hip):
    """One dtype code is passed for both tensors, so a differing xk must not share it."""
    xq = torch.randn(2, 4, 64, 64, device=DEV, dtype=torch.bfloat16)
    xk = xq.to(torch.float16)
    freqs = torch.randn(1, 1, 64, 32, 2, 2, device=DEV, dtype=torch.float32)

    q, k = hip.apply_rope(xq, xk, freqs)

    assert q.dtype == torch.bfloat16
    assert k.dtype == torch.float16
    torch.testing.assert_close(q.float(), hip.apply_rope1(xq, freqs).float())
    torch.testing.assert_close(k.float(), hip.apply_rope1(xk, freqs).float())


@pytest.mark.parametrize(
    ("shape", "why"),
    [
        ((1, 1, 64, 16, 2, 2), "head_dim/2 too small"),
        ((1, 1, 64, 32, 3, 2), "rotation dim is not 2"),
        ((3, 1, 64, 32, 2, 2), "leading dim neither 1 nor the batch"),
    ],
)
def test_rope_rejects_malformed_freqs(hip, shape, why):
    """The kernel indexes the trailing dims blind, so the binding has to check them."""
    xq = torch.randn(2, 4, 64, 64, device=DEV, dtype=torch.bfloat16)
    freqs = torch.randn(*shape, device=DEV, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="freqs_cis"):
        hip.apply_rope1(xq, freqs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_convrot_falls_back_to_eager_past_the_lds_bound(hip, dtype):
    """The fused rotation stages a whole row in LDS, so a large K does not fit.

    The launch does not fail cleanly past the budget, so the wrapper has to route
    those shapes to eager rather than reach the kernel.
    """
    max_k = hip._C.convrot_max_k(hip.DTYPE_TO_CODE[dtype])
    assert max_k > 0

    k = (max_k + 1024) & ~63  # past the bound, still a multiple of the group size
    x = torch.randn(2, k, device=DEV, dtype=dtype)
    h = torch.eye(64, device=DEV, dtype=dtype)

    q, scales = hip.quantize_and_rotate_rowwise(x, h, 64)
    torch.cuda.synchronize()
    assert q.shape == (2, k)
    assert torch.isfinite(scales).all()

    # The launcher itself still refuses, so a C++ caller cannot slip past.
    qb = torch.zeros(2, k, dtype=torch.int8, device=DEV)
    sb = torch.zeros(2, dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="LDS"):
        hip._C.quantize_int8_convrot(
            hip._dl(x), hip._dl(qb), hip._dl(sb), None, None, 2, k, 64, 0, hip._stream(x)
        )


def test_convrot_spill_rotated_must_match_input_dtype(hip):
    """The two-pass path preserves the fused row-buffer rounding contract."""
    m, k = 2, 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    q = torch.zeros(m, k, dtype=torch.int8, device=DEV)
    scales = torch.zeros(m, dtype=torch.float32, device=DEV)
    spill_rotated = torch.empty(m, k, dtype=torch.float32, device=DEV)
    spill_partials = torch.empty(m, k // 256, dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="spill_rotated"):
        hip._C.quantize_int8_convrot(
            hip._dl(x),
            hip._dl(q),
            hip._dl(scales),
            hip._dl(spill_rotated),
            hip._dl(spill_partials),
            m,
            k,
            256,
            0,
            hip._stream(x),
        )


@pytest.mark.parametrize(
    "operand_name",
    ["x", "norm_weight", "modulation_scale", "q", "scales"],
)
def test_rms_modulated_convrot_binding_rejects_noncontiguous_operand(
    hip, operand_name
):
    """The raw-pointer kernel accepts only the packed layout it indexes."""
    m, k = 2, 256
    operands = {
        "x": torch.empty(m, k, device=DEV, dtype=torch.bfloat16),
        "norm_weight": torch.empty(k, device=DEV, dtype=torch.bfloat16),
        "modulation_scale": torch.empty(k, device=DEV, dtype=torch.bfloat16),
        "q": torch.empty(m, k, device=DEV, dtype=torch.int8),
        "scales": torch.empty(m, device=DEV, dtype=torch.float32),
    }
    operand = operands[operand_name]
    if operand.ndim == 1:
        operand = torch.empty(
            operand.numel() * 2, device=DEV, dtype=operand.dtype
        )[::2]
    else:
        operand = torch.empty(
            operand.shape[0], operand.shape[1] * 2,
            device=DEV, dtype=operand.dtype,
        )[:, ::2]
    assert operand.shape == operands[operand_name].shape
    assert not operand.is_contiguous()
    operands[operand_name] = operand

    with pytest.raises(RuntimeError, match=f"{operand_name} must be contiguous"):
        hip._C.quantize_int8_convrot_rms_modulated_fused_stats(
            hip._dl(operands["x"]),
            hip._dl(operands["norm_weight"]),
            hip._dl(operands["modulation_scale"]),
            hip._dl(operands["q"]),
            hip._dl(operands["scales"]),
            m,
            k,
            256,
            1.0e-5,
            hip._stream(operands["x"]),
        )


@needs_wmma
def test_convrot_int8_needs_spill_probe(hip):
    in_code = hip.DTYPE_TO_CODE[torch.bfloat16]
    with torch.cuda.device(DEV):
        assert not hip._C.convrot_int8_needs_spill(4128, 10240, in_code)
        assert hip._C.convrot_int8_needs_spill(4128, 32768, in_code)


@needs_wmma
def test_convrot_wide_global_is_exact_to_fused_lds(hip):
    """The global-spill implementation matches the fused-LDS one row for row."""
    torch.manual_seed(37)
    m, k = 96, 24576
    in_code = hip.DTYPE_TO_CODE[torch.bfloat16]
    with torch.cuda.device(DEV):
        # 96 rows of this width take the global path; 64 fit the one-wave
        # fused-LDS schedule.
        assert hip._C.convrot_int8_needs_spill(m, k, in_code)
        assert not hip._C.convrot_int8_needs_spill(64, k, in_code)
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    global_q = torch.empty(m, k, device=DEV, dtype=torch.int8)
    global_scales = torch.empty(m, device=DEV, dtype=torch.float32)
    fused_q = torch.empty_like(global_q)
    fused_scales = torch.empty_like(global_scales)
    spill_rotated = torch.empty(m, k, device=DEV, dtype=x.dtype)
    spill_partials = torch.empty(m, k // 256, device=DEV, dtype=torch.float32)

    hip._C.quantize_int8_convrot(
        hip._dl(x), hip._dl(global_q), hip._dl(global_scales),
        hip._dl(spill_rotated), hip._dl(spill_partials), m, k, 256, 0,
        hip._stream(x),
    )
    # ConvRot is row-independent, so two launches below 96 rows, which take
    # the fused-LDS schedule, form a reference for the same 96 rows.
    for start, end in ((0, 64), (64, m)):
        hip._C.quantize_int8_convrot(
            hip._dl(x[start:end]), hip._dl(fused_q[start:end]),
            hip._dl(fused_scales[start:end]), hip._dl(spill_rotated),
            hip._dl(spill_partials), end - start, k, 256, 0,
            hip._stream(x),
        )
    torch.cuda.synchronize()

    assert torch.equal(global_q, fused_q)
    assert torch.equal(global_scales, fused_scales)


@needs_wmma
@pytest.mark.parametrize("tiled", [False, True])
def test_convrot_wide_spill_chunks_are_exact(hip, monkeypatch, tiled):
    """Bounded row chunks write into the caller's q and scales in place."""
    torch.manual_seed(41)
    m, k = 257, 32768
    in_code = hip.DTYPE_TO_CODE[torch.bfloat16]
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    assert hip._convrot_int8_needs_spill(m, k, in_code, x.device)
    expected_q = torch.empty(m, k, device=DEV, dtype=torch.int8)
    expected_scales = torch.empty(m, device=DEV, dtype=torch.float32)
    spill_rotated = torch.empty(m, k, device=DEV, dtype=x.dtype)
    spill_partials = torch.empty(m, k // 256, device=DEV, dtype=torch.float32)

    hip._C.quantize_int8_convrot(
        hip._dl(x), hip._dl(expected_q), hip._dl(expected_scales),
        hip._dl(spill_rotated), hip._dl(spill_partials), m, k, 256, 1,
        hip._stream(x),
    )
    # 190 rows fit this cap, so the call runs two chunks of 129 and 128 rows;
    # the second chunk's scales slice starts at a 4-byte (not 16-byte) offset.
    # Tiled output uses whole-tile chunks followed by a one-row tail instead.
    monkeypatch.setattr(hip, "_CONVROT_SPILL_WORKSPACE_BYTES", 12 << 20)
    actual_q, actual_scales = hip._rotate_quant_int8(x, 256, "gelu_tanh", tiled_output=tiled)
    if tiled:
        actual_q = actual_q.reshape(-1, k // 128, 128, 128).permute(0, 2, 1, 3).reshape(-1, k)[:m]
    torch.cuda.synchronize()

    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_scales, expected_scales)


def test_convrot_spill_rebalancing_preserves_workspace_cap(hip, monkeypatch):
    """A 96-row rebalance cannot merge two capacity-safe chunks into one."""
    m, k = 96, 256
    x = torch.empty(m, k, device=DEV, dtype=torch.bfloat16)
    workspace_per_row = x.element_size() * k + 4 * (k // 256)
    workspace_bytes = 95 * workspace_per_row
    launched_rows = []

    monkeypatch.setattr(hip, "_CONVROT_SPILL_WORKSPACE_BYTES", workspace_bytes)
    monkeypatch.setattr(hip, "_convrot_int8_needs_spill", lambda *_: True)
    monkeypatch.setattr(
        hip._C,
        "quantize_int8_convrot",
        lambda *args: launched_rows.append(args[5]),
    )

    hip._rotate_quant_int8(x, 256)

    assert sum(launched_rows) == m
    assert max(launched_rows) * workspace_per_row <= workspace_bytes


def test_convrot_lds_bound_accounts_for_row_dtype(hip):
    max_fp32 = hip._C.convrot_max_k(hip.DTYPE_TO_CODE[torch.float32])
    max_fp16 = hip._C.convrot_max_k(hip.DTYPE_TO_CODE[torch.float16])
    max_bf16 = hip._C.convrot_max_k(hip.DTYPE_TO_CODE[torch.bfloat16])

    assert 0 < max_fp32 < max_fp16
    assert max_fp16 == max_bf16
    assert hip._C.convrot_max_k(99) == 0


@pytest.mark.parametrize("group_size", [0, 32, 512])
def test_convrot_launcher_rejects_unsupported_group_size(hip, group_size):
    """The fused rotation only handles G in {16, 64, 256}; the dispatch wrappers
    fall back to eager, so guard the launcher the C++ callers see."""
    x = torch.randn(8, 128, device=DEV, dtype=torch.bfloat16)
    q = torch.zeros(8, 64, dtype=torch.int8, device=DEV)
    scales = torch.zeros(8, dtype=torch.float32, device=DEV)

    with pytest.raises(RuntimeError, match="group_size"):
        hip._C.convrot_quant_int4(
            hip._dl(x), hip._dl(q), hip._dl(scales), 8, 128, group_size, hip._stream(x)
        )


# ---------------------------------------------------------------------------
# Neighborhood attention
# ---------------------------------------------------------------------------


def _na_window(i, kernel, length, causal):
    if causal:
        return max(0, i - kernel + 1), i + 1
    kernel = min(kernel, length)
    s = min(max(i - kernel // 2, 0), length - kernel)
    return s, s + kernel


def _ref_na3d(q, k, v, kernel_size, is_causal, scale):
    """Per-query loop over the NATTEN window, accumulated and returned in fp32.

    Upstream's copy of this reference rounds each window result back to the input
    dtype. Keeping it in fp32 costs nothing and stops a fifth of the bf16 tolerance
    budget going on a rounding the reference never had to do.
    """
    b, t, h, w, nh, hd = q.shape
    if scale is None:
        scale = hd ** -0.5
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    for ti in range(t):
        t0, t1 = _na_window(ti, kernel_size[0], t, is_causal[0])
        for hi in range(h):
            h0, h1 = _na_window(hi, kernel_size[1], h, is_causal[1])
            for wi in range(w):
                w0, w1 = _na_window(wi, kernel_size[2], w, is_causal[2])
                kk = k[:, t0:t1, h0:h1, w0:w1].reshape(b, -1, nh, hd)
                vv = v[:, t0:t1, h0:h1, w0:w1].reshape(b, -1, nh, hd)
                s = torch.einsum("bnd,bknd->bnk", q[:, ti, hi, wi].float(), kk.float()) * scale
                a = torch.softmax(s, dim=-1)
                out[:, ti, hi, wi] = torch.einsum("bnk,bknd->bnd", a, vv.float())
    return out


NA_CASES = [
    ((1, 5, 9, 12, 2, 64), (3, 7, 7), (False, False, False)),
    ((1, 12, 13, 15, 2, 64), (11, 11, 11), (False, False, False)),
    ((2, 6, 8, 8, 4, 64), (5, 5, 5), (True, False, False)),
    ((1, 3, 6, 6, 2, 64), (5, 5, 5), (True, False, False)),    # kernel > dims, causal T
    ((1, 2, 5, 5, 2, 64), (3, 7, 7), (False, False, False)),   # kernel > dims -> clamp
    ((1, 1, 16, 16, 2, 64), (1, 5, 5), (False, False, False)),  # single frame (na2d shape)
    ((1, 4, 7, 40, 2, 32), (3, 5, 5), (False, False, False)),
    ((1, 2, 3, 65, 2, 64), (3, 3, 5), (False, False, False)),  # ragged tail query block
    ((1, 2, 3, 96, 1, 64), (1, 3, 33), (False, False, False)),  # window wider than a key tile
    ((1, 3, 4, 34, 2, 16), (3, 3, 5), (False, False, False)),
    ((1, 3, 4, 34, 2, 48), (3, 3, 5), (False, False, False)),  # head_dim not a power of 2
    ((1, 4, 6, 20, 2, 64), (3, 5, 7), (False, False, True)),   # causal W
    ((1, 4, 6, 20, 2, 64), (3, 5, 7), (False, True, False)),   # causal H
    ((1, 4, 6, 20, 2, 64), (3, 5, 7), (True, True, True)),
    ((2, 3, 4, 18, 3, 32), (3, 3, 5), (False, False, False)),  # batch and heads > 1
]


@pytest.mark.parametrize(("shape", "kernel", "causal"), NA_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [None, 1.0])
@needs_wmma
def test_na3d_matches_the_windowed_reference(hip, shape, kernel, causal, dtype, scale):
    torch.manual_seed(0)
    q = torch.randn(shape, device=DEV, dtype=dtype)
    k = torch.randn(shape, device=DEV, dtype=dtype)
    v = torch.randn(shape, device=DEV, dtype=dtype)

    out = hip.na3d(q, k, v, list(kernel), list(causal), scale)
    ref = _ref_na3d(q, k, v, kernel, causal, scale)

    assert out.shape == q.shape
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@needs_wmma
def test_na3d_reads_a_non_contiguous_input(hip):
    """The kernel indexes off bare pointers with contiguous strides, so a permuted
    view has to be materialised rather than read at its own strides."""
    torch.manual_seed(0)
    shape = (1, 4, 6, 20, 2, 64)
    kernel, causal = (3, 5, 5), (False, False, False)
    # A head slice, so the head stride no longer packs. All three operands get one:
    # the kernel reads each off a bare pointer, so a copy dropped from any of them
    # would leave that one read at packed strides.
    views = [
        torch.randn(1, 4, 6, 20, 4, 64, device=DEV, dtype=torch.bfloat16)[:, :, :, :, :2]
        for _ in range(3)
    ]
    assert all(x.shape == shape and not x.is_contiguous() for x in views)

    torch.testing.assert_close(
        hip.na3d(*views, list(kernel), list(causal), None).float(),
        hip.na3d(*(x.contiguous() for x in views), list(kernel), list(causal), None).float(),
        rtol=0,
        atol=0,
    )


@needs_wmma
def test_na3d_dispatches_to_hip(hip):
    """fp32 has no 16-bit matrix path and must not reach the kernel; the half types
    must, or the op silently needs triton at runtime."""
    constraints = hip._build_constraints(has_wmma=True)["na3d"]
    shape = (1, 4, 6, 20, 2, 64)
    for dtype, expected in ((torch.bfloat16, True), (torch.float16, True), (torch.float32, False)):
        x = torch.zeros(shape, device=DEV, dtype=dtype)
        kwargs = {"q": x, "k": x, "v": x, "kernel_size": [3, 5, 5], "is_causal": None}
        assert validate_function_call(constraints, kwargs).success is expected

    # head_dim is bounded by the WMMA K-step and the register-resident accumulators.
    for head_dim, expected in ((16, True), (48, True), (64, True), (80, False), (24, False)):
        x = torch.zeros(1, 2, 3, 8, 2, head_dim, device=DEV, dtype=torch.bfloat16)
        kwargs = {"q": x, "k": x, "v": x, "kernel_size": [1, 3, 3], "is_causal": None}
        assert validate_function_call(constraints, kwargs).success is expected

    # Both grid dims at their boundary, off a stride-0 view so the rejected shape
    # costs no memory. The reason is read back as well, or a shape some other rule
    # happens to decline would pass this for the wrong branch.
    base = torch.zeros(1, 1, 1, 1, 1, 64, device=DEV, dtype=torch.bfloat16)
    for fits, over in (
        ((1, 65535, 1, 1, 1, 64), (1, 65536, 1, 1, 1, 64)),  # blocks over T*H
        ((65535, 1, 1, 1, 1, 64), (65536, 1, 1, 1, 1, 64)),  # blocks over B*heads
    ):
        def call(shape):
            x = base.expand(shape)
            return validate_function_call(
                constraints,
                {"q": x, "k": x, "v": x, "kernel_size": [1, 1, 1], "is_causal": None},
            )

        assert call(fits).success
        assert call(over).failure_reason == "grid dims exceed HIP limits"


@needs_wmma
def test_na3d_launcher_rejects_a_mismatched_operand(hip):
    """_C is importable, so the size checks cannot be left to the Python layer: the
    kernel reads k and v with q's extents."""
    q = torch.zeros(1, 2, 3, 16, 2, 64, device=DEV, dtype=torch.bfloat16)
    short = torch.zeros(1, 2, 3, 8, 2, 64, device=DEV, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    # Codes come from the shared table the wrapper dispatches on, so a change there
    # cannot leave this test asserting against a stale literal.
    extents = (1, 2, 3, 16, 2, 64, 1, 3, 3, 0, 0, 0, 0.125)
    stream = 0

    # Both operands are read with q's extents, so both slots are checked: a launcher
    # that validates one and forgets the other reads past the end of the other.
    for k_arg, v_arg in ((short, q), (q, short)):
        with pytest.raises(RuntimeError, match="needs at least"):
            hip._C.na3d(hip._dl(q), hip._dl(k_arg), hip._dl(v_arg), hip._dl(out),
                        *extents, hip.DTYPE_TO_CODE[torch.bfloat16], stream)
    with pytest.raises(RuntimeError, match="float16 or bfloat16"):
        hip._C.na3d(hip._dl(q.float()), hip._dl(q), hip._dl(q), hip._dl(out),
                    *extents, hip.DTYPE_TO_CODE[torch.float32], stream)


@needs_wmma
def test_window_attention_launcher_rejects_a_mismatched_operand(hip):
    """q is sized with the query extents and k/v with the key-plane extents, so a
    short k or v is caught in _C rather than read past its end."""
    q = torch.zeros(1, 1, 3, 16, 4, 64, device=DEV, dtype=torch.bfloat16)
    kv = torch.zeros(1, 2, 3, 16, 2, 64, device=DEV, dtype=torch.bfloat16)
    short = torch.zeros(1, 1, 3, 16, 2, 64, device=DEV, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    code = hip.DTYPE_TO_CODE[torch.bfloat16]

    def call(k_arg, v_arg, kh=(3,), kw=(5,), tq=1, tk=2, q_arg=q):
        hip._C.window_attention(hip._dl(q_arg), hip._dl(k_arg), hip._dl(v_arg), hip._dl(out),
                                1, tq, tk, 3, 16, 4, 2, 64, list(kh), list(kw), 2, 1, 0.125,
                                code, 0)

    for k_arg, v_arg in ((short, kv), (kv, short)):
        with pytest.raises(RuntimeError, match="needs at least"):
            call(k_arg, v_arg)
    with pytest.raises(ValueError, match="1 to 8 windows"):
        call(kv, kv, kh=(3,) * 9, kw=(5,) * 9)
    with pytest.raises(ValueError, match="tq <= tk"):
        call(kv, kv, tq=3)
    # Three key planes need more k/v than q, so k/v cannot be checked against q's size.
    with pytest.raises(RuntimeError, match="needs at least"):
        call(kv, kv, tk=3)
    with pytest.raises(RuntimeError, match="packed layout"):
        call(kv.transpose(2, 3), kv)
    with pytest.raises(RuntimeError, match="ROCm device"):
        call(kv.cpu(), kv)
    with pytest.raises(ValueError, match="overflow"):
        hip._C.window_attention(hip._dl(q), hip._dl(kv), hip._dl(kv), hip._dl(out),
                                1, 1, 2, 1 << 30, 1 << 30, 4, 2, 1 << 30, [3], [5], 2, 1,
                                0.125, code, 0)


# ---------------------------------------------------------------------------
# GatedDeltaNet decode
#
# tests/test_gated_delta_fused.py covers the shape the CUDA backend is built for
# and runs here unchanged. What it cannot cover is the part of the HIP kernel that
# is not a transcription: the recurrent state is [DK, DV] fp32, 64 KiB at DK = DV
# = 128, which is the whole RDNA per-workgroup LDS budget, so it lives in
# registers split R ways across the DK axis. R changes with DV, and each R is a
# separate instantiation with its own partition reduction.
# ---------------------------------------------------------------------------

needs_gated_delta = pytest.mark.skipif(
    not ck.gated_delta_decode_is_available(), reason="fused DeltaNet decode kernels unavailable"
)


def _gated_delta_reference(conv_out, x, w_a, w_b, dt_bias, g_decay, state, z, norm_w,
                           heads, key_heads, key_dim_head, value_dim, scale, eps):
    from torch.nn import functional

    batch, seq = x.shape[0], x.shape[1]
    key_dim = key_heads * key_dim_head
    a = functional.linear(x, w_a)
    b = functional.linear(x, w_b)
    beta = b.sigmoid().reshape(batch, seq, heads)
    g = (g_decay * functional.softplus(a.float() + dt_bias)).reshape(batch, seq, heads).exp()
    query, key, value = conv_out.transpose(1, 2).split(
        [key_dim, key_dim, heads * value_dim], dim=-1
    )
    repeats = heads // key_heads
    q = functional.normalize(
        query.reshape(batch, seq, key_heads, key_dim_head).float(), dim=-1
    ).repeat_interleave(repeats, dim=2) * scale
    k = functional.normalize(
        key.reshape(batch, seq, key_heads, key_dim_head).float(), dim=-1
    ).repeat_interleave(repeats, dim=2)
    v = value.reshape(batch, seq, heads, value_dim).float()
    outs, snaps = [], []
    for s in range(seq):
        state.mul_(g[:, s, :, None, None])
        kv_mem = torch.einsum("bhk,bhkv->bhv", k[:, s], state)
        delta = (v[:, s] - kv_mem) * beta[:, s, :, None]
        state.add_(torch.einsum("bhk,bhv->bhkv", k[:, s], delta))
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, s], state))
        if s < seq - 1:
            snaps.append(state.clone())
    out = torch.stack(outs, dim=1).to(x.dtype)
    out = functional.rms_norm(out.reshape(-1, value_dim), (value_dim,), norm_w, eps)
    out = out * functional.silu(z.reshape(-1, value_dim))
    return out.reshape(batch, seq, heads, value_dim), (torch.stack(snaps) if snaps else None)


@pytest.mark.parametrize("value_dim", [128, 256, 512])
@pytest.mark.parametrize("key_heads", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@needs_gated_delta
def test_gated_delta_decode_across_key_slices(hip, value_dim, key_heads, dtype, seed):
    """One instantiation per DK slice, and the slice is chosen from DV: 128 takes 8
    threads per key column, 256 takes 4 and 512 takes 2. key_heads sweeps the GQA
    fan-out, which is what decides which q/k row a value head reads."""
    batch, heads, key_dim_head, hidden, seq = 2, 4, 128, 256, 4
    if not ck.gated_delta_decode_is_available(
        key_head_dim=key_dim_head, value_head_dim=value_dim
    ):
        pytest.skip(f"value_head_dim {value_dim} unsupported here")
    key_dim = key_heads * key_dim_head
    channels = 2 * key_dim + heads * value_dim
    scale, eps = key_dim_head ** -0.5, 1e-6

    conv_out = torch.randn(batch, channels, seq, device=DEV, dtype=dtype)
    x = torch.randn(batch, seq, hidden, device=DEV, dtype=dtype)
    w_a = torch.randn(heads, hidden, device=DEV, dtype=dtype) * 0.05
    w_b = torch.randn(heads, hidden, device=DEV, dtype=dtype) * 0.05
    dt_bias = torch.randn(heads, device=DEV)
    g_decay = -torch.rand(heads, device=DEV) - 0.5
    state = torch.randn(batch, heads, key_dim_head, value_dim, device=DEV) * 0.1
    z = torch.randn(batch, seq, heads * value_dim, device=DEV, dtype=dtype)
    norm_w = torch.rand(value_dim, device=DEV, dtype=dtype) + 0.5

    ref_state = state.clone()
    ref_out, ref_snaps = _gated_delta_reference(
        conv_out, x, w_a, w_b, dt_bias, g_decay, ref_state, z, norm_w, heads, key_heads,
        key_dim_head, value_dim, scale, eps,
    )

    got_state = state.clone()
    snaps = torch.empty((seq - 1, batch, heads, key_dim_head, value_dim), device=DEV)
    got = ck.gated_delta_decode_fused(
        conv_out, x, w_a, w_b, dt_bias, g_decay, got_state, key_dim, key_heads, scale, z,
        norm_w, eps, snaps,
    )

    # The DK reduction is split across threads and summed partition by partition,
    # so it reassociates against the reference rather than matching it exactly.
    tol = 1e-5 if dtype == torch.float32 else 6e-3
    assert got.shape == (batch, seq, heads, value_dim)
    assert _rel_err(got.float(), ref_out.float()) < tol
    assert _rel_err(got_state, ref_state) < tol
    assert _rel_err(snaps, ref_snaps) < tol


@pytest.mark.parametrize("kernel_size", [2, 4, 8])
@pytest.mark.parametrize("seq", [1, 5, 8])
@needs_gated_delta
def test_deltanet_conv_step_window_fits_registers(hip, kernel_size, seq, seed):
    """The conv window is a private array, so the carried state plus this step's
    tokens has to stay inside it; KS = 8 with seq = 8 is the widest that does."""
    from torch.nn import functional

    batch, channels, dtype = 2, 512, torch.bfloat16
    proj = torch.randn(batch, seq, channels, device=DEV, dtype=dtype)
    state = torch.randn(batch, channels, kernel_size - 1, device=DEV, dtype=dtype)
    w = torch.randn(channels, 1, kernel_size, device=DEV, dtype=dtype) * 0.5
    b = torch.randn(channels, device=DEV, dtype=dtype) * 0.1

    combined = torch.cat([state, proj.transpose(1, 2)], dim=-1)
    ref = functional.silu(functional.conv1d(combined, w, b, groups=channels))
    ref_state = combined[:, :, seq:].contiguous()

    got_state = state.clone()
    snaps = (
        torch.empty((seq - 1, batch, channels, kernel_size - 1), device=DEV, dtype=dtype)
        if seq > 1
        else None
    )
    got = ck.deltanet_conv_step(proj, got_state, w, b, snaps)

    assert _rel_err(got, ref) < 1e-2
    assert torch.equal(got_state, ref_state)
    if seq > 1:
        expected = torch.stack(
            [combined[:, :, 1 + s: s + kernel_size] for s in range(seq - 1)]
        )
        assert torch.equal(snaps, expected)
