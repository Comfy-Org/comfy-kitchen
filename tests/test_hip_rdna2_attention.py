"""Correctness and numerical parity tests for native RDNA2 (gfx1030-gfx1036) Pure-INT8 SageAttention."""
import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.registry import registry

DEV = "cuda"


def _rdna2_available() -> bool:
    if not registry.is_available("hip"):
        return False
    from comfy_kitchen.backends import hip as hip_backend

    return hip_backend._is_rdna2_dot()


pytestmark = pytest.mark.skipif(not _rdna2_available(), reason="requires RDNA2 HIP backend")


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(("qo_len", "kv_len"), [(17, 33), (129, 257), (256, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rdna2_int8_attention_dense_matches_fp32_sdpa(head_dim, qo_len, kv_len, dtype):
    assert ck.int8_attention_is_available()
    torch.manual_seed(head_dim * 31 + qo_len + kv_len)
    q = torch.randn(1, qo_len, 8, head_dim, device=DEV, dtype=dtype).transpose(1, 2)
    k = torch.randn(1, kv_len, 4, head_dim, device=DEV, dtype=dtype).transpose(1, 2)
    v = torch.randn(1, kv_len, 4, head_dim, device=DEV, dtype=dtype).transpose(1, 2)

    out = ck.int8_attention(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(),
        k.float().repeat_interleave(2, dim=1),
        v.float().repeat_interleave(2, dim=1),
    )
    nrmse = ((out.float() - ref).square().mean().sqrt() / ref.square().mean().sqrt()).item()
    assert out.shape == (1, 8, qo_len, head_dim)
    assert out.dtype == dtype
    assert nrmse < 0.03, f"HD={head_dim} ({qo_len},{kv_len}) {dtype}: nrmse={nrmse:.4f}"


def test_rdna2_int8_attention_extreme_negative_uniform_bias():
    """Uniform finite biases (FP16 -60000, BF16 min, FP32 -1e31) must produce normalized softmax."""
    q = torch.randn(1, 1, 2, 64, device=DEV, dtype=torch.float16)
    k = torch.randn(1, 1, 65, 64, device=DEV, dtype=torch.float16)
    v = torch.ones(1, 1, 65, 64, device=DEV, dtype=torch.float16)
    mask = torch.full((1, 1, 2, 65), -60000.0, device=DEV, dtype=torch.float16)

    out = ck.int8_attention(q, k, v, attn_mask=mask, scale=0.0)
    torch.testing.assert_close(out.float(), torch.ones_like(out, dtype=torch.float32), atol=0.02, rtol=0.02)

    # Uniform BF16 min (~-3.39e38) in kPreparedDenseBF16 must not overflow tile_m * kLog2e to NaN.
    mask_bf16_min = torch.full((1, 1, 2, 65), torch.finfo(torch.bfloat16).min, device=DEV, dtype=torch.bfloat16)
    out_bf16 = ck.int8_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), attn_mask=mask_bf16_min, scale=0.0)
    assert torch.isfinite(out_bf16).all()
    torch.testing.assert_close(out_bf16.float(), torch.ones_like(out_bf16, dtype=torch.float32), atol=0.02, rtol=0.02)

    # Raw FP32 mask below -1e30 on kv_len=1 (63 padded keys) must exclude dropped keys from max/prob.
    q1 = torch.randn(1, 1, 1, 64, device=DEV, dtype=torch.float16)
    k1 = torch.randn(1, 1, 1, 64, device=DEV, dtype=torch.float16)
    v1 = torch.ones(1, 1, 1, 64, device=DEV, dtype=torch.float16)
    mask_f32_extreme = torch.full((1, 1, 1, 1), -1.0e31, device=DEV, dtype=torch.float32)
    out_f32 = ck.int8_attention(q1, k1, v1, attn_mask=mask_f32_extreme, scale=0.0)
    assert torch.isfinite(out_f32).all()
    torch.testing.assert_close(out_f32.float(), torch.ones_like(out_f32, dtype=torch.float32), atol=0.02, rtol=0.02)

    # Raw BF16 mask (kv_len <= 64 -> MaskMode::kCustom) with bf16.min must not overflow bias * kLog2e to NaN.
    q_s = torch.randn(1, 1, 2, 64, device=DEV, dtype=torch.bfloat16)
    k_s = torch.randn(1, 1, 4, 64, device=DEV, dtype=torch.bfloat16)
    v_s = torch.ones(1, 1, 4, 64, device=DEV, dtype=torch.bfloat16)
    mask_raw_bf16_min = torch.full((1, 1, 2, 4), torch.finfo(torch.bfloat16).min, device=DEV, dtype=torch.bfloat16)
    out_raw_bf16 = ck.int8_attention(q_s, k_s, v_s, attn_mask=mask_raw_bf16_min, scale=0.0)
    assert torch.isfinite(out_raw_bf16).all()
    torch.testing.assert_close(out_raw_bf16.float(), torch.ones_like(out_raw_bf16, dtype=torch.float32), atol=0.02, rtol=0.02)

    # Distinct extreme finite biases (-2.5e38 vs -3.0e38) on kCustom must put all weight on key 0 (V0).
    q2 = torch.zeros(1, 1, 1, 64, device=DEV, dtype=torch.float16)
    k2 = torch.zeros(1, 1, 2, 64, device=DEV, dtype=torch.float16)
    v2 = torch.zeros(1, 1, 2, 64, device=DEV, dtype=torch.float16)
    v2[:, :, 0, :] = 1.0
    v2[:, :, 1, :] = -1.0
    mask_two_extreme = torch.tensor([[[[-2.5e38, -3.0e38]]]], device=DEV, dtype=torch.float32)
    out_two = ck.int8_attention(q2, k2, v2, attn_mask=mask_two_extreme, scale=0.0)
    assert torch.isfinite(out_two).all()
    torch.testing.assert_close(out_two.float(), torch.ones_like(out_two, dtype=torch.float32), atol=0.02, rtol=0.02)

    # Interior vs boundary tail consistency under extreme scale=2**24 (unmasked).
    q_big = torch.ones(1, 1, 1, 64, device=DEV, dtype=torch.float16)
    k_big = torch.ones(1, 1, 65, 64, device=DEV, dtype=torch.float16)
    k_big[:, :, 0, :] = -1.0
    v_big = torch.zeros(1, 1, 65, 64, device=DEV, dtype=torch.float16)
    v_big[:, :, -1, :] = 1.0
    out_big = ck.int8_attention(q_big, k_big, v_big, scale=float(2**24))
    assert torch.isfinite(out_big).all()
    torch.testing.assert_close(
        out_big.float(), torch.full_like(out_big, 1.0 / 64.0, dtype=torch.float32), atol=2e-3, rtol=1e-2,
    )

    # Fully -inf masked row must still produce exact zeros without NaNs.
    mask_inf = torch.full((1, 1, 2, 65), float("-inf"), device=DEV, dtype=torch.float16)
    out_zero = ck.int8_attention(q, k, v, attn_mask=mask_inf, scale=0.0)
    assert torch.equal(out_zero, torch.zeros_like(out_zero))
