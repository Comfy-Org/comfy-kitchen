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
