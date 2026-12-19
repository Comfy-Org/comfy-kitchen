import pytest
import torch

import comfy_kitchen as ck


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("modulation_batch", [1, 2])
@pytest.mark.parametrize("eps", [1e-6, 1e-40])
def test_gated_residual_adaln(device, modulation_batch, eps):
    if device == "cuda" and (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported(including_emulation=False)
        or not ck.registry.is_available("triton")
    ):
        pytest.skip("requires the BF16 NVIDIA Triton backend")

    generator = torch.Generator(device=device).manual_seed(731)

    def randn(shape):
        return torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)

    x = randn((2, 1, 10, 12, 2048))
    x[0, :, :2] *= 16
    x[1, :, :2].fill_(4)
    update = randn(x.shape)
    x[0, :, 2].zero_()
    update[0, :, 2].zero_()
    gate, scale, shift = randn((modulation_batch, 1, 1, 1, 6144)).chunk(3, dim=-1)
    kwargs = {"x": x, "update": update, "gate": gate, "scale": scale, "shift": shift, "eps": eps}
    backend = "triton" if device == "cuda" and eps == 1e-6 else "eager"

    with torch.inference_mode():
        expect_residual = torch.addcmul(x, gate, update)
        expect_normalized = (
            torch.nn.functional.layer_norm(expect_residual, (2048,), eps=eps) * (1 + scale) + shift
        )
        assert ck.registry.get_capable_backend("gated_residual_adaln", kwargs) == backend
        residual, normalized = ck.gated_residual_adaln(**kwargs)
    assert torch.equal(residual.view(torch.int16), expect_residual.view(torch.int16))
    assert torch.equal(normalized.view(torch.int16), expect_normalized.view(torch.int16))


def test_gated_residual_adaln_falls_back_on_other_layouts():
    x = torch.randn(2, 3, 4, 16).transpose(1, 2)
    update = torch.randn_like(x)
    gate, scale, shift = torch.randn(1, 1, 1, 48).chunk(3, dim=-1)
    kwargs = {"x": x, "update": update, "gate": gate, "scale": scale, "shift": shift, "eps": 1e-5}
    x.requires_grad_()
    residual, normalized = ck.gated_residual_adaln(**kwargs)
    expected = torch.addcmul(x, gate, update)
    assert torch.equal(residual, expected)
    assert torch.equal(
        normalized, torch.nn.functional.layer_norm(expected, (16,), eps=1e-5) * (1 + scale) + shift
    )
    normalized.square().sum().backward()
    assert x.grad is not None
