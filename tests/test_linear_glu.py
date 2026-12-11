# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional

import comfy_kitchen as ck
from tests.conftest import assert_values_close, get_capable_backends

# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------


def _ref_geglu(x, weight, bias, approximate="none"):
    """fp32 reference, rounded to x's dtype at the end."""
    b = None if bias is None else bias.float()
    h, gate = functional.linear(x.float(), weight.float(), b).chunk(2, dim=-1)
    return (h * functional.gelu(gate, approximate=approximate)).to(x.dtype)


def _ref_swiglu(x, w1, w3, b1=None, b3=None):
    """fp32 reference, rounded to x's dtype at the end."""
    xf = x.float()
    gate = functional.linear(xf, w1.float(), None if b1 is None else b1.float())
    up = functional.linear(xf, w3.float(), None if b3 is None else b3.float())
    return (functional.silu(gate) * up).to(x.dtype)


def _weight(rows, k, dtype, device):
    # Scaled so the pre-activations are O(1) and the activations' curved region is hit.
    return (torch.randn(rows, k, dtype=torch.float32, device=device) * k ** -0.5).to(dtype)


def _bias(rows, dtype, device):
    return torch.randn(rows, dtype=dtype, device=device) * 0.5


def _geglu_inputs(lead, k, n, dtype, device, bias=True):
    x = torch.randn(*lead, k, dtype=dtype, device=device)
    weight = _weight(2 * n, k, dtype, device)  # packed [h | gate]
    return x, weight, _bias(2 * n, dtype, device) if bias else None


def _swiglu_inputs(lead, k, n, dtype, device, bias=False):
    x = torch.randn(*lead, k, dtype=dtype, device=device)
    w1, w3 = _weight(n, k, dtype, device), _weight(n, k, dtype, device)
    b1, b3 = (_bias(n, dtype, device), _bias(n, dtype, device)) if bias else (None, None)
    return x, w1, w3, b1, b3


def _tol(dtype):
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    if dtype == torch.float16:
        return 1e-2, 1e-2
    return 1e-4, 1e-4


def _geglu_kwargs(x, weight, bias, approximate="none"):
    return {"x": x, "weight": weight, "bias": bias, "approximate": approximate}


def _swiglu_kwargs(x, w1, w3, b1=None, b3=None):
    return {"x": x, "w1": w1, "w3": w3, "b1": b1, "b3": b3}


def _require(func, backend, device):
    capable = get_capable_backends(func, device)
    if backend not in capable:
        pytest.skip(f"backend '{backend}' not capable for {func} on {device}")


def _require_served(backend, func, kwargs):
    # get_capable_backends does not check constraints such as
    # min_compute_capability, so ask the registry the same question dispatch does.
    valid = ck.registry.validate_backend_for_call(backend, func, kwargs)
    if not valid.success:
        why = f"{valid.failed_param}: {valid.failure_reason}"
        pytest.skip(f"{backend} refuses this call here: {why}")


# Shapes served by the triton kernel: (lead, K, N) with N (one half / the output
# width) % 64 == 0, K % 64 == 0, and at least 256 rows of x. M not a multiple of
# any tile size exercises the row mask.
_SERVED = [
    ((300,), 256, 256),
    ((2, 520), 640, 1280),
]

# The model shapes the kernel was written for (batch 2 = cond + uncond for SDXL).
_SDXL_GEGLU = [
    ((2, 1024), 1280, 5120),  # SDXL UNet GEGLU, 1024x1024 image, 32x32 tokens
    ((2, 4096), 640, 2560),  # SDXL UNet GEGLU, 1024x1024 image, 64x64 tokens
]
_ZIMAGE_SWIGLU = ((1, 4160), 3840, 10240)  # Z-Image FFN w1 / w3, 1024x1024 image


# ---------------------------------------------------------------------------
# linear_geglu
# ---------------------------------------------------------------------------


class TestLinearGeglu:
    @pytest.mark.parametrize("backend", ["triton", "eager"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("shape", _SERVED)
    @pytest.mark.parametrize("has_bias", [True, False])
    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_forward(self, backend, dtype, shape, has_bias, approximate, seed, cuda_available):
        device = "cuda" if cuda_available else "cpu"
        if device == "cpu":
            pytest.skip("fp16/bf16 GEMM reference is checked on GPU")
        _require("linear_geglu", backend, device)

        lead, k, n = shape
        x, weight, bias = _geglu_inputs(lead, k, n, dtype, device, bias=has_bias)
        kwargs = _geglu_kwargs(x, weight, bias, approximate)
        if backend != "eager":
            _require_served(backend, "linear_geglu", kwargs)

        with ck.use_backend(backend):
            out = ck.linear_geglu(x, weight, bias, approximate)
        ref = _ref_geglu(x, weight, bias, approximate)

        assert out.shape == (*lead, n)
        assert out.dtype == dtype
        assert out.is_contiguous()
        rtol, atol = _tol(dtype)
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name=f"linear_geglu[{backend}/{dtype}/{shape}/{approximate}]")

    @pytest.mark.parametrize("shape", _SDXL_GEGLU)
    def test_sdxl_shapes(self, shape, seed, cuda_available):
        """SDXL's GEGLU (fp16, packed weight with bias, erf GELU): triton vs eager vs fp32."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_geglu", "triton", device)
        _require("linear_geglu", "eager", device)

        lead, k, n = shape
        x, weight, bias = _geglu_inputs(lead, k, n, torch.float16, device)
        _require_served("triton", "linear_geglu", _geglu_kwargs(x, weight, bias))
        with ck.use_backend("eager"):
            eager = ck.linear_geglu(x, weight, bias)
        with ck.use_backend("triton"):
            out = ck.linear_geglu(x, weight, bias)
        ref = _ref_geglu(x, weight, bias)

        rtol, atol = _tol(torch.float16)
        assert_values_close(out.float(), eager.float(), rtol=rtol, atol=atol,
                            name=f"linear_geglu[triton vs eager/{shape}]")
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name=f"linear_geglu[triton vs fp32/{shape}]")

    def test_strided_weight_rows(self, seed, cuda_available):
        """Weight rows with a stride larger than in_features (a column slice) are read in place."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_geglu", "triton", device)

        x, weight, bias = _geglu_inputs((300,), 256, 256, torch.float16, device)
        wide = torch.zeros(weight.shape[0], 320, dtype=weight.dtype, device=device)
        wide[:, :256] = weight
        view = wide[:, :256]  # stride (320, 1)
        _require_served("triton", "linear_geglu", _geglu_kwargs(x, view, bias))
        with ck.use_backend("triton"):
            out = ck.linear_geglu(x, view, bias)
        rtol, atol = _tol(torch.float16)
        assert_values_close(out.float(), _ref_geglu(x, weight, bias).float(), rtol=rtol,
                            atol=atol, name="linear_geglu[strided weight rows]")

    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_gelu_form(self, approximate, seed, cuda_available):
        """The epilogue applies the GELU form asked for (erf for "none", tanh for
        "tanh"), not the other one. The two differ by less than an fp16 ulp at most
        inputs, so the GEMM is made exact: each x row is one-hot, so every output is
        1.0 * gelu(gate) with gate an fp16 weight value spread over [-2.5, 4] (below
        that the 1 + erf / 1 + tanh terms cancel in fp32). Where the fp64
        references, rounded to fp16, differ, the output must be the requested one."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_geglu", "triton", device)

        m, k, n = 256, 64, 1024
        x = torch.zeros(m, k, dtype=torch.float16, device=device)
        x[torch.arange(m), torch.arange(m) % k] = 1.0
        gate = torch.linspace(-2.5, 4.0, n * k, device=device).reshape(n, k).half()
        weight = torch.cat([torch.ones(n, k, dtype=torch.float16, device=device), gate])
        _require_served("triton", "linear_geglu", _geglu_kwargs(x, weight, None, approximate))
        with ck.use_backend("triton"):
            out = ck.linear_geglu(x, weight, None, approximate)

        g64 = gate.double().t()[torch.arange(m) % k]  # (m, n): the exact gate of every output
        other = "tanh" if approximate == "none" else "none"
        want = functional.gelu(g64, approximate=approximate).half()
        alt = functional.gelu(g64, approximate=other).half()
        differ = want != alt
        assert differ.sum().item() >= 1000, "inputs do not separate the two GELU forms"
        assert (out == want).float().mean().item() >= 0.99
        assert (out[differ] == want[differ]).float().mean().item() >= 0.9, (
            f"output follows approximate={other!r}, not {approximate!r}"
        )

    def test_non_contiguous_input(self, seed, cuda_available):
        """A transposed x still computes the right result on whichever backend runs."""
        device = "cuda" if cuda_available else "cpu"
        if not get_capable_backends("linear_geglu", device):
            pytest.skip("no capable backend available")
        dtype = torch.float16 if device == "cuda" else torch.float32

        x, weight, bias = _geglu_inputs((512, 2), 256, 256, dtype, device)
        x = x.transpose(0, 1)  # (2, 512, 256), non-contiguous
        out = ck.linear_geglu(x, weight, bias)
        ref = _ref_geglu(x, weight, bias)

        rtol, atol = _tol(dtype)
        assert out.shape == (2, 512, 256)
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name="linear_geglu[non-contiguous x]")

    @pytest.mark.parametrize(
        "case", ["n_not_multiple", "k_not_multiple", "few_rows", "float32", "weight_transposed"]
    )
    def test_unserved_calls_fall_back(self, case, seed, cuda_available):
        """Calls the triton kernel does not serve are rejected by its constraints and
        dispatch to eager, with the same result as the unfused ops."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_geglu", "triton", device)

        dtype = torch.float16
        lead, k, n = (300,), 256, 256
        if case == "n_not_multiple":
            n = 260  # packed rows 520, not a multiple of 128
        elif case == "k_not_multiple":
            k = 200
        elif case == "few_rows":
            lead = (16,)
        elif case == "float32":
            dtype = torch.float32
        x, weight, bias = _geglu_inputs(lead, k, n, dtype, device)
        if case == "weight_transposed":
            weight = weight.t().contiguous().t()  # same values, stride(1) != 1

        kwargs = _geglu_kwargs(x, weight, bias)
        assert not ck.registry.validate_backend_for_call("triton", "linear_geglu", kwargs).success

        with ck.use_backend("triton"):
            out = ck.linear_geglu(x, weight, bias)
        h, gate = functional.linear(x, weight, bias).chunk(2, dim=-1)
        ref = h * functional.gelu(gate)

        rtol, atol = _tol(dtype)
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name=f"linear_geglu[fallback/{case}]")

    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_eager_matches_torch(self, approximate, seed, cuda_available):
        """The eager backend is exactly the unfused PyTorch ops (fp32, any device)."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_geglu", "eager", device)

        x, weight, bias = _geglu_inputs((3, 17), 40, 12, torch.float32, device)
        with ck.use_backend("eager"):
            out = ck.linear_geglu(x, weight, bias, approximate)
        h, gate = functional.linear(x, weight, bias).chunk(2, dim=-1)
        assert torch.equal(out, h * functional.gelu(gate, approximate=approximate))

    def test_eager_autocast_returns_x_dtype(self, seed, cuda_available):
        """Under autocast the eager matmuls run in the autocast dtype; the results still come
        back in x's dtype, as documented and as the fake implementations promise."""
        if not cuda_available:
            pytest.skip("autocast check is done on GPU")
        _require("linear_geglu", "eager", "cuda")
        _require("linear_swiglu", "eager", "cuda")
        x, weight, bias = _geglu_inputs((3, 17), 64, 32, torch.float32, "cuda")
        xs, w1, w3, b1, b3 = _swiglu_inputs((3, 17), 64, 32, torch.float32, "cuda", bias=True)
        with ck.use_backend("eager"), torch.autocast("cuda", dtype=torch.bfloat16):
            geglu = ck.linear_geglu(x, weight, bias)
            swiglu = ck.linear_swiglu(xs, w1, w3, b1, b3)
        assert geglu.dtype == torch.float32
        assert swiglu.dtype == torch.float32
        bf = torch.bfloat16
        h, gate = functional.linear(x.to(bf), weight.to(bf), bias.to(bf)).chunk(2, dim=-1)
        geglu_ref = (h * functional.gelu(gate)).float()
        swiglu_ref = (functional.silu(functional.linear(xs.to(bf), w1.to(bf), b1.to(bf)))
                      * functional.linear(xs.to(bf), w3.to(bf), b3.to(bf))).float()
        rtol, atol = _tol(bf)
        assert_values_close(geglu, geglu_ref, rtol=rtol, atol=atol, name="linear_geglu[eager/autocast]")
        assert_values_close(swiglu, swiglu_ref, rtol=rtol, atol=atol, name="linear_swiglu[eager/autocast]")

    def test_eager_cpu_matches_torch(self, seed):
        """CPU dispatch (no GPU backend involved) is the unfused PyTorch ops."""
        x, weight, bias = _geglu_inputs((3, 17), 40, 12, torch.float32, "cpu")
        out = ck.linear_geglu(x, weight, bias)
        h, gate = functional.linear(x, weight, bias).chunk(2, dim=-1)
        assert torch.equal(out, h * functional.gelu(gate))

    def test_odd_packed_rows_rejected(self, seed):
        """A packed weight with an odd row count has no [h | gate] split; no backend
        takes it (the fake impl's N = rows // 2 would not match a chunked result)."""
        x = torch.randn(3, 40)
        weight = torch.randn(13, 40)
        with pytest.raises(ck.NoCapableBackendError):
            ck.linear_geglu(x, weight)

    def test_public_api(self):
        assert "linear_geglu" in ck.__all__


# ---------------------------------------------------------------------------
# linear_swiglu
# ---------------------------------------------------------------------------


class TestLinearSwiglu:
    @pytest.mark.parametrize("backend", ["triton", "eager"])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("shape", _SERVED)
    @pytest.mark.parametrize("has_bias", [True, False])
    def test_forward(self, backend, dtype, shape, has_bias, seed, cuda_available):
        device = "cuda" if cuda_available else "cpu"
        if device == "cpu":
            pytest.skip("fp16/bf16 GEMM reference is checked on GPU")
        _require("linear_swiglu", backend, device)

        lead, k, n = shape
        x, w1, w3, b1, b3 = _swiglu_inputs(lead, k, n, dtype, device, bias=has_bias)
        kwargs = _swiglu_kwargs(x, w1, w3, b1, b3)
        if backend != "eager":
            _require_served(backend, "linear_swiglu", kwargs)

        with ck.use_backend(backend):
            out = ck.linear_swiglu(x, w1, w3, b1, b3)
        ref = _ref_swiglu(x, w1, w3, b1, b3)

        assert out.shape == (*lead, n)
        assert out.dtype == dtype
        assert out.is_contiguous()
        rtol, atol = _tol(dtype)
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name=f"linear_swiglu[{backend}/{dtype}/{shape}/bias={has_bias}]")

    def test_zimage_shape(self, seed, cuda_available):
        """Z-Image's FFN (bf16, separate w1 / w3, no bias): triton vs eager vs fp32."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_swiglu", "triton", device)
        _require("linear_swiglu", "eager", device)

        lead, k, n = _ZIMAGE_SWIGLU
        x, w1, w3, _, _ = _swiglu_inputs(lead, k, n, torch.bfloat16, device)
        _require_served("triton", "linear_swiglu", _swiglu_kwargs(x, w1, w3))
        with ck.use_backend("eager"):
            eager = ck.linear_swiglu(x, w1, w3)
        with ck.use_backend("triton"):
            out = ck.linear_swiglu(x, w1, w3)
        ref = _ref_swiglu(x, w1, w3)

        rtol, atol = _tol(torch.bfloat16)
        assert_values_close(out.float(), eager.float(), rtol=rtol, atol=atol,
                            name="linear_swiglu[triton vs eager/Z-Image]")
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name="linear_swiglu[triton vs fp32/Z-Image]")

    def test_one_bias(self, seed, cuda_available):
        """b1 and b3 are independent: only the up bias given."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_swiglu", "triton", device)

        x, w1, w3, _, b3 = _swiglu_inputs((300,), 256, 256, torch.float16, device, bias=True)
        _require_served("triton", "linear_swiglu", _swiglu_kwargs(x, w1, w3, None, b3))
        with ck.use_backend("triton"):
            out = ck.linear_swiglu(x, w1, w3, None, b3)
        rtol, atol = _tol(torch.float16)
        assert_values_close(out.float(), _ref_swiglu(x, w1, w3, None, b3).float(), rtol=rtol,
                            atol=atol, name="linear_swiglu[b3 only]")

    def test_packed_w13_views(self, seed, cuda_available):
        """w1 / w3 may be row slices of one packed [w1; w3] tensor (no copies needed)."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_swiglu", "triton", device)

        x, w1, w3, _, _ = _swiglu_inputs((300,), 256, 256, torch.bfloat16, device)
        w13 = torch.cat([w1, w3], dim=0)
        v1, v3 = w13[:256], w13[256:]
        _require_served("triton", "linear_swiglu", _swiglu_kwargs(x, v1, v3))
        with ck.use_backend("triton"):
            out = ck.linear_swiglu(x, v1, v3)
        rtol, atol = _tol(torch.bfloat16)
        assert_values_close(out.float(), _ref_swiglu(x, w1, w3).float(), rtol=rtol, atol=atol,
                            name="linear_swiglu[packed w13 views]")

    def test_non_contiguous_input(self, seed, cuda_available):
        """A transposed x still computes the right result on whichever backend runs."""
        device = "cuda" if cuda_available else "cpu"
        if not get_capable_backends("linear_swiglu", device):
            pytest.skip("no capable backend available")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        x, w1, w3, _, _ = _swiglu_inputs((512, 2), 256, 256, dtype, device)
        x = x.transpose(0, 1)  # (2, 512, 256), non-contiguous
        out = ck.linear_swiglu(x, w1, w3)
        ref = _ref_swiglu(x, w1, w3)

        rtol, atol = _tol(dtype)
        assert out.shape == (2, 512, 256)
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name="linear_swiglu[non-contiguous x]")

    @pytest.mark.parametrize(
        "case", ["n_not_multiple", "k_not_multiple", "few_rows", "float32", "w3_transposed"]
    )
    def test_unserved_calls_fall_back(self, case, seed, cuda_available):
        """Calls the triton kernel does not serve are rejected by its constraints and
        dispatch to eager, with the same result as the unfused ops."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_swiglu", "triton", device)

        dtype = torch.bfloat16
        lead, k, n = (300,), 256, 256
        if case == "n_not_multiple":
            n = 260
        elif case == "k_not_multiple":
            k = 200
        elif case == "few_rows":
            lead = (16,)
        elif case == "float32":
            dtype = torch.float32
        x, w1, w3, _, _ = _swiglu_inputs(lead, k, n, dtype, device)
        if case == "w3_transposed":
            w3 = w3.t().contiguous().t()  # same values, stride(1) != 1

        kwargs = _swiglu_kwargs(x, w1, w3)
        assert not ck.registry.validate_backend_for_call("triton", "linear_swiglu", kwargs).success

        with ck.use_backend("triton"):
            out = ck.linear_swiglu(x, w1, w3)
        ref = functional.silu(functional.linear(x, w1)) * functional.linear(x, w3)

        rtol, atol = _tol(dtype)
        assert_values_close(out.float(), ref.float(), rtol=rtol, atol=atol,
                            name=f"linear_swiglu[fallback/{case}]")

    def test_eager_matches_torch(self, seed, cuda_available):
        """The eager backend is exactly the unfused PyTorch ops (fp32, any device)."""
        device = "cuda" if cuda_available else "cpu"
        _require("linear_swiglu", "eager", device)

        x, w1, w3, b1, b3 = _swiglu_inputs((3, 17), 40, 24, torch.float32, device, bias=True)
        with ck.use_backend("eager"):
            out = ck.linear_swiglu(x, w1, w3, b1, b3)
        ref = functional.silu(functional.linear(x, w1, b1)) * functional.linear(x, w3, b3)
        assert torch.equal(out, ref)

    def test_eager_cpu_matches_torch(self, seed):
        """CPU dispatch (no GPU backend involved) is the unfused PyTorch ops."""
        x, w1, w3, _, _ = _swiglu_inputs((3, 17), 40, 24, torch.float32, "cpu")
        out = ck.linear_swiglu(x, w1, w3)
        ref = functional.silu(functional.linear(x, w1)) * functional.linear(x, w3)
        assert torch.equal(out, ref)

    def test_mismatched_weights_rejected(self, seed):
        """w1 and w3 of different shapes are not a SwiGLU pair; no backend takes them
        (eager would broadcast a one-row gate, which the fake impl does not model)."""
        x = torch.randn(3, 40)
        with pytest.raises(ck.NoCapableBackendError):
            ck.linear_swiglu(x, torch.randn(24, 40), torch.randn(1, 40))

    def test_public_api(self):
        assert "linear_swiglu" in ck.__all__


# ---------------------------------------------------------------------------
# Autotune configs whose tile width BN does not divide N
# ---------------------------------------------------------------------------

# (forced config, N): a served N (multiple of 64) that is not a multiple of the
# config's BN, so the last N tile is partial.
_PARTIAL_N_TILE = [
    ({"block_m": 64, "block_n": 128, "block_k": 32, "group_size_m": 8}, 4, 192),
    ({"block_m": 64, "block_n": 256, "block_k": 32, "group_size_m": 8}, 8, 384),
]


class TestPartialNTile:
    @pytest.mark.parametrize("op", ["geglu", "swiglu"])
    @pytest.mark.parametrize("case", _PARTIAL_N_TILE)
    def test_forced_config_vs_eager(self, op, case, seed, cuda_available):
        """The kernel must cover every output column for any config the autotuner
        may pick, not only for configs whose BN divides N."""
        device = "cuda" if cuda_available else "cpu"
        _require(f"linear_{op}", "triton", device)
        _require(f"linear_{op}", "eager", device)
        import triton

        from comfy_kitchen.backends.triton import linear_act

        kwargs, num_warps, n = case
        lead, k, dtype = (300,), 256, torch.float16
        if op == "geglu":
            x, weight, bias = _geglu_inputs(lead, k, n, dtype, device)
            args = (x, weight, bias)
            _require_served("triton", "linear_geglu", _geglu_kwargs(x, weight, bias))
        else:
            x, w1, w3, b1, b3 = _swiglu_inputs(lead, k, n, dtype, device, bias=True)
            args = (x, w1, w3, b1, b3)
            _require_served("triton", "linear_swiglu", _swiglu_kwargs(x, w1, w3, b1, b3))
        fn = getattr(ck, f"linear_{op}")
        with ck.use_backend("eager"):
            eager = fn(*args)

        tuner = getattr(linear_act, f"_linear_{op}_kernel")
        saved = tuner.configs, tuner.cache
        tuner.configs = [triton.Config(kwargs, num_warps=num_warps, num_stages=1)]
        tuner.cache = {}
        try:
            # Hand the output allocation a NaN-filled block, so columns the
            # kernel never writes cannot pass by matching stale memory.
            torch.full((x.shape[0], n), float("nan"), dtype=dtype, device=device)
            with ck.use_backend("triton"):
                out = fn(*args)
            torch.cuda.synchronize()
        finally:
            tuner.configs, tuner.cache = saved

        rtol, atol = _tol(dtype)
        assert_values_close(out.float(), eager.float(), rtol=rtol, atol=atol,
                            name=f"linear_{op}[BN {kwargs['block_n']} / N {n} vs eager]")


# ---------------------------------------------------------------------------
# Autotune timer
# ---------------------------------------------------------------------------


def _linear_act():
    pytest.importorskip("triton")
    from comfy_kitchen.backends.triton import linear_act

    return linear_act


class TestAutotuneTimer:
    def test_autotuners_use_warm_timer(self):
        """Both autotuners time with _bench_warm where Triton accepts a do_bench."""
        la = _linear_act()
        import inspect

        import triton

        if "do_bench" not in inspect.signature(triton.autotune).parameters:
            pytest.skip("triton.autotune has no do_bench (Triton < 3.2)")
        for tuner in (la._linear_geglu_kernel, la._linear_swiglu_kernel):
            assert tuner.do_bench is la._bench_warm

    def test_warm_timer_quantiles(self, seed, cuda_available):
        """The timer returns one time (ms) per requested quantile, in order."""
        if not cuda_available:
            pytest.skip("needs a GPU")
        la = _linear_act()
        a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
        q50, q20, q80 = la._bench_warm(lambda: a @ a, quantiles=(0.5, 0.2, 0.8), warmup=1, rep=5)
        assert 0 < q20 <= q50 <= q80
