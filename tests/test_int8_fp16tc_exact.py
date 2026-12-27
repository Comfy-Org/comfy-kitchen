# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact INT8 GEMM on FP16 tensor cores (Volta / sm_70).

The split plan is pure tensor arithmetic and is tested on any device.  The
bit-exactness tests need a real sm_70 card and are skipped elsewhere.
"""

import itertools

import pytest
import torch

from comfy_kitchen.backends.eager import quantization as quant

LIMIT = 1 << 24


def _volta() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (7, 0)


def _half_norm_supported() -> bool:
    try:
        torch.linalg.vector_norm(torch.ones(1, 1, 16, dtype=torch.float16), ord=1, dim=2)
    except RuntimeError:
        return False
    return True


def _rows_int8(n: int, k: int, seed: int, device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, k, generator=g) * torch.exp(0.5 * torch.randn(n, k, generator=g))
    q = torch.round(x / (x.abs().amax(dim=1, keepdim=True) / 127.0)).clamp_(-128, 127)
    return q.to(torch.int8).to(device)


def _plan(weight: torch.Tensor) -> tuple[int, ...]:
    return quant._fp16tc_split_plan(weight.to(torch.float16).contiguous())


def _slice_bound_holds(weight: torch.Tensor, plan: tuple[int, ...]) -> bool:
    absw = weight.to(torch.int32).abs()
    return all(
        128 * int(absw[:, k0:k1].sum(dim=1).amax()) <= LIMIT
        for k0, k1 in itertools.pairwise(plan)
    )


@pytest.mark.skipif(not _half_norm_supported(), reason="needs FP16 reductions on the CPU")
class TestSplitPlan:
    def test_narrow_weight_is_one_gemm(self):
        w = torch.full((4, 1024), -128, dtype=torch.int8)
        assert _plan(w) == (0, 1024)

    def test_typical_weight_is_one_gemm(self):
        w = _rows_int8(64, 4096, seed=0)
        plan = _plan(w)
        assert plan == (0, 4096)
        assert _slice_bound_holds(w, plan)

    def test_extreme_weight_splits_until_exact(self):
        w = torch.full((2, 4096), -128, dtype=torch.int8)
        plan = _plan(w)
        assert plan == (0, 1024, 2048, 3072, 4096)
        assert _slice_bound_holds(w, plan)

    def test_one_heavy_row_is_enough_to_split(self):
        w = _rows_int8(64, 4096, seed=4)
        w[17] = 127
        assert _plan(w) == (0, 1024, 2048, 3072, 4096)

    @pytest.mark.parametrize("k", [1025, 2048, 4096, 5000, 8192, 16384])
    def test_bound_holds_for_every_slice(self, k):
        w = _rows_int8(48, k, seed=k)
        w[0] = 127  # one saturated row forces the worst case
        plan = _plan(w)
        assert plan[0] == 0 and plan[-1] == k
        assert list(plan) == sorted(set(plan))
        assert _slice_bound_holds(w, plan)

    @pytest.mark.parametrize("k", [3000, 5000, 8192, 16384])
    def test_typical_wide_weight_keeps_the_bound(self, k):
        w = _rows_int8(48, k, seed=k + 1)
        plan = _plan(w)
        assert plan[0] == 0 and plan[-1] == k
        assert _slice_bound_holds(w, plan)

    def test_plan_follows_an_in_place_update(self):
        w = _rows_int8(8, 4096, seed=3)
        assert _plan(w) == (0, 4096)
        w.fill_(-128)  # same tensor object, new values
        assert _plan(w) == (0, 1024, 2048, 3072, 4096)

    def test_not_used_off_volta(self):
        a = _rows_int8(4, 256, seed=1)
        w = _rows_int8(8, 256, seed=2)
        assert quant._int8_matmul_accumulate_fp16tc(a, w) is None


def _fp16tc(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """The FP16 tensor-core result for a weight buffer that has been seen before."""
    quant._int8_matmul_accumulate_fp16tc(a, w)  # a new buffer is only registered
    return quant._int8_matmul_accumulate_fp16tc(a, w)


def _same_accumulators(got: torch.Tensor, ref: torch.Tensor) -> bool:
    if got.dtype == torch.int32:
        return torch.equal(got, ref)
    return torch.equal(got, ref.float())  # FP32 results stand for ``ref.float()``


@pytest.mark.skipif(not _volta(), reason="needs an sm_70 (Volta) CUDA device")
class TestExactOnVolta:
    @pytest.mark.parametrize(
        "m,k,n",
        [(1, 256, 1), (17, 2048, 2048), (51, 2048, 8192), (126, 8192, 2048), (588, 4096, 4096), (1024, 4096, 16384), (333, 16384, 4096), (40, 5000, 77)],
    )
    def test_matches_integer_gemm(self, m, k, n):
        a = _rows_int8(m, k, seed=m + k, device="cuda")
        w = _rows_int8(n, k, seed=n + k + 1, device="cuda")
        ref = quant._int8_matmul_accumulate(a, w.T.contiguous())
        got = _fp16tc(a, w)
        assert got is not None
        assert torch.equal(got.to(torch.int64), ref.to(torch.int64))

    @pytest.mark.parametrize("k", [4096, 16384])
    @pytest.mark.parametrize("a_val,w_val", [(127, 127), (-128, -128), (-128, 127)])
    def test_saturated_operands(self, k, a_val, w_val):
        a = torch.full((33, k), a_val, dtype=torch.int8, device="cuda")
        w = torch.full((65, k), w_val, dtype=torch.int8, device="cuda")
        got = _fp16tc(a, w)
        assert got is not None and got.dtype == torch.int32
        assert torch.equal(got.to(torch.int64), torch.full((33, 65), a_val * w_val * k, dtype=torch.int64, device="cuda"))

    def test_alternating_signs_near_the_limit(self):
        k = 16384
        a = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
        a[:, 1::2] = -128
        w = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
        w[:, 2::3] = -128
        ref = a.cpu().to(torch.int64) @ w.cpu().to(torch.int64).T  # CUDA has no INT64 GEMM
        got = _fp16tc(a, w)
        assert got is not None
        assert torch.equal(got.cpu().to(torch.int64), ref)

    def test_two_slices_round_like_the_integer_accumulators(self):
        # Each 2048-column slice sums to less than 2^24 and is exact; the total
        # is an odd integer above 2^24, which FP32 cannot hold.
        k = 4096
        a = torch.full((8, k), 127, dtype=torch.int8, device="cuda")
        a[:, 0] = 126
        w = torch.full((16, k), 63, dtype=torch.int8, device="cuda")
        assert _plan(w) == (0, 2048, 4096)
        ref = quant._int8_matmul_accumulate(a, w.T.contiguous())
        assert int(ref[0, 0]) == 127 * 63 * k - 63 and int(ref[0, 0]) % 2 == 1
        got = _fp16tc(a, w)
        assert got is not None and got.dtype == torch.float32
        assert torch.equal(got, ref.float())

    def test_new_weight_buffer_is_planned_on_its_second_call(self):
        a = _rows_int8(32, 4096, seed=30, device="cuda")
        w = _rows_int8(64, 4096, seed=31, device="cuda")
        assert quant._int8_matmul_accumulate_fp16tc(a, w) is None
        got = quant._int8_matmul_accumulate_fp16tc(a, w)
        assert got is not None
        assert _same_accumulators(got, quant._int8_matmul_accumulate(a, w.T.contiguous()))

    def test_narrow_weight_needs_no_plan(self):
        a = _rows_int8(32, 1024, seed=32, device="cuda")
        w = _rows_int8(64, 1024, seed=33, device="cuda")
        got = quant._int8_matmul_accumulate_fp16tc(a, w)
        assert got is not None
        assert _same_accumulators(got, quant._int8_matmul_accumulate(a, w.T.contiguous()))

    def test_weight_copied_for_each_call_is_never_planned(self, monkeypatch):
        calls = []
        plan = quant._fp16tc_split_plan
        monkeypatch.setattr(quant, "_fp16tc_split_plan", lambda w_16: calls.append(1) or plan(w_16))
        a = _rows_int8(48, 4096, seed=21, device="cuda")
        w = _rows_int8(96, 8192, seed=22, device="cuda")[:, ::2]  # non-contiguous view
        for _ in range(4):
            assert quant._int8_matmul_accumulate_fp16tc(a, w.contiguous()) is None
        assert not calls

    def test_tracked_in_place_update_drops_the_plan(self):
        k = 4096
        a = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
        a[:, 1::2] = -128
        w = _rows_int8(64, k, seed=9, device="cuda")
        assert _fp16tc(a, w) is not None
        w.fill_(127)  # same buffer; one GEMM is no longer exact for these values
        w[:, 2::3] = -128
        assert quant._int8_matmul_accumulate_fp16tc(a, w) is None
        ref = a.cpu().to(torch.int64) @ w.cpu().to(torch.int64).T
        got = quant._int8_matmul_accumulate_fp16tc(a, w)
        assert got is not None and got.dtype == torch.int32
        assert torch.equal(got.cpu().to(torch.int64), ref)

    def test_forget_plan_covers_untracked_in_place_update(self):
        k = 4096
        with torch.inference_mode():
            a = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
            w = _rows_int8(64, k, seed=10, device="cuda").clone()
            assert w.is_inference()
            assert _fp16tc(a, w) is not None
            w.fill_(-128)
            quant._fp16tc_forget_plan(w)
            assert quant._int8_matmul_accumulate_fp16tc(a, w) is None
            got = quant._int8_matmul_accumulate_fp16tc(a, w)
            assert got is not None and got.dtype == torch.int32
            assert torch.equal(got.to(torch.int64), torch.full((32, 64), -128 * 127 * k, dtype=torch.int64, device="cuda"))

    @pytest.mark.parametrize("keep_old_view", [False, True])
    def test_new_view_of_a_rewritten_buffer_starts_over(self, keep_old_view):
        # What a loader that owns the memory does: raw bytes go into the buffer,
        # then a new weight tensor is built on it.  No tensor sees the write.
        k = 4096
        with torch.inference_mode():
            a = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
            buffer = torch.zeros(64 * k, dtype=torch.uint8, device="cuda")
            old = buffer.view(torch.int8).view(64, k)
            assert _fp16tc(a, old) is not None
            buffer.fill_(128)  # -128 as INT8: one GEMM is no longer exact
            if not keep_old_view:
                del old
            new = buffer.view(torch.int8).view(64, k)
            assert quant._int8_matmul_accumulate_fp16tc(a, new) is None
            got = quant._int8_matmul_accumulate_fp16tc(a, new)
            assert got is not None and got.dtype == torch.int32
            assert torch.equal(got.to(torch.int64), torch.full((32, 64), -128 * 127 * k, dtype=torch.int64, device="cuda"))

    def test_reused_address_is_not_mistaken_for_the_old_weight(self):
        a = _rows_int8(32, 4096, seed=40, device="cuda")
        w = _rows_int8(64, 4096, seed=41, device="cuda")
        assert _fp16tc(a, w) is not None
        ptr = w.data_ptr()
        del w
        w2 = torch.full((64, 4096), 127, dtype=torch.int8, device="cuda")
        if w2.data_ptr() != ptr:
            pytest.skip("the allocator did not reuse the address")
        assert quant._int8_matmul_accumulate_fp16tc(a, w2) is None

    def test_runs_when_another_device_context_is_entered(self):
        a = _rows_int8(32, 4096, seed=23, device="cuda:0")
        w = _rows_int8(64, 4096, seed=24, device="cuda:0")
        with torch.cuda.device(torch.cuda.device_count() - 1):
            got = _fp16tc(a, w)
        assert got is not None
        assert _same_accumulators(got, quant._int8_matmul_accumulate(a, w.T.contiguous()))

    @pytest.mark.parametrize("convrot", [False, True])
    @pytest.mark.parametrize("out_dtype", [torch.float32, torch.float16])
    @pytest.mark.parametrize("per_row_scale", [False, True])
    def test_int8_linear_is_bit_identical(self, monkeypatch, convrot, out_dtype, per_row_scale):
        g = torch.Generator().manual_seed(11)
        k, n = 4096, 2048
        x = (torch.randn(2, 37, k, generator=g) * torch.exp(torch.randn(2, 37, k, generator=g))).to("cuda")
        w = _rows_int8(n, k, seed=5, device="cuda")
        scale = (torch.rand(n if per_row_scale else 1, generator=g) * 1e-2 + 1e-6).to("cuda")
        bias = torch.randn(n, generator=g).to("cuda")
        monkeypatch.setenv("COMFY_KITCHEN_INT8_FP16TC_EXACT", "0")
        ref = quant.int8_linear(x, w, scale, bias, out_dtype, convrot, 256)
        monkeypatch.setenv("COMFY_KITCHEN_INT8_FP16TC_EXACT", "1")
        used = []
        gemm = quant._fp16tc_gemm
        monkeypatch.setattr(quant, "_fp16tc_gemm", lambda *args: used.append(1) or gemm(*args))
        first = quant.int8_linear(x, w, scale, bias, out_dtype, convrot, 256)
        assert not used and torch.equal(first, ref)
        got = quant.int8_linear(x, w, scale, bias, out_dtype, convrot, 256)
        assert used
        assert got.dtype == ref.dtype
        assert torch.equal(got, ref)

    def test_cublas_error_falls_back_to_integer_gemm(self, monkeypatch):
        g = torch.Generator().manual_seed(12)
        x = torch.randn(3, 19, 4096, generator=g).to("cuda")
        w = _rows_int8(256, 4096, seed=6, device="cuda")
        scale = torch.full((1,), 1e-3, device="cuda")
        monkeypatch.setenv("COMFY_KITCHEN_INT8_FP16TC_EXACT", "0")
        ref = quant.int8_linear(x, w, scale, None, torch.float32, True, 256)
        monkeypatch.setenv("COMFY_KITCHEN_INT8_FP16TC_EXACT", "1")
        assert torch.equal(quant.int8_linear(x, w, scale, None, torch.float32, True, 256), ref)
        monkeypatch.setattr(quant, "_fp16tc_cublas", lambda *args: 13)  # CUBLAS_STATUS_EXECUTION_FAILED
        monkeypatch.setattr(quant, "_fp16tc_cublas_failed", False)
        with pytest.warns(RuntimeWarning, match="cublasGemmEx failed"):
            got = quant.int8_linear(x, w, scale, None, torch.float32, True, 256)
        assert torch.equal(got, ref)
        assert quant._load_cublas_gemmex() is None  # the path stays off afterwards

    def test_opt_out(self, monkeypatch):
        a = _rows_int8(32, 2048, seed=7, device="cuda")
        w = _rows_int8(64, 2048, seed=8, device="cuda")
        assert _fp16tc(a, w) is not None
        monkeypatch.setenv("COMFY_KITCHEN_INT8_FP16TC_EXACT", "0")
        assert quant._int8_matmul_accumulate_fp16tc(a, w) is None
