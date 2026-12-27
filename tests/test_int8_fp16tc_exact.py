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


def _rows_int8(n: int, k: int, seed: int, device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, k, generator=g) * torch.exp(0.5 * torch.randn(n, k, generator=g))
    q = torch.round(x / (x.abs().amax(dim=1, keepdim=True) / 127.0)).clamp_(-128, 127)
    return q.to(torch.int8).to(device)


def _slice_bound_holds(weight: torch.Tensor, plan: tuple[int, ...]) -> bool:
    absw = weight.to(torch.int32).abs()
    return all(
        128 * int(absw[:, k0:k1].sum(dim=1).amax()) <= LIMIT
        for k0, k1 in itertools.pairwise(plan)
    )


class TestSplitPlan:
    def test_narrow_weight_is_one_gemm(self):
        w = torch.full((4, 1024), -128, dtype=torch.int8)
        assert quant._fp16tc_split_plan(w) == (0, 1024)

    def test_typical_weight_is_one_gemm(self):
        w = _rows_int8(64, 4096, seed=0)
        plan = quant._fp16tc_split_plan(w)
        assert plan == (0, 4096)
        assert _slice_bound_holds(w, plan)

    def test_extreme_weight_splits_until_exact(self):
        w = torch.full((2, 4096), -128, dtype=torch.int8)
        plan = quant._fp16tc_split_plan(w)
        assert plan == (0, 1024, 2048, 3072, 4096)
        assert _slice_bound_holds(w, plan)

    @pytest.mark.parametrize("k", [2048, 4096, 5000, 8192, 16384])
    def test_bound_holds_for_every_slice(self, k):
        w = _rows_int8(48, k, seed=k)
        w[0] = 127  # one saturated row forces the worst case
        plan = quant._fp16tc_split_plan(w)
        assert plan[0] == 0 and plan[-1] == k
        assert list(plan) == sorted(set(plan))
        assert _slice_bound_holds(w, plan)

    def test_plan_is_cached_per_tensor(self):
        w = _rows_int8(8, 2048, seed=3)
        assert quant._fp16tc_split_plan(w) is quant._fp16tc_split_plan(w)

    def test_not_used_off_volta(self):
        a = _rows_int8(4, 256, seed=1)
        w = _rows_int8(8, 256, seed=2)
        assert quant._int8_matmul_accumulate_fp16tc(a, w) is None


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
        got = quant._int8_matmul_accumulate_fp16tc(a, w)
        assert got is not None
        assert torch.equal(got.to(torch.int64), ref.to(torch.int64))

    @pytest.mark.parametrize("k", [4096, 16384])
    @pytest.mark.parametrize("a_val,w_val", [(127, 127), (-128, -128), (-128, 127)])
    def test_saturated_operands(self, k, a_val, w_val):
        a = torch.full((33, k), a_val, dtype=torch.int8, device="cuda")
        w = torch.full((65, k), w_val, dtype=torch.int8, device="cuda")
        got = quant._int8_matmul_accumulate_fp16tc(a, w)
        assert got is not None
        assert torch.equal(got.to(torch.int64), torch.full((33, 65), a_val * w_val * k, dtype=torch.int64, device="cuda"))

    def test_alternating_signs_near_the_limit(self):
        k = 16384
        a = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
        a[:, 1::2] = -128
        w = torch.full((32, k), 127, dtype=torch.int8, device="cuda")
        w[:, 2::3] = -128
        ref = a.cpu().to(torch.int64) @ w.cpu().to(torch.int64).T  # CUDA has no INT64 GEMM
        got = quant._int8_matmul_accumulate_fp16tc(a, w)
        assert got is not None
        assert torch.equal(got.cpu().to(torch.int64), ref)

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
        got = quant.int8_linear(x, w, scale, bias, out_dtype, convrot, 256)
        assert got.dtype == ref.dtype
        assert torch.equal(got, ref)

    def test_opt_out(self, monkeypatch):
        a = _rows_int8(32, 2048, seed=7, device="cuda")
        w = _rows_int8(64, 2048, seed=8, device="cuda")
        monkeypatch.setenv("COMFY_KITCHEN_INT8_FP16TC_EXACT", "0")
        assert quant._int8_matmul_accumulate_fp16tc(a, w) is None
