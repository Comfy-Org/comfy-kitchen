# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row offsets that cross 2^31 in the RDNA2 VALU GEMM.

The gfx10 kernels index A and C with ``row * K`` and ``row * ldc``.  A 32-bit
product overflows on the H3 shapes whose activation or output exceeds 2 GiB, and
the overflow lands on the last rows, so the shapes here are chosen to put the
boundary inside the operand and compare the rows around it (and the last row)
against a float reference.  Requires gfx103x, whose kernels these are.
"""

import pytest
import torch

from comfy_kitchen.backends import hip

pytestmark = pytest.mark.slow


def _int8_gemm_checked(m, n, k, rows):
    a = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 127, (n, k), dtype=torch.int8, device="cuda")
    c = torch.empty((m, n), dtype=torch.float16, device="cuda")
    scale = 0.01
    sa = torch.full((m,), scale, dtype=torch.float32, device="cuda")
    sb = torch.ones(1, dtype=torch.float32, device="cuda")

    hip._C.int8_gemm(
        hip._dl(a), hip._dl(b), hip._dl(c), hip._dl(sa), hip._dl(sb),
        0, None, m, n, k, 1, hip._stream(a),
    )
    torch.cuda.synchronize()

    idx = torch.tensor(rows, dtype=torch.long)
    ref = (a[idx].float() @ b.float().t()) * scale
    got = c[idx].float()
    assert torch.isfinite(got).all()
    # fp16 output over hundreds of thousands of products, and an overflowed
    # offset reads whole unrelated rows, not a rounding difference.
    rel = (got - ref).abs().max().item() / ref.abs().max().item()
    assert rel < 2e-3, f"rows {rows}: rel={rel:.3e}"
    del a, b, c, sa, sb, ref, got
    torch.cuda.empty_cache()


def test_a_row_offset_crosses_int32():
    if not getattr(torch.version, "hip", None) or not hip.has_valu_gemm():
        pytest.skip("requires the RDNA2 VALU int8 GEMM")
    if torch.cuda.mem_get_info()[0] < 5 * 2**30:
        pytest.skip("needs 2 GiB for the activation")

    k = 131200  # 1025 * 128, so m*k > 2^31 at m = 16384
    m = 16384
    boundary = 2**31 // k
    _int8_gemm_checked(m, 8, k, [0, 1, boundary - 1, boundary, boundary + 1,
                                 m - 2, m - 1])


def test_c_row_offset_crosses_int32():
    if not getattr(torch.version, "hip", None) or not hip.has_valu_gemm():
        pytest.skip("requires the RDNA2 VALU int8 GEMM")
    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("needs 4 GiB for the output")

    n = 4096  # ldc == n, so m*n > 2^31 at m = 524800
    m = 524800
    boundary = 2**31 // n
    _int8_gemm_checked(m, n, 128, [0, 1, boundary - 1, boundary, boundary + 1,
                                   m - 2, m - 1])
