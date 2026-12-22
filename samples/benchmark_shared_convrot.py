# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare CUDA ConvRot projections with identical inputs and quantized weights."""
import argparse
import json
import statistics
import time

import torch

from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    t = time.perf_counter()
    begin.record()
    result = fn()
    end.record()
    end.synchronize()
    wall = (time.perf_counter() - t) * 1000
    if result is NotImplemented:
        raise RuntimeError("shared ConvRot did not dispatch")
    return result, {"wall_ms": wall, "event_ms": begin.elapsed_time(end),
                    "peak_delta": torch.cuda.max_memory_allocated() - initial,
                    "peak_reserved": torch.cuda.max_memory_reserved()}


def run(rows, outputs, dtype, repeats):
    x = torch.randn(1, rows, 6144, dtype=dtype, device="cuda")
    weights = tuple(QuantizedTensor.from_float(
        torch.randn(n, 6144, device=x.device, dtype=dtype),
        "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256,
    ) for n in outputs)
    arms = {
        "separate": lambda: tuple(torch.nn.functional.linear(x, w) for w in weights),
        "shared": lambda: TensorWiseINT8Layout.linear_shared_input(x, weights),
    }
    reference, first = measure(arms["separate"])
    candidate, other = measure(arms["shared"])
    if not all(torch.equal(a, b) for a, b in zip(reference, candidate, strict=True)):
        raise RuntimeError("shared path changed the projection output")
    del reference, candidate
    samples = {arm: [] for arm in arms}
    for r in range(repeats + 2):
        for arm in (list(arms) if r % 2 == 0 else list(reversed(arms))):
            result, sample = measure(arms[arm])
            del result
            if r >= 2:
                samples[arm].append(sample)
    return {"rows": rows, "outputs": outputs, "dtype": str(dtype), "equal": True,
            "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "first": {"separate": first, "shared": other}, "samples": samples,
            "median_ms": {arm: statistics.median(v["wall_ms"] for v in group)
                          for arm, group in samples.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[74224])
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.rows) <= 2 or args.repeats <= 0 or not torch.cuda.is_available():
        parser.error("requires CUDA, >2 rows and positive repeats")
    torch.manual_seed(754)
    with torch.inference_mode():
        for rows in args.rows:
            for outputs in ((6144, 1536, 1536, 6144), (16384, 16384)):
                print(json.dumps(run(rows, outputs, getattr(torch, args.dtype), args.repeats),
                                 allow_nan=False), flush=True)
