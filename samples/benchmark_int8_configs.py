# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweep bias-free fused INT8 GEMM configurations on Krea 2 projection shapes.

This isolates the GEMM and its existing fused dequantization epilogue.
It does not measure activation quantization, a full model, or image quality.
"""
import argparse
import json
import random
import statistics

import torch

from comfy_kitchen.backends import cuda as backend

# Image rows plus conditioning/reference rows. Override for a different prompt.
ROWS = (8049, 24330, 74289)
# name, output width, input width, occurrences per native block
GEOMETRIES = (
    ("q_gate_out", 6144, 6144, 3),
    ("kv", 1536, 6144, 2),
    ("mlp_gate_up", 16384, 6144, 2),
    ("mlp_down", 6144, 16384, 1),
)
CONFIGS = tuple(range(14))


def median_ms(samples):
    return statistics.median(samples)


def sweep(m, n, k, dtype, code, repeats, scrub, seed):
    c, wrap = backend._C, backend._wrap_for_dlpack
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    order = random.Random(seed)
    a = torch.randint(-127, 128, (m, k), device=device, dtype=torch.int8, generator=rng)
    b = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8, generator=rng)
    xs = torch.rand((m, 1), device=device, dtype=torch.float32, generator=rng) * 0.01 + 0.001
    ws = torch.rand(n, device=device, dtype=torch.float32, generator=rng) * 0.01 + 0.001
    ref = torch.empty((m, n), device=device, dtype=dtype)
    out = torch.empty_like(ref)
    empty = backend._empty_cuda_tensor(device, dtype)
    ptr = stream.cuda_stream

    def launch(config, dst=out):
        # DLPack capsules are single-use; export fresh capsules per invocation.
        aw, bw, xw, ww = map(wrap, (a, b, xs, ws))
        if config == "auto":
            return c.cutlass_int8_dequant(aw, bw, xw, ww, wrap(empty), wrap(dst), code, ptr)
        return c.cutlass_int8_dequant_config(aw, bw, xw, ww, wrap(dst), code, config, ptr)

    if not launch("auto", ref):
        raise RuntimeError(f"automatic CUTLASS route rejected {(m, n, k)}")
    stream.synchronize()
    # Check a small independently computed sample using exact integer accumulation.
    ri = torch.linspace(0, m - 1, min(m, 8), device=device).long()
    ci = torch.linspace(0, n - 1, min(n, 16), device=device).long()
    expected = ((a[ri].cpu().to(torch.int64) @ b[ci].cpu().to(torch.int64).T).float()
                * xs[ri].cpu() * ws[ci].cpu()).to(dtype)
    torch.testing.assert_close(ref[ri[:, None], ci].cpu(), expected, rtol=0, atol=0)
    accepted = ["auto"]
    rejected = []
    unequal = []
    for cfg in CONFIGS:
        if not launch(cfg):
            stream.synchronize()
            rejected.append(cfg)
            continue
        if not torch.equal(ref, out):
            unequal.append(cfg)
            continue
        accepted.append(cfg)
    if len(accepted) == 1:
        raise RuntimeError(
            f"No explicit config matched automatic dispatch for {(m, n, k)}; "
            f"rejected={rejected}, unequal={unequal}. Check the installed CUDA build."
        )
    # No timing of incorrect or unsupported candidates.
    del ref
    samples = {str(cfg): [] for cfg in accepted}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for iteration in range(repeats + 1):
        configs = accepted.copy()
        order.shuffle(configs)
        for cfg in configs:
            if scrub is not None:
                # Not part of timing. Perturbs cache residency, not a hardware cache flush.
                scrub.add_(1)
            begin.record(stream)
            ok = launch(cfg)
            end.record(stream)
            end.synchronize()
            if not ok:
                raise RuntimeError(f"previously accepted config {cfg} failed for {(m, n, k)}")
            if iteration:
                samples[str(cfg)].append(begin.elapsed_time(end))
    medians = {cfg: median_ms(values) for cfg, values in samples.items()}
    ranked = sorted(medians, key=medians.get)
    return {
        "m": m, "n": n, "k": k, "dtype": str(dtype),
        "heuristic_config": c.cutlass_int8_selected_config(m, n, k),
        "rejected": rejected, "unequal": unequal, "sample_reference_equal": True,
        "samples_ms": samples, "median_ms": medians, "ranking": ranked,
        "best_over_auto": medians["auto"] / medians[ranked[0]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=ROWS)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--cache-scrub-mib", type=int, default=256,
                        help="Cache-perturbation buffer before each sample; 0 disables it")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if min(args.rows) <= 2 or args.repeats < 3 or args.cache_scrub_mib < 0:
        parser.error("requires rows > 2, at least three repeats and nonnegative cache buffer")
    if not torch.cuda.is_available():
        parser.error("requires CUDA")
    if any(m * 16384 >= 2**31 for m in args.rows):
        parser.error("row count exceeds supported output indexing")
    dtype = getattr(torch, args.dtype)
    code = 1 if dtype == torch.float16 else 2
    with torch.cuda.device(args.device), torch.inference_mode():
        if torch.cuda.get_device_capability()[0] < 8:
            parser.error("requires SM80 or later")
        c = backend._C
        if c is None or not hasattr(c, "cutlass_int8_dequant_config"):
            parser.error("requires the CUDA backend with CUTLASS config support")
        scrub = (torch.zeros(args.cache_scrub_mib * 2**20, device="cuda", dtype=torch.uint8)
                 if args.cache_scrub_mib else None)
        props = torch.cuda.get_device_properties(args.device)
        print(json.dumps({"type": "metadata", "device": props.name,
                          "capability": [props.major, props.minor],
                          "sm_count": props.multi_processor_count,
                          "torch": torch.__version__, "cuda": torch.version.cuda,
                          "cache_scrub_mib": args.cache_scrub_mib,
                          "repeats": args.repeats, "dtype": args.dtype}), flush=True)
        for m in args.rows:
            for i, (name, n, k, count) in enumerate(GEOMETRIES):
                result = sweep(m, n, k, dtype, code, args.repeats, scrub, 754 + i)
                result.update(type="gemm", geometry=name, per_block=count)
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
