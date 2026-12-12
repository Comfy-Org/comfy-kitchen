"""Measure grouped Spark output/LSE and partition recombination on CUDA."""
import argparse
import json
import statistics
import time

import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda


def measure(run, repeats, device):
    counts = ck.spark_basis_stats()
    torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    run()
    torch.cuda.synchronize(device)
    first_call = 1000 * (time.perf_counter() - start_time)
    for _ in range(2):
        run()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_bytes = torch.cuda.memory_allocated(device)
    wall_ms = []
    device_ms = []
    submission_ms = []
    result = None
    for _ in range(repeats):
        del result
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start_time = time.perf_counter()
        begin.record()
        result = run()
        submission_ms.append(1000 * (time.perf_counter() - start_time))
        end.record()
        end.synchronize()
        wall_ms.append(1000 * (time.perf_counter() - start_time))
        device_ms.append(begin.elapsed_time(end))
    after = ck.spark_basis_stats()
    return result, {
        "first_call_ms": first_call,
        "submission_ms": submission_ms,
        "solver_requested": counts["requested"],
        "batched_solves": after["batched"] - counts["batched"],
        "solver_fallbacks": after["fallback"] - counts["fallback"],
        "wall_ms_median": statistics.median(wall_ms),
        "wall_ms_samples": wall_ms,
        "device_timeline_ms_median": statistics.median(device_ms),
        "peak_allocated_above_inputs_bytes": torch.cuda.max_memory_allocated(device) - start_bytes,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def dense(q, k, v, scale):
    scores = q @ k.transpose(-1, -2) * scale
    return scores.softmax(-1) @ v, scores.logsumexp(-1)


def distribution(x):
    levels = torch.tensor([0.0, 0.5, 0.95, 0.99, 1.0], dtype=x.dtype, device=x.device)
    return dict(zip(("min", "p50", "p95", "p99", "max"), x.flatten().quantile(levels).tolist(), strict=True))


def relative_rms(value, ref):
    return float((value - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30))


def assess(result, ref, text, reference, group):
    image, log_i = result
    expected_image, expected_log_i = ref
    text_out, log_t = text
    ref_out, log_r = reference
    log_gain = -1.0498221244986778  # log(0.35)
    p = (log_t + log_gain - log_i).sigmoid()
    p_ref = (log_t + log_gain - expected_log_i).sigmoid()
    r = (log_r + log_gain - log_i).sigmoid()
    r_ref = (log_r + log_gain - expected_log_i).sigmoid()
    # Simplified continuous competition at anchor 1 with content disabled.
    # This kernel benchmark does not execute selective value reweighting or ASAG bounds.
    correction = (p - r)[..., None] * (text_out - image)
    correction_ref = (p_ref - r_ref)[..., None] * (text_out - expected_image)
    gained_group = 2 * group / (1 + group)
    return {
        "image_output_relative_rms": relative_rms(image, expected_image),
        "image_lse_abs_error_nats": distribution((log_i - expected_log_i).abs()),
        "image_lse_signed_error_nats": {**distribution(log_i - expected_log_i),
                                        "mean": float((log_i - expected_log_i).mean())},
        "absolute_text_mass_error": distribution((p - p_ref).abs()),
        "signed_text_mass_error": distribution(p - p_ref),
        "absolute_guided_group_mass_error": distribution(((p - p_ref) * gained_group).abs()),
        "joint_output_relative_rms": relative_rms(torch.lerp(image, text_out, p[..., None]),
                                                  torch.lerp(expected_image, text_out, p_ref[..., None])),
        "correction_relative_rms": relative_rms(correction, correction_ref),
        "correction_cosine": distribution(torch.nn.functional.cosine_similarity(correction, correction_ref, dim=-1)),
        "correction_norm_ratio": distribution(correction.norm(dim=-1) / correction_ref.norm(dim=-1).clamp_min(1e-30)),
        "reference_image_result_relative_rms": relative_rms(torch.lerp(image, ref_out, r[..., None]),
                                                            torch.lerp(expected_image, ref_out, r_ref[..., None])),
    }


def run_size(tokens, args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)

    def inputs(length):
        return tuple(torch.randn((1, length, args.heads, args.width), dtype=dtype,
                                 device=device, generator=gen) for _ in range(3))

    q, k, v = inputs(tokens)
    heads_first = tuple(t.transpose(1, 2) for t in (q, k, v))
    scale = args.width ** -0.5

    def spark():
        return ck.spark_attention_with_lse(q, k, v, topk_ratio=args.keep)

    ((image, lse), spark_stats) = measure(spark, args.repeats, device)
    rows = torch.linspace(0, tokens - 1, min(args.query_samples, tokens), device=device).long()
    sparse = (image.transpose(1, 2).index_select(2, rows).double(), lse.index_select(2, rows).double())
    del image, lse
    plain, plain_stats = measure(lambda: cuda.sol_attn(q, k, v, key_order_from=0, topk_ratio=args.keep),
                                 args.repeats, device)
    plain_sample = plain.transpose(1, 2).index_select(2, rows)
    spark_stats["output_relative_rms_vs_plain_spark"] = relative_rms(plain_sample, sparse[0])
    del plain, plain_sample
    image, int8_stats = measure(lambda: ck.int8_attention(*heads_first, scale=scale),
                                args.repeats, device)
    int8_sample = image.index_select(2, rows).double()
    del image
    sampled_q = heads_first[0].index_select(2, rows).double()
    expected = dense(sampled_q, heads_first[1].double(), heads_first[2].double(), scale)
    _, tk, tv = (t.transpose(1, 2).double() for t in inputs(128))
    _, rk, rv = (t.transpose(1, 2).double() for t in inputs(73))
    text = dense(sampled_q, tk, tv, scale)
    reference = dense(sampled_q, rk, rv, scale)
    _, log_group = dense(sampled_q, tk[:, :, :12], tv[:, :, :12], scale)
    group = (log_group - text[1]).exp()
    return {
        "image_tokens": tokens,
        "spark": {**spark_stats, **assess(sparse, expected, text, reference, group)},
        "plain_spark": plain_stats,
        "dense_int8": {**int8_stats, "image_output_relative_rms": relative_rms(int8_sample, expected[0])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[7744, 24025, 73984])
    parser.add_argument("--keep", type=float, default=0.2)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--query-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=754)
    args = parser.parse_args()
    if min(*args.tokens, args.heads, args.width, args.repeats, args.query_samples) <= 0 or not 0 < args.keep < 1:
        parser.error("dimensions, sample and repeat counts must be positive, and keep must be in (0, 1)")
    device = torch.device("cuda")
    if not ck.spark_attention_lse_is_available(device, args.width):
        parser.error("this device or Comfy Kitchen build lacks grouped Spark LSE")
    print(json.dumps({"device": torch.cuda.get_device_name(device), "torch": torch.__version__,
                      "fixture": "seeded synthetic Q/K/V with sampled FP64 queries",
                      "settings": vars(args)}, sort_keys=True), flush=True)
    with torch.inference_mode():
        for tokens in args.tokens:
            print(json.dumps(run_size(tokens, args, device), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
