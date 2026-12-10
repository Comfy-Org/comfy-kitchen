import torch

from .allocation import set_allocation_context
from .backends import cuda as _cuda_backend

# Import backends to trigger auto-registration
from .backends import ascend as _ascend_backend  # noqa: F401
from .backends import eager as _eager_backend  # noqa: F401
from .backends import nvrtc as _nvrtc_backend  # noqa: F401
from .backends import tilelang as _tilelang_backend  # noqa: F401
from .backends import triton as _triton_backend  # noqa: F401
# The adapters API imports eager ops and tensor layouts, which need the CUDA module in place.
from . import adapters
from .backends.cuda import sol_attn_chunked  # chunked-producer form of sol_attn (HIP's below)
from .backends.cuda import memmove_ as _memmove_
from .backends.eager.quantization import DTYPE_TO_CODE
from .backends.eager.quantization import mm_int8 as _mm_int8
from .exceptions import (
    BackendError,
    BackendNotFoundError,
    BackendNotImplementedError,
    NoCapableBackendError,
)
from .flash_attention import flash_attention_decode
from .flash_attention import is_available as flash_attention_decode_is_available
from .flash_attention import flash_attention_decode_gqa, flash_attention_decode_gqa_is_available
from .flash_attention import flash_attention_decode_step_merge, flash_attention_decode_tree_merge
from .float_utils import from_blocked, swap_nibbles, to_blocked
from .gated_delta import deltanet_conv_step, gated_delta_decode_fused
from .gated_delta import is_available as gated_delta_decode_is_available
from .gated_delta import deferred_is_available as gated_delta_deferred_is_available
from .gated_delta import deferred_buffers as gated_delta_deferred_buffers
from .gated_delta import deltanet_conv_step_deferred, gated_delta_decode_deferred
from .gated_delta import CTL_INTS as gated_delta_ctl_ints  # noqa: N811
from .gated_delta import SLOT_MAX as gated_delta_slot_max  # noqa: N811
from .registry import registry
from .sage_attention import (
    PrequantizedInt8Attention,
    int8_attention,
    int8_attention_from_prequantized,
    prequantize_int8_attention,
)
from .sage_attention import is_available as int8_attention_is_available
from .tensor.convrot_w4a4 import (
    convrot_w4a4_linear,
    dequantize_convrot_w4a4_weight,
    quantize_convrot_w4a4_weight,
)
from .tensor.w4a8_int8 import (
    dequantize_w4a8_int8_weight,
    quantize_w4a8_int8_weight,
    w4a8_int8_linear,
)

# Loading the HIP extension also loads the ROCm runtime. Do that only under a
# ROCm PyTorch build so CUDA/CPU processes do not pay the import cost or acquire
# an unrelated GPU runtime merely because a combined wheel contains the module.
if getattr(torch.version, "hip", None):
    from .backends import hip as _hip_backend

    # The HIP backend registers only on a supported AMD device (RDNA2/3/3.5/4),
    # and advertises only the ops that device can run; prefer it where it registers.
    if registry.is_available("hip"):
        registry.set_priority(["hip", "cuda", "triton", "eager"])
        sol_attn_chunked = _hip_backend.sol_attn_chunked
        _memmove_ = _hip_backend.memmove_
else:
    registry.mark_unavailable("hip", "PyTorch ROCm/HIP runtime not available")

__all__ = [
    # Normalization
    "adaln",
    "rms_gated_residual",
    "fp16_conv3d",
    "group_norm_silu_pad3d",
    "group_norm_stats3d",
    "rms_adaln",
    # Attention
    "PrequantizedInt8Attention",
    "int8_attention",
    "int8_attention_from_prequantized",
    "int8_attention_is_available",
    "prequantize_int8_attention",
    "flash_attention_decode",
    "flash_attention_decode_gqa",
    "flash_attention_decode_gqa_is_available",
    "flash_attention_decode_step_merge",
    "flash_attention_decode_tree_merge",
    "gated_delta_decode_fused",
    "deltanet_conv_step",
    "gated_delta_decode_is_available",
    "gated_delta_deferred_is_available",
    "gated_delta_deferred_buffers",
    "deltanet_conv_step_deferred",
    "gated_delta_decode_deferred",
    "gated_delta_ctl_ints",
    "gated_delta_slot_max",
    "flash_attention_decode_is_available",
    "na2d",
    "na3d",
    "window_attention",
    "sol_attn",
    "sol_attn_chunked",
    "sol_attn_is_available",
    "vsa2_attn",
    "vsa2_attn_is_available",
    # Quantization / dequantization
    "quantize_per_tensor_fp8",
    "dequantize_per_tensor_fp8",
    "quantize_nvfp4",
    "dequantize_nvfp4",
    "quantize_mxfp8",
    "dequantize_mxfp8",
    "quantize_svdquant_w4a4",
    "quantize_convrot_w4a4_weight",
    "quantize_w4a8_int8_weight",
    "quantize_int8_rowwise",
    "quantize_int8_tensorwise",
    "dequantize_int8_simple",
    # Fused matmul
    "scaled_mm_nvfp4",
    "scaled_mm_mxfp8",
    "scaled_mm_svdquant_w4a4",
    "convrot_w4a4_linear",
    "dequantize_convrot_w4a4_weight",
    "dequantize_w4a8_int8_weight",
    "gemv_awq_w4a16",
    "fp16_linear",
    "int8_linear",
    "int8_linear_modulated",
    "int8_linear_rms_modulated",
    "w4a8_int8_linear",
    # Positional encoding
    "apply_rope",
    "apply_rope_",
    "apply_rope1",
    "apply_rope1_",
    "apply_rope_split_half",
    "apply_rope_split_half_",
    "apply_rope_split_half1",
    "apply_rope_split_half1_",
    "rms_rope",
    "rms_rope_",
    "rms_rope1",
    "rms_rope1_",
    "rms_rope_split_half",
    "rms_rope_split_half_",
    "rms_rope_split_half1",
    "rms_rope_split_half1_",
    # Geometry
    "delaunay3d",
    "mesh_bvh",
    "closest_point_on_mesh",
    "closest_hit_on_mesh",
    "connected_components",
    "edge_collapse_checks",
    "min_cut",
    # Weight adapters (LoRA, LoHa, LoKr, OFT, DoRA, IA3)
    "adapters",
    # Utilities
    "swap_nibbles",
    "to_blocked",
    "from_blocked",
    "set_allocation_context",
    "memmove",
    # Backend configuration
    "list_backends",
    "set_backend_priority",
    "enable_backend",
    "disable_backend",
    "stochastic_rounding_fp8",
    "use_backend",
    # Exceptions
    "BackendError",
    "BackendNotFoundError",
    "BackendNotImplementedError",
    "NoCapableBackendError",
]


# =============================================================================
# Public API Functions
# =============================================================================


def _call_backend(name: str, kwargs: dict):
    """Dispatch a thin public wrapper whose signature matches its backends."""
    impl = registry.get_implementation(name, kwargs=kwargs)
    return impl(**kwargs)


def sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tau: float = 1.0,
    scale: float | None = None,
    sink_blocks: list[int] | None = None,
    sink_q: list[int] | None = None,
    key_bias: torch.Tensor | None = None,
    topk_ratio: float = 0.0,
    tail: bool = True,
    block_len: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    token_aug: int = 0,
    q_offset: int = 0,
    key_order_from: int | None = None,
) -> torch.Tensor:
    """Sol-Attn training-free sparse attention (arXiv 2607.24027).

    Each 64-token query block attends a routed subset of key blocks exactly and
    covers the rest with one pooled term per block, so the full sequence still
    contributes to the softmax denominator. The win grows with sequence length;
    below roughly 12k tokens dense or a fused attention is usually faster.

    Args:
        q, k, v: ``(B, T, H, D)`` tensors of one dtype. k and v share a
            length ``Tk >= T``: they may carry keys the queries leave out,
            such as clean conditioning frames (see ``q_offset``). The fused
            backends take bfloat16 or float16 at the head_dims their kernels
            are built for (``sol_attn_is_available(device, head_dim)``).
        tau: Routing threshold in sigmas of the proxy row. Higher routes fewer
            blocks exactly: cheaper and less accurate.
        scale: Score scale; None means ``head_dim ** -0.5``.
        sink_blocks: ``[start, end)`` key blocks always attended exactly by every
            query -- conditioning rows, typically.
        sink_q: ``[start, end)`` query blocks that attend everything exactly.
        key_bias: Per-key additive logit bias in natural log, ``(Tk,)``,
            ``(B, Tk)`` or an SDPA-style ``(B|1, 1, 1, Tk)`` float or bool mask.
            Honoured by the exact branch only, so biased blocks must be
            covered by ``sink_blocks``.
        topk_ratio: > 0 selects SLA-style top-k instead of the tau threshold:
            keep this fraction of key blocks per query block (the selection the
            lightx2v SLA LoRAs were distilled against). tau is ignored then.
        tail: False drops the pooled term so the softmax runs over the routed
            blocks only (VSA / SLA fine stage).
        block_len: int32 ``(ceil(T/64),)`` live tokens at the front of each
            64-token block, for zero-padded tiles. Values are clamped to
            ``[1, rows in the block]``; dead rows are never keys and their
            output rows are unspecified.
        coarse_gate: ``(B, T, H, D)`` per-token gate for VSA's coarse branch:
            ``gate * softmax(q_mean k_mean^T * scale) v_mean`` is added per block.
        token_aug: 0, or a multiple of 64 up to 256: up to that many tokens per
            query block are routed individually, the highest-scoring ones outside
            the routed blocks, and attended exactly. The eager reference ignores
            it.
        q_offset: Index in the key sequence of q's first token, when k and v
            are longer than q: query ``i`` is key ``q_offset + i``, so the
            keys before it are a prefix (cover them with ``sink_blocks`` to
            keep them exact). It only places the band of always-exact key
            blocks around each query block. At most ``Tk - T``.
        key_order_from: Spark-Attn key grouping (arXiv 2611.24256): from this
            row on (a multiple of 64; earlier rows stay in place) each head's
            rows are regrouped so that every 64-token block holds similar keys,
            and the blocks a query block leaves out reach each of its rows as
            one weighted summary key per block. Pairs with ``topk_ratio``.
            ``sink_blocks`` and ``sink_q`` count blocks after the regrouping,
            so they hold their original rows only below this row. CUDA and HIP;
            needs k and v as long as q and no ``q_offset``, ``block_len``,
            ``key_bias``, ``coarse_gate`` or ``token_aug``.

    Returns:
        ``(B, T, H, D)`` attention output, one row per query.
    """
    return torch.ops.comfy_kitchen.sol_attn(
        q, k, v, tau, scale,
        [0, 0] if sink_blocks is None else list(sink_blocks),
        [0, 0] if sink_q is None else list(sink_q),
        key_bias,
        float(topk_ratio),
        bool(tail),
        block_len,
        coarse_gate,
        int(token_aug),
        int(q_offset),
        None if key_order_from is None else int(key_order_from),
    )


def vsa2_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor | None,
    thw: list[int],
    text_len: int,
    topk: int,
    scale: float | None = None,
    token_order: torch.Tensor | None = None,
) -> torch.Tensor:
    """VSA2 sparse attention (Zhang et al., ICML 2026) over a joint text and video sequence, as FastVideo runs it;
    backends/eager/vsa2_attn.py is the definition.

    Args:
        q, k, v: ``(B, T, H, 128)`` over the ``text_len + t * h * w`` tokens: the text, then the ``thw`` video
            latent in raster order, unless ``token_order`` says otherwise.
        gate: ``(B, T', H, 128)``, T' <= T, the coarse branch's gate (a layer's ``to_gate_compress``) for the
            first T' input rows. Only video rows take it; None drops the branch.
        thw: the latent's extent in tokens.
        topk: tiles a query tile keeps on average: per head the router's top ``N_v * topk`` tile pairs are
            attended exactly, plus every tile with itself.
        scale: score scale; None means ``head_dim ** -0.5``.
        token_order: int32 ``[T]`` permutation, the token each input row holds. The output keeps the input's rows.
    """
    return torch.ops.comfy_kitchen.vsa2_attn(q, k, v, gate, [int(x) for x in thw], int(text_len), int(topk), scale,
                                             token_order)


def memmove(dst: torch.Tensor, src: torch.Tensor):
    """Copy src's bytes into dst in place; the two ranges may overlap."""
    if dst.device.type == "cuda" and registry.is_available("hip" if torch.version.hip else "cuda"):
        return _memmove_(dst, src)
    dst.copy_(src.clone())


def sol_attn_is_available(device: torch.device | None = None, head_dim: int = 128) -> bool:
    """Whether the compiled Sol-Attn kernels can run on ``device`` at this head
    width: the CUDA backend on sm_80+ or the HIP backend on a GPU with matrix
    cores, at the widths it is built for (``SOL_ATTN_HEAD_DIMS`` of the backend).
    Any other width has no capable backend. The per-call rules (bf16/fp16,
    matching q/k/v) still apply."""
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        # torch.cuda is the ROCm API here; the HIP backend advertises sol_attn
        # only on WMMA parts, so its registration is the answer
        return (registry.is_available("hip") and head_dim in _hip_backend.SOL_ATTN_HEAD_DIMS
                and registry.get_constraints("hip", "sol_attn") is not None)
    rules = registry.get_constraints("cuda", "sol_attn")
    ext = getattr(_cuda_backend, "_C", None)
    return (registry.is_available("cuda") and _cuda_backend._EXT_AVAILABLE and hasattr(ext, "sol_attn")
            and head_dim in _cuda_backend.SOL_ATTN_HEAD_DIMS and rules is not None
            and torch.cuda.get_device_capability(device) >= rules.min_compute_capability)


def vsa2_attn_is_available(device: torch.device | None = None) -> bool:
    """Whether ``vsa2_attn`` has its fused path on ``device``: the CUDA backend on sm_80+, or the HIP backend on a
    GPU with matrix cores. Elsewhere the op is the eager definition, which scores every pair."""
    if getattr(torch.version, "hip", None):
        return sol_attn_is_available(device) and registry.get_constraints("hip", "vsa2_attn") is not None
    return sol_attn_is_available(device)


def na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: int | list[int],
    is_causal: bool | list[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """3D neighborhood attention (NATTEN ``na3d`` semantics, dilation 1).

    Per non-causal axis each query attends a window of exactly
    ``kernel_size`` positions centered on it, shifted inward at grid
    boundaries (kernels larger than an axis clamp to that axis); per causal
    axis it attends the ``min(i + 1, kernel_size)`` nearest previous
    positions. RoPE/normalization are the caller's responsibility.

    Args:
        q, k, v: ``(B, T, H, W, num_heads, head_dim)`` tensors, same shape/dtype.
        kernel_size: Per-axis window sizes ``[k_t, k_h, k_w]``; a bare int
            repeats across the axes (NATTEN convention).
        is_causal: Per-axis causal flags; a bare bool repeats across the axes;
            None means non-causal everywhere.
        scale: Score scale; None means ``head_dim ** -0.5``. Pass 1.0 for
            pre-scaled queries.

    Returns:
        ``(B, T, H, W, num_heads, head_dim)`` attention output.
    """
    if isinstance(kernel_size, int):
        kernel_size = [kernel_size] * 3
    if is_causal is None:
        is_causal = [False, False, False]
    elif isinstance(is_causal, bool):
        is_causal = [is_causal] * 3
    return torch.ops.comfy_kitchen.na3d(q, k, v, kernel_size, is_causal, scale)


def na2d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: int | list[int],
    is_causal: bool | list[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """2D neighborhood attention over ``(B, H, W, num_heads, head_dim)``
    tensors; equivalent to ``na3d`` with a singleton, non-causal T axis.
    Bare-scalar ``kernel_size``/``is_causal`` repeat across both axes."""
    if isinstance(kernel_size, int):
        kernel_size = [kernel_size] * 2
    if is_causal is None:
        is_causal = [False, False]
    elif isinstance(is_causal, bool):
        is_causal = [is_causal] * 2
    # Checked here: both lists gain a T entry below, hiding a wrong length.
    if len(kernel_size) != 2:
        raise ValueError(f"na2d kernel_size must have 2 elements, got {len(kernel_size)}")
    if len(is_causal) != 2:
        raise ValueError(f"na2d is_causal must have 2 elements, got {len(is_causal)}")
    out = torch.ops.comfy_kitchen.na3d(
        q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1),
        [1, *kernel_size], [False, *is_causal], scale,
    )
    return out.squeeze(1)


def window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    windows: list[int] | list[list[int]],
    temporal_window: int | None = None,
    clamp: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """Attention of query planes over local 2D windows of a stack of key planes.

    The Tq query planes are the last Tq of the Tk key planes. Query plane i
    attends key plane i + Tk - Tq and the ``temporal_window - 1`` before it
    (all earlier planes when None). In key plane p a query at (y, x) attends
    the ``windows[p]`` = (wh, ww) keys centered on (y, x), shifted inward at
    the frame border when ``clamp`` is set (NATTEN) or cut off by it. With
    Tq == Tk, one window and clamp this is ``na3d`` with a causal T axis.

    Args:
        q: ``(B, Tq, H, W, num_heads, head_dim)``.
        k, v: ``(B, Tk, H, W, kv_heads, head_dim)``, kv_heads dividing
            num_heads (grouped-query attention).
        windows: One (wh, ww) for every key plane, or Tk of them.
        temporal_window: Key planes each query plane attends, counting its own.
        clamp: Shift border windows inward instead of cutting them off.
        scale: Score scale; None means ``head_dim ** -0.5``.

    Returns:
        ``(B, Tq, H, W, num_heads, head_dim)`` attention output.
    """
    if windows and isinstance(windows[0], int):
        windows = [windows]
    if len(set(map(tuple, windows))) == 1:
        windows = windows[:1]
    kh = [int(wh) for wh, _ in windows]
    kw = [int(ww) for _, ww in windows]
    if temporal_window is None:
        temporal_window = k.shape[1]
    return torch.ops.comfy_kitchen.window_attention(q, k, v, kh, kw, temporal_window, clamp, scale)


def adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Adaptive Layer Normalization: layernorm(x) * (1 + scale) + shift.

    Args:
        x: Input tensor of any shape (..., D)
        scale: Modulation scale, broadcastable to x's shape
        shift: Modulation shift, broadcastable to x's shape
        eps: LayerNorm epsilon

    Returns:
        Normalized and modulated tensor with the same shape as x
    """
    return torch.ops.comfy_kitchen.adaln(x, scale, shift, eps)


def fp16_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    stride: int | tuple[int, int, int] = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """fp16-accumulate conv3d with bias and residual fused into the epilogue.

    x [N, C, D, H, W], weight [K, C, T, R, S], zero padding only. Same opt-in
    numerics as fp16_linear; shapes the kernel declines run torch's conv. x and out may be
    NDHWC-ordered views of larger tensors, so a tiled conv needs no per-tile copies.
    """
    stride = [stride] * 3 if isinstance(stride, int) else list(stride)
    if out is None:
        return torch.ops.comfy_kitchen.fp16_conv3d(x, weight, bias, residual, stride)
    torch.ops.comfy_kitchen.fp16_conv3d_out(x, weight, bias, residual, stride, out)
    return out


def group_norm_silu_pad3d(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    num_groups: int = 32,
    eps: float = 1e-6,
    pad: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0),
    silu: bool = True,
    zero_pad: bool = False,
    out: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-frame GroupNorm, SiLU and causal conv3d padding in one pass.

    x [B, C, T, H, W]; pad is (left, right, top, bottom, front). The spatial border
    reflects, or is zero when zero_pad; the front frames are always zero. weight=None is
    pad-only. stats from group_norm_stats3d normalizes with those per-frame statistics
    instead of x's own, so x may be a row strip of the frame they describe. Output is
    channels_last_3d, into out when given, which is returned; for a batch of one out may
    be a frame-offset view, leaving room for a caller's real halo.
    """
    if out is None:
        return torch.ops.comfy_kitchen.group_norm_silu_pad3d(
            x, weight, bias, num_groups, eps, list(pad), silu, zero_pad, stats)
    torch.ops.comfy_kitchen.group_norm_silu_pad3d_out(
        x, weight, bias, num_groups, eps, list(pad), silu, zero_pad, out, stats)
    return out


def group_norm_stats3d(x: torch.Tensor, num_groups: int = 32, eps: float = 1e-6) -> torch.Tensor:
    """Per-frame GroupNorm statistics of x [B, C, T, H, W]: float32 [B*T, num_groups, 2]
    of (mean, rstd), for group_norm_silu_pad3d's stats argument."""
    return torch.ops.comfy_kitchen.group_norm_stats3d(x, num_groups, eps)


def rms_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Adaptive Layer Normalization with RMSNorm: rmsnorm(x) * (1 + scale) + shift.

    Same modulation as :func:`adaln`, but normalizing by the root mean square
    instead of subtracting the mean — the form used by LTX/LTX2-style DiTs.

    Args:
        x: Input tensor of any shape (..., D)
        scale: Modulation scale, broadcastable to x's shape
        shift: Modulation shift, broadcastable to x's shape
        eps: RMSNorm epsilon

    Returns:
        Normalized and modulated tensor with the same shape as x
    """
    return torch.ops.comfy_kitchen.rms_adaln(x, scale, shift, eps)


def quantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    """Quantize tensor to FP8 format with per-tensor scaling.

    Args:
        x: Input tensor
        scale: Scale tensor (scalar)
        output_type: FP8 dtype (float8_e4m3fn or float8_e5m2)

    Returns:
        Quantized FP8 tensor
    """
    dtype_code = DTYPE_TO_CODE[output_type]
    return torch.ops.comfy_kitchen.quantize_fp8(x, scale, dtype_code)


def dequantize_per_tensor_fp8(
    x: torch.Tensor,
    scale: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize tensor from FP8 format with per-tensor scaling.

    Args:
        x: Input FP8 tensor (float8_e4m3fn or float8_e5m2)
        scale: Scale tensor (scalar)
        output_type: Target dtype (float32, float16, or bfloat16)

    Returns:
        Dequantized tensor in specified output format
    """
    dtype_code = DTYPE_TO_CODE[output_type]
    return torch.ops.comfy_kitchen.dequantize_fp8(x, scale, dtype_code)


def stochastic_rounding_fp8(
    x: torch.Tensor,
    rng: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    """Stochastically round tensor to FP8 format.

    Args:
        x: Input tensor
        rng: Random uint8 tensor with the same shape as x
        output_type: FP8 dtype (float8_e4m3fn or float8_e5m2)

    Returns:
        Stochastically rounded FP8 tensor
    """
    kwargs = {"x": x, "rng": rng, "output_type": output_type}
    impl = registry.get_implementation("stochastic_rounding_fp8", kwargs=kwargs)
    return impl(**kwargs)


def quantize_nvfp4(
    x: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    epsilon: float = 0.0,
    pad_16x: bool = False,
    hi_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to NVFP4 format with block-wise scaling.

    Args:
        x: Input tensor (2D)
        per_tensor_scale: Global scale factor
        epsilon: Epsilon for numerical stability
        pad_16x: If True, implicit zero-padding is applied to make dimensions divisible by 16
        hi_first: Nibble packing order. If True (default), the even-indexed element
                  is stored in the high nibble of each packed byte. If False, the
                  even-indexed element is stored in the low nibble.

    Returns:
        Tuple of (quantized_tensor, block_scales)
    """
    return torch.ops.comfy_kitchen.quantize_nvfp4(x, per_tensor_scale, epsilon, pad_16x, hi_first)


def dequantize_nvfp4(
    qx: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
    hi_first: bool = True,
) -> torch.Tensor:
    """Dequantize tensor from NVFP4 format with block-wise scaling.

    Args:
        qx: Quantized FP4 tensor (packed as uint8)
        per_tensor_scale: Global scale factor
        block_scales: Block scales in swizzled layout (float8_e4m3fn)
        output_type: Target output dtype (float32, float16, or bfloat16)
        hi_first: Nibble packing order. Must match the packing order used
                  during quantization. If True (default), the even-indexed
                  element is in the high nibble.

    Returns:
        Dequantized tensor in specified output format
    """
    dtype_code = DTYPE_TO_CODE[output_type]
    return torch.ops.comfy_kitchen.dequantize_nvfp4(qx, per_tensor_scale, block_scales, dtype_code, hi_first)


def scaled_mm_nvfp4(
    a: torch.Tensor,
    b: torch.Tensor,
    tensor_scale_a: torch.Tensor,
    tensor_scale_b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """Matrix multiplication with NVFP4 quantized inputs.

    Computes: y = (a @ b.T) * (tensor_scale_a * tensor_scale_b) + bias

    Args:
        a: Quantized matrix A (M, K//2) in uint8 format
        b: Quantized matrix B (N, K//2) in uint8 format
        tensor_scale_a: Global scale for A
        tensor_scale_b: Global scale for B
        block_scale_a: Block-wise scales for A
        block_scale_b: Block-wise scales for B
        bias: Optional bias vector
        out_dtype: Output dtype (defaults to bfloat16)
        alpha: Output scale (tensor_scale_a * tensor_scale_b)

    Returns:
        Result tensor of shape (M, N)
    """
    if out_dtype is None:
        out_dtype = torch.bfloat16
    dtype_code = DTYPE_TO_CODE[out_dtype]
    return torch.ops.comfy_kitchen.scaled_mm_nvfp4(
        a, b, tensor_scale_a, tensor_scale_b,
        block_scale_a, block_scale_b, bias, dtype_code, alpha
    )


def quantize_mxfp8(
    x: torch.Tensor,
    pad_32x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to MXFP8 format with block-wise E8M0 scaling.

    MXFP8 uses block size 32 with power-of-2 (E8M0) block scales.

    Args:
        x: Input tensor (2D, shape M x K, K must be divisible by 32)
        pad_32x: If True, pad dimensions to be divisible by 32

    Returns:
        Tuple of (quantized_fp8_tensor, block_scales_e8m0)
        - quantized_fp8_tensor: FP8 E4M3 data of shape (M, K)
        - block_scales_e8m0: E8M0 scales in swizzled layout
    """
    return torch.ops.comfy_kitchen.quantize_mxfp8(x, pad_32x)


def dequantize_mxfp8(
    qx: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize tensor from MXFP8 format.

    Args:
        qx: Quantized FP8 tensor (float8_e4m3fn)
        block_scales: E8M0 block scales in swizzled layout (float8_e8m0fnu)
        output_type: Target output dtype (float32, float16, or bfloat16)

    Returns:
        Dequantized tensor in specified output format
    """
    dtype_code = DTYPE_TO_CODE[output_type]
    return torch.ops.comfy_kitchen.dequantize_mxfp8(qx, block_scales, dtype_code)


def scaled_mm_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Matrix multiplication with MXFP8 quantized inputs.

    Computes: y = a @ b.T + bias

    Args:
        a: Quantized FP8 matrix A (M, K)
        b: Quantized FP8 matrix B (N, K)
        block_scale_a: E8M0 block scales for A in swizzled layout
        block_scale_b: E8M0 block scales for B in swizzled layout
        bias: Optional bias vector
        out_dtype: Output dtype (defaults to bfloat16)

    Returns:
        Result tensor of shape (M, N)
    """
    if out_dtype is None:
        out_dtype = torch.bfloat16
    dtype_code = DTYPE_TO_CODE[out_dtype]
    return torch.ops.comfy_kitchen.scaled_mm_mxfp8(
        a, b, block_scale_a, block_scale_b, bias, dtype_code
    )


def quantize_svdquant_w4a4(
    x: torch.Tensor,
    smooth: torch.Tensor,
    lora_down: torch.Tensor,
    pad_size: int = 256,
    act_unsigned: bool = False,
    lora_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize activations to int4 with smoothing + LoRA down projection.

    Args:
        x: (M, K) bf16/fp16 main-path input (caller pre-shifts if unsigned path).
        smooth: (K,) smoothing factor applied before quantization.
        lora_down: (K, R) low-rank down projection weight.
        pad_size: pad M to multiple of this value (default 256).
        act_unsigned: if True, quantize into uint4 [0, 15] (scale=max/15) for u4
            MMA downstream. Caller must ensure x is non-negative — the shift
            constant is a model-topology concern, not part of this op.
        lora_x: (M, K) optional pre-shift activation for LoRA. Defaults to x.
            Pass raw (un-shifted) x when x has been pre-shifted for unsigned path.

    Returns:
        (quantized_x uint8 [M_pad, K//2], ascales [K//64, M_pad], lora_act [M_pad, R])

    Note: eager returns fp32 lora_act as a high-precision reference. The CUDA
    backend returns lora_act in x.dtype because the runtime epilogue consumes it
    as bf16/fp16; this avoids an otherwise redundant cast/allocation.
    """
    return torch.ops.comfy_kitchen.quantize_svdquant_w4a4(
        x, smooth, lora_down, pad_size, act_unsigned, lora_x,
    )


def scaled_mm_svdquant_w4a4(
    act: torch.Tensor,
    wgt: torch.Tensor,
    ascales: torch.Tensor,
    wscales: torch.Tensor,
    lora_act_in: torch.Tensor,
    lora_up: torch.Tensor,
    bias: torch.Tensor | None = None,
    act_unsigned: bool = False,
) -> torch.Tensor:
    """SVDQuant W4A4 int4 GEMM + LoRA-up + bias.

    Computes out = int4_matmul(act, wgt, ascales, wscales) + lora_act_in @ lora_up^T + bias.
    The CUDA backend performs int4 MMA + per-group dequant + bias in one
    kernel and, when lora_act_in/proj_up layout and dtype allow it, fuses
    LoRA-up into the same writeback epilogue with bf16/fp16 tensor-core MMA.
    Unsupported combinations fall back to the wrapper's bf16/fp16 addmm_ path.

    Args:
        act: (M, K//2) uint8 packed activations from quantize_svdquant_w4a4.
        wgt: (N, K//2) int8 packed weights (natural row-major), or backend
            specific tile-packed storage.
        ascales: (K//64, M) activation scales.
        wscales: (K//64, N) weight scales.
        lora_act_in: (M, R) LoRA activations from quantize step.
        lora_up: (N, R) LoRA up projection weight, or matching tile-packed
            storage for tile-packed weights.
        bias: optional (N,) bias.
        act_unsigned: if True, activations are interpreted as unsigned [0,15] by
            u4.s4 MMA (for post-GELU+shift fc2). Caller pre-shifts.

    Returns:
        (M, N) output tensor (same dtype as lora_up).
    """
    return torch.ops.comfy_kitchen.scaled_mm_svdquant_w4a4(
        act, wgt, ascales, wscales, lora_act_in, lora_up, bias, act_unsigned
    )


def gemv_awq_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    wzeros: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 64,
) -> torch.Tensor:
    """AWQ W4A16 quantized GEMV (for modulation-style layers called with small batch).

    Args:
        x: (..., K) bf16/fp16 input.
        qweight: (N//4, K//2) int32 packed weight.
        wscales: (K//group_size, N) per-group scales.
        wzeros: (K//group_size, N) per-group zero points.
        bias: optional (N,) bias.
        group_size: quantization group size.

    Returns:
        (..., N) output tensor.
    """
    return torch.ops.comfy_kitchen.gemv_awq_w4a16(
        x, qweight, wscales, wzeros, bias, group_size
    )


def apply_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding (RoPE) to query and key tensors.

    Interleaved layout: pair k uses adjacent elements [2k, 2k+1].

    Args:
        xq: Query tensor
        xk: Key tensor
        freqs_cis: Precomputed frequency tensor

    Returns:
        Tuple of (transformed_query, transformed_key)
    """
    return torch.ops.comfy_kitchen.apply_rope(xq, xk, freqs_cis)


def apply_rope_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.apply_rope_(xq, xk, freqs_cis)
    return xq, xk


def rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head RMSNorm followed by interleaved RoPE to query and key tensors.

    Interleaved layout: pair k uses adjacent elements [2k, 2k+1].

    Args:
        q: Query tensor.
        k: Key tensor. Its head count may differ from q for grouped-query attention.
        freqs_cis: Precomputed frequency tensor.
        q_scale: Per-dimension RMSNorm scale for q.
        k_scale: Optional per-dimension RMSNorm scale for k. Defaults to q_scale.
        epsilon: RMSNorm numerical-stability epsilon.

    Returns:
        Tuple of normalized and rotated (query, key) tensors.
    """
    return torch.ops.comfy_kitchen.rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon)


def rms_rope_(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor,
    q_scale: torch.Tensor, k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm and interleaved RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.rms_rope_(q, k, freqs_cis, q_scale, k_scale, epsilon)
    return q, k


def rms_rope1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Apply per-head RMSNorm followed by interleaved RoPE to a single tensor."""
    return torch.ops.comfy_kitchen.rms_rope1(x, freqs_cis, scale, epsilon)


def rms_rope1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm and interleaved RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.rms_rope1_(x, freqs_cis, scale, epsilon)
    return x


def rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head RMSNorm and split-half RoPE to query and key tensors.

    Split-half layout: pair i uses elements [i] and [i + rot_dim//2]. rot_dim
    restricts the rotation to a head-dim prefix (partial rotary; the norm
    always spans the full head_dim); 0 rotates everything.
    """
    return torch.ops.comfy_kitchen.rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)


def rms_rope_split_half_(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor,
    q_scale: torch.Tensor, k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6, rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm and split-half RoPE in place (inference only).

    rot_dim restricts the rotation to a head-dim prefix (partial rotary; the
    norm always spans the full head_dim); 0 rotates everything.
    """
    torch.ops.comfy_kitchen.rms_rope_split_half_(
        q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim
    )
    return q, k


def rms_rope_split_half1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Apply per-head RMSNorm followed by split-half RoPE to a single tensor.

    Split-half layout: pair k uses elements [k] and [k + head_dim//2].
    """
    return torch.ops.comfy_kitchen.rms_rope_split_half1(x, freqs_cis, scale, epsilon)


def rms_rope_split_half1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm and split-half RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.rms_rope_split_half1_(x, freqs_cis, scale, epsilon)
    return x


def apply_rope1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embedding (RoPE) to a single tensor.

    Interleaved layout: pair k uses adjacent elements [2k, 2k+1].

    Args:
        x: Input tensor
        freqs_cis: Precomputed frequency tensor

    Returns:
        Transformed tensor
    """
    return torch.ops.comfy_kitchen.apply_rope1(x, freqs_cis)


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.apply_rope1_(x, freqs_cis)
    return x


def apply_rope_split_half(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding (RoPE) to query and key tensors.

    Split-half layout: pair k uses elements [k] and [k + head_dim//2].
    Matches the formula:
        t_ = t.reshape(*t.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(freqs.dtype)
        t_out = freqs[..., 0] * t_[..., 0] + freqs[..., 1] * t_[..., 1]
        t_out.movedim(-1, -2).reshape(*t.shape).type_as(t)

    Args:
        xq: Query tensor
        xk: Key tensor
        freqs_cis: Precomputed frequency tensor shape (..., head_dim//2, 2, 2)

    Returns:
        Tuple of (transformed_query, transformed_key)
    """
    return torch.ops.comfy_kitchen.apply_rope_split_half(xq, xk, freqs_cis)


def apply_rope_split_half_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply split-half RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.apply_rope_split_half_(xq, xk, freqs_cis)
    return xq, xk


def apply_rope_split_half1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embedding (RoPE) to a single tensor.

    Split-half layout: pair k uses elements [k] and [k + head_dim//2].
    Matches the formula:
        t_ = t.reshape(*t.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(freqs.dtype)
        t_out = freqs[..., 0] * t_[..., 0] + freqs[..., 1] * t_[..., 1]
        t_out.movedim(-1, -2).reshape(*t.shape).type_as(t)

    Args:
        x: Input tensor
        freqs_cis: Precomputed frequency tensor shape (..., head_dim//2, 2, 2)

    Returns:
        Transformed tensor
    """
    return torch.ops.comfy_kitchen.apply_rope_split_half1(x, freqs_cis)


def apply_rope_split_half1_(
    x: torch.Tensor, freqs_cis: torch.Tensor
) -> torch.Tensor:
    """Apply split-half RoPE in place (inference only)."""
    torch.ops.comfy_kitchen.apply_rope_split_half1_(x, freqs_cis)
    return x


def quantize_int8_tensorwise(
    x: torch.Tensor,
    scale: torch.Tensor | float | str | None = None,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with single tensorwise scale."""
    kwargs = {"x": x, "scale": scale, "stochastic_rounding": stochastic_rounding}
    impl = registry.get_implementation("quantize_int8_tensorwise", kwargs=kwargs)
    return impl(**kwargs)


def quantize_int8_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with per-row scales."""
    kwargs = {"x": x, "stochastic_rounding": stochastic_rounding}
    impl = registry.get_implementation("quantize_int8_rowwise", kwargs=kwargs)
    return impl(**kwargs)


def dequantize_int8_simple(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize INT8 tensor with scale."""
    return torch.ops.comfy_kitchen.dequantize_int8_simple(q, scale)


def mm_int8(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """INT8 matrix multiplication: C[M,N] = A[M,K] @ B[K,N]."""
    return _mm_int8(a, b)


def rms_gated_residual(
    activation: torch.Tensor,
    norm_weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1.0e-5,
) -> torch.Tensor:
    """Compute ``residual + gate * rms_norm(activation, norm_weight)``.

    Each step is rounded to the input dtype as in the unfused PyTorch ops.
    """
    return _call_backend(
        "rms_gated_residual",
        {
            "activation": activation,
            "norm_weight": norm_weight,
            "residual": residual,
            "gate": gate,
            "eps": eps,
        },
    )


def fp16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """fp16-accumulate linear, optionally with ``residual + residual_scale * out`` fused.

    Same numerics as ``torch.backends.cuda.matmul.allow_fp16_accumulation``, so
    route here only when the user opted into that mode.
    """
    if not _fp16_linear_fills_gpu(x.shape[:-1].numel(), weight.shape[0], weight.shape[1]):
        # cuBLAS (already fp16-accumulate when the caller opted in) wins outright
        # below these sizes, and the dispatch alone would cost more than the call
        out = torch.nn.functional.linear(x, weight, bias)
        if residual is None:
            return out
        if residual_scale is None:
            raise ValueError("fp16_linear: residual requires residual_scale")
        return torch.addcmul(residual.to(out.dtype), out, residual_scale.to(out.dtype))
    kwargs = {
        "x": x,
        "weight": weight,
        "bias": bias,
        "residual": residual,
        "residual_scale": residual_scale,
    }
    impl = registry.get_implementation("fp16_linear", kwargs=kwargs)
    return impl(**kwargs)


def _fp16_linear_fills_gpu(m: int, n: int, k: int) -> bool:
    """Mirror of the launcher's tile gate (cutlass_gemm_fp16.cu), so small
    launches skip the dispatch entirely."""
    if k > 4096:
        return ((m + 127) // 128) * ((n + 127) // 128) >= 32
    tile_n = 256 if n <= 3072 or n > 8192 else 128
    return ((m + 127) // 128) * ((n + tile_n - 1) // tile_n) >= 96


def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    weight_tiled: bool = False,
) -> torch.Tensor:
    """INT8 linear layer dynamically quantized.

    Args:
        x: Input tensor.
        weight: INT8 weight tensor.
        weight_scale: Scalar weight scale.
        bias: Optional bias.
        out_dtype: Output dtype.
        convrot: If True, apply online activation rotation.
        convrot_groupsize: Group size for Hadamard rotation.
        input_act: Optional activation applied to x before quantization
            ("gelu_tanh", "swiglu", "situ", "rms_norm", or None). When
            the fused ConvRot quantizer handles the shape it is folded in, so
            an MLP's ``linear(act(proj(x)))`` or a pre-norm block's
            ``linear(rms_norm(x))`` never writes the intermediate to HBM;
            every other path applies it eagerly for identical results.
        input_act_weight: K-element norm weight, required for "rms_norm".
        input_act_eps: Norm eps for "rms_norm".
        residual: Optional [..., N] tensor; the result becomes
            ``residual + residual_scale * linear(x)`` (a pre-norm block's
            addcmul), fused into the GEMM epilogue where supported.
        residual_scale: Per-channel [N] scale for the residual form.
        weight_tiled: ``weight`` uses the resident tiled layout produced by
            ``TensorWiseINT8Layout.optimize_for_gemm``.

    Returns:
        Result tensor.
    """
    if out_dtype is None:
        out_dtype = torch.bfloat16
    kwargs = {
        "x": x,
        "weight": weight,
        "weight_scale": weight_scale,
        "bias": bias,
        "out_dtype": out_dtype,
        "convrot": convrot,
        "convrot_groupsize": convrot_groupsize,
        "input_act": input_act,
        "input_act_weight": input_act_weight,
        "input_act_eps": input_act_eps,
        "residual": residual,
        "residual_scale": residual_scale,
    }
    operation = "int8_linear_tiled_weight" if weight_tiled else "int8_linear"
    impl = registry.get_implementation(operation, kwargs=kwargs)
    return impl(**kwargs)


def int8_linear_modulated(
    x: torch.Tensor,
    modulation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    """Batch-one modulation with fused INT8 quantization."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    return _call_backend(
        "int8_linear_modulated",
        {
            "x": x,
            "modulation_scale": modulation_scale,
            "weight": weight,
            "weight_scale": weight_scale,
            "bias": bias,
            "out_dtype": out_dtype,
            "convrot": convrot,
            "convrot_groupsize": convrot_groupsize,
        },
    )


def int8_linear_rms_modulated(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    modulation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    """INT8 projection with RMSNorm and batch-one modulation in its producer."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    return _call_backend(
        "int8_linear_rms_modulated",
        {
            "x": x,
            "norm_weight": norm_weight,
            "norm_eps": norm_eps,
            "modulation_scale": modulation_scale,
            "weight": weight,
            "weight_scale": weight_scale,
            "bias": bias,
            "out_dtype": out_dtype,
            "convrot": convrot,
            "convrot_groupsize": convrot_groupsize,
        },
    )


def delaunay3d(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """3D Delaunay tetrahedralization of distinct points (N, 3) float32/float64.

    Returns (vertices (N + 4, 3) float64, tets (M, 4) int32, neighbors (M, 4) int32).
    Vertices N..N+3 are the corners of a large bounding tet; tets using them fill the space
    outside the convex hull. Tets satisfy (v1 - v0) . ((v2 - v0) x (v3 - v0)) > 0, and
    neighbors[i, k] is the tet across the face opposite vertex k, or -1 on the bounding
    tet's outer faces.

    Like qhull's QJ, points are joggled by up to 1e-10 of their extent or largest
    coordinate, whichever is larger, so no four are exactly coplanar; the returned vertices
    are the joggled ones. A small fraction of faces may stay non-Delaunay, mostly on nearly
    cospherical input, but the result is always a valid tetrahedralization.
    """
    kwargs = {"points": points}
    impl = registry.get_implementation("delaunay3d", kwargs=kwargs)
    return impl(**kwargs)


def mesh_bvh(triangles: torch.Tensor):
    """Linear BVH over triangles (F, 3, 3) float32 for closest_point_on_mesh and closest_hit_on_mesh.

    Returns a reusable tuple (triangles in Morton order, their original ids, child links,
    node boxes).
    """
    kwargs = {"triangles": triangles}
    impl = registry.get_implementation("mesh_bvh", kwargs=kwargs)
    return impl(**kwargs)


def closest_point_on_mesh(
    bvh, points: torch.Tensor, max_dist: float = float("inf")
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closest point on the `bvh` mesh to each of points (N, 3) float32.

    Returns (distance (N,) float32, closest point (N, 3) float32, triangle id (N,) int64
    into the triangles given to mesh_bvh). Points with nothing within `max_dist` get
    distance max_dist, the point itself and triangle -1.
    """
    kwargs = {"bvh": bvh, "points": points, "max_dist": max_dist}
    impl = registry.get_implementation("closest_point_on_mesh", kwargs=kwargs)
    return impl(**kwargs)


def closest_hit_on_mesh(
    bvh, origins: torch.Tensor, directions: torch.Tensor, tmin: float = 0.0, tmax: float = float("inf"),
    cull_backface: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest hit on the `bvh` mesh of each ray origins + t * directions, (N, 3) float32, for t in (tmin, tmax).

    Triangles are double-sided unless cull_backface, which keeps those whose winding normal faces the ray; edges
    count as inside. Returns (t (N,) float32, triangle id (N,) int64 into the triangles given to mesh_bvh); rays
    that hit nothing get t = tmax and triangle -1.
    """
    kwargs = {"bvh": bvh, "origins": origins, "directions": directions, "tmin": tmin, "tmax": tmax,
              "cull_backface": cull_backface}
    impl = registry.get_implementation("closest_hit_on_mesh", kwargs=kwargs)
    return impl(**kwargs)


def connected_components(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Connected components of an undirected graph with edges (E, 2) int32/int64 in
    [0, num_nodes). Returns (num_nodes,) int64: the smallest node index in each node's
    component.
    """
    kwargs = {"edges": edges, "num_nodes": num_nodes}
    impl = registry.get_implementation("connected_components", kwargs=kwargs)
    return impl(**kwargs)


def edge_collapse_checks(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    edges: torch.Tensor,
    positions: torch.Tensor,
    cos_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Checks for collapsing each edge i = (a, b) into one vertex at positions[i].

    vertices (V, 3) float32, faces (F, 3) int32/int64 with distinct corners, edges (E, 2)
    int32/int64, positions (E, 3) float32. Returns per edge, over the faces that keep a or b:

    - flips (E,) int32: faces with cos(old normal, new normal) < cos_threshold, skipping
      faces with |normal| <= 1e-6 x their sum of squared edge lengths before or after.
    - skinny (E,) float32: mean of 1 - clamp(4√3·area / sum of squared edge lengths, 0, 1),
      0 for equilateral faces.
    - link_ok (E,) bool: a and b share at most as many neighbours as faces on the edge, so
      the collapse keeps the topology.
    """
    kwargs = {"vertices": vertices, "faces": faces, "edges": edges, "positions": positions,
              "cos_threshold": cos_threshold}
    impl = registry.get_implementation("edge_collapse_checks", kwargs=kwargs)
    return impl(**kwargs)


def min_cut(nbr: torch.Tensor, cap: torch.Tensor, s_cap: torch.Tensor, t_cap: torch.Tensor) -> torch.Tensor:
    """Minimum s-t cut of a graph given as neighbour slots: nbr (N, K) int32/int64, -1 for an
    empty slot, symmetric (j lists i whenever i lists j); cap (N, K) float32 symmetric edge
    capacities; s_cap / t_cap (N,) float32 capacities to the source and the sink. Returns
    (N,) bool, True on the source side (the largest source side among the minimum cuts).
    """
    kwargs = {"nbr": nbr, "cap": cap, "s_cap": s_cap, "t_cap": t_cap}
    impl = registry.get_implementation("min_cut", kwargs=kwargs)
    return impl(**kwargs)


# =============================================================================
# Backend Configuration
# =============================================================================


def set_backend_priority(priority: list[str]) -> None:
    """Set the priority order for backend selection.

    Args:
        priority: List of backend names in order of preference
                 Example: ["cuda", "eager"] to prefer CUDA over Torch
    """
    registry.set_priority(priority)


def disable_backend(name: str) -> None:
    """Disable a backend, preventing its use.

    Args:
        name: Backend name to disable ("eager", "cuda", or "triton")
    """
    registry.disable(name)


def enable_backend(name: str) -> None:
    """Re-enable a previously disabled backend.

    Args:
        name: Backend name to enable ("eager", "cuda", or "triton")
    """
    registry.enable(name)


def list_backends() -> dict:
    """Get status information for all backends.

    Returns:
        Dictionary mapping backend names to their status:
        {
            "backend_name": {
                "available": bool,
                "disabled": bool,
                "unavailable_reason": str or None,
                "capabilities": list[str]
            }
        }
    """
    return registry.list_backends()


def use_backend(name: str):
    """Context manager to temporarily use a specific backend.

    Args:
        name: Backend name to use within the context

    Example:
        with comfy_kitchen.use_backend("eager"):
            result = comfy_kitchen.quantize_per_tensor_fp8(x, scale)
    """
    return registry.use_backend(name)


# =============================================================================
# Fused LLM / MoE / KV-Cache NVRTC Operations
# =============================================================================


def moe_prologue_fused(
    x: torch.Tensor,
    rms_w: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    top_k: int = 8,
    eps: float = 1e-6,
    quant_format: str = "W4A8",
    nvfp4_global_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Fused RMSNorm + router top-K + activation quantization for MoE layers."""
    kwargs = {
        "x": x,
        "rms_w": rms_w,
        "router_logits": router_logits,
        "top_k": top_k,
        "eps": eps,
        "quant_format": quant_format,
        "nvfp4_global_scale": nvfp4_global_scale,
    }
    impl = registry.get_implementation("moe_prologue_fused", kwargs=kwargs)
    return impl(**kwargs)


def moe_swiglu_quant_fused(
    gate_up: torch.Tensor,
    *,
    quant_format: str = "W4A8",
    nvfp4_global_scale: float = 1.0,
    m_tokens: int | None = None,
    top_k: int = 8,
    topk_ids: torch.Tensor | None = None,
    topk_w: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Fused SwiGLU + activation quantization for MoE expert intermediates."""
    kwargs = {
        "gate_up": gate_up,
        "quant_format": quant_format,
        "nvfp4_global_scale": nvfp4_global_scale,
        "m_tokens": m_tokens,
        "top_k": top_k,
        "topk_ids": topk_ids,
        "topk_w": topk_w,
    }
    impl = registry.get_implementation("moe_swiglu_quant_fused", kwargs=kwargs)
    return impl(**kwargs)


def moe_epilogue_scatter_fused(
    down_out: torch.Tensor,
    down_scale: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    quant_format: str = "W4A8",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted MoE expert combine with optional shared-expert residual."""
    kwargs = {
        "down_out": down_out,
        "down_scale": down_scale,
        "topk_w": topk_w,
        "shared_out": shared_out,
        "quant_format": quant_format,
        "out": out,
    }
    impl = registry.get_implementation("moe_epilogue_scatter_fused", kwargs=kwargs)
    return impl(**kwargs)


def kv_int8_quantize(
    kv: torch.Tensor,
    *,
    group_size: int = 64,
    finite_fp16_clamp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group-64 finite-fp16 clamped INT8 KV-cache quantizer."""
    kwargs = {
        "kv": kv,
        "group_size": group_size,
        "finite_fp16_clamp": finite_fp16_clamp,
    }
    impl = registry.get_implementation("kv_int8_quantize", kwargs=kwargs)
    return impl(**kwargs)


def kv_int8_dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-group-64 INT8 KV-cache dequantizer."""
    kwargs = {
        "q": q,
        "scale": scale,
        "group_size": group_size,
        "out_dtype": out_dtype,
    }
    impl = registry.get_implementation("kv_int8_dequantize", kwargs=kwargs)
    return impl(**kwargs)


def router_padded_f32(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    phase: str = "decode",
) -> torch.Tensor:
    """Padded FP32 router GEMM (N=264 prefill / N=272 decode)."""
    kwargs = {"hidden": hidden, "weight": weight, "phase": phase}
    impl = registry.get_implementation("router_padded_f32", kwargs=kwargs)
    return impl(**kwargs)


def gdn_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Sigmoid-gated GDN RMSNorm: rmsnorm(x) * weight * sigmoid(gate)."""
    kwargs = {"x": x, "gate": gate, "weight": weight, "eps": eps}
    impl = registry.get_implementation("gdn_norm_gated", kwargs=kwargs)
    return impl(**kwargs)


def exact_int8_lm_head(
    hidden: torch.Tensor,
    weight_i8: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    rescore_weights: torch.Tensor | None = None,
    row_err_l2: torch.Tensor | None = None,
    shortlist_k: int = 0,
) -> torch.Tensor:
    """Exact-INT8 lm_head scorer with optional Cauchy-Schwarz or top-K shortlist rescore."""
    kwargs = {
        "hidden": hidden,
        "weight_i8": weight_i8,
        "weight_scales": weight_scales,
        "rescore_weights": rescore_weights,
        "row_err_l2": row_err_l2,
        "shortlist_k": shortlist_k,
    }
    impl = registry.get_implementation("exact_int8_lm_head", kwargs=kwargs)
    return impl(**kwargs)


def rmsnorm_f32(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """IEEE-exact FP32 RMSNorm."""
    kwargs = {"x": x, "weight": weight, "eps": eps}
    impl = registry.get_implementation("rmsnorm_f32", kwargs=kwargs)
    return impl(**kwargs)


def swiglu_residual_f32(
    gate: torch.Tensor,
    up: torch.Tensor,
    residual: torch.Tensor,
    *,
    residual_scale: float = 0.01,
) -> torch.Tensor:
    """Fused SwiGLU with scaled residual add."""
    kwargs = {
        "gate": gate,
        "up": up,
        "residual": residual,
        "residual_scale": residual_scale,
    }
    impl = registry.get_implementation("swiglu_residual_f32", kwargs=kwargs)
    return impl(**kwargs)


# =============================================================================
# Optional Sub-4-Bit & DCC Codec NVRTC Operations
# =============================================================================


def zplane_bf16_gemv(
    x: torch.Tensor,
    hi12: torch.Tensor,
    lo4: torch.Tensor,
) -> torch.Tensor:
    """12+4 bit-exact lossless BF16 DCC GEMV."""
    kwargs = {"x": x, "hi12": hi12, "lo4": lo4}
    impl = registry.get_implementation("zplane_bf16_gemv", kwargs=kwargs)
    return impl(**kwargs)


def e5m2_dcc_gemv(
    x: torch.Tensor,
    hi6: torch.Tensor,
    lo2: torch.Tensor,
    *,
    row_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """6+2 E5M2 DCC GEMV."""
    kwargs = {"x": x, "hi6": hi6, "lo2": lo2, "row_scales": row_scales}
    impl = registry.get_implementation("e5m2_dcc_gemv", kwargs=kwargs)
    return impl(**kwargs)


def e2m1_shift_unpack(
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    """Zero-I2F E2M1 FP4 shift-unpack to dense FP32."""
    kwargs = {"w_packed": w_packed, "scales": scales, "group_size": group_size}
    impl = registry.get_implementation("e2m1_shift_unpack", kwargs=kwargs)
    return impl(**kwargs)


def e2m1_gemv(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 16,
) -> torch.Tensor:
    """Zero-I2F E2M1 FP4 fused shift-unpack GEMV."""
    kwargs = {"x": x, "w_packed": w_packed, "scales": scales, "group_size": group_size}
    impl = registry.get_implementation("e2m1_gemv", kwargs=kwargs)
    return impl(**kwargs)


def llvq_tetra48_gemv(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    """48-centroid lattice vector quantization GEMV."""
    kwargs = {"x": x, "codes": codes, "scales": scales, "codebook": codebook}
    impl = registry.get_implementation("llvq_tetra48_gemv", kwargs=kwargs)
    return impl(**kwargs)


def st16x256_trellis_gemv(
    x: torch.Tensor,
    tiles: torch.Tensor,
) -> torch.Tensor:
    """Contiguous st16x256 trellis super-tile GEMV."""
    kwargs = {"x": x, "tiles": tiles}
    impl = registry.get_implementation("st16x256_trellis_gemv", kwargs=kwargs)
    return impl(**kwargs)


# =============================================================================
# Blackwell (sm_120) NVRTC Operations
# =============================================================================


def bf16_hc_zerofence_proj(
    xn: torch.Tensor,
    w_dn: torch.Tensor,
    w_inj: torch.Tensor,
    *,
    scale: float = 0.25,
    splits: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-fence split-K native BF16 hyper-connection projection."""
    kwargs = {"xn": xn, "w_dn": w_dn, "w_inj": w_inj, "scale": scale, "splits": splits}
    impl = registry.get_implementation("bf16_hc_zerofence_proj", kwargs=kwargs)
    return impl(**kwargs)


def prefill_moe_16kb_gemm(
    x_sorted: torch.Tensor,
    weights: torch.Tensor,
    expert_counts: list[int] | tuple[int, ...] | torch.Tensor,
    *,
    tile_m: int = 16,
) -> torch.Tensor:
    """16 KB-SMEM tile-scheduled prefill MoE GEMM."""
    kwargs = {
        "x_sorted": x_sorted,
        "weights": weights,
        "expert_counts": expert_counts,
        "tile_m": tile_m,
    }
    impl = registry.get_implementation("prefill_moe_16kb_gemm", kwargs=kwargs)
    return impl(**kwargs)


def sliding_window_splitkv_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    base_pos: int = 0,
    sw_window: int = 2048,
    use_ring: bool = False,
) -> torch.Tensor:
    """Split-KV online-softmax sliding-window attention."""
    kwargs = {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "base_pos": base_pos,
        "sw_window": sw_window,
        "use_ring": use_ring,
    }
    impl = registry.get_implementation("sliding_window_splitkv_attn", kwargs=kwargs)
    return impl(**kwargs)


# =============================================================================
# Optional Blackwell (sm_120) Speculative Verification Operation
# =============================================================================


def zero_mat_spec_verify(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_tok_ids: torch.Tensor,
    *,
    q_is_sparse_miss: torch.Tensor | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Zero-materialization fused stochastic speculative verification.

    When ``seed`` is ``None``, a fresh non-constant 63-bit random seed is drawn via
    ``torch.randint`` so callers never accidentally reuse identical Philox uniforms
    across verification steps. When all ``K`` draft tokens are accepted,
    ``resampled_tok`` is set to ``-1`` (the caller samples the bonus token from the
    next-position logits).
    """
    if seed is None:
        seed = int(torch.randint(0, (1 << 63) - 1, (1,)).item())
    kwargs = {
        "target_logits": target_logits,
        "draft_logits": draft_logits,
        "draft_tok_ids": draft_tok_ids,
        "q_is_sparse_miss": q_is_sparse_miss,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
    }
    impl = registry.get_implementation("zero_mat_spec_verify", kwargs=kwargs)
    return impl(**kwargs)
