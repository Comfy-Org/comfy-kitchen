from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import torch

__all__ = [
    "with_out_param",
    "DivisibleBy",
    "ExactDims",
    "FunctionConstraints",
    "MinDims",
    "ParamConstraint",
    "ShapeRule",
    "ValidationResult",
    "validate_function_call",
    "validate_param",
    "with_w4a8_packed_storage",
]


# =============================================================================
# Shape Rules
# =============================================================================


class ShapeRule(ABC):
    """Base class for shape validation rules."""

    @abstractmethod
    def check(self, tensor: torch.Tensor) -> bool:
        """Check if tensor satisfies this shape rule."""
        ...

    @abstractmethod
    def describe(self) -> str:
        """Human-readable description of the rule."""
        ...


@dataclass(frozen=True)
class DivisibleBy(ShapeRule):
    """Check that a tensor dimension is divisible by a factor."""

    dim: int
    factor: int

    def check(self, tensor: torch.Tensor) -> bool:
        if tensor.dim() <= self.dim:
            return False
        return tensor.shape[self.dim] % self.factor == 0

    def describe(self) -> str:
        return f"dim[{self.dim}] divisible by {self.factor}"


@dataclass(frozen=True)
class MinDims(ShapeRule):
    """Check that tensor has at least N dimensions."""

    ndim: int

    def check(self, tensor: torch.Tensor) -> bool:
        return tensor.dim() >= self.ndim

    def describe(self) -> str:
        return f"at least {self.ndim}D"


@dataclass(frozen=True)
class ExactDims(ShapeRule):
    """Check that tensor has exactly N dimensions."""

    ndim: int

    def check(self, tensor: torch.Tensor) -> bool:
        return tensor.dim() == self.ndim

    def describe(self) -> str:
        return f"exactly {self.ndim}D"


# =============================================================================
# Parameter and Function Constraints
# =============================================================================


@dataclass(frozen=True)
class ParamConstraint:
    """Constraints for a single parameter.

    Attributes:
        dtypes: Allowed dtypes for this parameter. None means any dtype.
        devices: Allowed device types. None means inherit from function default.
        shape_rules: Tuple of shape rules that must all pass.
    """

    dtypes: frozenset[torch.dtype] | None = None
    devices: frozenset[str] | None = None
    shape_rules: tuple[ShapeRule, ...] = ()

    def check_dtype(self, value: torch.Tensor | torch.dtype) -> bool:
        """Check if value's dtype is allowed."""
        if self.dtypes is None:
            return True
        if isinstance(value, torch.Tensor):
            return value.dtype in self.dtypes
        # value is a dtype directly (e.g., output_type parameter) or a Python built-in type instance
        return value in self.dtypes or type(value) in self.dtypes

    def check_device(self, tensor: torch.Tensor, default_devices: frozenset[str]) -> bool:
        """Check if tensor's device is allowed."""
        devices = self.devices if self.devices is not None else default_devices
        if "*" in devices:
            return True
        return tensor.device.type in devices

    def check_shape(self, tensor: torch.Tensor) -> bool:
        """Check if tensor satisfies all shape rules."""
        return all(rule.check(tensor) for rule in self.shape_rules)


@dataclass(frozen=True)
class FunctionConstraints:
    """Constraints for an entire function.

    Attributes:
        params: Per-parameter constraints keyed by parameter name.
        default_devices: Default allowed devices when param doesn't specify.
        min_compute_capability: Minimum CUDA compute capability (major, minor).
    """

    params: dict[str, ParamConstraint] = field(default_factory=dict)
    default_devices: frozenset[str] = field(default_factory=lambda: frozenset({"cuda", "cpu"}))
    min_compute_capability: tuple[int, int] | None = None
    call_rules: tuple[Callable[[Mapping[str, object]], ValidationResult], ...] = ()

    def __hash__(self) -> int:
        return hash((
            tuple(sorted(self.params.items(), key=lambda x: x[0])),
            self.default_devices,
            self.min_compute_capability,
            self.call_rules,
        ))


# =============================================================================
# Validation Logic
# =============================================================================


@dataclass
class ValidationResult:
    """Result of constraint validation."""

    success: bool
    failed_param: str | None = None
    failure_reason: str | None = None

    @staticmethod
    def ok() -> ValidationResult:
        return ValidationResult(success=True)

    @staticmethod
    def fail(param: str, reason: str) -> ValidationResult:
        return ValidationResult(success=False, failed_param=param, failure_reason=reason)


def validate_param(
    name: str,
    value: torch.Tensor | torch.dtype | None,
    constraint: ParamConstraint,
    default_devices: frozenset[str],
) -> ValidationResult:
    """Validate a single parameter against its constraint.

    Args:
        name: Parameter name (for error messages)
        value: The parameter value
        constraint: Constraint to validate against
        default_devices: Default devices from FunctionConstraints

    Returns:
        ValidationResult indicating success or failure with details
    """
    failure = _validate_param_error(name, value, constraint, default_devices)
    return failure if failure is not None else ValidationResult.ok()


def _validate_param_error(
    name: str,
    value: torch.Tensor | torch.dtype | None,
    constraint: ParamConstraint,
    default_devices: frozenset[str],
) -> ValidationResult | None:
    if value is None:
        return None

    if not constraint.check_dtype(value):
        if isinstance(value, torch.Tensor):
            return ValidationResult.fail(
                name, f"dtype {value.dtype} not in {set(constraint.dtypes)}"
            )
        else:
            return ValidationResult.fail(
                name, f"dtype {value} not in {set(constraint.dtypes)}"
            )

    if not isinstance(value, torch.Tensor):
        return None

    if not constraint.check_device(value, default_devices):
        allowed = constraint.devices if constraint.devices is not None else default_devices
        return ValidationResult.fail(
            name, f"device {value.device.type} not in {set(allowed)}"
        )

    for rule in constraint.shape_rules:
        if not rule.check(value):
            return ValidationResult.fail(name, f"shape {list(value.shape)} fails: {rule.describe()}")

    return None


def validate_function_call(
    constraints: FunctionConstraints,
    kwargs: Mapping[str, torch.Tensor | torch.dtype | None],
    compute_capability: tuple[int, int] | None = None,
) -> ValidationResult:
    """Validate all parameters for a function call.

    Args:
        constraints: Function constraints to validate against
        kwargs: Keyword arguments passed to the function
        compute_capability: Current device's compute capability (major, minor)

    Returns:
        ValidationResult indicating success or first failure
    """
    if constraints.min_compute_capability is not None:
        if compute_capability is None:
            return ValidationResult.fail(
                "__hardware__", "CUDA compute capability required but not available"
            )
        min_major, min_minor = constraints.min_compute_capability
        curr_major, curr_minor = compute_capability
        if (curr_major, curr_minor) < (min_major, min_minor):
            return ValidationResult.fail(
                "__hardware__",
                f"compute capability {curr_major}.{curr_minor} < required {min_major}.{min_minor}",
            )

    for param_name, param_constraint in constraints.params.items():
        value = kwargs.get(param_name)
        result = _validate_param_error(param_name, value, param_constraint, constraints.default_devices)
        if result is not None:
            return result

    for rule in constraints.call_rules:
        result = rule(kwargs)
        if not result.success:
            return result

    return ValidationResult.ok()


def check_spark_layout(layout, key_order_from, topk_ratio, tail, t, head_dim, *,
                       q=None, k=None, order=None, block_len=None, key_bias=None,
                       coarse_gate=None, token_aug=0, q_offset=0):
    """Validate an opt-in layout before dispatch, or before consuming any chunks."""
    if layout not in ("independent", "independent-max"):
        raise ValueError("sol_attn: spark_layout must be 'q_reuse_k', 'independent' or 'independent-max'")
    if key_order_from is None or not 0 <= key_order_from < t or key_order_from % 64:
        raise ValueError("sol_attn: independent layouts require key_order_from at a 64-row boundary in the sequence")
    if not topk_ratio or not 0.0 < topk_ratio <= 1.0:
        raise ValueError("sol_attn: independent layouts require topk_ratio in (0, 1]")
    if not tail:
        raise ValueError("sol_attn: independent layouts require tail=True")
    if head_dim != 128 or (q is not None and q.dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError("sol_attn: independent layouts require head_dim=128 and bfloat16 or float16")
    if q is not None and q.shape != k.shape:
        raise ValueError("sol_attn: independent layouts require q and k of the same shape")
    if (order is not None or block_len is not None or key_bias is not None or coarse_gate is not None
            or token_aug or q_offset):
        raise ValueError("sol_attn: independent layouts take no order, block_len, key_bias, "
                         "coarse_gate, token_aug or q_offset")


def sol_attn_common_call_rule(kwargs):
    """Shared ``sol_attn`` validation. The fused backends size everything from
    ``q`` and ``k`` and reach the tensors as bare pointers, so a mismatch becomes
    an out-of-bounds read. The head width is each backend's own rule
    (``sol_attn_head_dims_call_rule``): the kernels' layout is built per head_dim.
    ``k``/``v`` share one length, at least ``q``'s."""
    q = kwargs.get("q")
    if q is not None:
        k = kwargs.get("k")
        key_len = k.shape[1] if k is not None and k.dim() == 4 else q.shape[1]
        if q.shape[1] < 1:   # plans zero blocks
            return ValidationResult.fail("q", "needs at least one token")
        if key_len < q.shape[1]:   # a query block past the keys has no always-exact band
            return ValidationResult.fail(
                "k", f"needs at least as many rows as q ({q.shape[1]}), got shape {tuple(k.shape)}")
        want = (q.shape[0], key_len, *q.shape[2:])
        for name in ("k", "v"):
            other = kwargs.get(name)
            if other is None:
                continue
            if tuple(other.shape) != want:
                return ValidationResult.fail(
                    name, f"must have shape {want} (q's, at the length k and v share), "
                          f"got {tuple(other.shape)}"
                )
            if other.dtype != q.dtype:
                return ValidationResult.fail(
                    name, f"must have the same dtype as q ({q.dtype}), got {other.dtype}"
                )
            if other.device != q.device:
                return ValidationResult.fail(
                    name, f"must be on the same device as q ({q.device}), got {other.device}"
                )
        for name in ("block_len", "coarse_gate"):   # they describe query and key blocks alike
            if key_len != q.shape[1] and kwargs.get(name) is not None:
                return ValidationResult.fail(name, "needs q and k of the same length")
        block_len = kwargs.get("block_len")
        if block_len is not None:
            n = (q.shape[1] + 63) // 64
            if block_len.dtype != torch.int32 or block_len.dim() != 1 or block_len.numel() != n:
                return ValidationResult.fail(
                    "block_len", f"must be int32 of shape ({n},), got {block_len.dtype} {tuple(block_len.shape)}")
            if block_len.device != q.device:
                return ValidationResult.fail("block_len", f"must be on {q.device}, got {block_len.device}")
        coarse_gate = kwargs.get("coarse_gate")
        if coarse_gate is not None:
            if tuple(coarse_gate.shape) != tuple(q.shape):
                return ValidationResult.fail(
                    "coarse_gate", f"must have q's shape {tuple(q.shape)}, got {tuple(coarse_gate.shape)}")
            if coarse_gate.device != q.device:
                return ValidationResult.fail("coarse_gate", f"must be on {q.device}, got {coarse_gate.device}")
        # query i is key q_offset + i: past this the always-exact band leaves the keys
        q_offset, room = kwargs.get("q_offset") or 0, key_len - q.shape[1]
        if not 0 <= q_offset <= room:
            return ValidationResult.fail(
                "q_offset", f"must be in [0, {room}] so the queries sit inside the keys, got {q_offset}")
    # Both sinks are half-open [start, end) block ranges.
    for name in ("sink_blocks", "sink_q"):
        value = kwargs.get(name)
        if value is None:
            continue
        if len(value) != 2:
            return ValidationResult.fail(name, f"must have 2 elements [start, end), got {len(value)}")
        start, end = value
        if start < 0 or end < 0:
            return ValidationResult.fail(name, f"entries must be non-negative, got {list(value)}")
        if end < start:
            return ValidationResult.fail(name, f"must be [start, end) with end >= start, got {list(value)}")
    # 0 means "tau threshold"; anything else is a fraction of the key blocks.
    topk_ratio = kwargs.get("topk_ratio")
    if kwargs.get("spark_layout") in ("independent", "independent-max"):
        if not topk_ratio or not 0.0 < topk_ratio <= 1.0:
            return ValidationResult.fail("topk_ratio", f"must be in (0, 1], got {topk_ratio}")
    elif topk_ratio and not 0.0 < topk_ratio < 1.0:
        return ValidationResult.fail("topk_ratio", f"must be 0 or in (0, 1), got {topk_ratio}")
    # token routing budget: 64-token tiles, at most the kernels' list capacity
    token_aug = kwargs.get("token_aug") or 0
    if token_aug < 0 or token_aug > 256 or token_aug % 64:
        return ValidationResult.fail("token_aug", f"must be 0 or a multiple of 64 up to 256, got {token_aug}")
    return ValidationResult.ok()


def sol_attn_head_dims_call_rule(head_dims):
    """A ``sol_attn`` call rule for a backend built for these head widths. A
    width no backend is built for has no capable backend: the eager reference
    takes 128 only, so nothing falls through to its O(T^2) scores unasked."""
    def rule(kwargs):
        q = kwargs.get("q")
        if q is not None and q.shape[-1] not in head_dims:
            return ValidationResult.fail("q", f"head_dim must be one of {list(head_dims)}")
        return ValidationResult.ok()
    return rule


sol_attn_head_dim_128_call_rule = sol_attn_head_dims_call_rule((128,))


def sol_attn_no_row_order_call_rule(kwargs):
    """For a ``sol_attn`` backend without row orders (``key_order_from``)."""
    if kwargs.get("key_order_from") is not None:
        return ValidationResult.fail("key_order_from", "row orders need the CUDA backend")
    return ValidationResult.ok()


def vsa2_attn_common_call_rule(kwargs):
    """Shared ``vsa2_attn`` validation of the tensors against ``thw`` and ``text_len``."""
    thw, text_len = kwargs.get("thw"), kwargs.get("text_len")
    if thw is not None and (len(thw) != 3 or any(int(n) <= 0 for n in thw)):
        return ValidationResult.fail("thw", f"must be three positive latent extents in tokens, got {list(thw)}")
    if text_len is not None and text_len < 0:
        return ValidationResult.fail("text_len", f"must be non-negative, got {text_len}")
    q = kwargs.get("q")
    if q is not None:
        if q.dim() != 4 or q.shape[-1] != 128:
            return ValidationResult.fail("q", f"must be (B, S, H, 128), got {tuple(q.shape)}")
        for name in ("k", "v", "gate"):
            other = kwargs.get(name)
            if other is None:
                continue
            shape_ok = other.dim() == 4 and (other.shape[0], *other.shape[2:]) == (q.shape[0], *q.shape[2:]) and (
                other.shape[1] <= q.shape[1] if name == "gate" else other.shape[1] == q.shape[1])
            if not shape_ok or other.dtype != q.dtype or other.device != q.device:
                return ValidationResult.fail(
                    name, f"must match q ({tuple(q.shape)} {q.dtype} on {q.device}"
                          f"{', or fewer rows' if name == 'gate' else ''}), "
                          f"got {tuple(other.shape)} {other.dtype} on {other.device}")
        if thw is not None and text_len is not None:
            tokens = int(text_len) + math.prod(int(n) for n in thw)
            if q.shape[1] != tokens:
                return ValidationResult.fail(
                    "q", f"holds {q.shape[1]} rows; text {text_len} and latent {list(thw)} make {tokens} tokens")
        order = kwargs.get("token_order")
        if order is not None and (order.dtype != torch.int32 or tuple(order.shape) != (q.shape[1],)
                                  or order.device != q.device):
            return ValidationResult.fail(
                "token_order", f"must be int32 [{q.shape[1]}] on {q.device}, "
                               f"got {order.dtype} {list(order.shape)} on {order.device}")
    return ValidationResult.ok()


def na3d_common_call_rule(kwargs):
    """Shared ``na3d`` validation (used by every backend's entry).

    The fused backends size everything from ``q`` and pass ``k``/``v`` as bare
    pointers, so a mismatch becomes an out-of-bounds read.
    """
    q = kwargs.get("q")
    if q is not None:
        for name in ("k", "v"):
            other = kwargs.get(name)
            if other is None:
                continue
            if tuple(other.shape) != tuple(q.shape):
                return ValidationResult.fail(
                    name, f"must have the same shape as q {tuple(q.shape)}, got {tuple(other.shape)}"
                )
            if other.dtype != q.dtype:
                return ValidationResult.fail(
                    name, f"must have the same dtype as q ({q.dtype}), got {other.dtype}"
                )
            if other.device != q.device:
                return ValidationResult.fail(
                    name, f"must be on the same device as q ({q.device}), got {other.device}"
                )
    for name in ("kernel_size", "is_causal"):
        value = kwargs.get(name)
        if value is not None and len(value) != 3:
            return ValidationResult.fail(name, f"must have 3 elements, got {len(value)}")
    kernel_size = kwargs.get("kernel_size")
    if kernel_size is not None and any(k < 1 for k in kernel_size):
        return ValidationResult.fail(
            "kernel_size", f"entries must be positive, got {list(kernel_size)}"
        )
    return ValidationResult.ok()


def window_attention_common_call_rule(kwargs):
    """Shared ``window_attention`` validation (used by every backend's entry).

    The fused backend sizes q from ``q`` and k/v from ``k`` and passes them as
    bare pointers, so a mismatch becomes an out-of-bounds read.
    """
    q, k, v = kwargs.get("q"), kwargs.get("k"), kwargs.get("v")
    if k is not None and v is not None and tuple(v.shape) != tuple(k.shape):
        return ValidationResult.fail("v", f"must have the same shape as k {tuple(k.shape)}, got {tuple(v.shape)}")
    if q is not None:
        for name, other in (("k", k), ("v", v)):
            if other is None:
                continue
            if other.dtype != q.dtype:
                return ValidationResult.fail(name, f"must have the same dtype as q ({q.dtype}), got {other.dtype}")
            if other.device != q.device:
                return ValidationResult.fail(name, f"must be on the same device as q ({q.device}), got {other.device}")
        if k is not None:
            b, tq, h, w, nh, hd = q.shape
            if (k.shape[0], k.shape[2], k.shape[3], k.shape[5]) != (b, h, w, hd):
                return ValidationResult.fail(
                    "k", f"must match q in batch, height, width and head_dim, got {tuple(k.shape)} for q {tuple(q.shape)}"
                )
            if tq > k.shape[1]:
                return ValidationResult.fail("q", f"has {tq} planes, more than the {k.shape[1]} key planes")
            if k.shape[4] < 1 or nh % k.shape[4] != 0:
                return ValidationResult.fail("k", f"{k.shape[4]} heads do not divide the {nh} query heads")
    kh, kw = kwargs.get("kh"), kwargs.get("kw")
    if kh is not None and kw is not None:
        if len(kh) != len(kw) or len(kh) == 0:
            return ValidationResult.fail("kh", f"kh and kw must be non-empty and the same length, got {len(kh)} and {len(kw)}")
        if k is not None and len(kh) not in (1, k.shape[1]):
            return ValidationResult.fail("kh", f"needs one window for every key plane or one for all, got {len(kh)} for {k.shape[1]} planes")
        if any(x < 1 for x in (*kh, *kw)):
            return ValidationResult.fail("kh", f"windows must be positive, got {list(kh)} x {list(kw)}")
    temporal_window = kwargs.get("temporal_window")
    if temporal_window is not None and temporal_window < 1:
        return ValidationResult.fail("temporal_window", f"must be positive, got {temporal_window}")
    return ValidationResult.ok()


def with_out_param(base: FunctionConstraints) -> FunctionConstraints:
    """The ``_out`` form of an op: base constraints plus a 5-D ``out`` in x's dtypes."""
    out = ParamConstraint(dtypes=base.params["x"].dtypes, shape_rules=(ExactDims(5),))
    return replace(base, params={**base.params, "out": out})


def with_w4a8_packed_storage(base: FunctionConstraints) -> FunctionConstraints:
    """Packed linear uses 1D records and empty scales instead of canonical 2D storage."""
    params = dict(base.params)
    for name in ("qdata", "s_rel"):
        params[name] = replace(params[name], shape_rules=(ExactDims(1),))
    return replace(base, params=params)
