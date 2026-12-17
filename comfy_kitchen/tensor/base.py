"""Base classes for quantized tensors with typed layout parameters."""
from __future__ import annotations

import contextlib
import dataclasses
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch._dynamo

logger = logging.getLogger(__name__)

LAYOUTS = {}


def register_layout_class(name: str, cls):
    LAYOUTS[name] = cls


def get_layout_class(name: str):
    return LAYOUTS[name]


# ==================== Capability Utilities ====================

@lru_cache(maxsize=1)
def get_cuda_capability() -> tuple[int, int] | None:
    """Get CUDA compute capability (SM version), cached."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability()


def _capture_active() -> bool:
    """Whether a CUDA graph capture is in progress right now."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


_native_scaled_mm_probe: dict[torch.device, bool] = {}


def _resolve_device(device: torch.device | str) -> torch.device:
    """Resolve an index-less CUDA device to the current device."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def native_scaled_mm_usable(device: torch.device | str) -> bool:
    """Whether ``torch._scaled_mm`` actually runs on this device's backend.

    ``get_cuda_capability`` cannot answer this. On ROCm it reports a gfx-shaped
    number, so every layout's ``MIN_SM_VERSION`` check passes on an AMD part,
    while PyTorch implements ``_scaled_mm`` only
    for SM89/SM90 and above and for ROCm MI300 or above.

    A layout whose only fast path is that op used to cope by catching the
    resulting ``NotImplementedError`` and falling back to dequantization, but
    that only survives in eager mode: under ``torch.compile`` the op is traced
    into the graph, the exception escapes at runtime, and the model dies.
    Consulting this from the layout handler decides the matter in Python, where
    dynamo evaluates it while tracing and bakes in the branch eager would have
    taken.

    Scoped to the layouts that genuinely have nowhere else to go. FP8 and INT8
    are deliberately not gated this way: on a WMMA part the HIP backend serves
    both from its own kernels, and gating them would push working matmuls onto
    a dequantize fallback. NVFP4 has a kernel there too and now reaches this
    through :func:`quantized_mm_has_fast_path`, which is what turns the answer
    into "yes" on an AMD part.

    Probed once per device rather than read off the capability number,
    because what matters is the shape PyTorch actually accepts, which no version
    query reports. The operands are FP8 at a 16-aligned shape, because that is
    the only thing ``_scaled_mm`` takes: a bf16 probe raises on the dtype check,
    and ``(1, 16) @ (16, 1)`` raises because the output dimension is not a
    multiple of 16, so a probe of either shape answers "unsupported" on every
    part and the answer is then held for the process -- FP8 and NVFP4 lose their
    scaled GEMM on the NVIDIA hardware this gate exists to detect.

    During CUDA graph capture the probe cannot run at all -- its allocations
    would be recorded into the graph -- so the answer is deferred rather than
    produced: :func:`quantized_mm_has_fast_path` comes through here, and so does
    the NVFP4 gate that delegates to it (:func:`nvfp4_mm_has_fast_path`), and
    what a capture gets is "no fast path", which is the branch dequantize-and-matmul
    takes and therefore always a correct one. Deferring
    also means not caching: a capture-time "no" recorded for the process would
    cost a supported part its fast path long after the capture ended. An answer
    already in the dict -- a probe run before the capture, or during an earlier
    one -- is returned as it is, so priming is all it takes to keep the fast path
    inside a capture.
    """
    device = _resolve_device(device)
    cached = _native_scaled_mm_probe.get(device)
    if cached is not None:
        return cached
    if _capture_active():
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        _native_scaled_mm_probe[device] = False
        return False
    try:
        with torch.cuda.device(device):
            a = torch.zeros((16, 16), device=device).to(torch.float8_e4m3fn)
            b = torch.zeros((16, 16), device=device).to(torch.float8_e4m3fn)
            scale = torch.ones((), device=device, dtype=torch.float32)
            torch._scaled_mm(
                a, b.t(), scale_a=scale, scale_b=scale, bias=None, out_dtype=torch.bfloat16
            )
    except Exception:
        _native_scaled_mm_probe[device] = False
        return False
    _native_scaled_mm_probe[device] = True
    return True


# ==================== Base Params Dataclass ====================

@dataclass(frozen=True)
class BaseLayoutParams:
    """Base dataclass for layout parameters with common functionality.

    Subclasses should define additional fields and override _tensor_fields()
    if they have additional tensor fields beyond 'scale'.
    """
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: tuple[int, ...]

    def __post_init__(self):
        self._validate_tensor_fields()

    def _validate_tensor_fields(self):
        # Implemented in subclasses
        pass

    def _tensor_fields(self) -> list[str]:
        """Return list of field names that are tensors. Override in subclass."""
        return ["scale"]

    def to_device(self, device: torch.device) -> BaseLayoutParams:
        """Move all tensor fields to the specified device."""
        kwargs = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        for field in self._tensor_fields():
            kwargs[field] = kwargs[field].to(device=device)
        return type(self)(**kwargs)

    def clone(self) -> BaseLayoutParams:
        """Clone all tensor fields.

        The clone is taken under the field's own inference status. ``Tensor.clone``
        does not preserve it -- cloning an ordinary tensor inside
        ``inference_mode`` yields an inference tensor -- so without this a params
        object rebuilt inside inference mode would mix an ordinary wrapper (see
        ``QuantizedTensor.__new__``) with inference-mode scales, and any later
        in-place touch of one of them would be rejected.
        """
        kwargs = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        for field in self._tensor_fields():
            src = kwargs[field]
            if src.is_inference() != torch.is_inference_mode_enabled():
                with torch.inference_mode(src.is_inference()):
                    kwargs[field] = src.clone()
            else:
                kwargs[field] = src.clone()
        return type(self)(**kwargs)

    def copy_from(self, src: BaseLayoutParams, non_blocking: bool = False) -> None:
        """Copy tensor fields in-place from src, reusing existing memory.

        Args:
            src: Source params to copy from (must be same type).
            non_blocking: If True, use non-blocking copy for tensors.
        """
        for field in dataclasses.fields(self):
            src_val = getattr(src, field.name)
            if field.name in self._tensor_fields():
                getattr(self, field.name).copy_(src_val, non_blocking=non_blocking)
            else:
                object.__setattr__(self, field.name, src_val)


def quantized_mm_has_fast_path(device: torch.device | str) -> bool:
    """Whether a quantized matmul has anything faster than dequantize-and-matmul.

    Two things can serve one: PyTorch's own scaled/IMMA GEMM, and this fork's HIP
    backend kernels. Either is enough, and neither can be assumed, because on
    ROCm the capability number is a gfx shape rather than an SM version (see
    :func:`native_scaled_mm_usable`), so a layout's ``MIN_SM_VERSION`` check alone
    passes on parts where neither exists.

    The HIP backend's GEMMs are WMMA kernels. RDNA2 has no matrix cores and this
    fork builds only the elementwise kernels there, so a quantized matmul there
    genuinely has no fast path and has to fall back -- which is a decision that
    has to be made while dynamo is tracing, not by catching the op's failure
    afterwards.

    The two are asked in that order for a reason that is not a preference. On a
    WMMA part ``has_wmma`` settles the question by itself -- a part that has
    matrix cores has a fast path whatever PyTorch thinks, and a part that has
    none is RDNA2, where the probe would not succeed either -- so
    :func:`native_scaled_mm_usable` is left to run only where its answer is the
    only answer. That also keeps ``torch._scaled_mm`` off this path on every part
    the WMMA kernels cover. The probe is a 1x1 capability check, not a matmul, but
    it is still the entry point that reaches hipBLASLt, and
    ``test_no_hipblaslt_on_the_quantized_paths`` fails on it while never being
    able to see that the 1x1 result was discarded right after.

    Which also makes this the answer during CUDA graph capture, where the probe
    cannot run at all. That matters: capture reaches this on a part with no
    matrix cores, where the probe's answer is "no", and assuming "yes" there
    would trace the op that does not exist into the graph.

    On every other backend the answer is "yes", preserving upstream's behaviour:
    the handler attempts its own path and falls back on failure.
    """
    device = _resolve_device(device)
    if device.type == "cuda" and getattr(torch.version, "hip", None) is not None:
        from ..backends.hip import has_wmma

        if has_wmma():
            return True
        if _capture_active():
            # No matrix cores, so _scaled_mm has no WMMA path to take and the
            # probe cannot run inside a capture either; dequantize-and-matmul is
            # the branch eager would have taken. See native_scaled_mm_usable.
            return False
        return native_scaled_mm_usable(device)
    # Elsewhere upstream's behaviour is preserved: the handler attempts its own
    # path and falls back on failure.
    return True


def nvfp4_mm_has_fast_path(device: torch.device | str) -> bool:
    """Whether an NVFP4 matmul can stay fused on this device.

    The HIP backend's NVFP4 GEMM is a WMMA tile on the matrix-core parts and a
    ``v_dot4_i32_i8`` VALU GEMV or register tile on gfx103x (nvfp4_gfx10.h, reached
    behind ``comfy_is_gfx10()`` and advertised by ``_VALU_GEMM_OPS``), so on both
    families a fast path exists and this defers to the two of them:

    - ``has_wmma()`` -- a matrix-core part has the tile whatever PyTorch thinks.
    - ``has_valu_gemm()`` -- gfx103x has the VALU kernels, and there is no
      ``torch._scaled_mm`` to probe (it refuses on ROCm below MI300), so the probe
      below would answer "no" and send every NVFP4 matmul to dequantize on a part
      that can run it fused. That is the same reason ``quantized_mm_has_fast_path``
      does not fall through to ``native_scaled_mm_usable`` when ``has_wmma()``
      holds; here it is the only answer on gfx103x, so it is asked first.

    The CPU case is taken back out either way, because the fallback this gate guards
    is not symmetric across layouts. FP8's registry entry (``scaled_mm_v2``) ends in
    ``torch._scaled_mm``, which exists on CPU and fails per call. NVFP4's ends in
    ``a.view(torch.float4_e2m1fn_x2)`` (eager/quantization.py:238), a dtype only
    CUDA tensors have, so a CPU answer of "yes" is not a slower path but a wrong
    one -- and under ``torch.compile`` the resulting exception escapes the graph
    instead of being caught, which is the whole hazard this gate exists to avoid.
    """
    device = _resolve_device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None) is not None:
        from ..backends.hip import has_valu_gemm, has_wmma

        if has_wmma() or has_valu_gemm():
            return True
    return quantized_mm_has_fast_path(device)


class QuantizedLayout(ABC):
    """Base class for quantization layouts. Subclasses define inner Params dataclass."""

    Params: type[Any]

    # Minimum SM version for fast matmul. None means no requirement.
    MIN_SM_VERSION: tuple[int, int] | None = None

    @classmethod
    @abstractmethod
    def quantize(cls, tensor: torch.Tensor, **kwargs) -> tuple[torch.Tensor, Any]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def dequantize(cls, qdata: torch.Tensor, params: Any) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Any) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, Any]:
        """Return layout-specific kwargs for requantizing a dequantized tensor."""
        return {}

    @classmethod
    def linear_input_act(cls, weight: QuantizedTensor, x: torch.Tensor, bias=None,
                         input_act=None, input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        """Return the activated linear result, or NotImplemented without modifying inputs."""
        return NotImplemented

    @classmethod
    def optimize_for_gemv(cls, weight: QuantizedTensor, storage: torch.Tensor) -> QuantizedTensor:
        """Optionally optimize resident storage for small-M linear calls."""
        return weight

    @classmethod
    def optimize_for_gemm(cls, weight: QuantizedTensor, storage: torch.Tensor) -> QuantizedTensor:
        """Optionally optimize resident storage for large-M linear calls."""
        return weight

    @classmethod
    def supports_fast_matmul(cls) -> bool:
        """Check if fast quantized matmul is supported on current hardware."""
        if cls.MIN_SM_VERSION is None:
            return True
        cap = get_cuda_capability()
        if cap is None:
            return False
        return cap >= cls.MIN_SM_VERSION

    @classmethod
    def get_requirements(cls) -> dict[str, Any]:
        """Return hardware/software requirements for this layout."""
        cap = get_cuda_capability()
        return {
            "layout": cls.__name__,
            "min_sm_version": cls.MIN_SM_VERSION,
            "current_sm_version": cap,
            "fast_matmul_supported": cls.supports_fast_matmul(),
        }


class QuantizedTensor(torch.Tensor):
    """
    Quantized tensor with typed layout parameters.

    Properties:
        shape: Original (unpadded) shape
        storage_shape: Actual shape of quantized data (may be padded)
        is_padded: True if storage_shape != original shape
    """

    @staticmethod
    def __new__(
        cls,
        qdata: torch.Tensor,
        layout_cls: str,
        params: Any,
    ):
        # The wrapper must come out with the same inference status as the data it
        # wraps, and it cannot come out with it by accident.
        #
        # An ordinary op result inherits its inference status from its inputs: a
        # ``clone``/``to`` of a tensor that was made outside inference mode is not
        # an inference tensor even when it runs inside one, and an alias
        # (``detach``/``view``/``select``/``t``) hands the input's *enabled*
        # VariableVersion to the result. `_make_wrapper_subclass` is not such an
        # op -- it allocates directly -- so it gets neither half of that: whatever
        # it builds while ``torch.inference_mode()`` is on is an inference tensor
        # no matter what the operands are.
        #
        # For an alias op the two disagree and PyTorch refuses outright, with
        # "Cannot set version_counter for inference tensor" from
        # ``TensorImpl::set_version_counter``: the dispatcher is attaching the
        # input's enabled version counter to an inference tensor, which has no
        # version counter to attach. That is reachable from ordinary inference-mode
        # code -- ``torch.nn.Parameter(quantized, requires_grad=False)`` does
        # ``data.detach()`` -- and it is not hypothetical: ComfyUI re-wraps every
        # quantized parameter in ``ops.py::_quantized_apply`` after each
        # ``.to()``/``.cuda()``, and calls that while sampling runs inside
        # ``inference_mode``, so any checkpoint whose weights were materialized
        # outside inference mode dies on the first model (re)load. Anima did;
        # SDXL did not, because by the time it reloaded its parameters had already
        # been replaced by inference-mode ones.
        #
        # So pin the status explicitly instead of inheriting whatever the ambient
        # mode happens to be. Inference mode is a thread-local, so narrowing it
        # around this one allocation is enough, and it is a no-op on the paths that
        # already agree.
        if qdata.is_inference() != torch.is_inference_mode_enabled():
            with torch.inference_mode(qdata.is_inference()):
                return torch.Tensor._make_wrapper_subclass(
                    cls,
                    params.orig_shape,
                    device=qdata.device,
                    dtype=params.orig_dtype,
                    requires_grad=False,
                )
        return torch.Tensor._make_wrapper_subclass(
            cls,
            params.orig_shape,
            device=qdata.device,
            dtype=params.orig_dtype,
            requires_grad=False,
        )

    def __init__(
        self,
        qdata: torch.Tensor,
        layout_cls: str,
        params: Any,
    ):
        assert isinstance(layout_cls, str)
        self._qdata = qdata
        self._layout_cls = layout_cls
        self._params = params

    def __repr__(self) -> str:
        return (
            f"QuantizedTensor(shape={tuple(self.shape)}, "
            f"storage_shape={self.storage_shape}, "
            f"layout={self._layout_cls}, "
            f"dtype={self._params.orig_dtype})"
        )

    # ==================== Properties ====================

    @property
    def storage_shape(self) -> tuple[int, ...]:
        return tuple(self._qdata.shape)

    @property
    def storage_dtype(self) -> torch.dtype:
        """The dtype of the underlying quantized storage (e.g., float8_e4m3fn, uint8)."""
        return self._qdata.dtype

    @property
    def nbytes(self) -> int:
        """Return the actual storage size in bytes.

        Note: This returns the true memory footprint of the quantized data,
        not the logical size based on orig_dtype. For example, an FP8 quantized
        tensor with logical dtype bfloat16 returns the FP8 storage size.
        """
        return self._qdata.nbytes

    @property
    def padded_shape(self) -> tuple[int, ...]:
        layout_cls = get_layout_class(self._layout_cls)
        if hasattr(layout_cls, "get_logical_shape_from_storage"):
            return layout_cls.get_logical_shape_from_storage(self.storage_shape)
        return self.storage_shape

    @property
    def is_padded(self) -> bool:
        return self._params.orig_shape != self.padded_shape

    @property
    def layout_cls(self) -> type[QuantizedLayout]:
        return get_layout_class(self._layout_cls)

    @property
    def params(self) -> Any:
        return self._params

    # ==================== Factory Methods ====================

    @classmethod
    def from_float(
        cls,
        tensor: torch.Tensor,
        layout_cls: str,
        **kwargs,
    ) -> QuantizedTensor:
        qdata, params = get_layout_class(layout_cls).quantize(tensor, **kwargs)
        return cls(qdata, layout_cls, params)

    def _copy_with(
        self,
        qdata: torch.Tensor | None = None,
        params: Any | None = None,
        clone_params: bool = True,
    ) -> QuantizedTensor:
        """Create a copy with optionally modified qdata/params.

        Args:
            qdata: New quantized data tensor. If None, uses self._qdata.
            params: New parameters. If None, uses self._params (cloned if clone_params=True).
            clone_params: If True and params is None, clone self._params. Set to False
                when you know params don't need cloning (e.g., they're already new).
        """
        if params is None:
            params = self._params.clone() if clone_params else self._params
        return QuantizedTensor(
            qdata if qdata is not None else self._qdata,
            self._layout_cls,
            params,
        )

    # ==================== Core Operations ====================

    def data_ptr(self):
        return self._qdata.data_ptr()

    def is_pinned(self):
        return self._qdata.is_pinned()

    def storage(self):
        return self._qdata.storage()

    def optimize_for_gemv(self, storage: torch.Tensor) -> QuantizedTensor:
        """Optimize a resident weight within its caller-owned byte buffer.

        May overwrite this weight's storage; use the returned tensor afterwards.
        Other weights/metadata in the buffer remain intact. Both GEMV and GEMM must
        remain supported. Unsupported layouts return self without modifying storage.
        """
        return self.layout_cls.optimize_for_gemv(self, storage)

    def optimize_for_gemm(self, storage: torch.Tensor) -> QuantizedTensor:
        """Optimize a resident weight for large-M linear calls; same storage contract as optimize_for_gemv."""
        return self.layout_cls.optimize_for_gemm(self, storage)

    def linear_input_act(self, x: torch.Tensor, bias=None, input_act=None,
                         input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        """Compute linear(act(x), self, bias), optionally followed by residual addcmul.

        Return NotImplemented when the layout cannot handle this operation; the caller
        owns the eager fallback. Norm weights must already be prepared on x's device.
        """
        return self.layout_cls.linear_input_act(
            self, x, bias, input_act, input_act_weight, input_act_eps, residual, residual_scale,
        )

    def dequantize(self) -> torch.Tensor:
        # Ensure qdata is contiguous - backends may not handle non-contiguous views
        # (e.g., after transpose/view operations)
        qdata = self._qdata.contiguous() if not self._qdata.is_contiguous() else self._qdata

        # Check if this is a logically transposed tensor (e.g., NVFP4 with deferred transpose)
        is_transposed = getattr(self._params, "transposed", False)

        if is_transposed:
            physical_shape = (self._params.orig_shape[1], self._params.orig_shape[0])
            full = self.layout_cls.dequantize(qdata, self._params)
            if full.shape[:2] != physical_shape:
                slices = tuple(slice(0, s) for s in physical_shape)
                full = full[slices]
            return full.t()

        full = self.layout_cls.dequantize(qdata, self._params)
        orig = self._params.orig_shape
        if full.shape != orig:
            slices = tuple(slice(0, s) for s in orig)
            return full[slices]
        return full

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        tensors = self.layout_cls.state_dict_tensors(self._qdata, self._params)
        return {f"{prefix}{suffix}": tensor for suffix, tensor in tensors.items()}

    def requantize_from_float(self, tensor: torch.Tensor, **kwargs) -> QuantizedTensor:
        """Quantize a float tensor using this tensor's layout-specific options.

        Caller-supplied kwargs override preserved layout options such as scale.
        """
        qkwargs = self.layout_cls.requantize_kwargs(self)
        qkwargs.update(kwargs)
        return type(self).from_float(tensor, self._layout_cls, **qkwargs)

    # ==================== Flatten/Unflatten Protocol ====================

    def __tensor_flatten__(self):
        inner_tensors = ["_qdata"]
        tensor_fields = {}
        non_tensor_fields = {}

        for field in dataclasses.fields(self._params):
            value = getattr(self._params, field.name)
            if isinstance(value, torch.Tensor):
                attr_name = f"_param_{field.name}"
                object.__setattr__(self, attr_name, value)
                inner_tensors.append(attr_name)
                tensor_fields[field.name] = attr_name
            else:
                non_tensor_fields[field.name] = value

        return inner_tensors, {
            "layout_cls": self._layout_cls,
            "params_class": type(self._params),
            "tensor_fields": tensor_fields,
            "non_tensor_fields": non_tensor_fields,
        }

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        params_kwargs = dict(ctx["non_tensor_fields"])
        for field_name, attr_name in ctx["tensor_fields"].items():
            params_kwargs[field_name] = inner_tensors[attr_name]

        params = ctx["params_class"](**params_kwargs)
        return QuantizedTensor(inner_tensors["_qdata"], ctx["layout_cls"], params)

    # ==================== Torch Dispatch ====================

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        qt = args[0] if args else None

        # Step 1: Check generic dispatch table (layout-agnostic operations)
        handler = _DISPATCH_TABLE.get(func)
        if handler is not None:
            return handler(qt, args, kwargs)

        # Step 2: Check layout-specific dispatch table (with MRO lookup for subclasses)
        layout_cls = _get_layout_from_args(args)
        if layout_cls and func in _LAYOUT_DISPATCH_TABLE:
            op_handlers = _LAYOUT_DISPATCH_TABLE[func]
            for parent_cls in layout_cls.__mro__:
                if parent_cls in op_handlers:
                    return op_handlers[parent_cls](qt, args, kwargs)

        # Step 3: Fallback to dequantization
        logger.debug(f"Unhandled op {func} for {layout_cls.__name__ if layout_cls else 'unknown'}, dequantizing")
        return cls._dequant_and_fallback(func, args, kwargs)

    @classmethod
    def _dequant_and_fallback(cls, func, args, kwargs):
        return func(*dequantize_args(args), **dequantize_args(kwargs))


# ==================== Dispatch Utilities ====================

def dequantize_args(args):
    """Recursively dequantize QuantizedTensors in args/kwargs.

    Useful for fallback implementations that need to convert quantized
    tensors back to regular tensors before calling the underlying op.
    """
    if isinstance(args, QuantizedTensor):
        return args.dequantize()
    elif isinstance(args, dict):
        return {k: dequantize_args(v) for k, v in args.items()}
    elif isinstance(args, (list, tuple)):
        return type(args)(dequantize_args(a) for a in args)
    return args


# ==================== Dispatch Handlers ====================

def _parse_to_args(args, kwargs):
    """Extract device and dtype from .to() arguments."""
    device = kwargs.get("device")
    dtype = kwargs.get("dtype")
    for arg in args[1:]:
        if isinstance(arg, torch.device):
            device = arg
        elif isinstance(arg, torch.dtype):
            dtype = arg
        elif isinstance(arg, str):
            with contextlib.suppress(Exception):
                device = torch.device(arg)
    if isinstance(device, str):
        device = torch.device(device)
    return device, dtype


def _handle_detach(qt, args, kwargs):
    return qt._copy_with(qdata=qt._qdata.detach())


def _handle_clone(qt, args, kwargs):
    return qt._copy_with(qdata=qt._qdata.clone())


def _handle_to(qt, args, kwargs, force_copy=False):
    target_device, target_dtype = _parse_to_args(args, kwargs)

    needs_device = target_device is not None and target_device != qt._qdata.device
    needs_dtype = target_dtype is not None and target_dtype != qt._params.orig_dtype

    if not needs_device and not needs_dtype and not force_copy:
        return qt

    if needs_device:
        new_qdata = qt._qdata.to(device=target_device)
        new_params = qt._params.to_device(target_device)
    else:
        new_qdata = qt._qdata.clone() if force_copy else qt._qdata
        new_params = qt._params.clone()

    if needs_dtype:
        new_params = dataclasses.replace(new_params, orig_dtype=target_dtype)

    return qt._copy_with(qdata=new_qdata, params=new_params, clone_params=False)


def _handle_to_copy(qt, args, kwargs):
    return _handle_to(qt, args, kwargs, force_copy=True)


def _handle_contiguous(qt, args, kwargs):
    if qt._qdata.is_contiguous():
        return qt
    return qt._copy_with(qdata=qt._qdata.contiguous())


def _handle_is_contiguous(qt, args, kwargs):
    return qt._qdata.is_contiguous()


def _handle_copy_(qt, args, kwargs):
    dst, src = args[0], args[1]
    if not isinstance(src, QuantizedTensor):
        raise TypeError(f"Cannot copy {type(src).__name__} to QuantizedTensor")
    if dst._layout_cls != src._layout_cls:
        raise TypeError(f"Layout mismatch: {dst._layout_cls} vs {src._layout_cls}")

    dst_orig_dtype = dst._params.orig_dtype
    non_blocking = kwargs.get("non_blocking", len(args) >= 3)

    dst._qdata.copy_(src._qdata, non_blocking=non_blocking)
    dst._params.copy_from(src._params, non_blocking=non_blocking)
    dst._params = dataclasses.replace(dst._params, orig_dtype=dst_orig_dtype)
    return dst


def _handle_empty_like(qt, args, kwargs):
    target_dtype = kwargs.pop("dtype", None)
    target_device = kwargs.get("device")

    new_qdata = torch.empty_like(qt._qdata, device=target_device)
    new_params = qt._params.clone()

    if target_device is not None:
        new_params = new_params.to_device(target_device)
    if target_dtype is not None:
        new_params = dataclasses.replace(new_params, orig_dtype=target_dtype)

    return qt._copy_with(qdata=new_qdata, params=new_params, clone_params=False)


_DISPATCH_TABLE = {
    torch.ops.aten.detach.default: _handle_detach,
    torch.ops.aten.clone.default: _handle_clone,
    torch.ops.aten._to_copy.default: _handle_to_copy,
    torch.ops.aten.to.dtype_layout: _handle_to,
    torch.ops.aten.to.dtype: _handle_to,
    torch.ops.aten.contiguous.default: _handle_contiguous,
    torch.ops.aten.is_contiguous.default: _handle_is_contiguous,
    torch.ops.aten.copy_.default: _handle_copy_,
    torch.ops.aten.empty_like.default: _handle_empty_like,
    torch.ops.aten._has_compatible_shallow_copy_type.default: lambda qt, args, kwargs: True,
}

# Layout-specific dispatch table: {torch_op: {layout_cls: handler}}
_LAYOUT_DISPATCH_TABLE: dict[Any, dict[type[QuantizedLayout], Any]] = {}


def register_layout_op(torch_op: Any, layout_cls: type[QuantizedLayout]):
    """Decorator to register a layout-specific operation handler.

    Args:
        torch_op: PyTorch operation (e.g., torch.ops.aten.linear.default)
        layout_cls: Layout class (e.g., TensorCoreFP8Layout)
    """
    def decorator(handler_func):
        if torch_op not in _LAYOUT_DISPATCH_TABLE:
            _LAYOUT_DISPATCH_TABLE[torch_op] = {}
        _LAYOUT_DISPATCH_TABLE[torch_op][layout_cls] = handler_func
        return handler_func
    return decorator


def _get_layout_from_args(args) -> type[QuantizedLayout] | None:
    """Extract layout class from operation arguments."""
    for arg in args:
        if isinstance(arg, QuantizedTensor):
            return get_layout_class(arg._layout_cls)
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                if isinstance(item, QuantizedTensor):
                    return get_layout_class(item._layout_cls)
    return None
