# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import contextlib
import ctypes
import importlib.util
import os
import sys
import weakref
from dataclasses import replace
from functools import cache
from typing import NamedTuple

import torch

from comfy_kitchen._rope_utils import (
    _tensors_overlap,
    check_rope_inplace,
    detect_rms_rope_bnhd,
    trim_rope_freqs,
)
from comfy_kitchen.allocation import allocation_context

__all__ = [
    "na3d",
    "window_attention",
    "delaunay3d",
    "mesh_bvh",
    "closest_point_on_mesh",
    "closest_hit_on_mesh",
    "connected_components",
    "edge_collapse_checks",
    "min_cut",
    "sol_attn",
    "sol_attn_chunked",
    "sol_key_order",
    "vsa2_attn",
    "adaln",
    "fp16_conv3d",
    "fp16_conv3d_out",
    "group_norm_silu_pad3d",
    "group_norm_silu_pad3d_out",
    "group_norm_stats3d",
    "rms_adaln",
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
    "dequantize_nvfp4",
    "dequantize_per_tensor_fp8",
    "dequantize_int8_simple",
    "dequantize_int8_simple_dtype",
    "dequantize_int8_convrot_weight",
    "dequantize_int8_convrot_weight_dtype",
    "dequantize_convrot_w4a4_weight",
    "dequantize_w4a8_int8_weight",
    "fp16_linear",
    "int8_linear",
    "w4a8_int8_linear",
    "w4a8_packed_linear",
    "pack_w4a8_mma_weights_",
    "int4_linear",
    "convrot_w4a4_linear",
    "prepare_int4_weight_for_int8_linear",
    "quantize_int8_tensorwise",
    "quantize_int8_rowwise",
    "quantize_int4_rowwise",
    "quantize_int4_rowwise_convrot64",
    "quantize_int4_rowwise_convrot64_to_int8",
    "quantize_convrot_w4a4_weight",
    "quantize_w4a8_int8_weight",
    "quantize_int8_convrot_weight",
    "rotate_int8_convrot_weight",
    "quantize_int8_rowwise_convrot64",
    "quantize_and_rotate_rowwise",
    "gemv_awq_w4a16",
    "quantize_mxfp8",
    "quantize_nvfp4",
    "quantize_per_tensor_fp8",
    "quantize_svdquant_w4a4",
    "scaled_mm_nvfp4",
    "scaled_mm_svdquant_w4a4",
    "stochastic_rounding_fp8",
]


_dll_handle = None
try:
    try:
        import nvidia.cu13
        nvidia_cu13_path = nvidia.cu13.__path__[0]
    except Exception:
        nvidia_cu13_path = torch.__path__[0]

    def find_lib_dir(start_dir, lib_pattern):
        for root, _dirs, files in os.walk(start_dir):
            for file in files:
                if lib_pattern in file:
                    return root
        return None

    if sys.platform == "win32":
        lib_dir = find_lib_dir(nvidia_cu13_path, "cublasLt64")
        if lib_dir:
            _dll_handle = os.add_dll_directory(lib_dir)
    else:
        lib_dir = find_lib_dir(nvidia_cu13_path, "libcublasLt.so")
        if lib_dir:
            for filename in os.listdir(lib_dir):
                if "cublasLt" in filename and ".so" in filename:
                    with contextlib.suppress(Exception):
                        ctypes.CDLL(os.path.join(lib_dir, filename), mode=ctypes.RTLD_GLOBAL)
except Exception:
    pass  # nvidia.cu13 not installed or path doesn't exist


# Load _C extension using importlib to avoid circular import issues on Windows
try:
    _C = None  # type: ignore
    _module_path = os.path.join(os.path.dirname(__file__), "_C.abi3.pyd" if sys.platform == "win32" else "_C.abi3.so")

    if not os.path.exists(_module_path):
        ext = '.pyd' if sys.platform == 'win32' else '.so'
        directory = os.path.dirname(__file__)
        for filename in os.listdir(directory):
            if filename.startswith('_C.') and filename.endswith(ext):
                _module_path = os.path.join(directory, filename)

    if os.path.exists(_module_path):
        _spec = importlib.util.spec_from_file_location(
            "comfy_kitchen.backends.cuda._C", _module_path
        )
        if _spec and _spec.loader:
            _C = importlib.util.module_from_spec(_spec)
            sys.modules["comfy_kitchen.backends.cuda._C"] = _C
            _spec.loader.exec_module(_C)
            _EXT_AVAILABLE = True
            _EXT_ERROR = None
        else:
            _EXT_AVAILABLE = False
            _EXT_ERROR = f"Could not create module spec for {_module_path}"
    else:
        _EXT_AVAILABLE = False
        _EXT_ERROR = f"Extension file not found: {_module_path}"
except ImportError as e:
    _EXT_AVAILABLE = False
    _EXT_ERROR = str(e)
    _C = None  # type: ignore
except Exception as e:
    _EXT_AVAILABLE = False
    _EXT_ERROR = f"Failed to load extension: {e}"
    _C = None  # type: ignore

from comfy_kitchen.backends._activations import (  # noqa: E402
    apply_input_act as _apply_input_act,
)
from comfy_kitchen.backends._activations import (  # noqa: E402
    apply_residual as _apply_residual,
)
from comfy_kitchen.backends._activations import (  # noqa: E402
    input_act_code as _input_act_code,
)
from comfy_kitchen.backends._activations import (  # noqa: E402
    input_act_width as _input_act_width,
)
from comfy_kitchen.backends._modulation import adaln_prep_modulation  # noqa: E402
from comfy_kitchen.backends.eager import rope as _eager_rope  # noqa: E402
from comfy_kitchen.backends.eager.group_norm_pad3d import (  # noqa: E402
    group_norm_silu_pad3d as _eager_group_norm_silu_pad3d,
    group_norm_stats3d as _eager_group_norm_stats3d,
)
from comfy_kitchen.backends.eager.quantization import (  # noqa: E402
    DTYPE_CODE_TO_DTYPE,
    DTYPE_TO_CODE,
)
from comfy_kitchen.backends.eager.quantization import (  # noqa: E402
    dequantize_int8_simple as eager_dequantize_int8_simple,
)
from comfy_kitchen.backends.eager.quantization import (  # noqa: E402
    quantize_int8_tensorwise as eager_quantize_int8_tensorwise,
)
from comfy_kitchen.backends.eager.sol_attn import (  # noqa: E402
    _LOG2E,
    _block_lengths,
    _normalize_key_bias,
    _sink_count,
    _topk_count,
    add_coarse_,
    coarse_output,
)
from comfy_kitchen.backends.eager.vsa2_attn import ROWS as VSA2_ROWS  # noqa: E402
from comfy_kitchen.backends.eager.vsa2_attn import (  # noqa: E402
    block_keep as vsa2_block_keep,
)
from comfy_kitchen.backends.eager.vsa2_attn import layout as vsa2_layout  # noqa: E402
from comfy_kitchen.backends.eager.vsa2_attn import (  # noqa: E402
    top_pairs as vsa2_top_pairs,
)
from comfy_kitchen.backends.eager.svdquant import (  # noqa: E402
    _INT4_GROUP_SIZE,
    _unpack_int4_row_major,
)
from comfy_kitchen.backends.eager.w4a8_int8 import (  # noqa: E402
    _QUANT_ROW_ELEM_BUDGET,
    _decide_codebook,
    _dequantize_w4a8_int8_weight_from_int8,
    _quantize_w4a8_chunked,
    _w4a8_geometry,
    validate_w4a8_operands,
    validate_w4a8_weight_shape,
)
from comfy_kitchen.tensor.w4a8_packed import _mma_bits, default_w4a8_codebook  # noqa: E402
from comfy_kitchen.backends.eager.w4a8_int8 import (  # noqa: E402
    w4a8_int8_linear as eager_w4a8_int8_linear,
)
from comfy_kitchen.constraints import (  # noqa: E402
    DivisibleBy,
    ExactDims,
    FunctionConstraints,
    MinDims,
    ParamConstraint,
    ValidationResult,
    na3d_common_call_rule,
    sol_attn_common_call_rule,
    sol_attn_head_dims_call_rule,
    vsa2_attn_common_call_rule,
    window_attention_common_call_rule,
    with_out_param,
    with_w4a8_packed_storage,
)
from comfy_kitchen.float_utils import roundup  # noqa: E402
from comfy_kitchen.registry import registry  # noqa: E402
from comfy_kitchen.tensor.int8_utils import (  # noqa: E402
    _build_hadamard,
    _rotate_activation,
    _rotate_weight,
)

_CUBLASLT_AVAILABLE = _EXT_AVAILABLE and getattr(_C, "HAS_CUBLASLT", False)
_empty_cuda_tensors: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}
_turing_device_cache: dict[int, bool] = {}
_nvidia_16_series_device_cache: dict[int, bool] = {}
_cutlass_int8_device_cache: dict[int, bool] = {}
_device_capability_cache: dict[int, tuple[int, int]] = {}
_device_multiprocessor_count_cache: dict[int, int] = {}
_device_l2_bytes_cache: dict[int, int] = {}
# kBandRetainL2Bytes in cutlass_gemm_common.cuh: an L2 below this keeps no weight slice resident
_SMALL_L2_BYTES = 16 << 20
_FORCE_INT4_INT8_FALLBACK = os.environ.get("COMFY_KITCHEN_FORCE_INT4_INT8_FALLBACK", "0") == "1"
_INT4_PACKED_WEIGHT_SMALL_M_MAX = 8
_INT4_INT8_WEIGHT_CHUNK_N = max(1, int(os.environ.get("COMFY_KITCHEN_INT4_INT8_WEIGHT_CHUNK_N", "4096")))
_W4A8_CHUNKED = os.environ.get("COMFY_KITCHEN_W4A8_CHUNKED", "1") != "0"
_W4A8_DECODE_LUTS: dict[tuple[torch.device, tuple[float, ...]], torch.Tensor] = {}
_W4A8_FIXED_CODEBOOKS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _w4a8_fixed_codebook(device: torch.device, levels: int) -> torch.Tensor:
    """The frozen codebook on ``device``, cached like the decode LUT below (outside
    execution-scoped allocations: the cache outlives every capture)."""
    if (codebook := _W4A8_FIXED_CODEBOOKS.get((device, levels))) is None:
        with allocation_context():
            codebook = default_w4a8_codebook(levels, device="cpu").to(device)
        _W4A8_FIXED_CODEBOOKS[(device, levels)] = codebook
    return codebook


def _w4a8_decode_lut(device: torch.device, codebook: torch.Tensor) -> torch.Tensor:
    """[256 fp8 scales, levels] int8 table of ``codebook`` (16 levels: 4-bit, 8: 3-bit): the
    int8-grid levels the M<=8 stream decodes to. Reads the table back (a sync), so callers
    build it once per weight at repack time, never per call; cached per device and table."""
    key = (device, tuple(codebook.float().cpu().tolist()))
    if (decode_lut := _W4A8_DECODE_LUTS.get(key)) is None:
        codebook = torch.tensor(key[1], dtype=torch.float32, device="cpu")
        scales = torch.arange(256, dtype=torch.uint8, device="cpu")
        scales = scales.view(torch.float8_e4m3fn).float()
        table = (
            (scales[:, None] * codebook[None, :])
            .round_()
            .clamp_(-127, 127)
            .to(torch.int8)
            .contiguous()
        )
        # The immutable table outlives each capture; finish its copy before another
        # stream can read it, and keep it outside execution-scoped allocations.
        with allocation_context():
            decode_lut = table.to(device)
        _W4A8_DECODE_LUTS[key] = decode_lut
    return decode_lut


@cache
def _w4a8_fixed_decode_lut(device: torch.device, levels: int = 16) -> torch.Tensor:
    """The decode table of the frozen codebook, for packed weights that carry none."""
    return _w4a8_decode_lut(device, default_w4a8_codebook(levels, device="cpu"))


_NVIDIA_16_SERIES = (
    "1660",
    "1650",
    "1630",
    "T500",
    "T550",
    "T600",
    "MX550",
    "MX450",
    "CMP 30HX",
    "T2000",
    "T1000",
    "T1200",
)


def _cuda_device_capability(device_index: int) -> tuple[int, int]:
    capability = _device_capability_cache.get(device_index)
    if capability is None:
        capability = torch.cuda.get_device_capability(device_index)
        _device_capability_cache[device_index] = capability
    return capability


def _cuda_device_multiprocessor_count(device_index: int) -> int:
    count = _device_multiprocessor_count_cache.get(device_index)
    if count is None:
        count = torch.cuda.get_device_properties(device_index).multi_processor_count
        _device_multiprocessor_count_cache[device_index] = count
    return count


def _cuda_device_l2_bytes(device_index: int) -> int:
    l2 = _device_l2_bytes_cache.get(device_index)
    if l2 is None:
        props = torch.cuda.get_device_properties(device_index)
        # unknown counts as large, which keeps every L2-sized default
        l2 = getattr(props, "L2_cache_size", 0) or (1 << 30)
        _device_l2_bytes_cache[device_index] = l2
    return l2


def _cuda_device_is_turing(device_index: int) -> bool:
    cached = _turing_device_cache.get(device_index)
    if cached is not None:
        return cached
    is_turing = torch.cuda.get_device_capability(device_index) == (7, 5)
    _turing_device_cache[device_index] = is_turing
    return is_turing


def _cuda_device_is_nvidia_16_series(device_index: int) -> bool:
    cached = _nvidia_16_series_device_cache.get(device_index)
    if cached is not None:
        return cached
    is_16_series = False
    if _cuda_device_is_turing(device_index):
        device_name = torch.cuda.get_device_name(device_index)
        is_16_series = any(model in device_name for model in _NVIDIA_16_SERIES)
    _nvidia_16_series_device_cache[device_index] = is_16_series
    return is_16_series


def _cuda_device_should_use_turing_kernels(device_index: int) -> bool:
    return _cuda_device_is_turing(device_index) and not _cuda_device_is_nvidia_16_series(
        device_index
    )


def _prefer_turing_fused_int8(m: int, n: int, k: int, *, wxa8: bool = False) -> bool:
    """Use fused SM75 kernels for latency shapes and feed-forward expansions."""
    if wxa8:
        # On Turing the fused epilogue pays off again at large M. cuBLASLt
        # wins the middle batch sizes for projections wide in both dimensions.
        if m >= 1024:
            return True
        if m >= 96 and min(n, k) >= 4096:
            return False
    return m <= 128 or n >= 2 * k


def _cuda_device_supports_cutlass_int8_dequant(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda:
        return False
    device_index = tensor.get_device()
    cached = _cutlass_int8_device_cache.get(device_index)
    if cached is not None:
        return cached
    major, _minor = torch.cuda.get_device_capability(device_index)
    supported = major >= 8
    _cutlass_int8_device_cache[device_index] = supported
    return supported


def _cuda_device_supports_native_int4_mma(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda or _FORCE_INT4_INT8_FALLBACK:
        return False
    major, _minor = _cuda_device_capability(tensor.get_device())
    # The current ConvRot W4A4 kernel emits m16n8k64 s4 MMA, which is the
    # sm80+ integer MMA shape. Hopper is routed through the INT8 fallback for
    # better behavior with this implementation.
    return major == 8


def _prefer_legacy_int4_kernel(
    m: int,
    n: int,
    k: int,
    device_index: int,
) -> bool:
    """Select the low-latency kernel for native SM8x INT4 shapes."""
    m_tile = max(32, 1 << (m - 1).bit_length())
    base_threshold = 1_048_576 if k <= 1_024 else 786_432
    threshold = base_threshold * _cuda_device_multiprocessor_count(device_index) // 142
    workload = m_tile * n
    return n < 32_768 and (
        workload < threshold
        or (k > 1_024 and workload == threshold and 128 <= m == m_tile < 512)
    )


def _should_use_turing_int4(tensor: torch.Tensor) -> bool:
    return (
        tensor.is_cuda
        and not _FORCE_INT4_INT8_FALLBACK
        and tensor.shape[0] > _INT4_PACKED_WEIGHT_SMALL_M_MAX
        and _cuda_device_should_use_turing_kernels(tensor.get_device())
        and hasattr(_C, "cutlass_turing_int4_dequant")
    )


def _cublas_int8_n_alignment(tensor: torch.Tensor) -> int:
    # Turing cuBLASLt INT8 rejects some skinny-N shapes, e.g. N=17.
    return 32 if tensor.is_cuda and _cuda_device_is_turing(tensor.get_device()) else 8


def _round_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _pad_2d_cols(x: torch.Tensor, padded_cols: int) -> torch.Tensor:
    if x.shape[1] == padded_cols:
        return x
    padding = torch.zeros((x.shape[0], padded_cols - x.shape[1]), dtype=x.dtype, device=x.device)
    return torch.cat((x, padding), dim=1).contiguous()


def _pad_2d_rows(x: torch.Tensor, padded_rows: int) -> torch.Tensor:
    if x.shape[0] == padded_rows:
        return x
    padding = torch.zeros((padded_rows - x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
    return torch.cat((x, padding), dim=0).contiguous()


def _pad_1d(x: torch.Tensor, padded_size: int) -> torch.Tensor:
    if x.numel() == padded_size:
        return x
    padding = torch.zeros((padded_size - x.numel(),), dtype=x.dtype, device=x.device)
    return torch.cat((x.reshape(-1), padding), dim=0).contiguous()


_max_shared_memory_cache: dict[int, int] = {}


def _max_dynamic_shared_memory_per_block(x: torch.Tensor) -> int:
    device_index = x.get_device()
    cached = _max_shared_memory_cache.get(device_index)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(device_index)
    if _cuda_device_is_turing(device_index):
        limit = props.shared_memory_per_block
    else:
        limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    _max_shared_memory_cache[device_index] = limit
    return limit


def _convrot_int8_fused_shared_memory_bytes(m: int, k: int) -> int:
    # mirrors launch_quantize_int8_rowwise_convrot64_kernel's block-size rule
    if m == 1:
        block_threads = 512
    elif k == 256:
        block_threads = 64
    elif k <= 3072:
        block_threads = 128
    elif k <= 6144:
        block_threads = 256
    elif k < 12288:
        block_threads = 512
    else:
        block_threads = 1024
    groups_in_flight = block_threads // 64
    return (k + groups_in_flight * 2 * 256) * 4


def _convrot_int4_fused_shared_memory_bytes(m: int, k: int, group_size: int, dtype_size: int) -> int:
    if group_size in (16, 64):
        block_threads = 512 if k > 4096 else 128
        groups_in_flight = block_threads // (group_size // 4)
        return (k + groups_in_flight * 2 * group_size) * dtype_size

    if m != 1 and k <= 4096:
        block_threads = 256
        scratch_buffers = 2
    elif m == 1:
        block_threads = 512
        scratch_buffers = 2
    elif k == 15360:
        block_threads = 640
        scratch_buffers = 1
    else:
        block_threads = 1024
        scratch_buffers = 2
    groups_in_flight = block_threads // 64
    return (k + groups_in_flight * scratch_buffers * 256) * dtype_size


def _convrot_fused_shared_memory_fits(x: torch.Tensor, k: int, group_size: int) -> bool:
    if not x.is_cuda or group_size != 256:
        return True
    requested_shared = _convrot_int8_fused_shared_memory_bytes(x.shape[0], k)
    return requested_shared < _max_dynamic_shared_memory_per_block(x)


def _convrot_int4_fused_shared_memory_fits(x: torch.Tensor, k: int, group_size: int) -> bool:
    if not x.is_cuda or group_size not in (16, 64, 256):
        return True
    requested_shared = _convrot_int4_fused_shared_memory_bytes(x.shape[0], k, group_size, x.element_size())
    return requested_shared < _max_dynamic_shared_memory_per_block(x)


def _should_use_convrot_fused_kernel(x: torch.Tensor, k: int, group_size: int) -> bool:
    return (
        group_size == 256
        and k % 256 == 0
        and k <= _CONVROT_FUSED_MAX_K
        and (k <= 5120 or k >= 8192)
        and _convrot_fused_shared_memory_fits(x, k, group_size)
    )


def _should_use_convrot_dequant_kernel(x: torch.Tensor, k: int, group_size: int) -> bool:
    # Dequant rotates each group independently, so it does not need the
    # whole row staged in shared memory like ConvRot quantization does.
    return group_size in (64, 256) and k % group_size == 0 and k <= _CONVROT_FUSED_MAX_K


def get_cublas_workspace_size_bytes() -> int:
    """Return 32 MiB if using hopper, 4 MiB for all other architectures."""
    if torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 9:
        return 33_554_432
    return 4_194_304


def get_cublas_workspace() -> torch.Tensor:
    """Return call-local scratch; caching retains tensors in CUDA graph pools."""
    return torch.empty(
        get_cublas_workspace_size_bytes(),
        dtype=torch.uint8,
        device=torch.cuda.current_device(),
    )


def _empty_cuda_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device.type, device.index, dtype)
    empty = _empty_cuda_tensors.get(key)
    if empty is None:
        empty = torch.empty(0, dtype=dtype, device=device)
        _empty_cuda_tensors[key] = empty
    return empty


def _aligned16(t: torch.Tensor) -> bool:
    return t.data_ptr() % 16 == 0


def _contiguous_aligned16(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if _aligned16(t) else t.clone()


def _gemm_vector_arg(v: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """A per-channel vector as the CUTLASS epilogues read it: on device, in dtype,
    contiguous and 16-byte aligned (the row-broadcast visitors load 16-byte vectors)."""
    if v.device == device and v.dtype == dtype and v.is_contiguous() and _aligned16(v):
        return v
    return _contiguous_aligned16(v.to(device=device, dtype=dtype))


def _int8_weight_scale_arg(weight_scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if weight_scale.device == device and weight_scale.dtype == torch.float32 and weight_scale.is_contiguous():
        return weight_scale
    return weight_scale.to(device=device, dtype=torch.float32).reshape(-1).contiguous()


def _prefer_cublas_int8_fallback(
    m: int,
    n: int,
    k: int,
    device_index: int,
) -> bool:
    return False


def _wrap_for_dlpack(tensor: torch.Tensor):
    """Export tensor via DLPack without cross-stream sync.

    Works around PyTorch issue where __dlpack__(stream=None) syncs with
    the default stream, breaking CUDA graph capture on non-default streams.
    See: https://github.com/pytorch/pytorch/pull/163242

    Detaches first so nn.Parameter (requires_grad=True) inputs like bias
    export without PyTorch's gradient-tracking refusal.

    Returns a PyCapsule containing the DLTensor that nanobind can import.
    """
    # The native capsule exporter is the last step of Tensor.__dlpack__.
    # For plain, strided tensors on the current CUDA device it can be called
    # directly, with the same storage lifetime and without stream negotiation.
    if (type(tensor) is torch.Tensor and tensor.is_cuda and tensor.layout == torch.strided
            and tensor.get_device() == torch.cuda.current_device() and not tensor.is_conj()
            and not torch.overrides.has_torch_function_unary(tensor)):
        return torch.utils.dlpack.to_dlpack(tensor)
    # Keep subclass overrides and PyTorch's diagnostics for other layouts.
    if tensor.requires_grad:
        tensor = tensor.detach()
    return tensor.__dlpack__(stream=-1)


def quantize_per_tensor_fp8(
    x: torch.Tensor, scale: torch.Tensor, output_type: torch.dtype = torch.float8_e4m3fn
) -> torch.Tensor:
    input_dtype_code = DTYPE_TO_CODE[x.dtype]
    output_dtype_code = DTYPE_TO_CODE[output_type]

    if not x.is_contiguous():
        x = x.contiguous()

    result_uint8 = torch.empty(x.shape, dtype=torch.uint8, device=x.device)

    numel = x.numel()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.quantize_per_tensor_fp8(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(scale),
        _wrap_for_dlpack(result_uint8),
        input_dtype_code,
        output_dtype_code,
        numel,
        stream_ptr,
    )

    return result_uint8.view(output_type)


def dequantize_per_tensor_fp8(
    x: torch.Tensor, scale: torch.Tensor, output_type: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    assert scale.numel() == 1, "Scale must be a scalar tensor"

    input_dtype_code = DTYPE_TO_CODE[x.dtype]
    output_dtype_code = DTYPE_TO_CODE[output_type]

    result = torch.empty(x.shape, dtype=output_type, device=x.device)
    numel = x.numel()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream

    _C.dequantize_per_tensor_fp8(
        _wrap_for_dlpack(x.view(torch.uint8)),
        _wrap_for_dlpack(scale),
        _wrap_for_dlpack(result),
        input_dtype_code,
        output_dtype_code,
        numel,
        stream_ptr,
    )

    return result


def stochastic_rounding_fp8(
    x: torch.Tensor,
    rng: torch.Tensor,
    output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    output_dtype_code = DTYPE_TO_CODE[output_type]

    if not x.is_contiguous():
        x = x.contiguous()
    if not rng.is_contiguous():
        rng = rng.contiguous()

    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.stochastic_round_fp8(
        _wrap_for_dlpack(rng),
        _wrap_for_dlpack(x),
        output_dtype_code,
        x.numel(),
        stream_ptr,
    )

    return rng.view(output_type)


def quantize_nvfp4(
    x: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    epsilon: float = 0.0,
    pad_16x: bool = False,
    hi_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    # CUDA backend: uses cuBLAS tiled layout for block scales
    assert x.is_contiguous(), "Input tensor must be contiguous"

    orig_rows, orig_cols = x.shape
    if pad_16x:
        num_rows = roundup(orig_rows, 16)
        num_cols = roundup(orig_cols, 16)
    else:
        num_rows, num_cols = orig_rows, orig_cols
        assert num_rows % 16 == 0, f"num_rows must be divisible by 16, got {num_rows}"
        assert num_cols % 16 == 0, f"num_cols must be divisible by 16, got {num_cols}"

    # Allocate output tensors
    # FP4: 2 values per uint8, so output is half the column size
    qx = torch.empty((num_rows, num_cols // 2), device=x.device, dtype=torch.uint8, memory_format=torch.contiguous_format)

    # Block scales: cuBLAS tiled layout
    # One scale per 16-element block, with tiling pattern
    # Allocate as uint8 for DLPack compatibility (nanobind doesn't handle float8 well)
    # Initialize to zero to avoid garbage in padded regions
    scale_rows = roundup(num_rows, 128)
    scale_cols = roundup(num_cols // 16, 4)
    sx_uint8 = torch.zeros((scale_rows, scale_cols), device=x.device, dtype=torch.uint8)

    # Reshape scalar to 1D for nanobind compatibility
    if per_tensor_scale.dim() == 0:
        per_tensor_scale = per_tensor_scale.reshape(1)

    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.quantize_nvfp4(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(per_tensor_scale),
        _wrap_for_dlpack(qx),
        _wrap_for_dlpack(sx_uint8),
        epsilon,
        pad_16x,
        hi_first,
        stream_ptr,
    )

    # View uint8 scales as float8_e4m3fn before returning
    sx = sx_uint8.view(torch.float8_e4m3fn)

    return qx, sx


def dequantize_nvfp4(
    qx: torch.Tensor,
    per_tensor_scale: torch.Tensor,
    block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16,
    hi_first: bool = True,
) -> torch.Tensor:
    assert qx.is_contiguous(), "Input tensor must be contiguous"

    num_rows, num_cols_packed = qx.shape
    num_cols = num_cols_packed * 2  # Each uint8 contains 2 FP4 values

    output = torch.empty((num_rows, num_cols), device=qx.device, dtype=output_type)

    # Reshape scalar to 1D for nanobind compatibility
    if per_tensor_scale.dim() == 0:
        per_tensor_scale = per_tensor_scale.reshape(1)

    block_scales_uint8 = block_scales.view(torch.uint8)
    output_dtype_code = DTYPE_TO_CODE[output_type]
    stream_ptr = torch.cuda.current_stream(qx.device).cuda_stream

    _C.dequantize_nvfp4(
        _wrap_for_dlpack(qx),
        _wrap_for_dlpack(per_tensor_scale),
        _wrap_for_dlpack(block_scales_uint8),
        _wrap_for_dlpack(output),
        output_dtype_code,
        hi_first,
        stream_ptr,
    )

    return output


def quantize_int8_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with per-row scales (for activations)."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    q_2d = torch.empty_like(x_2d, dtype=torch.int8)
    scales_2d = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x.device)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream

    _C.quantize_int8_rowwise(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        stochastic_rounding is not None and stochastic_rounding > 0,
        int(stochastic_rounding or 0),
        stream_ptr,
    )

    return q_2d.reshape(orig_shape), scales_2d.reshape(*orig_shape[:-1], 1)


def quantize_int4_rowwise(
    x: torch.Tensor,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous 2D tensor to signed int4 with one float scale per row."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if x_2d.shape[-1] % 64 != 0:
        raise ValueError(f"INT4 rowwise quantization requires K divisible by 64, got {x_2d.shape[-1]}")
    q_2d = torch.empty((x_2d.shape[0], x_2d.shape[1] // 2), dtype=torch.int8, device=x.device)
    scales_2d = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x.device)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.quantize_int4_rowwise(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        stochastic_rounding is not None and stochastic_rounding > 0,
        int(stochastic_rounding or 0),
        stream_ptr,
    )
    return q_2d.reshape(*orig_shape[:-1], orig_shape[-1] // 2), scales_2d.reshape(*orig_shape[:-1], 1)


def quantize_int4_rowwise_convrot64(
    x: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused regular ConvRot rotation plus rowwise signed int4 quantization."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if group_size not in (16, 64, 256):
        raise ValueError(f"INT4 ConvRot fused quantization requires group_size 16, 64, or 256, got {group_size}")
    if x_2d.shape[-1] % group_size != 0:
        raise ValueError(f"INT4 ConvRot fused quantization requires K divisible by group_size {group_size}, got {x_2d.shape[-1]}")
    q_2d = torch.empty((x_2d.shape[0], x_2d.shape[1] // 2), dtype=torch.int8, device=x.device)
    scales_2d = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x.device)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.quantize_int4_rowwise_convrot64(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        group_size,
        stochastic_rounding is not None and stochastic_rounding > 0,
        int(stochastic_rounding or 0),
        stream_ptr,
    )
    return q_2d.reshape(*orig_shape[:-1], orig_shape[-1] // 2), scales_2d.reshape(*orig_shape[:-1], 1)


def quantize_int4_rowwise_convrot64_to_int8(
    x: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ConvRot-256 rotation plus int4-scale quantization into INT8 storage."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if group_size != 256:
        raise ValueError(f"INT4 fallback INT8 activation quantization requires group_size 256, got {group_size}")
    if x_2d.shape[-1] % group_size != 0:
        raise ValueError(f"INT4 ConvRot fallback quantization requires K divisible by {group_size}, got {x_2d.shape[-1]}")
    q_2d = torch.empty_like(x_2d, dtype=torch.int8)
    scales_2d = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x.device)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.quantize_int4_rowwise_convrot64_to_int8(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        group_size,
        stochastic_rounding is not None and stochastic_rounding > 0,
        int(stochastic_rounding or 0),
        stream_ptr,
    )
    return q_2d.reshape(*orig_shape), scales_2d.reshape(*orig_shape[:-1], 1)


def _unpack_int4_to_int8_cuda(qdata: torch.Tensor) -> torch.Tensor:
    qdata_2d = qdata.contiguous()
    output = torch.empty((qdata_2d.shape[0], qdata_2d.shape[1] * 2), dtype=torch.int8, device=qdata_2d.device)
    stream_ptr = torch.cuda.current_stream(qdata_2d.device).cuda_stream
    _C.unpack_int4_to_int8(_wrap_for_dlpack(qdata_2d), _wrap_for_dlpack(output), stream_ptr)
    return output


def _int4_weight_int8_act_gemv_dequant(
    x_int8: torch.Tensor,
    weight_packed: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if x_int8.dim() != 2:
        raise ValueError("packed INT4 weight GEMV expects a 2D INT8 activation")
    if weight_packed.dim() != 2 or x_int8.shape[1] != weight_packed.shape[1] * 2:
        raise ValueError("packed INT4 weight GEMV K dimensions do not match")

    m = x_int8.shape[0]
    n = weight_packed.shape[0]
    output = torch.empty((m, n), dtype=out_dtype, device=x_int8.device)
    x_scale_arg = x_scale.to(device=x_int8.device, dtype=torch.float32).reshape(-1, 1).contiguous()
    if x_scale_arg.shape[0] != m:
        raise ValueError(f"packed INT4 weight GEMV x_scale must have {m} values, got {x_scale_arg.shape[0]}")
    weight_scale_arg = weight_scale.to(device=x_int8.device, dtype=torch.float32).reshape(-1).contiguous()
    if weight_scale_arg.numel() != n:
        raise ValueError(f"packed INT4 weight GEMV weight_scale must have {n} values, got {weight_scale_arg.numel()}")
    bias_arg = bias if bias is not None else _empty_cuda_tensor(x_int8.device, out_dtype)
    if bias is not None and (bias.device != x_int8.device or bias.dtype != out_dtype or not bias.is_contiguous()):
        bias_arg = bias.to(device=x_int8.device, dtype=out_dtype).contiguous()

    stream_ptr = torch.cuda.current_stream(x_int8.device).cuda_stream
    _C.int4_weight_int8_act_gemv_dequant(
        _wrap_for_dlpack(x_int8),
        _wrap_for_dlpack(weight_packed.contiguous()),
        _wrap_for_dlpack(x_scale_arg),
        _wrap_for_dlpack(weight_scale_arg),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(output),
        DTYPE_TO_CODE[out_dtype],
        stream_ptr,
    )
    return output


def _int4_int8_weight_chunk_cols(m: int, n: int) -> int:
    if n <= 2560:
        return n
    if m <= 128:
        return min(n, _INT4_INT8_WEIGHT_CHUNK_N)
    return min(n, _INT4_INT8_WEIGHT_CHUNK_N)


def _w4a8_weight_chunk_cols(m: int, n: int, device_index: int) -> int:
    # Chunks keep the decoded weight in L2; one that cannot fit only adds launches. Decoding
    # N > 4096 whole on a 3080 (5 MB) is up to 20% faster at M=512 and 2-5% at M=4096.
    if (
        _cuda_device_l2_bytes(device_index) < _SMALL_L2_BYTES
        and "COMFY_KITCHEN_INT4_INT8_WEIGHT_CHUNK_N" not in os.environ
    ):
        return n
    return _int4_int8_weight_chunk_cols(m, n)


def _int4_weight_int8_act_gemm_dequant_chunked(
    x_int8: torch.Tensor,
    weight_packed: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if x_int8.dim() != 2:
        raise ValueError("chunked INT4 weight GEMM expects a 2D INT8 activation")
    if weight_packed.dim() != 2 or x_int8.shape[1] != weight_packed.shape[1] * 2:
        raise ValueError("chunked INT4 weight GEMM K dimensions do not match")
    if not x_int8.is_contiguous() or not weight_packed.is_contiguous():
        raise ValueError("chunked INT4 weight GEMM expects contiguous activation and weight tensors")

    m, k = x_int8.shape
    n = weight_packed.shape[0]
    chunk_cols = _int4_int8_weight_chunk_cols(m, n)
    output = torch.empty((m, n), dtype=out_dtype, device=x_int8.device)
    weight_workspace = torch.empty((chunk_cols, k), dtype=torch.int8, device=x_int8.device)
    acc_workspace = torch.empty((m, chunk_cols), dtype=torch.int32, device=x_int8.device)
    x_scale_arg = x_scale.to(device=x_int8.device, dtype=torch.float32).reshape(-1, 1).contiguous()
    if x_scale_arg.shape[0] != m:
        raise ValueError(f"chunked INT4 weight GEMM x_scale must have {m} values, got {x_scale_arg.shape[0]}")
    weight_scale_arg = weight_scale.to(device=x_int8.device, dtype=torch.float32).reshape(-1).contiguous()
    if weight_scale_arg.numel() != n:
        raise ValueError(f"chunked INT4 weight GEMM weight_scale must have {n} values, got {weight_scale_arg.numel()}")
    # the strided CUTLASS route reads bias in the output dtype; the hand kernel takes any
    bias_arg = (_gemm_vector_arg(bias, x_int8.device, out_dtype) if bias is not None
                else _empty_cuda_tensor(x_int8.device, out_dtype))

    stream_ptr = torch.cuda.current_stream(x_int8.device).cuda_stream
    _C.int4_weight_int8_act_gemm_dequant_chunked(
        _wrap_for_dlpack(x_int8),
        _wrap_for_dlpack(weight_packed),
        _wrap_for_dlpack(x_scale_arg),
        _wrap_for_dlpack(weight_scale_arg),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(output),
        _wrap_for_dlpack(weight_workspace),
        _wrap_for_dlpack(acc_workspace),
        _wrap_for_dlpack(get_cublas_workspace()),
        chunk_cols,
        not _cuda_device_is_turing(x_int8.get_device()),
        DTYPE_TO_CODE[out_dtype],
        stream_ptr,
    )
    return output


def _cublas_int8_mm(x: torch.Tensor, weight: torch.Tensor, stream_ptr: int) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    padded_m, padded_n = m, n
    if x.is_cuda and _cuda_device_is_turing(x.get_device()):
        padded_k = _round_up(k, 16)
        padded_n = _round_up(n, _cublas_int8_n_alignment(x))
        # GTX 16-series cuBLASLt handles up to 16 rows, then needs whole 32-row tiles.
        if m > 16 and m % 32 and _cuda_device_is_nvidia_16_series(x.get_device()):
            padded_m = _round_up(m, 32)
        if padded_m != m or padded_k != k:
            x = torch.nn.functional.pad(x, (0, padded_k - k, 0, padded_m - m))
        weight = _pad_2d_rows(_pad_2d_cols(weight, padded_k), padded_n)

    out = torch.empty((padded_m, padded_n), dtype=torch.int32, device=x.device)
    _C.cublas_gemm_int8(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(weight),
        _wrap_for_dlpack(out),
        _wrap_for_dlpack(get_cublas_workspace()),
        stream_ptr,
    )
    if padded_m != m or padded_n != n:
        return out[:m, :n].contiguous()
    return out


def _int4_linear_via_int8_values(
    x_int8: torch.Tensor,
    weight_int8: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    wxa8: bool = False,
) -> torch.Tensor:
    if x_int8.dim() != 2 or weight_int8.dim() != 2:
        raise ValueError("INT4 fallback INT8 GEMM expects 2D activation and weight tensors")
    if x_int8.shape[1] != weight_int8.shape[1]:
        raise ValueError("INT4 fallback INT8 GEMM K dimensions do not match")
    m, k = x_int8.shape
    n = weight_int8.shape[0]
    output = torch.empty((m, n), dtype=out_dtype, device=x_int8.device)

    x_scale_arg = x_scale.to(device=x_int8.device, dtype=torch.float32).reshape(-1).contiguous()
    weight_scale_arg = weight_scale.to(device=x_int8.device, dtype=torch.float32).reshape(-1).contiguous()
    if x_scale_arg.numel() != m:
        raise ValueError(f"INT4 fallback x_scale must have {m} values, got {x_scale_arg.numel()}")
    if weight_scale_arg.numel() != n:
        raise ValueError(f"INT4 fallback weight_scale must have {n} values, got {weight_scale_arg.numel()}")
    bias_arg = (_gemm_vector_arg(bias, x_int8.device, out_dtype) if bias is not None
                else _empty_cuda_tensor(x_int8.device, out_dtype))

    stream_ptr = torch.cuda.current_stream(x_int8.device).cuda_stream
    if m == 1 and k % 4 == 0 and hasattr(_C, "int8_gemv_dequant"):
        _C.int8_gemv_dequant(
            _wrap_for_dlpack(x_int8),
            _wrap_for_dlpack(weight_int8),
            _wrap_for_dlpack(x_scale_arg.reshape(1, 1)),
            _wrap_for_dlpack(weight_scale_arg),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(output),
            DTYPE_TO_CODE[out_dtype],
            stream_ptr,
        )
        return output

    if (
        _prefer_turing_fused_int8(m, n, k, wxa8=wxa8)
        and _cuda_device_should_use_turing_kernels(x_int8.get_device())
        and hasattr(_C, "cutlass_turing_int8_dequant")
    ):
        turing_output = _int8_linear_turing_quantized(
            x_int8,
            weight_int8,
            x_scale_arg,
            weight_scale_arg,
            bias_arg if bias is not None else None,
            out_dtype,
        )
        if turing_output is not None:
            return turing_output

    used_cutlass = False
    prefer_cublas_fallback = _prefer_cublas_int8_fallback(
        m,
        n,
        k,
        x_int8.get_device(),
    )
    if (
        not prefer_cublas_fallback
        and not _DISABLE_CUTLASS_INT8
        and _cuda_device_supports_cutlass_int8_dequant(x_int8)
    ):
        ws_cutlass = weight_scale_arg if weight_scale_arg.numel() == n else weight_scale_arg.expand(n).contiguous()
        used_cutlass = _C.cutlass_int8_dequant(
            _wrap_for_dlpack(x_int8),
            _wrap_for_dlpack(weight_int8),
            _wrap_for_dlpack(x_scale_arg.reshape(m, 1)),
            _wrap_for_dlpack(ws_cutlass),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(output),
            DTYPE_TO_CODE[out_dtype],
            torch.cuda.current_stream(x_int8.device).cuda_stream,
        )
    if used_cutlass:
        return output

    out_int32 = _cublas_int8_mm(x_int8, weight_int8, stream_ptr)
    _C.dequantize_int8_linear(
        out_int32,
        x_scale_arg.reshape(m, 1),
        weight_scale_arg,
        bias_arg,
        output,
        DTYPE_TO_CODE[out_dtype],
        stream_ptr,
    )
    return output


def _int8_linear_turing_quantized(
    x_qdata: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Run row-wise INT8 GEMM with Turing tensor cores and a fused scale epilogue."""
    m = x_qdata.shape[0]
    n = weight.shape[0]
    output = torch.empty((m, n), dtype=out_dtype, device=x_qdata.device)
    weight_scale_arg = weight_scale.reshape(-1)
    bias_arg = (
        bias.to(device=x_qdata.device, dtype=out_dtype).contiguous()
        if bias is not None
        else _empty_cuda_tensor(x_qdata.device, out_dtype)
    )
    used_int8 = _C.cutlass_turing_int8_dequant(
        _wrap_for_dlpack(x_qdata),
        _wrap_for_dlpack(weight),
        _wrap_for_dlpack(x_scale.reshape(-1)),
        _wrap_for_dlpack(weight_scale_arg),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(output),
        DTYPE_TO_CODE[out_dtype],
        torch.cuda.current_stream(x_qdata.device).cuda_stream,
    )
    if not used_int8:
        return None
    return output


def _int4_linear_via_int8(
    x_qdata: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    weight_int8: torch.Tensor | None = None,
) -> torch.Tensor:
    _m, k_half = x_qdata.shape
    n = weight.shape[0]
    k = k_half * 2
    x_int8 = _unpack_int4_to_int8_cuda(x_qdata)
    if x_int8.shape[0] <= _INT4_PACKED_WEIGHT_SMALL_M_MAX and hasattr(_C, "int4_weight_int8_act_gemv_dequant"):
        return _int4_weight_int8_act_gemv_dequant(x_int8, weight, x_scale, weight_scale, bias, out_dtype)
    if weight_int8 is None:
        return _int4_weight_int8_act_gemm_dequant_chunked(x_int8, weight, x_scale, weight_scale, bias, out_dtype)
    elif weight_int8.shape != (n, k) or weight_int8.dtype != torch.int8 or weight_int8.device != weight.device:
        raise ValueError("prepared INT8 fallback weight has incompatible shape, dtype, or device")
    return _int4_linear_via_int8_values(x_int8, weight_int8, x_scale, weight_scale, bias, out_dtype)


def _int4_linear_turing(
    x_qdata: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Run packed W4A4 with Turing's native m8n8k32 INT4 tensor cores."""
    m = x_qdata.shape[0]
    n = weight.shape[0]
    output = torch.empty((m, n), dtype=out_dtype, device=x_qdata.device)
    stream_ptr = torch.cuda.current_stream(x_qdata.device).cuda_stream
    bias_arg = (
        bias.to(device=x_qdata.device, dtype=torch.float32).contiguous()
        if bias is not None
        else _empty_cuda_tensor(x_qdata.device, torch.float32)
    )
    used_int4 = _C.cutlass_turing_int4_dequant(
        _wrap_for_dlpack(x_qdata),
        _wrap_for_dlpack(weight),
        _wrap_for_dlpack(x_scale),
        _wrap_for_dlpack(weight_scale),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(output),
        DTYPE_TO_CODE[out_dtype],
        stream_ptr,
    )
    if not used_int4:
        return None
    return output


def int4_linear(
    x_qdata: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Signed INT4 linear: output = (x_q @ weight.T) * x_scale * weight_scale + bias."""
    if x_qdata.dim() != 2 or weight.dim() != 2:
        raise ValueError("INT4 linear expects 2D activation and weight tensors")
    if x_qdata.shape[1] != weight.shape[1]:
        raise ValueError("INT4 linear activation/weight K dimensions do not match")
    m, k_half = x_qdata.shape
    n = weight.shape[0]
    k = k_half * 2
    output = torch.empty((m, n), dtype=out_dtype, device=x_qdata.device)
    x_scale_arg = x_scale.to(device=x_qdata.device, dtype=torch.float32).reshape(-1).contiguous()
    weight_scale_arg = weight_scale.to(device=x_qdata.device, dtype=torch.float32).reshape(-1).contiguous()
    if x_scale_arg.numel() != m:
        raise ValueError(f"INT4 x_scale must have {m} values, got {x_scale_arg.numel()}")
    if weight_scale_arg.numel() != n:
        raise ValueError(f"INT4 weight_scale must have {n} values, got {weight_scale_arg.numel()}")
    bias_arg = (_gemm_vector_arg(bias, x_qdata.device, out_dtype) if bias is not None
                else _empty_cuda_tensor(x_qdata.device, out_dtype))
    stream_ptr = torch.cuda.current_stream(x_qdata.device).cuda_stream
    if _should_use_turing_int4(x_qdata):
        turing_output = _int4_linear_turing(
            x_qdata.contiguous(),
            weight.contiguous(),
            x_scale_arg,
            weight_scale_arg,
            bias_arg if bias is not None else None,
            out_dtype,
        )
        if turing_output is not None:
            return turing_output
    if not _cuda_device_supports_native_int4_mma(x_qdata):
        return _int4_linear_via_int8(
            x_qdata.contiguous(),
            weight.contiguous(),
            x_scale_arg,
            weight_scale_arg,
            bias_arg if bias is not None else None,
            out_dtype,
        )
    used_cutlass = False
    if (
        not _DISABLE_CUTLASS_INT8
        and not _prefer_legacy_int4_kernel(m, n, k, x_qdata.get_device())
        and _cuda_device_supports_cutlass_int8_dequant(x_qdata)
        and hasattr(_C, "cutlass_int4_dequant")
    ):
        used_cutlass = _C.cutlass_int4_dequant(
            _wrap_for_dlpack(x_qdata.contiguous()),
            _wrap_for_dlpack(weight.contiguous()),
            _wrap_for_dlpack(x_scale_arg),
            _wrap_for_dlpack(weight_scale_arg),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(output),
            DTYPE_TO_CODE[out_dtype],
            stream_ptr,
        )
    if used_cutlass:
        return output
    _C.int4_linear(
        _wrap_for_dlpack(x_qdata.contiguous()),
        _wrap_for_dlpack(weight.contiguous()),
        _wrap_for_dlpack(x_scale_arg),
        _wrap_for_dlpack(weight_scale_arg),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(output),
        DTYPE_TO_CODE[out_dtype],
        stream_ptr,
    )
    return output


def prepare_int4_weight_for_int8_linear(weight: torch.Tensor) -> torch.Tensor:
    """Prepare packed signed INT4 weight as INT8 for non-native INT4 GEMM fallback."""
    if weight.dim() != 2:
        raise ValueError("prepared INT4 fallback weight expects a 2D tensor")
    return _unpack_int4_to_int8_cuda(weight)


def quantize_convrot_w4a4_weight(
    weight: torch.Tensor,
    convrot_groupsize: int = 256,
    quant_group_size: int = _INT4_GROUP_SIZE,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline ConvRot weight rotation followed by row-wise signed INT4 quantization."""
    if quant_group_size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")
    if weight.dim() != 2:
        raise ValueError(f"ConvRot W4A4 expects a 2D tensor, got shape {tuple(weight.shape)}")
    if weight.shape[-1] % convrot_groupsize != 0:
        raise ValueError(f"in_features {weight.shape[-1]} not divisible by convrot_groupsize {convrot_groupsize}")
    weight_2d = weight.contiguous()
    if (
        convrot_groupsize in (16, 64, 256)
        and hasattr(_C, "quantize_int4_rowwise_convrot64")
        and _convrot_int4_fused_shared_memory_fits(weight_2d, weight_2d.shape[-1], convrot_groupsize)
    ):
        qdata, scales = quantize_int4_rowwise_convrot64(
            weight_2d,
            convrot_groupsize,
            stochastic_rounding=stochastic_rounding,
        )
    else:
        h = _build_hadamard(convrot_groupsize, device=weight.device, dtype=weight.dtype)
        weight_rot = _rotate_weight(weight_2d, h, convrot_groupsize)
        qdata, scales = quantize_int4_rowwise(weight_rot.contiguous(), stochastic_rounding=stochastic_rounding)
    return qdata, scales.reshape(-1)


def dequantize_convrot_w4a4_weight(
    qdata: torch.Tensor,
    scales: torch.Tensor,
    convrot_groupsize: int = 256,
    quant_group_size: int = _INT4_GROUP_SIZE,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed ConvRot W4A4 weights and rotate back to original basis."""
    if quant_group_size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")
    if qdata.dim() != 2:
        raise ValueError(f"ConvRot W4A4 dequant expects 2D qdata, got shape {tuple(qdata.shape)}")
    k = qdata.shape[-1] * 2
    if k % convrot_groupsize != 0:
        raise ValueError(f"in_features {k} not divisible by convrot_groupsize {convrot_groupsize}")
    if convrot_groupsize in (16, 64, 256) and hasattr(_C, "dequantize_int4_convrot64"):
        qdata_2d = qdata.contiguous()
        scale_arg = scales.to(device=qdata.device, dtype=torch.float32).reshape(-1).contiguous()
        output = torch.empty((qdata_2d.shape[0], k), dtype=output_dtype, device=qdata.device)
        stream_ptr = torch.cuda.current_stream(qdata.device).cuda_stream
        _C.dequantize_int4_convrot64(
            _wrap_for_dlpack(qdata_2d),
            _wrap_for_dlpack(scale_arg),
            _wrap_for_dlpack(output),
            convrot_groupsize,
            stream_ptr,
        )
        return output
    w_int = _unpack_int4_row_major(qdata).to(torch.float32)
    w_rot = w_int * scales.to(device=qdata.device, dtype=torch.float32).reshape(-1, 1)
    h = _build_hadamard(convrot_groupsize, device=qdata.device, dtype=torch.float32)
    return _rotate_weight(w_rot.float(), h, convrot_groupsize).to(output_dtype)


def convrot_w4a4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    bias: torch.Tensor | None = None,
    convrot_groupsize: int = 256,
    quant_group_size: int = _INT4_GROUP_SIZE,
    linear_dtype: str = "int4",
) -> torch.Tensor:
    """Compute ``x @ W.T + bias`` using ConvRot W4A4 signed INT4 MMA."""
    if linear_dtype not in {"int4", "int8"}:
        raise ValueError(f"ConvRot W4A4 linear_dtype must be 'int4' or 'int8', got {linear_dtype!r}")
    if quant_group_size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")
    if x.shape[-1] != qweight.shape[-1] * 2:
        raise ValueError(f"Input K={x.shape[-1]} does not match qweight K={qweight.shape[-1] * 2}")
    if x.shape[-1] % convrot_groupsize != 0:
        raise ValueError(f"Input K={x.shape[-1]} not divisible by convrot_groupsize {convrot_groupsize}")

    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).contiguous()
    if linear_dtype == "int8" or not (
        _cuda_device_supports_native_int4_mma(x2d) or _should_use_turing_int4(x2d)
    ):
        if (
            convrot_groupsize == 256
            and x2d.shape[-1] % 256 == 0
            and 256 <= x2d.shape[-1] <= _CONVROT_FUSED_MAX_K
            and _convrot_fused_shared_memory_fits(x2d, x2d.shape[-1], convrot_groupsize)
        ):
            qact_int8, x_scale = quantize_int8_rowwise_convrot64(x2d, convrot_groupsize)
        elif _should_use_convrot_fused_kernel(x2d, x2d.shape[-1], convrot_groupsize):
            qact_int8, x_scale = quantize_int8_rowwise_convrot(x2d, convrot_groupsize)
        else:
            h = _build_hadamard(convrot_groupsize, device=x2d.device, dtype=x2d.dtype)
            qact_int8, x_scale = quantize_and_rotate_rowwise(x2d, h, convrot_groupsize)
        if _cuda_device_is_turing(qact_int8.get_device()):
            qweight_int8 = prepare_int4_weight_for_int8_linear(qweight.contiguous())
            out = _int4_linear_via_int8_values(
                qact_int8,
                qweight_int8,
                x_scale,
                wscales,
                bias,
                x.dtype,
            )
            return out.reshape(*orig_shape[:-1], qweight.shape[0])
        if qact_int8.shape[0] <= _INT4_PACKED_WEIGHT_SMALL_M_MAX and hasattr(_C, "int4_weight_int8_act_gemv_dequant"):
            out = _int4_weight_int8_act_gemv_dequant(
                qact_int8,
                qweight,
                x_scale,
                wscales,
                bias,
                x.dtype,
            )
            return out.reshape(*orig_shape[:-1], qweight.shape[0])
        out = _int4_weight_int8_act_gemm_dequant_chunked(
            qact_int8,
            qweight,
            x_scale,
            wscales,
            bias,
            x.dtype,
        )
        return out[: x2d.shape[0]].reshape(*orig_shape[:-1], qweight.shape[0])
    if (
        convrot_groupsize in (16, 64, 256)
        and hasattr(_C, "quantize_int4_rowwise_convrot64")
        and _convrot_int4_fused_shared_memory_fits(x2d, x2d.shape[-1], convrot_groupsize)
    ):
        qact, x_scale = quantize_int4_rowwise_convrot64(x2d, convrot_groupsize)
    else:
        h = _build_hadamard(convrot_groupsize, device=x2d.device, dtype=x2d.dtype)
        x_rot = _rotate_activation(x2d, h, convrot_groupsize).contiguous()
        qact, x_scale = quantize_int4_rowwise(x_rot)
    out = int4_linear(
        qact,
        qweight,
        x_scale,
        wscales,
        bias=bias,
        out_dtype=x.dtype,
    )
    return out[: x2d.shape[0]].reshape(*orig_shape[:-1], qweight.shape[0])


def quantize_int8_rowwise_convrot(
    x_2d: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused online ConvRot rotation + per-row INT8 quantization (single kernel).

    Avoids materializing the rotated bf16 activation in global memory. Expects a
    contiguous 2D [M, K] input with K divisible by group_size (64 or 256).
    Falls back to the staged kernel when the row exceeds the device's dynamic
    shared-memory limit.
    """
    stochastic = stochastic_rounding is not None and stochastic_rounding > 0
    if (
        group_size in (64, 256)
        and x_2d.shape[-1] % group_size == 0
        and not _w4a8_fused_quant_fits(x_2d, x_2d.shape[-1], group_size, stochastic=stochastic)
    ):
        return quantize_int8_convrot_staged(
            x_2d, group_size, stochastic_rounding=stochastic_rounding
        )
    q_2d = torch.empty_like(x_2d, dtype=torch.int8)
    scales_2d = torch.empty((x_2d.shape[0], 1), dtype=torch.float32, device=x_2d.device)
    stream_ptr = torch.cuda.current_stream(x_2d.device).cuda_stream

    _C.quantize_int8_rowwise_convrot(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        group_size,
        stochastic,
        int(stochastic_rounding or 0),
        stream_ptr,
    )

    return q_2d, scales_2d


def rotate_int8_convrot_weight(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """ConvRot weight rotation using the CUDA FHT kernel."""
    if group_size not in (64, 256) or weight.shape[-1] % group_size != 0:
        return _rotate_weight(weight, _build_hadamard(group_size, weight.device, weight.dtype), group_size)
    output = torch.empty_like(weight)
    stream_ptr = torch.cuda.current_stream(weight.device).cuda_stream
    _C.rotate_int8_convrot_weight(
        _wrap_for_dlpack(weight),
        _wrap_for_dlpack(output),
        group_size,
        stream_ptr,
    )
    return output


_W4A8_STAGED_QUANT = hasattr(_C, "quantize_w4a8_convrot")
# The staged kernel keeps only K/16 fp32 group scales in shared memory.
# Reserve room for its static arrays within the 48 KiB default block limit.
_W4A8_STAGED_MAX_K = 16 * (47 * 1024 // 4)


def _quantize_w4a8_rotated(
    rotated: torch.Tensor,
    codebook_f32: torch.Tensor,
    packed: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    stochastic_rounding: int,
) -> None:
    """Run the fused kernel on ``rotated``, writing into the given (possibly row-sliced) outputs."""
    stream_ptr = torch.cuda.current_stream(rotated.device).cuda_stream
    _C.quantize_w4a8_convrot(
        _wrap_for_dlpack(rotated.contiguous()),
        _wrap_for_dlpack(codebook_f32),
        _wrap_for_dlpack(packed),
        _wrap_for_dlpack(s_rel.view(torch.uint8)),
        _wrap_for_dlpack(s_channel),
        stochastic_rounding > 0,
        int(stochastic_rounding),
        stream_ptr,
    )


def _quantize_w4a8_staged(
    weight: torch.Tensor,
    codebook: torch.Tensor,
    convrot_groupsize: int,
    stochastic_rounding: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """Rotate + fused requant (group_size 16, fp8 s_rel), row-chunked so peak memory stays
    capped -- no full rotated copy. The kernel is per-row and s_rel/s_channel/packed are all
    per-row, so row blocks write straight into their output slices (no cross-row reduction)."""
    n, k = weight.shape
    groups = k // 16
    cb = codebook.to(device=weight.device, dtype=torch.float32).contiguous()
    packed = torch.empty(n, k // 2, dtype=torch.int8, device=weight.device)
    s_rel = torch.empty(n, groups, dtype=torch.float8_e4m3fn, device=weight.device)
    s_channel = torch.empty(n, dtype=torch.float32, device=weight.device)
    block = max(1, _QUANT_ROW_ELEM_BUDGET // max(k, 1))
    for r0 in range(0, n, block):
        r1 = min(r0 + block, n)
        rot = rotate_int8_convrot_weight(weight[r0:r1].contiguous(), convrot_groupsize)
        # offset the SR seed per block so chunks decorrelate yet stay deterministic
        seed = stochastic_rounding + r0 if stochastic_rounding > 0 else 0
        _quantize_w4a8_rotated(rot, cb, packed[r0:r1], s_rel[r0:r1], s_channel[r0:r1], seed)
        del rot
    return packed, s_rel, s_channel, None, cb


_WXA8_FUSED_QUANT = hasattr(_C, "quantize_wxa8_convrot_fused")


def _fused_quantize_wxa8(weight, bits, group_size, convrot_groupsize, codebook, stochastic_rounding):
    """One launch: ConvRot + requant from the raw weight (fp8 s_rel, no scale search). None when
    the kernel declines the dtype or shape; the caller selects a staged fallback."""
    n, k = weight.shape
    if (not _WXA8_FUSED_QUANT or convrot_groupsize != 256 or n == 0 or k == 0
            or k % 256 != 0 or k % group_size != 0):
        return None
    if weight.dtype not in (torch.float16, torch.bfloat16) and not (
        weight.dtype == torch.float32 and bits != 4 and _cuda_device_is_turing(weight.get_device())
    ):
        return None
    if bits in (3, 4):
        cb = codebook.to(device=weight.device, dtype=torch.float32).contiguous()
    else:
        cb = _empty_cuda_tensor(weight.device, torch.float32)
    packed = torch.empty(n, k * bits // 8, dtype=torch.int8, device=weight.device)
    s_rel = torch.empty(n, k // group_size, dtype=torch.float8_e4m3fn, device=weight.device)
    s_channel = torch.empty(n, dtype=torch.float32, device=weight.device)
    ok = _C.quantize_wxa8_convrot_fused(
        _wrap_for_dlpack(weight.contiguous()),
        _wrap_for_dlpack(cb),
        _wrap_for_dlpack(packed),
        _wrap_for_dlpack(s_rel.view(torch.uint8)),
        _wrap_for_dlpack(s_channel),
        bits,
        group_size,
        stochastic_rounding > 0,
        int(stochastic_rounding),
        torch.cuda.current_stream(weight.device).cuda_stream,
    )
    if not ok:
        if weight.dtype != torch.float32 or not hasattr(_C, "quantize_wxa8_rotated_fp32"):
            return None
        # A wide FP32 row can exceed SM75 shared memory. Rotate bounded row
        # blocks in global memory and keep only per-group scales in shared memory.
        block = max(1, _QUANT_ROW_ELEM_BUDGET // k)
        stream = torch.cuda.current_stream(weight.device).cuda_stream
        for start in range(0, n, block):
            rows = slice(start, start + block)
            rotated = rotate_int8_convrot_weight(_contiguous_aligned16(weight[rows]), convrot_groupsize)
            if not _C.quantize_wxa8_rotated_fp32(
                _wrap_for_dlpack(rotated), _wrap_for_dlpack(cb), _wrap_for_dlpack(packed[rows]),
                _wrap_for_dlpack(s_rel[rows].view(torch.uint8)), _wrap_for_dlpack(s_channel[rows]),
                bits, group_size, stochastic_rounding > 0, int(stochastic_rounding), stream, start,
            ):
                return None
            del rotated
    return packed, s_rel, s_channel, None, (cb if bits in (3, 4) else None)


def quantize_w4a8_int8_weight(
    weight: torch.Tensor,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    symmetric: bool = True,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    codebook: bool = True,
    codebook_tensor: torch.Tensor | None = None,
    stochastic_rounding: int = 0,
    bits: int = 4,
    scale_search: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Prepare W4A8/W6A8 (and 3/5-bit) weights: the fused CUDA requant for the default configs
    (4/3-bit symmetric codebook g16, or 6/5-bit without the quantize-time scale search; fp8
    scales). W4A8 uses staged CUDA requant when fusion is unavailable; other configs use
    chunked eager."""
    validate_w4a8_weight_shape(weight, group_size, convrot_groupsize, bits,
                              codebook_tensor if symmetric and (bits == 3 or codebook) else None)
    fused_ok = scale_dtype == torch.float8_e4m3fn and symmetric and (
        ((bits == 3 or (bits == 4 and codebook)) and group_size == 16)   # 3-bit is always codebook
        or (bits in (5, 6) and not scale_search and group_size in (16, 32, 64))
    )
    if fused_ok:
        cb = None
        if bits in (3, 4):
            cb = (codebook_tensor if codebook_tensor is not None
                  else _decide_codebook(weight, rotate_int8_convrot_weight, group_size, convrot_groupsize,
                                        levels=16 if bits == 4 else 8))
        out = _fused_quantize_wxa8(weight, bits, group_size, convrot_groupsize, cb, stochastic_rounding)
        if out is not None:
            return out
        if (bits == 4 and _W4A8_STAGED_QUANT
                and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and weight.shape[1] <= _W4A8_STAGED_MAX_K):
            return _quantize_w4a8_staged(weight, cb, convrot_groupsize, stochastic_rounding)
        codebook_tensor = cb if cb is not None else codebook_tensor
    return _quantize_w4a8_chunked(
        weight,
        rotate_int8_convrot_weight,
        group_size=group_size,
        convrot_groupsize=convrot_groupsize,
        symmetric=symmetric,
        scale_dtype=scale_dtype,
        codebook=codebook,
        codebook_override=codebook_tensor,
        stochastic_rounding=stochastic_rounding,
        bits=bits,
        scale_search=scale_search,
    )


def quantize_int8_convrot_staged(
    weight_2d: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ConvRot rotation with partial absmax followed by INT8 quantization."""
    n_groups = weight_2d.shape[-1] // group_size
    rotated = torch.empty_like(weight_2d)
    partial_absmax = torch.empty((weight_2d.shape[0], n_groups), dtype=torch.float32, device=weight_2d.device)
    q_2d = torch.empty_like(weight_2d, dtype=torch.int8)
    scales_2d = torch.empty((weight_2d.shape[0], 1), dtype=torch.float32, device=weight_2d.device)
    stream_ptr = torch.cuda.current_stream(weight_2d.device).cuda_stream
    _C.quantize_int8_convrot_staged(
        _wrap_for_dlpack(weight_2d),
        _wrap_for_dlpack(rotated),
        _wrap_for_dlpack(partial_absmax),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        group_size,
        stochastic_rounding is not None and stochastic_rounding > 0,
        int(stochastic_rounding or 0),
        stream_ptr,
    )
    return q_2d, scales_2d


def quantize_int8_rowwise_convrot64(
    weight_2d: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ConvRot row-wise INT8 quantization using 64-lane groups.

    input_act applies an activation on the way in, so an MLP's
    `linear(act(proj(x)))` never materializes act's output in bf16. For the
    gated pairs ("swiglu" on [gate | up], "situ" on [hidden | gate]) the quantized
    rows are half as wide as the input rows. "rms_norm" normalizes each row with input_act_weight
    (K elements) and input_act_eps before rotating.
    """
    k_out = weight_2d.shape[1] // _input_act_width(input_act)
    if (
        group_size == 256
        and k_out % 256 == 0
        and _convrot_int8_fused_shared_memory_bytes(weight_2d.shape[0], k_out)
        >= _max_dynamic_shared_memory_per_block(weight_2d)
    ):
        if input_act not in (None, "none"):
            act_weight_arg = (
                _act_weight_arg(input_act, input_act_weight, weight_2d.device, weight_2d.dtype)
                if input_act == "rms_norm" and input_act_weight is not None
                else None
            )
            weight_2d = _apply_input_act(weight_2d, input_act, act_weight_arg, input_act_eps)
        return quantize_int8_convrot_staged(
            weight_2d, group_size, stochastic_rounding=stochastic_rounding
        )
    q_2d = torch.empty(
        (weight_2d.shape[0], k_out),
        dtype=torch.int8, device=weight_2d.device)
    scales_2d = torch.empty((weight_2d.shape[0], 1), dtype=torch.float32, device=weight_2d.device)
    stream_ptr = torch.cuda.current_stream(weight_2d.device).cuda_stream
    act_weight_arg = _act_weight_arg(
        input_act, input_act_weight, weight_2d.device, weight_2d.dtype)
    _C.quantize_int8_rowwise_convrot64(
        _wrap_for_dlpack(weight_2d),
        _wrap_for_dlpack(q_2d),
        _wrap_for_dlpack(scales_2d),
        group_size,
        stochastic_rounding is not None and stochastic_rounding > 0,
        _input_act_code(input_act),
        int(stochastic_rounding or 0),
        _wrap_for_dlpack(act_weight_arg),
        float(input_act_eps),
        stream_ptr,
    )
    return q_2d, scales_2d


# The fused kernel holds the whole rotated row ((K + tmp) * 4 bytes) in shared
# memory. It uses a narrow 256-thread block for small K and a wide 1024-thread
# block for large K to keep enough warps resident under the single-block-per-SM
# regime. Cap K so the shared-memory request stays within the opt-in limit;
# larger rows fall back to the rotate-matmul + rowwise-quant path.
_CONVROT_FUSED_MAX_K = 16384

# Set COMFY_KITCHEN_DISABLE_CUTLASS=1 to force the cuBLAS int8 GEMM + separate
# dequant path (for benchmarking against the CUTLASS fused kernel).
_DISABLE_CUTLASS_INT8 = os.environ.get("COMFY_KITCHEN_DISABLE_CUTLASS", "0") == "1"


def quantize_int8_tensorwise(
    x: torch.Tensor,
    scale: torch.Tensor | float | str | None = None,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to INT8 with a single tensor-wise scale."""
    return eager_quantize_int8_tensorwise(x, scale=scale, stochastic_rounding=stochastic_rounding)


def dequantize_int8_simple(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize INT8 tensor with scale."""
    return dequantize_int8_simple_dtype(q, scale, DTYPE_TO_CODE[torch.float32])


def dequantize_int8_simple_dtype(q: torch.Tensor, scale: torch.Tensor, output_dtype_code: int) -> torch.Tensor:
    """Dequantize INT8 tensor with scale into the requested floating output dtype."""
    if not q.is_contiguous():
        q = q.contiguous()

    scale_mode = -1
    inner_dim = q.shape[-1] if q.dim() > 0 else 1
    if scale.numel() == 1:
        scale_mode = 0
    elif tuple(scale.shape) == tuple(q.shape):
        scale_mode = 1
    elif (
        q.dim() > 0
        and scale.dim() == q.dim()
        and tuple(scale.shape[:-1]) == tuple(q.shape[:-1])
        and scale.shape[-1] == 1
    ):
        scale_mode = 2

    if scale_mode < 0:
        return eager_dequantize_int8_simple(q, scale).to(DTYPE_CODE_TO_DTYPE[output_dtype_code])

    scale = scale.to(device=q.device, dtype=torch.float32).contiguous()
    output_dtype = DTYPE_CODE_TO_DTYPE[output_dtype_code]
    output = torch.empty(q.shape, dtype=output_dtype, device=q.device)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    _C.dequantize_int8_simple(
        _wrap_for_dlpack(q),
        _wrap_for_dlpack(scale.reshape(-1)),
        _wrap_for_dlpack(output),
        inner_dim,
        scale_mode,
        stream_ptr,
    )
    return output


def quantize_and_rotate_rowwise(
    x: torch.Tensor,
    h: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Online activation rotation followed by CUDA row-wise quantization."""
    x_rot = _rotate_activation(x, h, group_size)
    return quantize_int8_rowwise(x_rot, stochastic_rounding=stochastic_rounding)


def quantize_int8_convrot_weight(
    weight: torch.Tensor,
    group_size: int,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline ConvRot weight rotation followed by row-wise INT8 quantization.

    Uses the fused ConvRot CUDA kernel when it matches the linear path's launch
    heuristics, otherwise falls back to explicit rotation plus row-wise quantize.
    """
    if weight.dim() != 2:
        raise ValueError("ConvRot INT8 weight quantization expects a 2D weight tensor")

    weight_2d = weight.contiguous()
    k = weight_2d.shape[-1]
    if (
        group_size == 256
        and k % 256 == 0
        and 256 <= k <= _CONVROT_FUSED_MAX_K
        and _convrot_fused_shared_memory_fits(weight_2d, k, group_size)
    ):
        return quantize_int8_rowwise_convrot64(weight_2d, group_size, stochastic_rounding=stochastic_rounding)

    if (
        group_size == 256
        and k % 256 == 0
        and 1024 <= k < 8192
    ):
        return quantize_int8_convrot_staged(weight_2d, group_size, stochastic_rounding=stochastic_rounding)

    if _should_use_convrot_fused_kernel(weight_2d, k, group_size):
        return quantize_int8_rowwise_convrot(weight_2d, group_size, stochastic_rounding=stochastic_rounding)

    if group_size in (64, 256) and k % group_size == 0:
        return quantize_int8_convrot_staged(weight_2d, group_size, stochastic_rounding=stochastic_rounding)

    h = _build_hadamard(group_size, device=weight_2d.device, dtype=weight_2d.dtype)
    return quantize_int8_rowwise(_rotate_weight(weight_2d, h, group_size), stochastic_rounding=stochastic_rounding)


def dequantize_int8_convrot_weight(q: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dequantize ConvRot INT8 weights and rotate them back to the original basis."""
    return dequantize_int8_convrot_weight_dtype(q, scale, group_size, DTYPE_TO_CODE[torch.float32])


def dequantize_int8_convrot_weight_dtype(
    q: torch.Tensor, scale: torch.Tensor, group_size: int, output_dtype_code: int
) -> torch.Tensor:
    """Dequantize ConvRot INT8 weights and rotate them back into the requested dtype."""
    if q.dim() != 2:
        raise ValueError("ConvRot INT8 weight dequantization expects a 2D q tensor")

    q_2d = q.contiguous()
    k = q_2d.shape[-1]
    output_dtype = DTYPE_CODE_TO_DTYPE[output_dtype_code]
    if _should_use_convrot_dequant_kernel(q_2d, k, group_size):
        scale_arg = scale.to(device=q_2d.device, dtype=torch.float32).reshape(-1).contiguous()
        output = torch.empty(q_2d.shape, dtype=output_dtype, device=q_2d.device)
        stream_ptr = torch.cuda.current_stream(q_2d.device).cuda_stream
        _C.dequantize_int8_convrot_weight(
            _wrap_for_dlpack(q_2d),
            _wrap_for_dlpack(scale_arg),
            _wrap_for_dlpack(output),
            group_size,
            stream_ptr,
        )
        return output

    h = _build_hadamard(group_size, device=q_2d.device, dtype=torch.float32)
    return _rotate_weight(dequantize_int8_simple(q_2d, scale), h, group_size).to(output_dtype)


def int8_gemv_dequant(
    x_qdata: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Single-row INT8 GEMV with fused dequantization."""
    out = torch.empty((1, weight.shape[0]), dtype=out_dtype, device=x_qdata.device)
    bias_arg = bias if bias is not None else _empty_cuda_tensor(x_qdata.device, out_dtype)
    if bias is not None and (bias.device != x_qdata.device or bias.dtype != out_dtype or not bias.is_contiguous()):
        bias_arg = bias.to(device=x_qdata.device, dtype=out_dtype).contiguous()
    stream_ptr = torch.cuda.current_stream(x_qdata.device).cuda_stream
    _C.int8_gemv_dequant(
        _wrap_for_dlpack(x_qdata),
        _wrap_for_dlpack(weight),
        _wrap_for_dlpack(x_scale),
        _wrap_for_dlpack(weight_scale),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(out),
        DTYPE_TO_CODE[out_dtype],
        stream_ptr,
    )
    return out


def quantize_mxfp8(
    x: torch.Tensor,
    pad_32x: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous(), "Input tensor must be contiguous"

    orig_rows, orig_cols = x.shape
    if pad_32x:
        num_rows = roundup(orig_rows, 32)
        num_cols = roundup(orig_cols, 32)
    else:
        num_rows, num_cols = orig_rows, orig_cols
        assert num_rows % 32 == 0, f"num_rows must be divisible by 32, got {num_rows}"
        assert num_cols % 32 == 0, f"num_cols must be divisible by 32, got {num_cols}"

    qx = torch.empty((num_rows, num_cols), device=x.device, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)

    scale_rows = roundup(num_rows, 128)
    scale_cols = roundup(num_cols // 32, 4)
    sx_uint8 = torch.zeros((scale_rows, scale_cols), device=x.device, dtype=torch.uint8)

    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.quantize_mxfp8(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(qx),
        _wrap_for_dlpack(sx_uint8),
        pad_32x,
        stream_ptr,
    )

    # View uint8 scales as float8_e8m0fnu before returning
    sx = sx_uint8.view(torch.float8_e8m0fnu)

    return qx, sx


def scaled_mm_nvfp4(
    a: torch.Tensor,
    b: torch.Tensor,
    tensor_scale_a: torch.Tensor,
    tensor_scale_b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    bias: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    alpha: torch.Tensor = None,
) -> torch.Tensor:
    # CUDA backend: cuBLAS FP4 GEMM (TN layout, K%32==0, N%8==0 required)
    # Scale layout: (RoundUp(M/N, 128), RoundUp(K//16, 4)) in swizzled format
    # See: https://docs.nvidia.com/cuda/cublas/index.html?highlight=fp4#d-block-quantization
    accumulate: bool = False
    block_length: int = 16

    # Convert Parameters to Tensors for nanobind compatibility (do this early)
    if isinstance(tensor_scale_a, torch.nn.Parameter):
        tensor_scale_a = tensor_scale_a.data
    if isinstance(tensor_scale_b, torch.nn.Parameter):
        tensor_scale_b = tensor_scale_b.data

    if alpha is None:
        alpha = tensor_scale_a * tensor_scale_b
    elif isinstance(alpha, torch.nn.Parameter):
        alpha = alpha.data

    # Ensure alpha is float32 and 1D with shape [1] for nanobind compatibility
    if alpha.dtype != torch.float32:
        alpha = alpha.to(torch.float32)
    if alpha.dim() == 0:
        alpha = alpha.reshape(1)

    # Convert remaining Parameters to Tensors for nanobind compatibility
    if isinstance(a, torch.nn.Parameter):
        a = a.data
    if isinstance(b, torch.nn.Parameter):
        b = b.data
    if isinstance(block_scale_a, torch.nn.Parameter):
        block_scale_a = block_scale_a.data
    if isinstance(block_scale_b, torch.nn.Parameter):
        block_scale_b = block_scale_b.data

    m, k_a = a.shape
    n, k_b = b.shape
    assert k_a == k_b, "Matrix dimensions do not match"

    # k is the number of FP4 elements in a row of a and b
    k = 2 * k_a  # 2 FP4 in 1 uint8 container

    out = torch.empty(m, n, dtype=out_dtype, device=a.device)

    # N must be aligned for cuBLAS (K alignment covered by constraint DivisibleBy(16))
    assert n % 8 == 0, "B tensor must have 8 alignment in N dimension"

    # Check scale layout
    assert block_scale_a.dtype == block_scale_b.dtype, "A and B scale dtype must match"

    if block_scale_a.dtype == torch.float8_e8m0fnu:
        # MXFP4: scales are E8M0, and stored in torch.uint8
        assert block_length == 32, "MXFP4 only supports block length 32"
        raise ValueError("MXFP4 is not supported yet for cuBLAS in CUDA 12.9")
    elif block_scale_a.dtype == torch.float8_e4m3fn:
        # NVFP4: scales are E4M3, and stored in torch.float8_e4m3fn
        assert block_length == 16, "NVFP4 only supports block length 16"
        assert alpha is not None, "alpha must be provided for NVFP4"
        assert alpha.dtype == torch.float32, "alpha must be float32"
        assert alpha.numel() == 1, "alpha must be a scalar"
    else:
        raise ValueError(f"Unsupported scale dtype: {block_scale_a.dtype}")

    roundup_m = roundup(m, 128)
    roundup_n = roundup(n, 128)
    # k is multiple of 32, so k / block_length is integer,
    roundup_sk = roundup(k // block_length, 4)

    assert block_scale_a.dim() == 2, "Invalid A scale shape"
    assert block_scale_a.size() == (roundup_m, roundup_sk), "Invalid A scale shape"

    assert block_scale_b.dim() == 2, "Invalid B scale shape"
    assert block_scale_b.size() == (roundup_n, roundup_sk), "Invalid B scale shape"

    if bias is None:
        bias = torch.Tensor()
    else:
        assert bias.dtype in (
            torch.float16,
            torch.bfloat16,
        ), "Only fp16 and bfloat16 bias are supported."

    # NVFP4/MXFP4 in sm100 supports TN layout only
    _transa, _transb = True, False

    # View float8 scales as uint8 for passing to C++
    block_scale_b_uint8 = block_scale_b.view(torch.uint8)
    block_scale_a_uint8 = block_scale_a.view(torch.uint8)

    out_dtype_code = DTYPE_TO_CODE[out_dtype]

    stream_ptr = torch.cuda.current_stream(a.device).cuda_stream

    # Handle empty bias
    if bias is None or bias.numel() == 0:
        bias = torch.empty(0, device=a.device, dtype=torch.float16)
    else:
        # Convert Parameter to Tensor for nanobind compatibility
        if isinstance(bias, torch.nn.Parameter):
            bias = bias.data

    _C.cublas_gemm_blockwise_fp4(
        _wrap_for_dlpack(b),
        _wrap_for_dlpack(block_scale_b_uint8),
        _wrap_for_dlpack(a),
        _wrap_for_dlpack(block_scale_a_uint8),
        _wrap_for_dlpack(out),
        out_dtype_code,
        _wrap_for_dlpack(bias),
        _wrap_for_dlpack(get_cublas_workspace()),
        accumulate,
        _wrap_for_dlpack(alpha),
        stream_ptr,
    )

    return out


def fp16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUTLASS fp16-accumulate GEMM with fused bias/residual; cuBLAS when the
    kernel cannot serve the shape.
    """
    if residual is not None and residual_scale is None:
        raise ValueError("fp16_linear: residual requires residual_scale")

    orig_shape = x.shape
    x_2d = x if x.dim() == 2 and x.is_contiguous() else x.reshape(-1, x.shape[-1]).contiguous()
    m = x_2d.shape[0]
    n = weight.shape[0]

    # cuBLAS fills the T4 more efficiently on wide, short FP16 projections.
    # GTX 16-series cards get better throughput from the fused SM75 tile.
    if (128 <= m <= 512 and n >= 4096 and x.shape[-1] >= 2048
            and x.is_cuda and _cuda_device_should_use_turing_kernels(x.get_device())):
        return _apply_residual(torch.nn.functional.linear(x, weight, bias), residual, residual_scale)

    supported = (
        x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.is_cuda
        and weight.device == x.device
        # the kernels issue 16-byte vector loads; misaligned views must fall back
        and _aligned16(x_2d)
        and _aligned16(weight)
        and (bias is None or bias.dtype == torch.float16)
        and (residual is None or (residual.dtype == torch.float16
                                  and residual_scale.dtype == torch.float16
                                  and _aligned16(residual)))
    )
    if not supported:
        out = torch.nn.functional.linear(x, weight, bias)
        return _apply_residual(out, residual, residual_scale)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    bias_arg = (_gemm_vector_arg(bias, x.device, torch.float16) if bias is not None
                else _empty_cuda_tensor(x.device, torch.float16))
    resid_2d = residual
    if residual is not None and (residual.shape != (m, n) or not residual.is_contiguous()):
        resid_2d = residual.reshape(m, n).contiguous()
    if resid_2d is None or not _C.cutlass_fp16_linear_residual(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(weight),
        _wrap_for_dlpack(bias_arg),
        _wrap_for_dlpack(_gemm_vector_arg(residual_scale, x.device, torch.float16)),
        _wrap_for_dlpack(resid_2d),
        _wrap_for_dlpack(out),
        stream_ptr,
    ):
        ok = _C.cutlass_fp16_linear(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(weight),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(out),
            stream_ptr,
        )
        if not ok:
            out = torch.nn.functional.linear(x_2d, weight, bias)
        out = _apply_residual(out, resid_2d, residual_scale)

    return out if len(orig_shape) == 2 else out.reshape(*orig_shape[:-1], n)


def _w4a8_cluster_quantizer_ok(k: int, input_act: str | None, device: torch.device) -> bool:
    """Whether the single-launch ConvRot quantizer of the streamed W4A8 decode (sm_90
    clusters, at most four passes of 8 x 8 groups) covers act(x) for a K-wide row."""
    return (
        device.type == "cuda"
        and input_act in (None, "swiglu", "rms_norm")
        and k % 256 == 0
        and k <= 256 * 8 * 8 * 4
        and _cuda_device_capability(device.index)[0] >= 9
    )


def _w4a8_mma_linear(
    x_2d, rotated, partial_absmax, act_weight, input_act_eps, input_act, xq, xs,
    qdata, s_channel, bias_float, resid_2d, resid_scale, out,
    convrot_groupsize, group_size, output_dtype_code, stream_ptr, decode_lut, codebook,
):
    """Quantize x_2d and run the streamed MMA GEMM into out."""
    m, n = out.shape
    # Call-local split-K sums and counters also isolate independently replayed graphs.
    # The C++ binding zeroes it (inside the cluster quantizer or via cudaMemsetAsync).
    scratch = torch.empty(m * n + n // 16, dtype=torch.int32, device=out.device)
    workspace, counters = scratch[:m * n].view(m, n), scratch[m * n:]
    used = _C.w4a8_codebook_mma_linear(
        _wrap_for_dlpack(x_2d),
        _wrap_for_dlpack(rotated) if rotated is not None else None,
        _wrap_for_dlpack(partial_absmax) if partial_absmax is not None else None,
        _wrap_for_dlpack(act_weight) if act_weight is not None else None,
        float(input_act_eps),
        _input_act_code(input_act),
        _wrap_for_dlpack(xq),
        _wrap_for_dlpack(qdata),
        _wrap_for_dlpack(decode_lut) if decode_lut is not None else None,
        _wrap_for_dlpack(s_channel),
        _wrap_for_dlpack(xs),
        _wrap_for_dlpack(bias_float) if bias_float is not None else None,
        _wrap_for_dlpack(resid_2d) if resid_2d is not None else None,
        _wrap_for_dlpack(resid_scale) if resid_scale is not None else None,
        _wrap_for_dlpack(workspace),
        _wrap_for_dlpack(counters),
        _wrap_for_dlpack(out),
        convrot_groupsize,
        group_size,
        output_dtype_code,
        stream_ptr,
        _wrap_for_dlpack(codebook) if codebook is not None else None,
    )
    if not used:
        raise RuntimeError("MMA-packed W4A8 weight is unsupported on this device")


def _act_weight_arg(input_act, input_act_weight, device, dtype: torch.dtype) -> torch.Tensor:
    """The fused quantizer's act-weight operand: the norm weight for acts
    that carry one, the empty placeholder otherwise."""
    if input_act == "rms_norm" and input_act_weight is not None:
        return input_act_weight.to(device=device, dtype=dtype).contiguous()
    return _empty_cuda_tensor(device, dtype)


def int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    convrot: bool = False,
    convrot_groupsize: int = 256,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if residual is not None and residual_scale is None:
        raise ValueError("int8_linear: residual requires residual_scale")
    orig_shape = x.shape
    x_2d = x if x.dim() == 2 and x.is_contiguous() else x.reshape(-1, x.shape[-1]).contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream

    # Only the fused ConvRot quantizer can absorb the activation; every other
    # route applies it eagerly here and proceeds unchanged, so all paths agree.
    # k_act is the activated (quantized) row width: swiglu halves the raw row.
    k_act = x_2d.shape[-1] // _input_act_width(input_act)
    _fused_convrot_ok = (
        convrot
        and convrot_groupsize == 256
        and k_act % 256 == 0
        and 256 <= k_act <= _CONVROT_FUSED_MAX_K
        and _convrot_fused_shared_memory_fits(x_2d, k_act, convrot_groupsize)
    )
    if input_act not in (None, "none") and not _fused_convrot_ok:
        x_2d = _apply_input_act(x_2d, input_act, input_act_weight, input_act_eps)
        input_act = None

    m = x_2d.shape[0]
    k = k_act
    n, k_w = weight.shape
    assert k == k_w, "Input and weight inner dimensions must match"

    out_dtype = out_dtype or x.dtype
    output_dtype_code = DTYPE_TO_CODE[out_dtype]
    is_2d_output = len(orig_shape) == 2

    # The residual is fused into the CUTLASS epilogue and the M=1 GEMV when those
    # paths run; every other route applies it eagerly here so all paths agree.
    fused_residual_done = False

    def _gemv_residual_args():
        # the GEMV epilogue takes residual [1, n] and scale [n] in the output dtype;
        # anything broadcast is left to the eager addcmul in _finish
        nonlocal fused_residual_done
        if (residual is None or residual.dtype != out_dtype or residual_scale.dtype != out_dtype
                or residual.numel() != n or residual_scale.numel() != n):
            return None, None
        fused_residual_done = True
        return (_wrap_for_dlpack(residual.reshape(1, n).contiguous()),
                _wrap_for_dlpack(_gemm_vector_arg(residual_scale, x.device, out_dtype)))

    def _finish(o):
        if not fused_residual_done:
            o = _apply_residual(o, None if residual is None else residual.reshape(o.shape),
                                residual_scale)
        return o if is_2d_output else o.reshape(*orig_shape[:-1], n)

    # The fused GEMV needs aligned weight rows and an extra shared-memory INT8 row.
    convrot_m1_supported = (
        m == 1
        and _fused_convrot_ok
        and weight.data_ptr() % 16 == 0
        and _convrot_int8_fused_shared_memory_bytes(m, k) + k < _max_dynamic_shared_memory_per_block(x_2d)
        # For Turing graph replay, share one quantized row across the GEMV
        # blocks of the wide Qwen/ACE projections. Eager keeps one launch.
        and not (k in (2048, 6144) and n >= 2048 and x.dtype == out_dtype == torch.float32
                 and _cuda_device_is_turing(x.get_device()) and torch.cuda.is_current_stream_capturing())
    )
    nonconvrot_m1_supported = (
        m == 1
        and not convrot
        and k % 4 == 0
        and (k <= 2560 or (k == 6144 and n <= 128))
    )
    # ConvRot M=1 runs the quantizer (with any input activation) inside the GEMV;
    # the non-ConvRot M=1 path still quantizes separately, so it needs a plain input.
    if convrot_m1_supported or (input_act in (None, "none") and nonconvrot_m1_supported):
        if convrot_m1_supported:
            # quantizer fused into the GEMV: no int8 scratch
            x_qdata = _empty_cuda_tensor(x.device, torch.int8)
            x_scale = _empty_cuda_tensor(x.device, torch.float32)
            act_weight_arg = _act_weight_arg(input_act, input_act_weight, x.device, x_2d.dtype)
        else:
            x_qdata = torch.empty((1, k), dtype=torch.int8, device=x.device)
            x_scale = torch.empty((1, 1), dtype=torch.float32, device=x.device)
            act_weight_arg = _empty_cuda_tensor(x.device, x_2d.dtype)
        weight_scale = _int8_weight_scale_arg(weight_scale, x.device)
        out = torch.empty((1, n), dtype=out_dtype, device=x.device)
        bias_arg = bias if bias is not None else _empty_cuda_tensor(x.device, out_dtype)
        if bias is not None and (bias.device != x.device or bias.dtype != out_dtype or not bias.is_contiguous()):
            bias_arg = bias.to(device=x.device, dtype=out_dtype).contiguous()
        resid_arg, resid_scale_arg = _gemv_residual_args()
        _C.int8_linear_m1(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(x_qdata),
            _wrap_for_dlpack(x_scale),
            _wrap_for_dlpack(weight),
            _wrap_for_dlpack(weight_scale),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(out),
            output_dtype_code,
            convrot,
            convrot_groupsize,
            _input_act_code(input_act),
            _wrap_for_dlpack(act_weight_arg),
            float(input_act_eps),
            stream_ptr,
            residual=resid_arg,
            residual_scale=resid_scale_arg,
        )
        return _finish(out)

    # cuBLAS INT8 GEMM requires row-wise quantized activations and tensor-wise quantized weights.
    if convrot:
        # Fused wins for small K (narrow block) and large K (wide block); the
        # 5120 < K < 8192 band loses to the rotate-matmul path on both, so skip
        # it. (Real model hidden dims avoid that band anyway.)
        if _fused_convrot_ok:
            x_qdata = torch.empty((m, k), dtype=torch.int8, device=x.device)
            x_scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
            act_weight_arg = _act_weight_arg(
                input_act, input_act_weight, x.device, x_2d.dtype)
            _C.quantize_int8_rowwise_convrot64(
                _wrap_for_dlpack(x_2d),
                _wrap_for_dlpack(x_qdata),
                _wrap_for_dlpack(x_scale),
                convrot_groupsize,
                False,
                _input_act_code(input_act),
                0,
                _wrap_for_dlpack(act_weight_arg),
                float(input_act_eps),
                stream_ptr,
            )
        elif _should_use_convrot_fused_kernel(x_2d, k, convrot_groupsize):
            # Fused single-kernel rotation + row-wise quant (no bf16 HBM round-trip).
            x_qdata, x_scale = quantize_int8_rowwise_convrot(x_2d, convrot_groupsize)
        else:
            # Fallback: standalone rotation matmul, then row-wise quant.
            h = _build_hadamard(convrot_groupsize, device=x_2d.device, dtype=x_2d.dtype)
            x_qdata, x_scale = quantize_and_rotate_rowwise(x_2d, h, convrot_groupsize)
    else:
        x_qdata = torch.empty((m, k), dtype=torch.int8, device=x.device)
        x_scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        if (2 < m <= 128 and n % 16 == 0 and k % 16 == 0 and _cuda_device_is_turing(x.get_device())
                and (_cuda_device_should_use_turing_kernels(x.get_device()) or n * k <= 1024 * 1024)
                and hasattr(_C, "quantize_turing_int8_linear")):
            out = torch.empty((m, n), dtype=out_dtype, device=x.device)
            ws = _int8_weight_scale_arg(weight_scale, x.device)
            bias_arg = _gemm_vector_arg(bias, x.device, out_dtype) if bias is not None else None
            used = _C.quantize_turing_int8_linear(
                _wrap_for_dlpack(x_2d), _wrap_for_dlpack(weight), _wrap_for_dlpack(ws),
                _wrap_for_dlpack(bias_arg) if bias_arg is not None else None,
                _wrap_for_dlpack(x_qdata), _wrap_for_dlpack(x_scale), _wrap_for_dlpack(out), stream_ptr)
            if used:
                return _finish(out)
        _C.quantize_int8_rowwise(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(x_qdata),
            _wrap_for_dlpack(x_scale),
            False,
            0,
            stream_ptr,
        )

    if (m == 1 and k % 4 == 0) or (m == 2 and k % 16 == 0):
        # The two-row kernel uses 16-byte loads, including for contiguous views.
        if m == 2 and not _aligned16(weight):
            weight = weight.clone()
        weight_scale = _int8_weight_scale_arg(weight_scale, x.device)
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
        bias_arg = bias if bias is not None else _empty_cuda_tensor(x.device, out_dtype)
        if bias is not None and (bias.device != x.device or bias.dtype != out_dtype or not bias.is_contiguous()):
            bias_arg = bias.to(device=x.device, dtype=out_dtype).contiguous()
        if m == 1:
            resid_arg, resid_scale_arg = _gemv_residual_args()
        else:
            resid_arg = resid_scale_arg = None
        _C.int8_gemv_dequant(
            _wrap_for_dlpack(x_qdata),
            _wrap_for_dlpack(weight),
            _wrap_for_dlpack(x_scale),
            _wrap_for_dlpack(weight_scale),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(out),
            output_dtype_code,
            stream_ptr,
            residual=resid_arg,
            residual_scale=resid_scale_arg,
        )
        return _finish(out)

    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    weight_scale = _int8_weight_scale_arg(weight_scale, x.device)
    bias_arg = (_gemm_vector_arg(bias, x.device, out_dtype) if bias is not None
                else _empty_cuda_tensor(x.device, out_dtype))

    if (
        _prefer_turing_fused_int8(m, n, k)
        and _cuda_device_should_use_turing_kernels(x_qdata.get_device())
        and hasattr(_C, "cutlass_turing_int8_dequant")
    ):
        turing_out = _int8_linear_turing_quantized(
            x_qdata,
            weight,
            x_scale,
            weight_scale,
            bias_arg if bias is not None else None,
            out_dtype,
        )
        if turing_out is not None:
            return _finish(turing_out)

    used_cutlass = False
    if (
        not _DISABLE_CUTLASS_INT8
        and out_dtype == torch.bfloat16
        and weight_scale.numel() == 1
        and m >= 1024
        and k <= 131071  # Keep every signed INT8 dot within INT32.
        and residual is None
        and _cuda_device_capability(x_qdata.get_device()) in ((9, 0), (10, 0))
        and hasattr(_C, "cutlass_int8_dequant_scalar")
    ):
        used_cutlass = _C.cutlass_int8_dequant_scalar(
            _wrap_for_dlpack(x_qdata),
            _wrap_for_dlpack(weight),
            _wrap_for_dlpack(x_scale),
            _wrap_for_dlpack(weight_scale),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(out),
            stream_ptr,
        )
    prefer_cublas_fallback = _prefer_cublas_int8_fallback(
        m,
        n,
        k,
        x_qdata.get_device(),
    )
    if (
        not used_cutlass
        and not prefer_cublas_fallback
        and not _DISABLE_CUTLASS_INT8
        and _cuda_device_supports_cutlass_int8_dequant(x_qdata)
    ):
        ws_cutlass = weight_scale if weight_scale.numel() == n else weight_scale.expand(n).contiguous()
        # the residual is fused only in the output dtype and 16-byte aligned
        # (the epilogue's vector loads); the per-channel scale is realigned instead
        resid_2d = None
        if residual is not None and residual.dtype == out_dtype and residual_scale.dtype == out_dtype:
            resid_2d = residual.reshape(m, n).contiguous()
            if not _aligned16(resid_2d):
                resid_2d = None
        if resid_2d is not None:
            used_cutlass = _C.cutlass_int8_dequant_residual(
                _wrap_for_dlpack(x_qdata),
                _wrap_for_dlpack(weight),
                _wrap_for_dlpack(x_scale),
                _wrap_for_dlpack(ws_cutlass),
                _wrap_for_dlpack(bias_arg),
                _wrap_for_dlpack(_gemm_vector_arg(residual_scale, x.device, out_dtype)),
                _wrap_for_dlpack(resid_2d),
                _wrap_for_dlpack(out),
                output_dtype_code,
                stream_ptr,
            )
            fused_residual_done = used_cutlass
        if not used_cutlass:
            used_cutlass = _C.cutlass_int8_dequant(
                _wrap_for_dlpack(x_qdata),
                _wrap_for_dlpack(weight),
                _wrap_for_dlpack(x_scale),
                _wrap_for_dlpack(ws_cutlass),
                _wrap_for_dlpack(bias_arg),
                _wrap_for_dlpack(out),
                output_dtype_code,
                stream_ptr,
            )
    if not used_cutlass:
        # Fallback: cuBLAS int8 GEMM (int32) + separate dequant kernel.
        out_int32 = _cublas_int8_mm(x_qdata, weight, stream_ptr)
        _C.dequantize_int8_linear(
            _wrap_for_dlpack(out_int32),
            _wrap_for_dlpack(x_scale),
            _wrap_for_dlpack(weight_scale),
            _wrap_for_dlpack(bias_arg),
            _wrap_for_dlpack(out),
            output_dtype_code,
            stream_ptr,
        )

    return _finish(out)


def _dequant_int4_grouped_to_int8(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    codebook: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    """Native decode of packed INT4/INT6 storage to the grouped INT8 grid the GEMM consumes
    (bit-exact with the eager decode). Shared by dequantize and the 2-pass linear."""
    qdata = _contiguous_aligned16(qdata)
    s_rel = s_rel.contiguous()
    n, k, _bits = _w4a8_geometry(qdata, s_rel, group_size)
    out = torch.empty(n, k, dtype=torch.int8, device=qdata.device)
    codebook_arg = _wrap_for_dlpack(codebook.contiguous()) if codebook is not None else None
    stream_ptr = torch.cuda.current_stream(qdata.device).cuda_stream
    if s_rel.dtype == torch.float8_e4m3fn:
        _C.dequant_int4_grouped_to_int8_e4m3(
            _wrap_for_dlpack(qdata),
            _wrap_for_dlpack(s_rel.view(torch.uint8)),
            codebook_arg,
            _wrap_for_dlpack(out),
            group_size,
            stream_ptr,
        )
    else:
        if s_rel.dtype != torch.float32:
            s_rel = s_rel.to(torch.float32)
        _C.dequant_int4_grouped_to_int8(
            _wrap_for_dlpack(qdata),
            _wrap_for_dlpack(s_rel),
            codebook_arg,
            _wrap_for_dlpack(out),
            group_size,
            stream_ptr,
        )
    return out


def dequantize_w4a8_int8_weight(
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None = None,
    correction: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize W4A8 weights with native CUDA decode and ConvRot operations."""
    validate_w4a8_operands(
        qdata,
        s_rel,
        s_channel,
        codebook,
        correction,
        group_size,
        convrot_groupsize,
    )
    int8_weight = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    weight_rotated = _dequantize_w4a8_int8_weight_from_int8(
        int8_weight,
        s_channel,
        correction,
        group_size,
        output_dtype,
    )
    return rotate_int8_convrot_weight(weight_rotated.contiguous(), convrot_groupsize).to(output_dtype)


def pack_w4a8_mma_weight_(dest: torch.Tensor, s_rel: torch.Tensor):
    """Canonical codes at dest's start -> packed records in the same storage.

    Scratch is the saved group scales plus the bottom slabs whose records overlap
    their codes. All work runs on the caller's stream; the output keeps slab/K
    order without a global permutation.
    """
    n, groups = s_rel.shape
    k = groups * 16
    bits = _mma_bits(dest.numel(), n, k)
    _pack_w4a8_mma_records_(dest, s_rel.view(torch.uint8).clone(), [0], [n], bits)


def _pack_w4a8_mma_records_(data: torch.Tensor, scales: torch.Tensor, offsets: list[int], rows: list[int], bits: int):
    # scales: uint8 [N, K / 16], already saved outside data. Segment s holds rows[s]
    # canonical rows at byte offsets[s] of data, the first at 0, in row order; the
    # records replace data's start. A segment's bottom slabs whose records would
    # overlap or sit below their own codes are saved in scratch before any write.
    from comfy_kitchen import prefetch_ring

    prefetch_ring.retire(data.device, sync=False)
    k = scales.shape[1] * 16
    slab, record = 2 * k * bits, 2 * k * bits + k
    zones, t0 = [], 0
    for offset, n in zip(offsets, rows, strict=True):
        zones.append(min(n // 16, max(0, -(-(offset - t0 * record + slab) // k))))
        t0 += n // 16
    scratch = torch.empty(sum(zones) * slab, dtype=torch.uint8, device=data.device)
    if bits in (3, 4):
        # Packing runs eagerly; build the decode table here so a first decode that
        # lands inside CUDA graph capture does not copy it from pageable host memory.
        _w4a8_fixed_decode_lut(data.device, 1 << bits)
    _C.pack_w4a8_mma_inplace(
        _wrap_for_dlpack(data), _wrap_for_dlpack(scales), _wrap_for_dlpack(scratch),
        offsets, rows, zones, bits, torch.cuda.current_stream(data.device).cuda_stream,
    )


def pack_w4a8_mma_weights_(
    storage: torch.Tensor, qdata: list[torch.Tensor], s_rel: list[torch.Tensor]
) -> torch.Tensor:
    """Pack ordered canonical weights in ``storage`` as one record stream at qdata[0].

    The caller has validated that the code arrays are ordered, disjoint and inside
    ``storage`` and share K and bit width. Group scales are saved first; the slabs
    are then expanded in place in one pass. All work runs on the caller's stream.
    """
    scales = torch.cat([s.view(torch.uint8) for s in s_rel])
    n, k = scales.shape[0], scales.shape[1] * 16
    bits = qdata[0].shape[1] * 8 // k
    base = qdata[0].data_ptr() - storage.data_ptr()
    data = storage[base:].view(torch.int8)
    _pack_w4a8_mma_records_(
        data, scales, [q.data_ptr() - storage.data_ptr() - base for q in qdata], [q.shape[0] for q in qdata], bits
    )
    return data[:n * k * (2 * bits + 1) // 16]


def memmove_(dst: torch.Tensor, src: torch.Tensor):
    """Copy src's bytes to dst on the current stream; the ranges may overlap."""
    flags = torch.zeros(dst.nbytes // 65536 + 2, dtype=torch.int32, device=dst.device)
    _C.memmove(
        _wrap_for_dlpack(dst.view(torch.uint8).view(-1)), _wrap_for_dlpack(src.view(torch.uint8).view(-1)), _wrap_for_dlpack(flags),
        torch.cuda.current_stream(dst.device).cuda_stream,
    )


def w4a8_int8_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None = None,
    correction: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    out_dtype: torch.dtype = torch.bfloat16,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA W4A8/W6A8 linear using chunked INT4/INT6 decode and the tuned INT8 GEMM."""
    if residual is not None:
        return _apply_residual(
            w4a8_int8_linear(
                x, qdata, s_rel, s_channel, codebook, correction, bias, group_size,
                convrot_groupsize, out_dtype, input_act, input_act_weight,
                input_act_eps,
            ),
            residual,
            residual_scale,
        )
    turing = _cuda_device_is_turing(x.get_device())
    if convrot_groupsize not in (64, 256) or (turing and (correction is not None or not _CUBLASLT_AVAILABLE)):
        # The native quantizer rotates groups of 64 or 256. Asymmetric Turing weights
        # keep the floating linear, including its full-precision accumulation.
        return eager_w4a8_int8_linear(
            x, qdata, s_rel, s_channel, codebook, correction, bias, group_size,
            convrot_groupsize, out_dtype, input_act, input_act_weight, input_act_eps,
        )
    chunked = (
        _W4A8_CHUNKED
        and not turing
        and correction is None
        and s_rel.dtype == torch.float8_e4m3fn
    )
    if input_act is not None and not (chunked and _w4a8_chunked_act_fusable(x, input_act, convrot_groupsize)):
        x = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
        input_act = None
    n, k, _bits = validate_w4a8_operands(
        qdata,
        s_rel,
        s_channel,
        codebook,
        correction,
        group_size,
        convrot_groupsize,
    )
    if x.shape[-1] != k * _input_act_width(input_act):
        raise ValueError(f"Input K={x.shape[-1]} does not match qdata K={k}")
    groups = k // group_size
    x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    output_dtype_code = DTYPE_TO_CODE[out_dtype]
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream

    if turing:
        if m == 0 or n == 0:
            return x.new_empty((*x.shape[:-1], n), dtype=out_dtype)
        s_channel = _contiguous_aligned16(s_channel)
    # both the chunked kernels and the 2-pass CUTLASS fallback read bias in the output dtype
    bias_arg = _gemm_vector_arg(bias, x.device, out_dtype) if bias is not None else None

    # Decode fast path: fused in-register dequant GEMV, no int8 workspace round-trip.
    # Bit-exact with the chunked path (same rounded int8 grid and epilogue).
    if (
        _W4A8_CHUNKED
        and m <= 8
        and _w4a8_fused_quant_fits(x_2d, k, convrot_groupsize)
        and correction is None
        and s_rel.dtype == torch.float8_e4m3fn
        and group_size >= 16
        and group_size % 16 == 0
    ):
        if turing:
            qdata = _contiguous_aligned16(qdata)
            s_rel = s_rel.contiguous()
            if codebook is not None:
                codebook = codebook.contiguous()
        xq = torch.empty(m, k, dtype=torch.int8, device=x.device)
        xs = torch.empty(m, 1, dtype=torch.float32, device=x.device)
        out = torch.empty(m, n, dtype=out_dtype, device=x.device)
        used = _C.w4a8_codebook_gemv(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(xq),
            _wrap_for_dlpack(xs),
            _wrap_for_dlpack(qdata),
            _wrap_for_dlpack(s_rel.view(torch.uint8)),
            _wrap_for_dlpack(codebook) if codebook is not None else None,
            _wrap_for_dlpack(s_channel),
            _wrap_for_dlpack(bias_arg) if bias_arg is not None else None,
            _wrap_for_dlpack(out),
            convrot_groupsize,
            group_size,
            output_dtype_code,
            stream_ptr,
        )
        if used:
            return out.reshape(*x.shape[:-1], n)

    # On Turing, combine ConvRot, weight decode and GEMM in one native call
    # for short prefill. Large GTX projections use the faster cuBLASLt path.
    if (turing and 8 < m <= 128 and _W4A8_CHUNKED and s_rel.dtype == torch.float8_e4m3fn
            and n % 16 == 0 and k % 256 == 0 and _w4a8_fused_quant_fits(x_2d, k, convrot_groupsize)
            and _prefer_turing_fused_int8(m, n, k, wxa8=True)
            and (_cuda_device_should_use_turing_kernels(x.get_device()) or n * k <= 1024 * 1024)):
        xq = torch.empty((m, k), dtype=torch.int8, device=x.device)
        xs = torch.empty((m, 1), dtype=torch.float32, device=x.device)
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
        used, _, _ = _w4a8_linear_chunked(
            x_2d, _contiguous_aligned16(qdata), s_rel.contiguous(), s_channel,
            codebook.contiguous() if codebook is not None else None, bias_arg,
            xq, xs, out, convrot_groupsize, group_size, False)
        if used:
            return out.reshape(*x.shape[:-1], n)

    if turing:
        if (m >= 1024 or k >= 4096) and _w4a8_fast_act_ok(x_2d, m, k, convrot_groupsize):
            xq, xs = quantize_int8_rowwise_convrot64(x_2d, convrot_groupsize)
        elif _w4a8_fused_quant_fits(x_2d, k, convrot_groupsize):
            xq, xs = quantize_int8_rowwise_convrot(x_2d, convrot_groupsize)
        else:
            xq, xs = quantize_int8_convrot_staged(x_2d, convrot_groupsize)
        weight = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
        out = _int4_linear_via_int8_values(xq, weight, xs, s_channel, bias_arg, out_dtype, wxa8=True)
        return out.reshape(*x.shape[:-1], n)

    xq = torch.empty(m, k, dtype=torch.int8, device=x.device)
    xs = torch.empty(m, 1, dtype=torch.float32, device=x.device)
    out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    if chunked:
        used, xq, xs = _w4a8_linear_chunked(
            x_2d, qdata, s_rel, s_channel, codebook, bias_arg, xq, xs, out,
            convrot_groupsize, group_size, False,
            input_act, input_act_weight, input_act_eps,
        )
        if used:
            return out.reshape(*x.shape[:-1], n)
    elif _w4a8_fused_quant_fits(x_2d, k, convrot_groupsize):
        _C.quantize_int8_rowwise_convrot(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(xq),
            _wrap_for_dlpack(xs),
            convrot_groupsize,
            False,
            0,
            stream_ptr,
        )
    else:
        xq, xs = quantize_int8_convrot_staged(x_2d, convrot_groupsize)

    int8_weight = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)

    used = _C.cutlass_int8_dequant(
        _wrap_for_dlpack(xq),
        _wrap_for_dlpack(int8_weight),
        _wrap_for_dlpack(xs),
        _wrap_for_dlpack(s_channel),
        _wrap_for_dlpack(bias_arg if bias_arg is not None else _empty_cuda_tensor(x.device, out_dtype)),
        _wrap_for_dlpack(out),
        output_dtype_code,
        stream_ptr,
    )
    if not used:
        return eager_w4a8_int8_linear(
            x,
            qdata,
            s_rel,
            s_channel,
            codebook=codebook,
            correction=correction,
            bias=bias,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            out_dtype=out_dtype,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
        )

    if correction is not None:
        sx = xq.view(m, groups, group_size).sum(-1, dtype=torch.int32).to(out_dtype)
        sx = sx * xs.to(out_dtype)
        out.addmm_(sx, correction.to(out_dtype))
    return out.reshape(*x.shape[:-1], n)


def w4a8_packed_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor | None = None,
    correction: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    out_dtype: torch.dtype = torch.bfloat16,
    input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
    decode_lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resident packed W4A8/W6A8: small-M MMA or direct packed dequantization for prefill.

    decode_lut is the stream's [256, levels] int8 table of ``codebook`` (built once at
    repack time by ``optimize_for_gemv``). A raw packed call can supply the codebook
    directly. Omitting both uses the frozen codebook.
    """
    if input_act in (None, "none"):
        input_act = None
    if residual is not None and residual_scale is None:
        raise ValueError("w4a8_int8_linear: residual requires residual_scale")
    n = s_channel.numel()
    k = x.shape[-1] // _input_act_width(input_act)
    m = x.numel() // x.shape[-1]
    cluster_quantizer = convrot_groupsize == 256 and _w4a8_cluster_quantizer_ok(k, input_act, x.device)
    cooperative_quantizer = False
    if (
        m <= 16
        and x.device.type == "cuda"
        and x.dtype == torch.bfloat16
        and convrot_groupsize == 256
        and _cuda_device_capability(x.device.index)[0] == 8
    ):
        cooperative_quantizer = _C.convrot_cooperative_supported(
            m, k, DTYPE_TO_CODE[x.dtype], _input_act_code(input_act),
            -1 if x.device.index is None else x.device.index,
        )
    fuse_act = (
        input_act is not None
        and (
            (m <= 16 and (cluster_quantizer or cooperative_quantizer))
            or (m > 16 and _w4a8_chunked_act_fusable(x, input_act, convrot_groupsize))
        )
    )
    if input_act is not None and not fuse_act:
        x = _apply_input_act(x, input_act, input_act_weight, input_act_eps)
        input_act = None
    if (
        qdata.dim() != 1
        or qdata.dtype != torch.int8
        or n % 16
        or s_rel.numel() != 0
        or group_size != 16
        or correction is not None
    ):
        raise ValueError("invalid MMA-packed W4A8 operands")
    bits = _mma_bits(qdata.numel(), n, k)
    if codebook is not None and (bits not in (3, 4) or codebook.shape != (1 << bits,)):
        raise ValueError(f"invalid codebook for {bits}-bit packed weight")
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    m = x_2d.shape[0]
    if residual is not None and not (
        m <= 16 and residual.numel() == m * n and residual_scale.numel() == n
    ):
        return _apply_residual(
            w4a8_packed_linear(
                x, qdata, s_rel, s_channel, codebook, correction, bias, group_size,
                convrot_groupsize, out_dtype, input_act, input_act_weight, input_act_eps,
                decode_lut=decode_lut,
            ),
            residual,
            residual_scale,
        )
    # GTX 16-series prefill is faster in cuBLASLt. Decode directly from the
    # records when the existing scratch budget covers the weight, and bound
    # the additional int32 accumulator to 16 MiB on these memory-limited cards.
    if (
        m > 16 and n * k >= 1024 * 1024 and m * n <= 4 * 1024 * 1024
        and _cuda_device_is_nvidia_16_series(x.get_device())
        and _CUBLASLT_AVAILABLE and hasattr(_C, "dequant_w4a8_mma_to_int8")
        and _w4a8_weight_chunk_cols(m, n, x.get_device()) >= n and _aligned16(qdata)
    ):
        if input_act is not None or _w4a8_fast_act_ok(x_2d, m, k, convrot_groupsize):
            xq, xs = quantize_int8_rowwise_convrot64(
                x_2d, convrot_groupsize, input_act=input_act,
                input_act_weight=input_act_weight, input_act_eps=input_act_eps)
        elif _w4a8_fused_quant_fits(x_2d, k, convrot_groupsize):
            xq, xs = quantize_int8_rowwise_convrot(x_2d, convrot_groupsize)
        else:
            xq, xs = quantize_int8_convrot_staged(x_2d, convrot_groupsize)
        if bits in (3, 4) and codebook is None:
            codebook = _w4a8_fixed_codebook(x.device, 1 << bits)
        weight = torch.empty((n, k), device=x.device, dtype=torch.int8)
        _C.dequant_w4a8_mma_to_int8(
            _wrap_for_dlpack(qdata.contiguous()),
            _wrap_for_dlpack(codebook.contiguous()) if codebook is not None else None,
            _wrap_for_dlpack(weight), torch.cuda.current_stream(x.device).cuda_stream)
        out = _int4_linear_via_int8_values(xq, weight, xs, s_channel, bias, out_dtype, wxa8=True)
        return out.reshape(*x.shape[:-1], n)
    xq = torch.empty(m, k, dtype=torch.int8, device=x.device)
    xs = torch.empty(m, 1, dtype=torch.float32, device=x.device)
    out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    if m <= 16:
        # Guard the operand device BEFORE all capture-sensitive preparation (including
        # is_current_stream_capturing() LUT selection and scratch allocation).
        dev_ctx = torch.cuda.device(x.device) if x.device.type == "cuda" else contextlib.nullcontext()
        with dev_ctx:
            stream_codebook = None
            # A captured call retains tensor addresses. copy_ updates codebook in
            # place and rebinds decode_lut, so graph replays must read codebook.
            if decode_lut is not None and codebook is not None and torch.cuda.is_current_stream_capturing():
                decode_lut = None
            if decode_lut is None and bits in (3, 4):
                if codebook is None:
                    decode_lut = _w4a8_fixed_decode_lut(x.device, 1 << bits)
                else:
                    stream_codebook = codebook.to(device=x.device, dtype=torch.float32).contiguous()
            # Cooperative blocks exchange maxima; only the staged fallback materializes rotation.
            rotated = partial_absmax = act_weight = None
            if not (convrot_groupsize == 256 and _w4a8_cluster_quantizer_ok(k, None, x.device)):
                if not cooperative_quantizer:
                    rotated = torch.empty_like(x_2d)
                partial_absmax = torch.empty(
                    m, k // convrot_groupsize, dtype=torch.float32, device=x.device
                )
            if input_act == "rms_norm":
                act_weight = _act_weight_arg(input_act, input_act_weight, x.device, x_2d.dtype)
            resid_2d = resid_scale = None
            if residual is not None:
                resid_2d = residual.reshape(m, n).to(out_dtype).contiguous()
                resid_scale = _gemm_vector_arg(residual_scale, x.device, out_dtype)
            bias_float = bias.float().contiguous() if bias is not None else None
            _w4a8_mma_linear(
                x_2d, rotated, partial_absmax, act_weight, input_act_eps, input_act, xq, xs,
                qdata, s_channel, bias_float, resid_2d, resid_scale, out,
                convrot_groupsize, group_size, DTYPE_TO_CODE[out_dtype],
                torch.cuda.current_stream(x.device).cuda_stream, decode_lut, stream_codebook,
            )
    else:
        if codebook is None and bits in (3, 4):
            codebook = _w4a8_fixed_codebook(x.device, 1 << bits)
        bias_arg = _gemm_vector_arg(bias, x.device, out_dtype) if bias is not None else None
        used, _, _ = _w4a8_linear_chunked(
            x_2d, qdata, s_rel, s_channel, codebook, bias_arg, xq, xs, out,
            convrot_groupsize, group_size, True,
            input_act, input_act_weight, input_act_eps,
        )
        if not used:
            raise RuntimeError("Packed W4A8 prefill is unsupported by the INT8 GEMM")
    return out.reshape(*x.shape[:-1], n)


def _w4a8_fast_act_ok(x: torch.Tensor, m: int, k: int, convrot_groupsize: int) -> bool:
    """Whether the chunked prefill path quantizes with the 64-lane ConvRot kernel (the one
    that fuses input activations): large M and a K-wide activated row it can hold in
    shared memory. x only supplies the device; m and k are the activated row count/width."""
    return (
        m >= 512
        and convrot_groupsize == 256
        and k % 256 == 0
        and 256 <= k <= _CONVROT_FUSED_MAX_K
        and (not x.is_cuda
             or _convrot_int8_fused_shared_memory_bytes(m, k) < _max_dynamic_shared_memory_per_block(x))
    )


def _w4a8_chunked_act_fusable(x: torch.Tensor, input_act: str | None, convrot_groupsize: int) -> bool:
    """Whether the chunked prefill path absorbs input_act; x is the raw input (2K wide for the gated pairs)."""
    if input_act in (None, "none"):
        return False
    return _w4a8_fast_act_ok(x, x.numel() // x.shape[-1], x.shape[-1] // _input_act_width(input_act), convrot_groupsize)


def _w4a8_fused_quant_fits(x, k, group_size=256, *, stochastic=False):
    if not stochastic and group_size == 256 and x.shape[0] <= 8 and k <= 24576:
        return True
    shared_bytes = (k + (2048 if k > 5120 else 512)) * 4
    return shared_bytes < _max_dynamic_shared_memory_per_block(x)


def _w4a8_linear_chunked(
    x_2d, qdata, s_rel, s_channel, codebook, bias_arg, xq, xs, out,
    convrot_groupsize, group_size, mma_packed,
    input_act=None, input_act_weight=None, input_act_eps=0.0,
):
    """Shared bounded INT8 GEMM; the native dequantizer reads the selected storage format.

    With input_act set, x_2d is the raw row (two K-wide halves for the gated pairs) and
    the 64-lane quantizer applies the activation; callers check _w4a8_chunked_act_fusable.
    """
    if input_act in (None, "none"):
        input_act = None
    m, k = x_2d.shape
    k //= _input_act_width(input_act)
    n = s_channel.numel()
    output_dtype_code = DTYPE_TO_CODE[out.dtype]
    stream_ptr = torch.cuda.current_stream(x_2d.device).cuda_stream
    chunk_cols = _w4a8_weight_chunk_cols(m, n, x_2d.get_device())
    workspace = torch.empty(min(chunk_cols, n), k, dtype=torch.int8, device=x_2d.device)
    # The 64-lane quantizer is faster at large M; at small M its extra launch costs more.
    fast_act = _w4a8_fast_act_ok(x_2d, m, k, convrot_groupsize)
    if input_act is not None and not fast_act:
        raise RuntimeError("w4a8 chunked linear: fused input activation needs the 64-lane quantizer")
    if fast_act:
        xq, xs = quantize_int8_rowwise_convrot64(
            x_2d, convrot_groupsize, input_act=input_act,
            input_act_weight=input_act_weight, input_act_eps=input_act_eps)
    elif not _w4a8_fused_quant_fits(x_2d, k, convrot_groupsize):
        xq, xs = quantize_int8_convrot_staged(x_2d, convrot_groupsize)
    elif hasattr(_C, "w4a8_codebook_linear_chunked"):
        used = _C.w4a8_codebook_linear_chunked(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(xq),
            _wrap_for_dlpack(xs),
            _wrap_for_dlpack(qdata),
            _wrap_for_dlpack(s_rel.view(torch.uint8)),
            _wrap_for_dlpack(codebook) if codebook is not None else None,
            _wrap_for_dlpack(s_channel),
            _wrap_for_dlpack(bias_arg) if bias_arg is not None else None,
            _wrap_for_dlpack(workspace),
            _wrap_for_dlpack(out),
            convrot_groupsize,
            group_size,
            chunk_cols,
            output_dtype_code,
            stream_ptr,
            mma_packed,
        )
        return used, xq, xs
    else:
        _C.quantize_int8_rowwise_convrot(
            _wrap_for_dlpack(x_2d),
            _wrap_for_dlpack(xq),
            _wrap_for_dlpack(xs),
            convrot_groupsize,
            False,
            0,
            stream_ptr,
        )
    used = _C.w4a8_codebook_gemm_chunked(
        _wrap_for_dlpack(xq),
        _wrap_for_dlpack(qdata),
        _wrap_for_dlpack(s_rel.view(torch.uint8)),
        _wrap_for_dlpack(codebook) if codebook is not None else None,
        _wrap_for_dlpack(s_channel),
        _wrap_for_dlpack(xs.reshape(m)),
        _wrap_for_dlpack(bias_arg) if bias_arg is not None else None,
        _wrap_for_dlpack(workspace),
        _wrap_for_dlpack(out),
        group_size,
        chunk_cols,
        output_dtype_code,
        stream_ptr,
        mma_packed,
    )
    return used, xq, xs


def na3d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: list[int],
    is_causal: list[bool] | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Fused 3D neighborhood attention (NATTEN ``na3d`` semantics) over
    ``(B, T, H, W, NH, HD)`` tensors. See ops/na3d.cu."""
    causal = [False, False, False] if is_causal is None else list(is_causal)
    batch, t, h, w, nh, hd = q.shape
    if scale is None:
        scale = hd ** -0.5
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    _C.na3d(
        _wrap_for_dlpack(q),
        _wrap_for_dlpack(k),
        _wrap_for_dlpack(v),
        _wrap_for_dlpack(out),
        batch, t, h, w, nh, hd,
        int(kernel_size[0]), int(kernel_size[1]), int(kernel_size[2]),
        int(causal[0]), int(causal[1]), int(causal[2]),
        float(scale),
        DTYPE_TO_CODE[q.dtype],
        stream_ptr,
    )
    return out


_NA3D_HEAD_DIMS = (16, 32, 48, 64, 128)


def window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kh: list[int],
    kw: list[int],
    temporal_window: int,
    clamp: bool,
    scale: float | None = None,
) -> torch.Tensor:
    """Window attention over stacked key planes, ``(B, Tq, H, W, NH, HD)``
    queries against ``(B, Tk, H, W, KVH, HD)`` keys. See ops/na3d.cu."""
    batch, tq, h, w, nh, hd = q.shape
    if scale is None:
        scale = hd ** -0.5
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    _C.window_attention(
        _wrap_for_dlpack(q),
        _wrap_for_dlpack(k),
        _wrap_for_dlpack(v),
        _wrap_for_dlpack(out),
        batch, tq, k.shape[1], h, w, nh, k.shape[4], hd,
        [int(x) for x in kh], [int(x) for x in kw],
        int(temporal_window), int(clamp),
        float(scale),
        DTYPE_TO_CODE[q.dtype],
        stream_ptr,
    )
    return out


# head widths the extension's Sol-Attn kernels are built for (the CMake list)
SOL_ATTN_HEAD_DIMS = tuple(sorted(getattr(_C, "sol_attn_head_dims", ())))


def _sol_input_dtype_rule(kwargs):
    q = kwargs.get("q")
    if q is not None and q.dtype == torch.float32 and (
        not q.is_cuda or torch.cuda.get_device_capability(q.device) not in ((7, 5), (8, 0))
    ):
        return ValidationResult.fail("q", "q/k/v must be bfloat16 or float16 on this device; SM75 and SM80 also support float32")
    return ValidationResult.ok()


_sol_attn_head_dims_rule = sol_attn_head_dims_call_rule(SOL_ATTN_HEAD_DIMS)
_SOL_VSCALE_MARGIN = 1.1   # clip headroom on last step's V absmax


def _check_block_len(block_len, t, device):
    n = (t + 63) // 64
    if block_len.dtype != torch.int32 or block_len.dim() != 1 or block_len.numel() != n:
        raise ValueError(
            f"sol_attn: block_len must be int32 of shape ({n},), got {block_len.dtype} "
            f"{tuple(block_len.shape)}")
    if block_len.device != device:
        raise ValueError(f"sol_attn: block_len must be on {device}, got {block_len.device}")
    return block_len.contiguous()


def _check_coarse_gate(coarse_gate, shape, device):
    if tuple(coarse_gate.shape) != tuple(shape) or coarse_gate.device != device:
        raise ValueError(
            f"sol_attn: coarse_gate must be {tuple(shape)} on {device}, got "
            f"{tuple(coarse_gate.shape)} on {coarse_gate.device}")
    return coarse_gate


_ROPE_FAB_CACHE = {}


def _packed_rope_fab(freqs, t, rot, split_half=True):
    """[..., T, 1, rot/2, 2, 2] -> [T, rot, 2] per-channel (self, partner)
    coefficients, pair i on channels (i, i + rot/2) or interleaved on
    (2i, 2i + 1). Cached per freqs tensor (H3 reuses one across a step's
    layers); the weak ref validates an id() hit without retaining freqs."""
    key = (id(freqs), t, rot, split_half)
    hit = _ROPE_FAB_CACHE.get(key)
    if hit is not None and hit[0]() is freqs:
        return hit[1]
    f = freqs.reshape(-1, rot // 2, 2, 2)
    if f.shape[0] != t:
        raise ValueError(f"sol_attn: rope_freqs covers {f.shape[0]} tokens, T={t}")
    with allocation_context():
        fab = torch.empty(t, rot, 2, device=freqs.device, dtype=torch.float32)
    first, second = ((slice(0, rot // 2), slice(rot // 2, rot)) if split_half
                     else (slice(0, rot, 2), slice(1, rot, 2)))
    fab[:, first, 0] = f[:, :, 0, 0]
    fab[:, first, 1] = f[:, :, 0, 1]
    fab[:, second, 0] = f[:, :, 1, 1]
    fab[:, second, 1] = f[:, :, 1, 0]
    _ROPE_FAB_CACHE.clear()   # one live entry
    _ROPE_FAB_CACHE[key] = (weakref.ref(freqs), fab)
    return fab


def _sink_pair(value):
    return [0, 0] if value is None else [int(value[0]), int(value[1])]


def _check_sol_args(device, sink_blocks, sink_q, topk_ratio, **tensors):
    """Shared by both CUDA entries (callers may bypass the registry): the
    registry rule plus a per-device sm_75 check -- the registry gate caches the
    CURRENT device's capability, and sub-sm_75 cubins return garbage."""
    cap = torch.cuda.get_device_capability(device)
    if cap < (7, 5):
        raise RuntimeError(
            f"sol_attn: requires sm_75+; {device} is "
            f"sm_{cap[0]}{cap[1]}")
    for rule in (sol_attn_common_call_rule, _sol_attn_head_dims_rule, _sol_input_dtype_rule):
        check = rule({"sink_blocks": sink_blocks, "sink_q": sink_q, "topk_ratio": topk_ratio, **tensors})
        if not check.success:
            raise ValueError(f"sol_attn: {check.failed_param}: {check.failure_reason}")


def _check_order(order, shape, device, name):
    """``order`` contiguous, after checking it is int32 ``shape`` ([B, H, T]) on ``device`` and holds
    each row of [0, T) once per head: a row outside is an out-of-bounds read that poisons the context,
    a repeated one leaves output rows unwritten. One device sync, skipped while a CUDA graph is being
    captured (as in ``_check_indices``: the caller who captures owns the order)."""
    t = shape[-1]
    if order.dtype != torch.int32 or tuple(order.shape) != tuple(shape) or order.device != device:
        raise ValueError(f"{name}: order must be int32 {list(shape)} on {device}, "
                         f"got {order.dtype} {list(order.shape)} on {order.device}")
    order = order.contiguous()
    if torch.cuda.is_current_stream_capturing():
        return order
    lo, hi = order.aminmax()
    rows = order.view(-1, t)
    hit = torch.zeros(rows.shape, dtype=torch.bool, device=device).scatter_(1, rows.long().clamp_(0, t - 1), True)
    if not bool(((lo >= 0) & (hi < t) & hit.all()).item()):
        raise ValueError(f"{name}: order must hold each row of [0, {t}) once per head")
    return order


def _topk_budget(p, sinks, topk_ratio):
    """The kernels' topk_count: key blocks kept beyond the sinks, or -1 for tau routing."""
    return _topk_count(p["NTB"] - _sink_count(p["NTB"], *sinks), topk_ratio) if topk_ratio else -1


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
    order: torch.Tensor | None = None,
    key_order_from: int | None = None,
) -> torch.Tensor:
    """Sol-Attn sparse attention over ``(B, T, H, D)`` bf16 or fp16 tensors;
    k and v may be longer than q. See sage_attention/sol_attn.cu and the
    public docstring for ``tail``, ``block_len``, ``coarse_gate``, ``q_offset``
    and ``key_order_from`` (the latter is ``order=sol_key_order(q, k, key_order_from)``).

    ``order`` (int32 ``[B, H, T]``, each row a permutation of ``range(T)``):
    position ``t`` of head ``h`` holds row ``order[b, h, t]`` of q, k and v, so
    the 64-token blocks can group similar keys (``sol_key_order``); the output
    comes back in the callers' row order. ``sink_blocks`` / ``sink_q`` count
    blocks of the reordered sequence. Not with ``block_len``, ``key_bias``,
    ``coarse_gate``, ``q_offset``, ``token_aug`` or longer k.

    ``topk_ratio`` > 0 switches selection from the tau threshold to SLA-style
    per-query-block top-k: keep that fraction of key blocks per query block
    (sinks and the diagonal still ride on top). tau is ignored then.

    ``token_aug`` (0, or a multiple of 64 up to 256): on top of the routed
    blocks, every row attends up to ``token_aug`` unrouted tokens its query
    block's centroid scores highest (whole histogram bins only, so the set
    never depends on scheduling; a flat score profile may admit none), and the
    remaining tail is exact for the centroid instead of pooled per block.
    The eager reference ignores it.
    """
    batch, t, h, d = q.shape
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"sol_attn: unsupported q/k/v dtype {q.dtype}")
    _check_sol_args(q.device, sink_blocks, sink_q, topk_ratio, q=q, k=k, v=v,
                    block_len=block_len, coarse_gate=coarse_gate, q_offset=q_offset)
    tk = k.shape[1]
    if scale is None:
        scale = d ** -0.5
    if block_len is not None:
        block_len = block_len.contiguous()
    # Only the last dim must be contiguous (16 B staging loads), so a BHND
    # view goes in as-is. A misaligned load faults asynchronously and poisons
    # the context, so base pointer and leading strides are checked here.
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.stride(-1) != 1:
            raise ValueError(f"sol_attn: {name} must have a contiguous last dim")
        if x.data_ptr() % 16:
            raise ValueError(
                f"sol_attn: {name} must be 16-byte aligned (storage_offset "
                f"{x.storage_offset()} leaves it at +{x.data_ptr() % 16}); "
                f"call .contiguous() on it")
        for dim in range(3):
            if x.shape[dim] > 1 and x.stride(dim) % 8:
                raise ValueError(
                    f"sol_attn: {name} stride({dim}) = {x.stride(dim)} elements "
                    f"is not a multiple of 8, so the 16-byte staging loads would "
                    f"be misaligned; call .contiguous() on it")
    sb, sq = _sink_pair(sink_blocks), _sink_pair(sink_q)
    if order is not None or key_order_from is not None:
        if (tk != t or q_offset or block_len is not None or key_bias is not None or coarse_gate is not None
                or token_aug):
            raise ValueError("sol_attn: a row order needs q and k of one length and no q_offset, block_len, "
                             "key_bias, coarse_gate or token_aug")
        if key_order_from is None:
            order = _check_order(order, (batch, h, t), q.device, "sol_attn")
        elif order is not None:
            raise ValueError("sol_attn: give order or key_order_from, not both")
        else:
            order = sol_key_order(q, k, key_order_from)
    kb = None
    if key_bias is not None:
        # exact branch only, in log2 units; biased blocks must be sink-covered
        kb = _normalize_key_bias(key_bias, batch, tk, q.device)
        kb = (kb * _LOG2E).expand(batch, tk).contiguous()
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    p = _C.sol_attn_plan(batch, t, h, token_aug=int(token_aug), key_len=tk, head_dim=d)
    workspace = torch.empty(p["total"], dtype=torch.uint8, device=q.device)
    # an order's blocks hold similar keys, not similar queries: the tail is taken per row (kernel tail 2)
    ktail = (2 if order is not None else 1) if tail else 0
    _C.sol_attn(
        _wrap_for_dlpack(q),
        _wrap_for_dlpack(k),
        _wrap_for_dlpack(v),
        _wrap_for_dlpack(out),
        _wrap_for_dlpack(workspace),
        batch, t, h, d,
        float(tau), float(scale),
        sb[0], sb[1], sq[0], sq[1],
        torch.cuda.current_stream(q.device).cuda_stream,
        key_bias=None if kb is None else _wrap_for_dlpack(kb),
        block_len=None if block_len is None else _wrap_for_dlpack(block_len),
        tail=ktail, token_aug=int(token_aug), q_offset=int(q_offset),
        order=None if order is None else _wrap_for_dlpack(order),
        topk_count=_topk_budget(p, sb, topk_ratio),
    )
    if coarse_gate is not None:
        lengths = _block_lengths(t, (t + 63) // 64, q.device, block_len)
        add_coarse_(out, coarse_output(*_ws_block_means(workspace, p, batch * h, lengths), scale),
                    coarse_gate)
    return out


_SOL_GROUP_DIMS = 16           # feature width (principal subspace of the keys)
_SOL_GROUP_BASIS_ROWS = (4096, 1024)   # queries and keys it is estimated from (sol_key_order.cu BASIS_QUERIES, _KEYS)


def sol_key_order(
    q: torch.Tensor,
    k: torch.Tensor,
    start: int = 0,
) -> torch.Tensor:
    """A row order for ``sol_attn(order=...)`` whose 64-token blocks hold similar
    keys: int32 ``[B, H, T]``, rows below ``start`` (a multiple of 64) in place,
    the rest grouped per head. q, k: ``(B, T, H, D)`` post-rope, as given to
    ``sol_attn``, D a multiple of 32 up to 256.

    Features are the unit keys under the queries' covariance, in their top
    principal subspace (covariance, not second moment: the mean query would
    dominate the metric in deep layers). Rows are halved recursively at exact
    block capacity along each node's principal directions.
    """
    if q.dim() != 4 or k.shape != q.shape:
        raise ValueError("sol_key_order: q and k must be (B, T, H, D) tensors of one shape")
    batch, t, h, d = q.shape
    if d % 32 or not 32 <= d <= 256:
        raise ValueError(f"sol_key_order: the head width must be a multiple of 32 up to 256, got {d}")
    if start < 0 or start % 64 or start >= t:
        raise ValueError(f"sol_key_order: start must be a multiple of 64 inside the sequence, got {start}")
    n, bh, dev = t - start, batch * h, q.device
    order = torch.arange(t, device=dev, dtype=torch.int32).expand(bh, t).contiguous()
    if n <= 64:
        return order.view(batch, h, t)
    r = _SOL_GROUP_DIMS
    # [H, rows, D] views of one batch item: no [BH, T, D] copy of the keys
    head_rows = lambda x, b, rows: x[b, rows].transpose(0, 1)   # noqa: E731

    def sample(x, want):
        step = max(1, n // want)   # sol_key_order.cu sample_row
        i = torch.arange(n // step, device=dev)
        rows = start + i * step + (((i * 2654435769) & 0xFFFFFFFF) * step >> 32)
        x = torch.cat([head_rows(x, b, rows) for b in range(batch)]).float()
        x *= 127.0 / x.abs().amax(-1, keepdim=True).clamp_(min=1e-20)
        return x.round_().to(torch.int8)

    dir8, dsc, _ = _key_basis(sample(q, _SOL_GROUP_BASIS_ROWS[0]), sample(k, _SOL_GROUP_BASIS_ROWS[1]),
                              torch.zeros(bh, d, dtype=torch.float32, device=dev))
    w = (dir8 * dsc.unsqueeze(-1)).transpose(1, 2).to(k.dtype)
    feat = torch.zeros(bh, n + 1, r, dtype=torch.int8, device=dev)   # row n: what padded node slots read
    for b in range(batch):
        f = torch.bmm(head_rows(k, b, slice(start, None)), w[b * h:(b + 1) * h])
        f *= 127.0 / torch.linalg.vector_norm(f, dim=-1, keepdim=True, dtype=torch.float32).clamp_(min=1e-12)
        feat[b * h:(b + 1) * h, :n] = f.round_()
    _group_rows(feat, order, start)
    return order.view(batch, h, t)


def _key_basis(q8: torch.Tensor, k8: torch.Tensor, kmean: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The 16 directions of the grouping features from int8 rows of queries and
    keys, ``[BH, rows, D]``, and the mean taken off the keys, in their units:
    int8 ``[BH, 16, D]``, their scales and the mean's features, fp32 ``[BH, 16]``."""
    bh, d, dev, r = q8.shape[0], q8.shape[2], q8.device, _SOL_GROUP_DIMS
    dir8 = torch.empty(bh, r, d, dtype=torch.int8, device=dev)
    dsc = torch.empty(bh, r, dtype=torch.float32, device=dev)
    doff = torch.empty(bh, r, dtype=torch.float32, device=dev)
    scratch = torch.empty(bh, 6, d + 1, d, dtype=torch.int32, device=dev)
    _C.sol_key_basis(_wrap_for_dlpack(q8), _wrap_for_dlpack(k8), _wrap_for_dlpack(kmean), _wrap_for_dlpack(scratch),
                     _wrap_for_dlpack(dir8), _wrap_for_dlpack(dsc), _wrap_for_dlpack(doff),
                     torch.cuda.current_stream(dev).cuda_stream)
    return dir8, dsc, doff


def _group_rows(feat: torch.Tensor, order: torch.Tensor, start: int, stored: bool = False) -> None:
    """Fills ``order[:, start:start + n]`` (int32 ``[BH, T]``) with the rows of feat,
    int8 ``[BH, n + 1, 16]`` unit rows x127 (row n zero), so that every 64-run holds
    similar ones: recursive halving along each node's principal directions. Nodes are
    aligned windows of a padded position range (padding sorts last, so the rows
    stay a prefix); the last levels, nodes of at most 32 blocks, run in one kernel
    (group_leaves). stored: feat's rows are the carriers', in perm_key order."""
    bh, n, dev = feat.shape[0], feat.shape[1] - 1, feat.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    nb = (n + 63) // 64
    levels = max(0, (nb - 1).bit_length() - 5)   # sol_key_order.cu LEAF_ROWS: 32 blocks
    total = -(-nb // (1 << levels)) * 64 << levels
    perm, done = None, 0
    while done < levels:
        nd = (levels - done - 1) % 2 + 1   # one set of directions serves a pass: more than 2 levels group worse
        dst, scratch = torch.empty(2, bh, total, dtype=torch.int32, device=dev)
        _C.sol_group_top(_wrap_for_dlpack(feat), None if perm is None else _wrap_for_dlpack(perm),
                         _wrap_for_dlpack(dst), _wrap_for_dlpack(scratch), total >> done, nd, stream)
        perm, done = dst, done + nd
    _C.sol_group_leaves(_wrap_for_dlpack(feat), None if perm is None else _wrap_for_dlpack(perm),
                        _wrap_for_dlpack(order), start, total >> levels, stored, stream)


def _key_order_from_carriers(ws, staging, p, kmean, t, h, start):
    """``sol_key_order`` on the producer's staged raster carriers. The int8 keys
    are centred, so their mean is added back in feature space. Full blocks from
    ``start`` on are grouped; a ragged last block stays in place."""
    d, dev, r = p["HD"], ws.device, _SOL_GROUP_DIMS   # group_features is built for 16 directions
    tfull = (t // 64) * 64
    n = tfull - start
    order = torch.arange(t, device=dev, dtype=torch.int32).expand(h, t).contiguous()
    if n <= 64:
        return order.view(1, h, t)
    tp = p["Tp"]
    # stored layout: row p of a block is logical key perm_key(p), channel c sits at perm_d(c)
    k8 = staging[p["rkiP"]:p["rkiP"] + h * tp * d].view(torch.int8).view(h, tp, d)[:, start:tfull]
    q8 = ws[p["qiP"]:p["qiP"] + t * h * d].view(torch.int8).view(t, h, d)[start:tfull].transpose(0, 1)
    # the basis is that of the whole keys: centred ones group worse
    ks = staging[p["rksb"]:p["rksb"] + h * tp * 8].view(torch.float32).view(h, tp, 2)[:, start:tfull, :1].mean(1)
    dir8, dsc, doff = _key_basis(q8, k8, kmean / ks)
    doff *= ks
    # the feature table borrows the V^T slot, which nothing reads or writes before sol_attn_reorder
    feat = ws[p["vTi"]:p["vTi"] + h * (n + 1) * r].view(torch.int8).view(h, n + 1, r)
    _C.sol_group_features(_wrap_for_dlpack(staging), _wrap_for_dlpack(dir8), _wrap_for_dlpack(dsc), _wrap_for_dlpack(doff),
                          _wrap_for_dlpack(feat), 1, t, h, start // 64, n // 64,
                          torch.cuda.current_stream(dev).cuda_stream, head_dim=d)
    feat[:, n] = 0
    _group_rows(feat, order, start, stored=True)
    return order.view(1, h, t)


_SOL_NEG = -3.0e38   # sol_layout.cuh NEG: the empty online-softmax state
_VSA2_LIST_HEADS = 8   # (batch, head) rows per slice of the routed-list sort
_VSA2_ADD_ROWS = 8192   # input rows per slice of the gated coarse add


def _write_routed_lists(workspace, p, keep, half_counts):
    """Fill sol's routed lists from ``keep``, a ``[B, H, N, N]`` selection of 128-row blocks: per 64-row query block
    the live 64-row key blocks it keeps, ascending, each from an empty softmax state."""
    b, h, n, _ = keep.shape
    bh, nq = b * h, p["NQ"]
    if nq != 2 * n or p["NTB"] != nq or nq > 32767:
        raise ValueError(f"vsa2_attn: {n} blocks of 128 rows do not fit sol's {nq} query blocks")
    live = half_counts > 0
    idx = workspace[p["idx"]:p["idx"] + bh * nq * nq * 2].view(torch.int16).view(bh, nq, nq)
    cnt = workspace[p["cnt"]:p["cnt"] + bh * nq * 4].view(torch.int32).view(bh, nq)
    keep = keep.reshape(bh, n, n)
    for a in range(0, bh, _VSA2_LIST_HEADS):
        k64 = keep[a:a + _VSA2_LIST_HEADS].repeat_interleave(2, 1).repeat_interleave(2, 2) & live
        cnt[a:a + _VSA2_LIST_HEADS] = k64.sum(-1, dtype=torch.int32)
        idx[a:a + _VSA2_LIST_HEADS] = k64.to(torch.uint8).argsort(dim=-1, descending=True, stable=True)
    workspace[p["oPart"]:p["oPart"] + bh * nq * p["HD"] * 2].zero_()
    workspace[p["mPart"]:p["mPart"] + bh * nq * 4].view(torch.float32).fill_(_SOL_NEG)
    workspace[p["lPart"]:p["lPart"] + bh * nq * 4].zero_()


def _vsa2_router_scores(q, k, rows, lay, scale):
    """The eager ``router_scores`` from the router kernel. rows: int32 ``[S]``, the input row at each layout row
    (-1 for padding)."""
    batch, _, h, d = q.shape
    means = torch.empty(2, batch * h, lay.video_tiles * 16, d, dtype=torch.float16, device=q.device)
    scores = torch.empty(batch, h, lay.video_tiles, lay.video_tiles, dtype=torch.float32, device=q.device)
    _C.vsa2_router(
        _wrap_for_dlpack(q), _wrap_for_dlpack(k), _wrap_for_dlpack(rows),
        _wrap_for_dlpack(lay.window_order), _wrap_for_dlpack(lay.window_start), _wrap_for_dlpack(lay.window_mask),
        _wrap_for_dlpack(means), _wrap_for_dlpack(scores), lay.prefix_blocks * 128, float(scale),
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    return scores


def _vsa2_coarse(workspace, p, h, lay, scale):
    """The coarse branch, ``[H, N, D]`` fp32, from the 64-row block means sol's preprocess left in the workspace."""
    halves = lay.half_counts.view(1, -1, 2, 1)
    qm, km, vm = ((x.view(h, -1, 2, p["HD"]) * halves).sum(2) / lay.counts.view(1, -1, 1)
                  for x in _ws_block_means(workspace, p, h, lay.half_counts.clamp(min=1)))
    return coarse_output(qm, km, vm, scale)


def _vsa2_add_gated_coarse_(out, gate, coarse, block, prefix_blocks):
    """out[:T'] += gate * coarse[block of the row], in place: out ``(T, H, D)``, gate ``(T', H, D)``."""
    oc = coarse.transpose(0, 1).to(out.dtype)
    oc[:prefix_blocks] = 0   # the text rows take no coarse term
    n = gate.shape[0]
    for a in range(0, n, _VSA2_ADD_ROWS):
        z = slice(a, min(a + _VSA2_ADD_ROWS, n))
        out[z].addcmul_(gate[z], oc[block[z]])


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
    """VSA2 (see backends/eager/vsa2_attn.py): the router kernel's scores, then the fine branch on sol's preprocess
    and exact stages over the router's lists, read and written through the layout's row order."""
    cap = torch.cuda.get_device_capability(q.device)
    if cap < (7, 5):
        raise RuntimeError(f"vsa2_attn: requires sm_75+; {q.device} is sm_{cap[0]}{cap[1]}")
    batch, t, h, d = q.shape
    lay = vsa2_layout(tuple(int(x) for x in thw), int(text_len), q.device)
    if scale is None:
        scale = d ** -0.5
    if token_order is not None:
        _check_order(token_order.view(1, 1, t), (1, 1, t), q.device, "vsa2_attn")
    pos = lay.token_pos if token_order is None else lay.token_pos[token_order.long()]
    rows = torch.full((lay.seq,), -1, dtype=torch.int32, device=q.device)
    rows[pos] = torch.arange(t, dtype=torch.int32, device=q.device)
    q, k, v = (x.contiguous() for x in (q, k, v))
    keep = vsa2_block_keep(vsa2_top_pairs(_vsa2_router_scores(q, k, rows, lay, scale), topk), lay)
    order = rows.expand(h, -1).contiguous()
    block = pos // VSA2_ROWS
    p = _C.sol_attn_plan(1, lay.seq, h)
    workspace = torch.empty(p["total"], dtype=torch.uint8, device=q.device)
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    # one batch item per call: the exact stage writes rows through the order at the layout's length
    for b in range(batch):
        _write_routed_lists(workspace, p, keep[b:b + 1], lay.half_counts)
        _C.vsa2_fine(
            _wrap_for_dlpack(q[b:b + 1]), _wrap_for_dlpack(k[b:b + 1]), _wrap_for_dlpack(v[b:b + 1]),
            _wrap_for_dlpack(out[b:b + 1]), _wrap_for_dlpack(workspace), _wrap_for_dlpack(order),
            _wrap_for_dlpack(lay.half_counts), float(scale), stream,
        )
        if gate is not None:
            _vsa2_add_gated_coarse_(out[b], gate[b], _vsa2_coarse(workspace, p, h, lay, scale), block,
                                    lay.prefix_blocks)
    return out


def sol_attn_chunked(
    qkv_chunks,
    t: int,
    h: int,
    rope_freqs: torch.Tensor,
    qk_norm_weights: tuple[torch.Tensor, torch.Tensor],
    kmean: torch.Tensor | None = None,
    vscale: torch.Tensor | None = None,
    tau: float = 1.0,
    topk_ratio: float = 0.0,
    scale: float | None = None,
    sink_blocks: list[int] | None = None,
    sink_q: list[int] | None = None,
    rope_eps: float = 1e-6,
    tail: bool = True,
    block_len: torch.Tensor | None = None,
    coarse_gate: torch.Tensor | None = None,
    token_aug: int = 0,
    rope_split_half: bool = True,
    order: torch.Tensor | None = None,
    key_order_from: int | None = None,
):
    """Chunked-producer Sol-Attn over fused qkv projection chunks ([M, 3*H*D]
    bf16 or fp16, 64-aligned starts, B=1); full Q/K/V are never materialised.
    The head width D is the norm weights'.
    ``tail`` / ``block_len`` / ``coarse_gate`` / ``token_aug`` as in ``sol_attn``.

    ``order`` as in ``sol_attn`` (int32 ``[1, H, T]``), or ``key_order_from`` (a
    multiple of 64) to group the rows from there on by key similarity on the
    producer's own carriers. The tail is then per row.
    Not with ``block_len``, ``coarse_gate`` or ``token_aug``.

    ``qkv_chunks``: an iterable of chunks or a zero-arg callable returning one.
    ``kmean``/``vscale`` are LAST step's statistics ([H,D] f32); when None the
    producer runs twice (measure, then quantize), so pass a callable to stream
    on the first call; under a row order it runs once, over chunks of one size
    (the last may be shorter). ``rope_split_half``: q and k rotate in the pairs
    (i, i + rot/2) of ``rms_rope_split_half``, or when False in the interleaved
    pairs (2i, 2i + 1) of ``rms_rope``; an odd multiple of 32 as head_dim takes split-half pairs only
    (ValueError otherwise, before any chunk is read). Returns ``(out[1,T,H,D] in the chunks'
    dtype, kmean_next, vscale_next)``."""
    d = qk_norm_weights[0].shape[-1]
    if d not in SOL_ATTN_HEAD_DIMS:
        raise ValueError(f"sol_attn_chunked: head_dim must be one of {list(SOL_ATTN_HEAD_DIMS)}, got {d}")
    if any(w.numel() != d for w in qk_norm_weights):
        raise ValueError(f"sol_attn_chunked: both norm weights must have {d} elements, got "
                         f"{[w.numel() for w in qk_norm_weights]}")
    rot = rope_freqs.shape[-3] * 2
    # the fused rope pairs channels across lanes of d / 32: rot/2 must be lane-aligned
    if rot % (d // 16) or not 0 < rot <= d:
        raise ValueError(f"sol_attn_chunked: rot_dim must be a multiple of {d // 16} in (0, {d}], got {rot}")
    if not rope_split_half and d // 32 % 2:   # an interleaved pair must sit in one lane
        raise ValueError(f"sol_attn_chunked: head_dim {d} takes split-half rope pairs only")
    fab = _packed_rope_fab(rope_freqs, t, rot, bool(rope_split_half))
    dev = fab.device
    _check_sol_args(dev, sink_blocks, sink_q, topk_ratio)
    if scale is None:
        scale = d ** -0.5
    if block_len is not None:
        block_len = _check_block_len(block_len, t, dev)
    if coarse_gate is not None:
        coarse_gate = _check_coarse_gate(coarse_gate, (1, t, h, d), dev)
    lengths = _block_lengths(t, (t + 63) // 64, dev, block_len)
    reorder = order is not None or key_order_from is not None
    if reorder:
        if block_len is not None or coarse_gate is not None or token_aug:
            raise ValueError("sol_attn_chunked: a row order takes no block_len, coarse_gate or token_aug")
        if order is not None and key_order_from is not None:
            raise ValueError("sol_attn_chunked: give order or key_order_from, not both")
        if order is not None:
            order = _check_order(order, (1, h, t), dev, "sol_attn_chunked")
        elif key_order_from < 0 or key_order_from % 64 or key_order_from >= t:
            raise ValueError("sol_attn_chunked: key_order_from must be a multiple of 64 inside the sequence, "
                             f"got {key_order_from}")
    qw, kw = (w.to(device=dev, dtype=torch.bfloat16).contiguous() for w in qk_norm_weights)
    factory = qkv_chunks if callable(qkv_chunks) else None
    if factory is None and (kmean is None or vscale is None) and not reorder:
        qkv_chunks = list(qkv_chunks)          # need two passes over it
        factory = lambda: iter(qkv_chunks)     # noqa: E731
    p = _C.sol_attn_plan(1, t, h, token_aug=int(token_aug), head_dim=d)
    ws = torch.empty(p["total"], dtype=torch.uint8, device=dev)
    # a row order's raster k / V rows: their own buffer, released before the output is allocated
    staging = torch.empty(p["stage"], dtype=torch.uint8, device=dev) if reorder else None
    stream = torch.cuda.current_stream(dev).cuda_stream
    width = 3 * h * d
    dtype = torch.bfloat16

    def stage(chunk, t0, km, vsc):
        """One chunk to the producer at row t0; ``vsc`` None: its values take their
        own range. Returns the V scale used."""
        nonlocal dtype
        if t0 % 64:
            raise ValueError("sol_attn_chunked: chunk starts must be 64-aligned")
        # bare pointers below: a wrong width reads OOB, a host tensor poisons the context
        if (chunk.shape[-1] != width or chunk.dtype not in (torch.bfloat16, torch.float16)
                or chunk.device != dev):
            raise ValueError(
                f"sol_attn_chunked: chunks must be [M, {width}] bfloat16 or float16 on {dev}, "
                f"got {tuple(chunk.shape)} {chunk.dtype} on {chunk.device}")
        dtype = chunk.dtype
        if vsc is None:
            vsc = (chunk[..., 2 * h * d:].abs().amax(-2).float().view(h, d) / 127.0).clamp_min(1e-8)
        _C.sol_producer_chunk(
            _wrap_for_dlpack(ws), _wrap_for_dlpack(chunk.to(torch.bfloat16).contiguous()),
            _wrap_for_dlpack(fab), _wrap_for_dlpack(qw), _wrap_for_dlpack(kw),
            _wrap_for_dlpack(km), _wrap_for_dlpack(vsc),
            float(rope_eps), rot, t0, chunk.shape[-2], 1, t, h, stream,
            block_len=None if block_len is None else _wrap_for_dlpack(block_len),
            token_aug=int(token_aug), split_half=bool(rope_split_half),
            staging=None if staging is None else _wrap_for_dlpack(staging), head_dim=d)
        return vsc

    def produce(km, vsc, chunks=None):
        """Stage every chunk; ``vsc`` as in stage. Returns the V scales used and
        the chunk length."""
        _C.sol_producer_begin(_wrap_for_dlpack(ws), 1, t, h, stream, token_aug=int(token_aug), head_dim=d)
        t0, scales, rows = 0, [], 0
        for chunk in (chunks if chunks is not None else factory() if factory is not None else qkv_chunks):
            m = chunk.shape[-2]
            if not m:
                continue
            # row r takes chunk r // rows's V scale: every chunk before this one was `rows` long
            if vsc is None and scales and (t0 != rows * len(scales) or m > rows):
                raise ValueError("sol_attn_chunked: a row order needs chunks of one size "
                                 "(the last may be shorter)")
            rows = rows or m
            scales.append(stage(chunk, t0, km, vsc))
            t0 += m
            del chunk   # gone before the next one is made
        if t0 != t:
            raise ValueError(f"sol_attn_chunked: chunks cover {t0} tokens, T={t}")
        return scales, rows

    def vscale_of(vamax):
        return (vamax / 127.0 * _SOL_VSCALE_MARGIN).clamp_min(1e-8)

    vfac, vfac_rows = None, 0
    if (kmean is None or vscale is None) and reorder:
        # one pass: with the per-row tail the key mean only centres the int8 keys, so the first
        # chunk's will do; each chunk's values take their own range, and sol_attn_reorder brings
        # them to the common scale as it regroups the rows
        it = iter(factory() if factory is not None else qkv_chunks)
        head = [next((c for c in it if c.shape[-2]), None)]
        if head[0] is None:
            raise ValueError(f"sol_attn_chunked: chunks cover 0 tokens, T={t}")
        m0 = head[0].shape[-2]
        _C.sol_producer_begin(_wrap_for_dlpack(ws), 1, t, h, stream, token_aug=int(token_aug), head_dim=d)
        stage(head[0], 0, torch.zeros(h, d, device=dev), torch.ones(h, d, device=dev))
        kmean = (_ws_ksums(ws, p, h)[:, :(m0 + 63) // 64].sum(1) / m0).contiguous()

        def again():   # the first chunk once more, then the rest; popped so nothing else holds it
            yield head.pop()
            yield from it

        scales, vfac_rows = produce(kmean, None, again())
        scales = torch.stack(scales)
        vscale = scales.amax(0).contiguous()
        vfac = (scales / vscale).contiguous()
    else:
        if kmean is None or vscale is None:
            # bootstrap: harvest the scale-independent statistics (post-rope K
            # sums, V absmax) with dummy scales, then produce for real
            produce(torch.zeros(h, d, device=dev), torch.ones(h, d, device=dev))
            kmean = _ws_ksums(ws, p, h).sum(1) / lengths.sum()   # live tokens, like prep_sums_to_means
            vscale = vscale_of(ws[p["statsV"]:p["statsV"] + h * d * 4].view(torch.float32))
        kmean = kmean.to(device=dev, dtype=torch.float32).contiguous()
        # a zero scale is 1/0 in the producer and 255/0 in route: clamp like vscale_of
        vscale = vscale.to(device=dev, dtype=torch.float32).clamp_min(1e-8).contiguous()
        produce(kmean, vscale)
    if reorder:
        if order is None:
            order = _key_order_from_carriers(ws, staging, p, kmean, t, h, int(key_order_from))
        _C.sol_attn_reorder(_wrap_for_dlpack(ws), _wrap_for_dlpack(staging), _wrap_for_dlpack(order),
                            _wrap_for_dlpack(kmean), _wrap_for_dlpack(vscale), 1, t, h, stream,
                            vfac=None if vfac is None else _wrap_for_dlpack(vfac), vfac_rows=int(vfac_rows),
                            head_dim=d)
        staging = None
    ktail = (2 if reorder else 1) if tail else 0
    sb, sq = _sink_pair(sink_blocks), _sink_pair(sink_q)
    out = torch.empty(1, t, h, d, dtype=torch.bfloat16, device=dev)
    kmean_next = torch.empty(h, d, device=dev, dtype=torch.float32)
    vamax = torch.empty(h, d, device=dev, dtype=torch.float32)
    _C.sol_attn_core(
        _wrap_for_dlpack(ws), _wrap_for_dlpack(out), _wrap_for_dlpack(vscale),
        _wrap_for_dlpack(kmean_next), _wrap_for_dlpack(vamax),
        1, t, h, float(tau), float(scale), sb[0], sb[1], sq[0], sq[1], stream,
        block_len=None if block_len is None else _wrap_for_dlpack(block_len), tail=ktail, token_aug=int(token_aug),
        order=_wrap_for_dlpack(order) if reorder else None, topk_count=_topk_budget(p, sb, topk_ratio),
        head_dim=d)
    if coarse_gate is not None:
        add_coarse_(out, coarse_output(*_ws_block_means(ws, p, h, lengths), scale), coarse_gate)
    ws = None   # released before a converted copy of out exists
    return out.to(dtype), kmean_next, vscale_of(vamax)


def _ws_ksums(ws, p, bh):
    """The producer's post-rope block K sums, [BH, NTB, D] f32 view into
    scratch (block MEANS on the direct path, and once sol_attn_core has run)."""
    d = p["HD"]
    return ws[p["scratch"]:p["scratch"] + bh * p["NPAD"] * d * 4] \
        .view(torch.float32).view(bh, p["NPAD"], d)[:, :p["NTB"]]


def _ws_block_means(ws, p, bh, lengths):
    """(qm, km, vm) ``[BH, NTB, D]`` fp32 block means over live rows, read
    from what the kernels already left in the workspace: the qmean slot, K
    means in scratch, V sums in vcT (bf16)."""
    ntb, npad, nq, d = p["NTB"], p["NPAD"], p["NQ"], p["HD"]
    qm = ws[p["qmean"]:p["qmean"] + bh * nq * d * 4].view(torch.float32).view(bh, nq, d)
    vm = ws[p["vcT"]:p["vcT"] + bh * d * npad * 2].view(torch.bfloat16).view(bh, d, npad)[:, :, :ntb]
    return qm, _ws_ksums(ws, p, bh), vm.transpose(1, 2).float() / lengths.view(1, -1, 1)


def _adaln_impl(kernel, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float):
    orig_shape = x.shape
    d = x.shape[-1]
    n = x.numel() // d

    x_flat = x.reshape(n, d)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()

    scale_flat, scale_group = adaln_prep_modulation(scale, x, n, d)
    shift_flat, shift_group = adaln_prep_modulation(shift, x, n, d)

    out_flat = torch.empty_like(x_flat)
    dtype_code = DTYPE_TO_CODE[x.dtype]
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream

    kernel(
        _wrap_for_dlpack(x_flat),
        _wrap_for_dlpack(scale_flat),
        _wrap_for_dlpack(shift_flat),
        _wrap_for_dlpack(out_flat),
        n,
        d,
        scale_group,
        shift_group,
        eps,
        dtype_code,
        stream_ptr,
    )

    return out_flat.reshape(orig_shape)


def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _adaln_impl(_C.adaln, x, scale, shift, eps)


def rms_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _adaln_impl(_C.rms_adaln, x, scale, shift, eps)


_INT32_MAX = 2**31 - 1
_DELAUNAY_MAX_FLIP_PASSES = 256  # per insertion round; faces still bad after that are left
_DELAUNAY_MAX_TETS = 2**29  # adjacency is stored as (tet << 2 | face) in int32


def delaunay3d(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """See comfy_kitchen.delaunay3d. Rounds and flip passes loop here because each
    launch is sized by the step before it."""
    _check_shape("points", points, (None, 3))
    device = points.device
    n = points.shape[0]
    if n == 0:
        raise ValueError("delaunay3d needs at least one point")
    stream = torch.cuda.current_stream(device).cuda_stream
    i32 = {"dtype": torch.int32, "device": device}
    u8 = {"dtype": torch.uint8, "device": device}

    verts = torch.empty((n + 4, 3), dtype=torch.float64, device=device)
    verts[:n] = points
    lo, hi = verts[:n].min(0).values, verts[:n].max(0).values
    radius, magnitude = torch.stack([(hi - lo).norm() / 2, verts[:n].abs().max()]).tolist()
    gen = torch.Generator(device=device).manual_seed(0)
    # joggle (qhull's QJ) so no split point sits exactly on a face and leaves a flat child; to
    # stay above double rounding it scales with the coordinates' magnitude, not just their spread
    jog = 1e-10 * max(radius, magnitude, 1e-12)
    verts[:n] += (torch.rand((n, 3), generator=gen, dtype=torch.float64, device=device) * 2 - 1) * jog
    corners = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float64, device=device)
    # bounding tet with inradius 11.5x the points' radius, floored for points spread only by the joggle
    verts[n:] = (lo + hi) / 2 + corners * (20 * max(radius, 10 * jog))

    cap = min(8 * n + 64, _DELAUNAY_MAX_TETS)
    tet_v = torch.full((cap, 4), -1, **i32)
    tet_v[0] = torch.tensor([n, n + 1, n + 3, n + 2], **i32)  # positively oriented corner order
    tet_opp = torch.full((cap, 4), -1, **i32)
    alive = torch.zeros(cap, **u8)
    alive[0] = 1
    pend = torch.zeros(4 * cap, **u8)
    pt_tet = torch.zeros(n, **i32)
    prio = torch.randperm(n, generator=gen, device=device).int()  # insertion order
    prio_to_pt = torch.argsort(prio).int()

    def grow(need):
        nonlocal cap, tet_v, tet_opp, alive, pend
        if need <= cap:
            return
        if need > _DELAUNAY_MAX_TETS:
            raise ValueError(f"delaunay3d: {n} points need more than {_DELAUNAY_MAX_TETS} tets")
        extra = min(max(need, cap * 3 // 2), _DELAUNAY_MAX_TETS) - cap
        tet_v = torch.cat([tet_v, torch.full((extra, 4), -1, **i32)])
        tet_opp = torch.cat([tet_opp, torch.full((extra, 4), -1, **i32)])
        alive = torch.cat([alive, torch.zeros(extra, **u8)])
        pend = torch.cat([pend, torch.zeros(4 * extra, **u8)])
        cap += extra

    w = _wrap_for_dlpack
    n_tets = 1

    def flip(active):
        # passes until nothing flips; faces that cannot flip yet are retried while others do
        nonlocal n_tets
        for _ in range(_DELAUNAY_MAX_FLIP_PASSES):
            active_flag = active[:n_tets] * alive[:n_tets]
            active_list = active_flag.nonzero().squeeze(1).int()
            if active_list.numel() == 0:
                return
            n_cand = 4 * active_list.numel()
            cand_info, cand_n, cand_m = (torch.empty(n_cand, **i32) for _ in range(3))
            owner = torch.full((n_tets,), _INT32_MAX, **i32)
            active = torch.zeros(cap, **u8)
            _C.delaunay_flip_detect(active_list.numel(), w(active_list), w(active_flag), w(tet_v), w(tet_opp),
                                    w(verts), w(cand_info), w(cand_n), w(cand_m), w(owner), w(active), stream)
            run = torch.empty(n_cand, **i32)
            _C.delaunay_flip_decide(n_cand, w(active_list), w(cand_info), w(cand_n), w(cand_m), w(owner), w(run),
                                    w(active), stream)
            ran = run != 0
            is23 = (run & 3) == 1
            n_run, n23 = torch.stack([ran.sum(), is23.sum()]).tolist()
            if n_run == 0:
                return
            slot_rank = torch.cumsum(is23, 0, dtype=torch.int32) - is23.int()
            run_rank = torch.cumsum(ran, 0, dtype=torch.int32) - ran.int()
            grow(n_tets + n23)
            active = torch.cat([active, torch.zeros(cap - active.numel(), **u8)])
            flipped = torch.zeros(n_tets, **i32)
            redirect = torch.empty(4 * n_tets, **i32)
            new_tets = torch.empty(3 * n_run, **i32)
            _C.delaunay_flip_execute(n_cand, w(active_list), w(run), w(cand_n), w(cand_m), w(slot_rank), w(run_rank),
                                     n_tets, w(verts), w(tet_v), w(tet_opp), w(alive), w(flipped), w(redirect),
                                     w(pend), w(new_tets), w(active), stream)
            _C.delaunay_flip_fixup(n_run, w(new_tets), w(flipped), w(redirect), w(tet_opp), w(pend), stream)
            _C.delaunay_relocate_flip(n, w(flipped), w(new_tets), w(tet_v), w(verts), w(pt_tet), stream)
            n_tets += n23

    def compacted(rows):
        # alive tets in order, adjacency still encoded
        new_index = torch.cumsum(alive[:n_tets], 0, dtype=torch.int32) - 1
        out_v = torch.full((rows, 4), -1, **i32)
        out_o = torch.full((rows, 4), -1, **i32)
        _C.delaunay_compact(n_tets, w(alive), w(new_index), w(tet_v), w(tet_opp), w(out_v), w(out_o), stream)
        return new_index, out_v, out_o

    while True:
        vote = torch.full((n_tets,), _INT32_MAX, **i32)
        _C.delaunay_vote(w(pt_tet), w(prio), n, w(vote), stream)
        split = vote != _INT32_MAX
        n_split = int(split.sum())
        if n_split == 0:
            break
        split_rank = torch.cumsum(split, 0, dtype=torch.int32) - split.int()
        grow(n_tets + 3 * n_split)
        active = torch.zeros(cap, **u8)
        _C.delaunay_split(n_tets, w(vote), w(split_rank), w(prio_to_pt), w(tet_v), w(tet_opp), w(alive),
                          w(pt_tet), w(active), stream)
        _C.delaunay_relocate_split(n, w(vote), w(split_rank), n_tets, w(tet_v), w(verts), w(pt_tet), stream)
        n_tets += 3 * n_split
        flip(active)
        n_alive = int(alive[:n_tets].sum())
        if 4 * n_alive < 3 * n_tets:  # a quarter of the slots died in 3-2 flips: reclaim them
            new_index, tet_v, tet_opp = compacted(cap)
            pt_tet.copy_(torch.where(pt_tet >= 0, new_index[pt_tet.clamp(min=0)], pt_tet))
            alive.zero_()
            alive[:n_alive] = 1
            n_tets = n_alive
    flip(alive.clone())  # final pass over all tets: faces stuck mid-insertion may flip now

    _, tets, neighbors = compacted(int(alive[:n_tets].sum()))
    return verts, tets, torch.where(neighbors >= 0, neighbors >> 2, neighbors)


class MeshBVH(NamedTuple):
    triangles: torch.Tensor  # (F, 3, 3) float32 in Morton order
    index: torch.Tensor  # (F,) int32: original id of each sorted triangle
    child: torch.Tensor  # (F - 1, 2) int32 children of internal nodes 0..F-2; leaves are F-1..2F-2
    box: torch.Tensor  # (2F - 1, 6) float32 node boxes (min xyz, max xyz)


def _morton_spread21(x: torch.Tensor) -> torch.Tensor:
    # 21 bits -> every third bit of 63
    x = x & 0x1FFFFF
    x = (x | x << 32) & 0x1F00000000FFFF
    x = (x | x << 16) & 0x1F0000FF0000FF
    x = (x | x << 8) & 0x100F00F00F00F00F
    x = (x | x << 4) & 0x10C30C30C30C30C3
    return (x | x << 2) & 0x1249249249249249


def mesh_bvh(triangles: torch.Tensor) -> MeshBVH:
    _check_shape("triangles", triangles, (None, 3, 3))
    device = triangles.device
    n = triangles.shape[0]
    if n == 0:
        raise ValueError("mesh_bvh needs at least one triangle")
    centre = (triangles.amin(1) + triangles.amax(1)) * 0.5
    # finite centres only: one NaN triangle would give every triangle the same code
    finite = centre.isfinite()
    lo = torch.where(finite, centre, float("inf")).amin(0)
    hi = torch.where(finite, centre, float("-inf")).amax(0)
    cell = ((centre - lo) / (hi - lo).clamp_min(1e-30) * (2**21 - 1)).long().clamp(0, 2**21 - 1)
    codes = _morton_spread21(cell[:, 0]) << 2 | _morton_spread21(cell[:, 1]) << 1 | _morton_spread21(cell[:, 2])
    codes, order = torch.sort(codes)
    tris = triangles[order]
    child = torch.empty((max(n - 1, 1), 2), dtype=torch.int32, device=device)
    parent = torch.empty(2 * n - 1, dtype=torch.int32, device=device)
    visits = torch.zeros(max(n - 1, 1), dtype=torch.int32, device=device)
    box = torch.empty((2 * n - 1, 6), dtype=torch.float32, device=device)
    w = _wrap_for_dlpack
    _C.mesh_bvh_build(w(codes), w(tris), n, w(child), w(parent), w(visits), w(box),
                      torch.cuda.current_stream(device).cuda_stream)
    return MeshBVH(tris, order.int(), child[: n - 1], box)


def closest_point_on_mesh(
    bvh: MeshBVH, points: torch.Tensor, max_dist: float = float("inf")
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_shape("points", points, (None, 3))
    if bvh.triangles.device != points.device:
        raise ValueError(f"bvh is on {bvh.triangles.device} but points are on {points.device}")
    n = points.shape[0]
    points = points.contiguous()
    if max_dist < 0:  # nothing lies within a negative cutoff; the kernel compares squares, so answer here
        return (torch.full((n,), float(max_dist), dtype=torch.float32, device=points.device), points.clone(),
                torch.full((n,), -1, dtype=torch.int64, device=points.device))
    dist = torch.empty(n, dtype=torch.float32, device=points.device)
    closest = torch.empty((n, 3), dtype=torch.float32, device=points.device)
    face = torch.empty(n, dtype=torch.int64, device=points.device)
    w = _wrap_for_dlpack
    _C.closest_point_on_mesh(w(points), n, w(bvh.triangles), w(bvh.index), bvh.triangles.shape[0], w(bvh.child),
                             w(bvh.box), float(max_dist), w(dist), w(closest), w(face),
                             torch.cuda.current_stream(points.device).cuda_stream)
    return dist, closest, face


def closest_hit_on_mesh(
    bvh: MeshBVH, origins: torch.Tensor, directions: torch.Tensor, tmin: float = 0.0, tmax: float = float("inf"),
    cull_backface: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_shape("origins", origins, (None, 3))
    _check_shape("directions", directions, (origins.shape[0], 3))
    if bvh.triangles.device != origins.device or directions.device != origins.device:
        raise ValueError(f"bvh is on {bvh.triangles.device}, origins on {origins.device} and directions on "
                         f"{directions.device}")
    n = origins.shape[0]
    t = torch.empty(n, dtype=torch.float32, device=origins.device)
    face = torch.empty(n, dtype=torch.int64, device=origins.device)
    w = _wrap_for_dlpack
    _C.closest_hit_on_mesh(w(origins.contiguous()), w(directions.contiguous()), n, w(bvh.triangles), w(bvh.index),
                           bvh.triangles.shape[0], w(bvh.child), w(bvh.box), float(tmin), float(tmax),
                           bool(cull_backface), w(t), w(face), torch.cuda.current_stream(origins.device).cuda_stream)
    return t, face


def _check_count(name: str, value) -> int:
    """A size the kernels index with: a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _check_shape(name: str, tensor: torch.Tensor, shape: tuple) -> None:
    """`shape` entries of None accept any size."""
    if tensor.dim() != len(shape) or any(s is not None and t != s for t, s in zip(tensor.shape, shape, strict=True)):
        want = ", ".join("*" if s is None else str(s) for s in shape)
        raise ValueError(f"{name} must have shape ({want}), got {tuple(tensor.shape)}")


def _check_indices(name: str, index: torch.Tensor, n: int, lowest: int = 0) -> None:
    """The kernels index raw buffers with these values, so out-of-range ones would read or write past them.

    Skipped while a CUDA graph is being captured: reading the bounds back would break the capture, and a replay
    cannot check them anyway, so the caller who captures owns the indices."""
    if index.numel() == 0 or torch.cuda.is_current_stream_capturing():
        return
    lo, hi = torch.stack(torch.aminmax(index)).tolist()
    if lo < lowest or hi >= n:
        raise ValueError(f"{name} must lie in [{lowest}, {n}), got values in [{lo}, {hi}]")


def connected_components(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    num_nodes = _check_count("num_nodes", num_nodes)
    _check_shape("edges", edges, (None, 2))
    _check_indices("edges", edges, num_nodes)
    edges = edges.contiguous()
    parent = torch.arange(num_nodes, dtype=torch.int32, device=edges.device)
    labels = torch.empty(num_nodes, dtype=torch.int64, device=edges.device)
    _C.connected_components(_wrap_for_dlpack(edges), edges.shape[0], edges.dtype == torch.int64, num_nodes,
                            _wrap_for_dlpack(parent), _wrap_for_dlpack(labels),
                            torch.cuda.current_stream(edges.device).cuda_stream)
    return labels


def edge_collapse_checks(
    vertices: torch.Tensor, faces: torch.Tensor, edges: torch.Tensor, positions: torch.Tensor,
    cos_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = vertices.device
    n_verts, n_edges = vertices.shape[0], edges.shape[0]
    _check_shape("vertices", vertices, (None, 3))
    _check_shape("faces", faces, (None, 3))
    _check_shape("edges", edges, (None, 2))
    _check_shape("positions", positions, (n_edges, 3))
    _check_indices("faces", faces, n_verts)
    _check_indices("edges", edges, n_verts)
    faces = faces.to(torch.int32).contiguous()
    corners = faces.reshape(-1)
    # vertex-to-face CSR, filled by the kernel: sorting the corners would take several times their size
    offsets = torch.zeros(n_verts + 1, dtype=torch.int32, device=device)
    torch.cumsum(torch.bincount(corners, minlength=n_verts), dim=0, out=offsets[1:])
    cursor = torch.zeros(n_verts, dtype=torch.int32, device=device)
    fan = torch.empty(corners.numel(), dtype=torch.int32, device=device)
    flips = torch.empty(n_edges, dtype=torch.int32, device=device)
    skinny = torch.empty(n_edges, dtype=torch.float32, device=device)
    link_ok = torch.empty(n_edges, dtype=torch.bool, device=device)
    _C.edge_collapse_checks(_wrap_for_dlpack(vertices.contiguous()), _wrap_for_dlpack(faces), _wrap_for_dlpack(offsets),
                            _wrap_for_dlpack(cursor), _wrap_for_dlpack(fan),
                            _wrap_for_dlpack(edges.to(torch.int32).contiguous()), _wrap_for_dlpack(positions.contiguous()),
                            corners.numel(), n_edges, cos_threshold,
                            _wrap_for_dlpack(flips), _wrap_for_dlpack(skinny), _wrap_for_dlpack(link_ok),
                            torch.cuda.current_stream(device).cuda_stream)
    return flips, skinny, link_ok


def min_cut(nbr: torch.Tensor, cap: torch.Tensor, s_cap: torch.Tensor, t_cap: torch.Tensor,
            relabel_every: int = 64) -> torch.Tensor:
    device = nbr.device
    n, k = nbr.shape
    if k > 128:
        raise ValueError(f"nbr can have at most 128 slots per node (reverse slots are int8), got {k}")
    _check_shape("cap", cap, (n, k))
    _check_shape("s_cap", s_cap, (n,))
    _check_shape("t_cap", t_cap, (n,))
    _check_indices("nbr", nbr, n, lowest=-1)
    if n == 0:
        return torch.empty(0, dtype=torch.bool, device=device)
    nbr = nbr.to(torch.int32).contiguous()
    cap = cap.contiguous()
    r = torch.empty_like(cap)
    rev = torch.empty((n, k), dtype=torch.int8, device=device)
    e = s_cap.clone()
    rt = t_cap.clone()
    h = torch.empty(n, dtype=torch.int32, device=device)
    lists = [torch.empty(n, dtype=torch.int32, device=device) for _ in range(2)]
    counts = [torch.zeros(1, dtype=torch.int32, device=device) for _ in range(2)]
    active = torch.zeros(1, dtype=torch.int32, device=device)
    queued = torch.zeros(n, dtype=torch.int32, device=device)
    inc = torch.zeros((n, k), dtype=torch.float32, device=device)   # amounts pushed into each slot this iteration
    hn = torch.empty(n, dtype=torch.int32, device=device)
    bfs_lists = torch.empty((2, n), dtype=torch.int32, device=device)
    bfs_counts = torch.zeros(2, dtype=torch.int32, device=device)
    tol = 1e-12 * float(cap.max()) if cap.numel() else 0.0  # a graph may have terminal edges only
    big = n + 2
    stream = torch.cuda.current_stream(device).cuda_stream
    w = _wrap_for_dlpack
    _C.min_cut_init(n, k, w(nbr), w(cap), w(r), w(rev), stream)
    cur, it = 0, 0
    while True:
        if it % relabel_every == 0:
            _C.min_cut_global_relabel(n, k, w(nbr), w(rev), w(r), w(rt), tol, big, w(h), w(bfs_lists), w(bfs_counts), stream)
            _C.min_cut_rebuild_active(n, w(e), w(h), tol, big, w(lists[cur]), w(counts[cur]), w(queued), stream)
            if int(counts[cur].item()) == 0:
                break
        _C.min_cut_iterate(n, k, w(nbr), w(rev), w(r), w(e), w(rt), w(h), w(inc), w(hn), tol, big, w(lists[cur]),
                           w(counts[cur]), w(lists[1 - cur]), w(counts[1 - cur]), w(queued), w(active), stream)
        cur = 1 - cur
        it += 1
        if int(active.item()) == 0:
            break
    _C.min_cut_global_relabel(n, k, w(nbr), w(rev), w(r), w(rt), tol, big, w(h), w(bfs_lists), w(bfs_counts), stream)
    return h >= big


_ZERO_VECTORS: dict[tuple, torch.Tensor] = {}


def _zero_vector(n: int, device: torch.device, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """A cached length-n zero vector: the "no bias" / "no residual" operand of
    the fused kernels, which read a vector unconditionally."""
    key = (n, device.type, device.index, dtype)
    vec = _ZERO_VECTORS.get(key)
    if vec is None:
        vec = _ZERO_VECTORS[key] = torch.zeros(n, dtype=dtype, device=device)
    return vec


def _ndhwc_strides(t: torch.Tensor):
    """(w, h, d, n) element strides of an NDHWC-ordered view with a dense channel row, else None.
    Strides must keep the kernel's 16-byte vector accesses aligned."""
    n, c = t.shape[0], t.shape[1]
    st = t.stride()
    if t.dim() != 5 or st[1] != 1 or st[4] != c:
        return None
    # never applied for a batch of one, and a frame window carries the whole tensor's, which
    # may not fit the kernel's 32-bit strides
    strides = (st[4], st[3], st[2], 0 if n == 1 else st[0])
    if any(s % 8 for s in strides) or any(s > 2**31 - 1 for s in strides):
        return None
    return strides


def _cutlass_fp16_conv3d(x, weight, bias, residual, stride, config=-1, out=None):
    """The fused kernel, or None when it does not apply to this call.
    config forces a tile config (benchmarking); -1 selects by shape. x and out may be
    NDHWC-ordered views of larger tensors, so a tiled convolution needs no per-tile copies."""
    n, c, d, h, w = x.shape
    k, _, t, r, s = weight.shape
    sd, sh, sw = stride
    if min(sd, sh, sw) < 1:
        return None  # torch's conv reports the bad stride
    z, p, q = (d - t) // sd + 1, (h - r) // sh + 1, (w - s) // sw + 1
    supported = (
        x.dtype == torch.float16 and weight.dtype == torch.float16
        and x.is_cuda and weight.device == x.device and weight.shape[1] == c
        and (c % 8 == 0 or c < 8) and k % 8 == 0 and d >= t and h >= r and w >= s
        and (bias is None or (bias.dtype == torch.float16 and bias.shape == (k,)))
        and (residual is None or (residual.dtype == torch.float16 and residual.shape == (n, k, z, p, q)))
    )
    if not supported:
        return None
    if c < 8:
        # zero-pad pixel-sized channel counts (conv_in) to the kernel's 8-channel vector width
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0, 0, 8 - c))
        weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, 8 - c))
        c = 8
    xs = _ndhwc_strides(x)
    if xs is None or x.is_contiguous(memory_format=torch.channels_last_3d):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        xs = (0, 0, 0, 0)
    weight = weight.contiguous(memory_format=torch.channels_last_3d)
    bias = bias.contiguous() if bias is not None else _zero_vector(k, x.device)
    residual = (residual.contiguous(memory_format=torch.channels_last_3d) if residual is not None
                else _zero_vector(k, x.device))
    if out is None:
        out = torch.empty((n, k, z, p, q), dtype=torch.float16, device=x.device, memory_format=torch.channels_last_3d)
        os = (0, 0, 0, 0)
    else:
        if out.shape != (n, k, z, p, q) or out.dtype != torch.float16 or out.device != x.device:
            raise ValueError("fp16_conv3d: out must be an fp16 [N, K, Z, P, Q] tensor on x's device")
        if out.is_contiguous(memory_format=torch.channels_last_3d):
            os = (0, 0, 0, 0)
        else:
            # the epilogue writes a packed 2-D [N*Z*P*Q, K] matrix, so only a frame window of a
            # single batch fits; anything else falls back to torch and a copy
            os = _ndhwc_strides(out)
            if os is None or os != (k, q * k, p * q * k, 0 if n == 1 else z * p * q * k):
                return None
    if not (_aligned16(x) and _aligned16(weight) and _aligned16(bias) and _aligned16(residual) and _aligned16(out)):
        return None
    ok = _C.cutlass_fp16_conv3d(
        _wrap_for_dlpack(x), _wrap_for_dlpack(weight), _wrap_for_dlpack(bias),
        _wrap_for_dlpack(residual), _wrap_for_dlpack(out),
        n, d, h, w, c, k, t, r, s, sd, sh, sw,
        torch.cuda.current_stream(x.device).cuda_stream, config, *xs, *os,
    )
    return out if ok else None


def fp16_conv3d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    stride: list[int],
) -> torch.Tensor:
    """fp16-accumulate conv3d with fused bias/residual, channels_last_3d in and out;
    torch's conv when the kernel declines the shape."""
    out = _cutlass_fp16_conv3d(x, weight, bias, residual, stride)
    if out is not None:
        return out
    out = torch.nn.functional.conv3d(x, weight, bias, stride=stride).contiguous(memory_format=torch.channels_last_3d)
    return out if residual is None else out + residual


def fp16_conv3d_out(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    stride: list[int],
    out: torch.Tensor,
) -> None:
    """fp16_conv3d into ``out``; torch's conv plus a copy when the kernel declines the shape."""
    if _cutlass_fp16_conv3d(x, weight, bias, residual, stride, out=out) is not None:
        return
    res = torch.nn.functional.conv3d(x, weight, bias, stride=stride)
    out.copy_(res if residual is None else res + residual)


def _group_norm_chunks(b: int, c: int, t: int, h: int, w: int) -> int:
    # Match group_norm_chunk_rows in group_norm_config.h.
    chunk_rows = 64
    while chunk_rows < 1024 and b * t * h * w * ((c + 63) // 64) > 512 * chunk_rows:
        chunk_rows *= 2
    return -(-(h * w) // chunk_rows)


def group_norm_silu_pad3d(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    pad: list[int],
    silu: bool,
    zero_pad: bool = False,
    out: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-frame GroupNorm + SiLU + causal conv padding in one pass, channels_last_3d out.
    ``stats`` from group_norm_stats3d normalizes a row strip of a frame with that frame's
    statistics. ``out`` is written in place where the kernel can index it, else copied into."""
    b, c, t, h, w = x.shape
    left, right, top, bottom, front = pad
    if min(pad) < 0:
        raise ValueError("group_norm_silu_pad3d: padding must be non-negative")
    if weight is not None:  # the affine params may be fp32; every path wants x's dtype
        weight = weight.to(x.dtype).contiguous()
        bias = _zero_vector(c, x.device, x.dtype) if bias is None else bias.to(x.dtype).contiguous()
    if stats is not None and (stats.shape, stats.dtype, stats.device) != ((b * t, num_groups, 2), torch.float32, x.device):
        raise ValueError(f"group_norm_silu_pad3d: stats must be float32 [{b * t}, {num_groups}, 2] on {x.device}")
    served = not (c % 8 or c > 2048 or (weight is not None and (c % num_groups or num_groups > 1024))
                  or (not zero_pad and (max(left, right) >= w or max(top, bottom) >= h))
                  or b * (t + front) > 65535)
    row_stride = _ndhwc_row_stride(x) if served else None
    if served and row_stride is None:
        if c >= 32 and h * w >= 64 and x.is_contiguous() and _aligned16(x) and x.numel() >= 1 << 20:
            row_stride = -t  # Use direct NCDHW reads when the transpose tile has enough work.
        else:
            row_stride = w * c
            x = x.contiguous(memory_format=torch.channels_last_3d)
    served = served and _aligned16(x)  # the kernels issue 16-byte vector loads
    if not served:
        res = _eager_group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, stats)
        if out is None:
            return res
        out.copy_(res)
        return out

    # frames are written in no particular order, so an out overlapping x goes via a copy
    dst = out if out is not None and _writes_packed_ndhwc(out) and _aligned16(out) and not _tensors_overlap(out, x) else None
    if dst is None:
        dst = torch.empty((b, c, t + front, h + top + bottom, w + left + right),
                          dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
    placeholder = _empty_cuda_tensor(x.device, torch.float32)
    workspace = placeholder
    if weight is None:
        weight = bias = placeholder
    elif stats is None:
        chunks = _group_norm_chunks(b, c, t, h, w)
        workspace = torch.empty(2 * b * t * (chunks * c + num_groups), dtype=torch.float32, device=x.device)
    _C.group_norm_silu_pad3d(
        _wrap_for_dlpack(x), _wrap_for_dlpack(weight), _wrap_for_dlpack(bias),
        _wrap_for_dlpack(dst), _wrap_for_dlpack(workspace),
        _wrap_for_dlpack(placeholder if stats is None else stats.contiguous()),
        b, c, t, h, w, num_groups, eps, left, right, top, bottom, front, silu, zero_pad, row_stride,
        DTYPE_TO_CODE[x.dtype], torch.cuda.current_stream(x.device).cuda_stream,
    )
    if out is None or dst is out:
        return dst
    out.copy_(dst)
    return out


def _ndhwc_row_stride(x: torch.Tensor):
    """Elements between image rows when x is a single frame with packed NHWC rows that sit farther
    apart than W * C (a row-interleaved view the kernels read in place); None otherwise."""
    b, c, t, h, w = x.shape
    if (t == 1 and x.stride(1) == 1 and x.stride(4) == c and x.stride(3) > w * c and x.stride(3) % 8 == 0
            and (b == 1 or x.stride(0) == h * x.stride(3))):
        return x.stride(3)
    return None


def group_norm_stats3d(x: torch.Tensor, num_groups: int, eps: float) -> torch.Tensor:
    """Per-frame GroupNorm (mean, rstd) of x [B, C, T, H, W] as float32 [B*T, num_groups, 2],
    the same statistics group_norm_silu_pad3d computes for itself."""
    b, c, t, h, w = x.shape
    served = not (c % 8 or c > 2048 or c % num_groups or num_groups > 1024 or b * t > 65535)
    row_stride = _ndhwc_row_stride(x) if served else None
    if served and row_stride is None:
        if x.is_contiguous() and _aligned16(x):
            row_stride = -t  # Native contiguous NCDHW input; avoid a layout copy.
        else:
            row_stride = w * c
            x = x.contiguous(memory_format=torch.channels_last_3d)
    served = served and _aligned16(x)
    if not served:
        return _eager_group_norm_stats3d(x, num_groups, eps)
    chunks = _group_norm_chunks(b, c, t, h, w)
    workspace = torch.empty(2 * b * t * chunks * c, dtype=torch.float32, device=x.device)
    stats = torch.empty((b * t, num_groups, 2), dtype=torch.float32, device=x.device)
    _C.group_norm_stats3d(
        _wrap_for_dlpack(x), _wrap_for_dlpack(workspace), _wrap_for_dlpack(stats),
        b, c, t, h, w, num_groups, eps, row_stride, DTYPE_TO_CODE[x.dtype], torch.cuda.current_stream(x.device).cuda_stream,
    )
    return stats


def _writes_packed_ndhwc(out: torch.Tensor) -> bool:
    """Packed channels_last_3d, or for a batch of one a frame-offset view of a longer buffer."""
    if out.is_contiguous(memory_format=torch.channels_last_3d):
        return True
    b, c, _, h, w = out.shape
    st = out.stride()
    return b == 1 and st[1] == 1 and st[4] == c and st[3] == w * c and st[2] == h * w * c


def group_norm_silu_pad3d_out(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out, stats=None) -> None:
    """group_norm_silu_pad3d into ``out``; a frame-offset view leaves room for a caller's halo."""
    group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out, stats)


def _apply_rope1_cuda(
    x: torch.Tensor, freqs_cis: torch.Tensor, *, split_half: bool, inplace: bool
) -> torch.Tensor:
    if not split_half:
        freqs_cis = trim_rope_freqs(x, freqs_cis)
    x_out = x if inplace else torch.empty_like(x)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream

    _C.apply_rope(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(freqs_cis),
        _wrap_for_dlpack(x_out),
        None,  # xk
        None,  # xk_out
        stream_ptr,
        split_half,
    )
    return x_out


def _apply_rope_cuda(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor, *,
    split_half: bool, inplace: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if xq.shape != xk.shape and (
        not hasattr(_C, "apply_rope_gqa") or xq.ndim != 4 or xk.ndim != 4
        or freqs_cis.ndim != 6 or xq.shape[0] != xk.shape[0]
        or xq.shape[3] != xk.shape[3]
        or xq.shape[2 if freqs_cis.shape[1] == 1 else 1]
        != xk.shape[2 if freqs_cis.shape[1] == 1 else 1]
    ):
        return (
            _apply_rope1_cuda(xq, freqs_cis, split_half=split_half, inplace=inplace),
            _apply_rope1_cuda(xk, freqs_cis, split_half=split_half, inplace=inplace),
        )
    if not split_half:
        freqs_cis = trim_rope_freqs(xq, freqs_cis)
    xq_out = xq if inplace else torch.empty_like(xq)
    xk_out = xk if inplace else torch.empty_like(xk)
    stream_ptr = torch.cuda.current_stream(xq.device).cuda_stream

    _C.apply_rope(
        _wrap_for_dlpack(xq),
        _wrap_for_dlpack(freqs_cis),
        _wrap_for_dlpack(xq_out),
        _wrap_for_dlpack(xk),
        _wrap_for_dlpack(xk_out),
        stream_ptr,
        split_half,
    )
    return xq_out, xk_out


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _apply_rope1_cuda(x, freqs_cis, split_half=False, inplace=False)


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis,))
    return _apply_rope1_cuda(x, freqs_cis, split_half=False, inplace=True)


def apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply_rope_cuda(xq, xk, freqs_cis, split_half=False, inplace=False)


def apply_rope_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    check_rope_inplace(xq, xk, readonly=(freqs_cis,))
    return _apply_rope_cuda(xq, xk, freqs_cis, split_half=False, inplace=True)


def _validate_cuda_rms_rope1(kwargs: dict[str, object]) -> ValidationResult:
    x = kwargs["x"]
    freqs_cis = kwargs["freqs_cis"]
    assert isinstance(x, torch.Tensor) and isinstance(freqs_cis, torch.Tensor)
    if _native_rms_rope_layout(x, freqs_cis, extension_op="rms_rope1") is None:
        return ValidationResult.fail("x", "CUDA fused RMS-RoPE requires a supported native layout")
    return ValidationResult.ok()


def _validate_cuda_rms_rope(kwargs: dict[str, object]) -> ValidationResult:
    q, k = kwargs["q"], kwargs["k"]
    q_scale = kwargs.get("q_scale")
    if q_scale is None:
        return ValidationResult.fail("q_scale", "is required for fused CUDA RMS-RoPE")
    k_scale = kwargs.get("k_scale")
    if k_scale is None:
        k_scale = q_scale
    assert all(isinstance(value, torch.Tensor) for value in (q, k, q_scale, k_scale))
    freqs_cis = kwargs["freqs_cis"]
    rot_dim = int(kwargs.get("rot_dim") or 0)
    extension_op = "rms_rope" if k.shape == q.shape else "rms_rope1"
    if _native_rms_rope_layout(q, freqs_cis, extension_op=extension_op, rot_dim=rot_dim) is None:
        return ValidationResult.fail("q", "CUDA fused RMS-RoPE requires a supported native layout")
    if k.dtype != q.dtype:
        return ValidationResult.fail("k", "must have the same dtype as q for fused CUDA RMS-RoPE")
    if k.shape != q.shape and _native_rms_rope_layout(k, freqs_cis, extension_op="rms_rope1", rot_dim=rot_dim) is None:
        return ValidationResult.fail("k", "CUDA fused RMS-RoPE requires a supported native layout")
    if q_scale.ndim != 1 or q_scale.numel() != q.shape[-1]:
        return ValidationResult.fail("q_scale", "must be a 1D tensor matching q head_dim")
    if k_scale.ndim != 1 or k_scale.numel() != k.shape[-1]:
        return ValidationResult.fail("k_scale", "must be a 1D tensor matching k head_dim")
    if k.shape == q.shape and k_scale.dtype != q_scale.dtype:
        return ValidationResult.fail("k_scale", "must match q_scale dtype for fused CUDA RMS-RoPE")
    return ValidationResult.ok()


def _native_rms_rope_layout(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    extension_op: str,
    rot_dim: int = 0,
) -> bool | None:
    bnhd = detect_rms_rope_bnhd(x, freqs_cis, rot_dim=rot_dim)
    if bnhd is None or not (
        _C is not None
        and hasattr(_C, extension_op)
        and x.shape[-1] >= 32
        and x.shape[-1] % 32 == 0
        and x.dtype in (torch.float16, torch.bfloat16)
    ):
        return None
    return bnhd


def _rms_rope1_cuda(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    *,
    split_half: bool,
    inplace: bool,
) -> torch.Tensor:
    assert _native_rms_rope_layout(x, freqs_cis, extension_op="rms_rope1") is not None

    out = x if inplace else torch.empty_like(x)
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    _C.rms_rope1(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(freqs_cis),
        _wrap_for_dlpack(scale),
        _wrap_for_dlpack(out),
        epsilon,
        stream_ptr,
        split_half,
    )
    return out


def _rms_rope_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None,
    epsilon: float,
    *,
    split_half: bool,
    inplace: bool,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k_scale is None:
        k_scale = q_scale

    if q.shape != k.shape:
        if rot_dim:
            fallback = (_eager_rope.rms_rope_split_half_ if inplace
                        else _eager_rope.rms_rope_split_half)
            return fallback(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim=rot_dim)
        if not hasattr(_C, "rms_rope_gqa"):
            return (
                _rms_rope1_cuda(
                    q, freqs_cis, q_scale, epsilon,
                    split_half=split_half, inplace=inplace,
                ),
                _rms_rope1_cuda(
                    k, freqs_cis, k_scale, epsilon,
                    split_half=split_half, inplace=inplace,
                ),
            )

    assert _native_rms_rope_layout(q, freqs_cis, extension_op="rms_rope", rot_dim=rot_dim) is not None

    q_out = q if inplace else torch.empty_like(q)
    k_out = k if inplace else torch.empty_like(k)
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    native_op = _C.rms_rope if q.shape == k.shape else _C.rms_rope_gqa
    native_op(
        _wrap_for_dlpack(q),
        _wrap_for_dlpack(k),
        _wrap_for_dlpack(freqs_cis),
        _wrap_for_dlpack(q_scale),
        _wrap_for_dlpack(k_scale),
        _wrap_for_dlpack(q_out),
        _wrap_for_dlpack(k_out),
        epsilon,
        stream_ptr,
        split_half,
        rot_dim,
    )
    return q_out, k_out


def rms_rope1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    return _rms_rope1_cuda(x, freqs_cis, scale, epsilon, split_half=False, inplace=False)


def rms_rope1_(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    return _rms_rope1_cuda(x, freqs_cis, scale, epsilon, split_half=False, inplace=True)


def rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rms_rope_cuda(
        q, k, freqs_cis, q_scale, k_scale, epsilon,
        split_half=False, inplace=False,
    )


def rms_rope_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k_scale is None:
        k_scale = q_scale
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, k_scale))
    return _rms_rope_cuda(
        q, k, freqs_cis, q_scale, k_scale, epsilon,
        split_half=False, inplace=True,
    )


def rms_rope_split_half1(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    return _rms_rope1_cuda(x, freqs_cis, scale, epsilon, split_half=True, inplace=False)


def rms_rope_split_half1_(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis, scale))
    return _rms_rope1_cuda(x, freqs_cis, scale, epsilon, split_half=True, inplace=True)


def rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _rms_rope_cuda(
        q, k, freqs_cis, q_scale, k_scale, epsilon,
        split_half=True, inplace=False, rot_dim=rot_dim,
    )


def rms_rope_split_half_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k_scale is None:
        k_scale = q_scale
    check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, k_scale))
    return _rms_rope_cuda(
        q, k, freqs_cis, q_scale, k_scale, epsilon,
        split_half=True, inplace=True, rot_dim=rot_dim,
    )



def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _apply_rope1_cuda(x, freqs_cis, split_half=True, inplace=False)


def apply_rope_split_half1_(
    x: torch.Tensor, freqs_cis: torch.Tensor
) -> torch.Tensor:
    check_rope_inplace(x, readonly=(freqs_cis,))
    return _apply_rope1_cuda(x, freqs_cis, split_half=True, inplace=True)


def apply_rope_split_half(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply_rope_cuda(xq, xk, freqs_cis, split_half=True, inplace=False)


def apply_rope_split_half_(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    check_rope_inplace(xq, xk, readonly=(freqs_cis,))
    return _apply_rope_cuda(xq, xk, freqs_cis, split_half=True, inplace=True)


# ---------------------------------------------------------------------------
# SVDQuant W4A4 — native kitchen kernels (int4 MMA GEMM with per-group dequant).
# ---------------------------------------------------------------------------

_SVDQUANT_W4A4_GROUP_SIZE = 64
_SVDQUANT_MIN_SM = (8, 0)
_SVDQUANT_W4A4_BLOCK_N = 128
_SVDQUANT_WORKSPACE_CACHE: dict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _is_svdquant_tile_packed_weight(wgt: torch.Tensor) -> bool:
    return wgt.dim() == 4


def _svdquant_out_features_from_weight(wgt: torch.Tensor) -> int:
    if _is_svdquant_tile_packed_weight(wgt):
        return int(wgt.shape[0]) * _SVDQUANT_W4A4_BLOCK_N
    return int(wgt.shape[0])


def _natural_lora_up_from_tile_packed(lora_up: torch.Tensor) -> torch.Tensor:
    """Return a natural (N, R) view/copy for tile-packed proj_up.

    Converter layout is (N/128, R, 128). cuBLAS addmm_ wants a natural
    row-major (N, R) tensor. Cache the one-time reorder on the source tensor so
    the runtime path keeps cuBLAS speed without paying a per-forward permute.
    """
    if lora_up.dim() != 3:
        return lora_up
    cached = getattr(lora_up, "_ck_natural_lora_up", None)
    if (
        cached is not None
        and cached.device == lora_up.device
        and cached.dtype == lora_up.dtype
        and cached.shape == (lora_up.shape[0] * _SVDQUANT_W4A4_BLOCK_N, lora_up.shape[1])
    ):
        return cached
    natural = lora_up.permute(0, 2, 1).reshape(
        lora_up.shape[0] * _SVDQUANT_W4A4_BLOCK_N, lora_up.shape[1],
    ).contiguous()
    lora_up._ck_natural_lora_up = natural
    return natural


def quantize_svdquant_w4a4(
    x: torch.Tensor,
    smooth: torch.Tensor,
    lora_down: torch.Tensor,
    pad_size: int = 256,
    act_unsigned: bool = False,
    lora_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVDQuant W4A4 activation quantize + smooth + LoRA-down (CUDA).

    Kitchen-native layouts:
      x         (M, K)       bf16/fp16  main-path input (pre-shifted if unsigned)
      smooth    (K,)         bf16/fp16
      lora_down (K, R)       bf16/fp16  natural row-major
      lora_x    (M, K)       bf16/fp16  pre-shift x for LoRA (defaults to x)
      q_x       (M_pad, K/2) int8       two int4 per byte
      ascales   (K/G, M_pad) bf16/fp16  per-row per-group
      lora_act  (M_pad, R)   bf16/fp16 by default (same dtype as x)

    act_unsigned=True selects scale=max/15 + clamp [0,15] (u4 bit patterns for
    downstream u4.s4 MMA). Caller must ensure x is non-negative — shift is a
    model-topology concern kept out of the kernel API. Pass lora_x=raw_x when
    x was pre-shifted (LoRA operates on pre-quantization, pre-shift activations).
    """
    if _cuda_device_capability(x.get_device()) < _SVDQUANT_MIN_SM:
        raise RuntimeError("CUDA SVDQuant W4A4 requires SM80 or newer")
    assert x.dim() == 2 and x.is_contiguous(), "x must be 2D contiguous"
    m, k = x.shape
    r = lora_down.shape[1]
    m_pad = roundup(m, pad_size)
    g = _SVDQUANT_W4A4_GROUP_SIZE
    assert k % g == 0, f"K={k} must be divisible by group_size={g}"

    lora_act_dtype = torch.float32 if os.getenv(
        "COMFY_KITCHEN_SVDQUANT_LORA_ACT_FP32", ""
    ).lower() in {"1", "true", "yes", "on"} else x.dtype
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    reuse_workspace = os.getenv(
        "COMFY_KITCHEN_SVDQUANT_REUSE_WORKSPACE", "1"
    ).lower() not in {"0", "false", "no", "off"}
    if reuse_workspace:
        device_index = x.device.index if x.device.index is not None else torch.cuda.current_device()
        key = (device_index, int(stream_ptr), x.dtype, lora_act_dtype, m_pad, k, r)
        cached = _SVDQUANT_WORKSPACE_CACHE.get(key)
        if cached is None:
            cached = (
                torch.empty(m_pad, k // 2, dtype=torch.uint8, device=x.device),
                torch.empty(k // g, m_pad, dtype=x.dtype, device=x.device),
                torch.empty(m_pad, r, dtype=lora_act_dtype, device=x.device),
            )
            _SVDQUANT_WORKSPACE_CACHE[key] = cached
        q_x, ascales, lora_act = cached
    else:
        q_x = torch.empty(m_pad, k // 2, dtype=torch.uint8, device=x.device)
        ascales = torch.empty(k // g, m_pad, dtype=x.dtype, device=x.device)
        lora_act = torch.empty(m_pad, r, dtype=lora_act_dtype, device=x.device)

    _C.svdquant_quantize_w4a4(
        _wrap_for_dlpack(x),
        _wrap_for_dlpack(smooth),
        _wrap_for_dlpack(lora_down),
        _wrap_for_dlpack(q_x),
        _wrap_for_dlpack(ascales),
        _wrap_for_dlpack(lora_act),
        bool(act_unsigned),
        stream_ptr,
    )

    # LoRA-down uses un-shifted, un-smoothed x (SVDQuant invariant). Pure bf16
    # matmul returns bf16/fp16, which is exactly what scaled_mm's Python
    # epilogue consumes. Keeping this buffer 16-bit avoids a per-layer fp32
    # allocation and a later fp32->bf16/fp16 cast without changing CUDA-path
    # numerics. Set COMFY_KITCHEN_SVDQUANT_LORA_ACT_FP32=1 to force the older
    # fp32 staging buffer if a quality regression is suspected.
    lora_src = lora_x if lora_x is not None else x
    if m > 0:
        lora_act_rows = lora_act[:m]
        if lora_act_rows.dtype == lora_src.dtype and lora_act_rows.is_contiguous():
            torch.mm(lora_src, lora_down, out=lora_act_rows)
        else:
            lora_act_rows.copy_(lora_src @ lora_down, non_blocking=True)
    if m_pad > m:
        lora_act[m:].zero_()
    return q_x.view(torch.int8), ascales, lora_act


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
    """SVDQuant W4A4 int4 GEMM + LoRA-up + bias (CUDA).

    int4 MMA + per-group dequant + bias run in one kernel. By default, when
    lora_act_in already has the output dtype and proj_up's layout matches the
    weight layout, LoRA-up is fused into the CUDA epilogue with bf16/fp16
    tensor-core MMA. Set COMFY_KITCHEN_SVDQUANT_FUSE_LORA_UP=0 to force the
    older Python/cuBLAS addmm_ epilogue for comparison.

    Kitchen-native layouts:
      act         (M, K/2)   int8       two int4 per byte (signed or unsigned)
      wgt         (N, K/2)   int8       signed int4 weight, natural row-major
        or        (N/128, K/64, 32, 128) int8 kitchen_tile_packed_w4a4
      ascales     (K/G, M)   bf16/fp16  per-row per-group
      wscales     (K/G, N)   bf16/fp16  per-col per-group
        or        (N/128, K/G, 128) bf16/fp16 for tile-packed wgt
      lora_act_in (M, R)     bf16/fp16 or fp32
      lora_up     (N, R) or (N/128, R, 128) bf16/fp16
      bias        (N,) or (N/128, 128) bf16/fp16  (optional)
      out         (M, N)     bf16/fp16  (= lora_up.dtype)

    act_unsigned: if True, A fragments go through u4.s4 MMA instead of s4.s4.
    Set COMFY_KITCHEN_SVDQUANT_FAST_ACCUM=1 to use the experimental packed
    half2/bfloat162 accumulator instead of the default fp32 accumulator.
    """
    if _cuda_device_capability(act.get_device()) < _SVDQUANT_MIN_SM:
        raise RuntimeError("CUDA SVDQuant W4A4 requires SM80 or newer")
    m = act.shape[0]
    n = _svdquant_out_features_from_weight(wgt)
    out = torch.empty(m, n, dtype=lora_up.dtype, device=act.device)
    empty = torch.empty(0, dtype=lora_up.dtype, device=act.device)
    fast_accum = os.getenv("COMFY_KITCHEN_SVDQUANT_FAST_ACCUM", "").lower() in {
        "1", "true", "yes", "on",
    }
    shared_scale_env = os.getenv("COMFY_KITCHEN_SVDQUANT_SHARED_SCALE")
    if shared_scale_env is None:
        shared_scale = _is_svdquant_tile_packed_weight(wgt)
    else:
        shared_scale = shared_scale_env.lower() in {"1", "true", "yes", "on"}
    lora_up_layout_matches_wgt = (
        _is_svdquant_tile_packed_weight(wgt) == (lora_up.dim() == 3)
    )
    fuse_lora_env = os.getenv("COMFY_KITCHEN_SVDQUANT_FUSE_LORA_UP")
    fuse_lora = (
        lora_act_in.dtype == out.dtype
        and lora_up_layout_matches_wgt
        and (fuse_lora_env is None or fuse_lora_env.lower() in {"1", "true", "yes", "on"})
    )

    stream_ptr = torch.cuda.current_stream(act.device).cuda_stream
    _C.svdquant_scaled_mm_w4a4(
        _wrap_for_dlpack(act.view(torch.uint8)),
        _wrap_for_dlpack(wgt.view(torch.uint8)),
        _wrap_for_dlpack(ascales),
        _wrap_for_dlpack(wscales),
        _wrap_for_dlpack(lora_act_in),
        _wrap_for_dlpack(lora_up),
        _wrap_for_dlpack(bias if bias is not None else empty),
        _wrap_for_dlpack(out),
        act_unsigned,
        fast_accum,
        shared_scale,
        fuse_lora,
        stream_ptr,
    )

    if not fuse_lora:
        # LoRA-up via bf16/fp16 addmm_. CUDA quantize normally returns lora_act
        # in out.dtype, so the common unfused comparison path avoids a cast.
        lora_bf16 = lora_act_in if lora_act_in.dtype == out.dtype else lora_act_in.to(out.dtype)
        lora_up_mm = _natural_lora_up_from_tile_packed(lora_up)
        out.addmm_(lora_bf16, lora_up_mm.t())
    return out


# Above this M the fused MMA kernel falls behind cuBLAS bf16 GEMM on Blackwell
# (cuBLAS approaches peak; the kernel here is single-thread-per-N-row in the
# dequant pass and lacks cp.async pipelining). Empirically the crossover sits
# near M=256 on RTX 5090 / Qwen-Image-Edit shapes (M=256: 1.6x vs eager,
# M=512: 0.88x). Above the limit we route to a CUDA-side dequant +
# torch.matmul (cuBLAS) path. Future tuning of the MMA kernel will raise
# this limit and eventually remove the fallback.
_AWQ_W4A16_MMA_M_LIMIT = 256


def _awq_w4a16_dequant_then_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    wzeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Large-M fallback: dequantize qweight to bf16 then bf16 cuBLAS matmul.

    qweight (N, K/2) int8 packed uint4 → W (N, K) bf16 via group dequant, then
    `out = x @ W.T`. Same algebra as eager.gemv_awq_w4a16 — used for M values
    where the in-kitchen MMA kernel is slower than cuBLAS bf16 GEMM.
    """
    n, k_half = qweight.shape
    k = k_half * 2
    g = group_size
    compute_dtype = wscales.dtype

    x32 = qweight.to(torch.int32)
    lo = (x32 & 0xF).to(torch.int8)
    hi = ((x32 >> 4) & 0xF).to(torch.int8)
    nibbles = torch.stack([lo, hi], dim=-1).reshape(n, k).to(compute_dtype)
    w = (
        (nibbles.view(n, k // g, g) - 8.0) * wscales.t().unsqueeze(-1)
        + wzeros.t().unsqueeze(-1)
    ).view(n, k)
    return x.matmul(w.t())


def gemv_awq_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    wscales: torch.Tensor,
    wzeros: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 64,
) -> torch.Tensor:
    """AWQ W4A16 matmul: int4 weight @ fp activation (CUDA, kitchen-native).

    Tiered routing:
      M ≤ 8                    naive 1-thread-per-output kernel (GEMV-style)
      8 < M ≤ 512              fused int4 x bf16/fp16 MMA kernel — dequant
                               into shmem, mma.m16n8k16.f32 along K, no
                               intermediate bf16 W workspace
      M > 512                  dequant + cuBLAS bf16 matmul fallback

    bias is applied externally (`out.add_`), mirroring
    scaled_mm_svdquant_w4a4's epilogue contract.

    Layouts (match comfy_kitchen.backends.eager.awq):
      x        (M, K)   bf16/fp16  row-major activation. Leading dims are
                                   flattened.
      qweight  (N, K/2) int8       two unsigned int4 per byte
      wscales  (K/G, N) bf16/fp16  per-group, per-output-col scale
      wzeros   (K/G, N) bf16/fp16  per-group, per-output-col zero
      bias     (N,)     bf16/fp16  optional (= wscales.dtype)
      out      (..., N) bf16/fp16  same dtype as wscales
    """
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    m, k = x2d.shape
    n = qweight.shape[0]
    if k % group_size != 0:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    if qweight.shape[1] * 2 != k:
        raise ValueError(f"qweight K//2={qweight.shape[1]} inconsistent with x K={k}")

    if (m >= 128 and 0 < n * k <= 16 * 1024 * 1024 and group_size % 2 == 0
            and wscales.dtype == torch.float16 and _cuda_device_is_turing(x.get_device())
            and not _cuda_device_is_nvidia_16_series(x.get_device()) and hasattr(_C, "unpack_awq_fp16")):
        weight = torch.empty((n, k), dtype=torch.float16, device=x.device)
        _C.unpack_awq_fp16(
            _wrap_for_dlpack(qweight.contiguous().view(torch.uint8)), _wrap_for_dlpack(wscales.contiguous()),
            _wrap_for_dlpack(wzeros.contiguous()), _wrap_for_dlpack(weight), group_size,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        out2d = x2d.to(weight.dtype).matmul(weight.t())
    elif m > _AWQ_W4A16_MMA_M_LIMIT:
        out2d = _awq_w4a16_dequant_then_matmul(
            x2d.contiguous().to(wscales.dtype), qweight, wscales, wzeros, group_size,
        )
    else:
        out2d = torch.empty(m, n, dtype=wscales.dtype, device=x.device)
        stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
        _C.awq_w4a16(
            _wrap_for_dlpack(x2d.contiguous().to(wscales.dtype)),
            _wrap_for_dlpack(qweight.view(torch.uint8)),
            _wrap_for_dlpack(wscales),
            _wrap_for_dlpack(wzeros),
            _wrap_for_dlpack(out2d),
            group_size,
            stream_ptr,
        )

    if bias is not None:
        out2d.add_(bias)

    return out2d.reshape(*orig_shape[:-1], n)


def _build_constraints() -> dict:
    def _na3d_launch_rule(q):
        # head dims the kernel is built for, and grid y = T * H, grid z = B * heads
        if q is not None:
            if q.shape[-1] not in _NA3D_HEAD_DIMS:
                return ValidationResult.fail("q", f"head_dim must be one of {_NA3D_HEAD_DIMS}")
            if q.shape[1] * q.shape[2] > 65535 or q.shape[0] * q.shape[4] > 65535:
                return ValidationResult.fail("q", "grid dims exceed CUDA limits")
        return ValidationResult.ok()

    def _na3d_call_rule(kwargs):
        common = na3d_common_call_rule(kwargs)
        if not common.success:
            return common
        return _na3d_launch_rule(kwargs.get("q"))

    def _window_attention_call_rule(kwargs):
        common = window_attention_common_call_rule(kwargs)
        if not common.success:
            return common
        launch = _na3d_launch_rule(kwargs.get("q"))
        if not launch.success:
            return launch
        kh = kwargs.get("kh")
        if kh is not None and len(kh) > 8:
            return ValidationResult.fail("kh", "at most 8 distinct per-plane windows")
        return ValidationResult.ok()

    cuda_devices = frozenset({"cuda"})

    constraints = {
        "sol_attn": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16, torch.float32}),
                    shape_rules=(ExactDims(4),),
                ),
                "k": ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16, torch.float32}),
                    shape_rules=(ExactDims(4),),
                ),
                "v": ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16, torch.float32}),
                    shape_rules=(ExactDims(4),),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
            call_rules=(sol_attn_common_call_rule, _sol_attn_head_dims_rule, _sol_input_dtype_rule),
        ),
        "vsa2_attn": FunctionConstraints(
            params={
                name: ParamConstraint(
                    dtypes=frozenset({torch.bfloat16, torch.float16}),
                    shape_rules=(ExactDims(4),),
                )
                for name in ("q", "k", "v")
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
            call_rules=(vsa2_attn_common_call_rule,),
        ),
        "na3d": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "k": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "v": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
            call_rules=(_na3d_call_rule,),
        ),
        "window_attention": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "k": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "v": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
            call_rules=(_window_attention_call_rule,),
        ),
        "delaunay3d": FunctionConstraints(
            params={
                "points": ParamConstraint(dtypes=frozenset({torch.float32, torch.float64}), shape_rules=(ExactDims(2),)),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "mesh_bvh": FunctionConstraints(
            params={"triangles": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(3),))},
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "closest_point_on_mesh": FunctionConstraints(
            params={"points": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(2),))},
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "closest_hit_on_mesh": FunctionConstraints(
            params={
                "origins": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(2),)),
                "directions": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(2),)),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "connected_components": FunctionConstraints(
            params={"edges": ParamConstraint(dtypes=frozenset({torch.int32, torch.int64}), shape_rules=(ExactDims(2),))},
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "edge_collapse_checks": FunctionConstraints(
            params={
                "vertices": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(2),)),
                "faces": ParamConstraint(dtypes=frozenset({torch.int32, torch.int64}), shape_rules=(ExactDims(2),)),
                "edges": ParamConstraint(dtypes=frozenset({torch.int32, torch.int64}), shape_rules=(ExactDims(2),)),
                "positions": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(2),)),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "min_cut": FunctionConstraints(
            params={
                "nbr": ParamConstraint(dtypes=frozenset({torch.int32, torch.int64}), shape_rules=(ExactDims(2),)),
                "cap": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(2),)),
                "s_cap": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(1),)),
                "t_cap": ParamConstraint(dtypes=frozenset({torch.float32}), shape_rules=(ExactDims(1),)),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "adaln": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "shift": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
        ),        "rms_adaln": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "shift": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "fp16_conv3d": FunctionConstraints(
            params={
                "x": ParamConstraint(dtypes=frozenset({torch.float16}), shape_rules=(ExactDims(5),)),
                "weight": ParamConstraint(dtypes=frozenset({torch.float16}), shape_rules=(ExactDims(5),)),
                "bias": ParamConstraint(dtypes=frozenset({torch.float16, type(None)})),
                "residual": ParamConstraint(dtypes=frozenset({torch.float16, type(None)})),
            },
            default_devices=cuda_devices,
        ),
        "group_norm_stats3d": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(5),),
                ),
            },
            default_devices=cuda_devices,
        ),
        "group_norm_silu_pad3d": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(5),),
                ),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16, type(None)}),
                ),
                "bias": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16, type(None)}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "quantize_per_tensor_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
                "output_type": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float8_e5m2}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "dequantize_per_tensor_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float8_e5m2}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
                "output_type": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "stochastic_rounding_fp8": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "rng": ParamConstraint(dtypes=frozenset({torch.uint8})),
                "output_type": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float8_e5m2}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "quantize_nvfp4": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "per_tensor_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "quantize_mxfp8": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
            },
            default_devices=cuda_devices,
        ),
        "dequantize_nvfp4": FunctionConstraints(
            params={
                "qx": ParamConstraint(
                    dtypes=frozenset({torch.uint8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=0, factor=16)),
                ),
                "per_tensor_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
                "block_scales": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn}),
                ),
                "output_type": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "apply_rope1": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
            },
            default_devices=cuda_devices,
        ),
        "apply_rope": FunctionConstraints(
            params={
                "xq": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "xk": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
            },
            default_devices=cuda_devices,
        ),
        "rms_rope": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "k": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "q_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
                "k_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
            },
            default_devices=cuda_devices,
            call_rules=(_validate_cuda_rms_rope,),
        ),
        "rms_rope1": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
            },
            default_devices=cuda_devices,
            call_rules=(_validate_cuda_rms_rope1,),
        ),
        "rms_rope_split_half": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "k": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "q_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
                "k_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
            },
            default_devices=cuda_devices,
            call_rules=(_validate_cuda_rms_rope,),
        ),
        "rms_rope_split_half1": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
            },
            default_devices=cuda_devices,
            call_rules=(_validate_cuda_rms_rope1,),
        ),
        "quantize_int8_tensorwise": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16, float, str}),
                ),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "quantize_int8_rowwise": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "quantize_and_rotate_rowwise": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "H": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "quantize_int8_convrot_weight": FunctionConstraints(
            params={
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "rotate_int8_convrot_weight": FunctionConstraints(
            params={
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "quantize_w4a8_int8_weight": FunctionConstraints(
            params={
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "symmetric": ParamConstraint(dtypes=frozenset({bool})),
                "scale_dtype": ParamConstraint(dtypes=frozenset({torch.float8_e4m3fn, torch.float32})),
                "codebook": ParamConstraint(dtypes=frozenset({bool})),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "dequantize_w4a8_int8_weight": FunctionConstraints(
            params={
                "qdata": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2),),
                ),
                "s_rel": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float32}),
                    shape_rules=(ExactDims(2),),
                ),
                "s_channel": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                    shape_rules=(ExactDims(1),),
                ),
                "codebook": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                    shape_rules=(ExactDims(1),),
                ),
                "correction": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "output_dtype": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "pack_w4a8_mma_weights_": FunctionConstraints(
            params={
                "storage": ParamConstraint(
                    dtypes=frozenset({torch.uint8}),
                    shape_rules=(ExactDims(1),),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(8, 0),
        ),
        "w4a8_int8_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "qdata": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2),),
                ),
                "s_rel": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn, torch.float32}),
                    shape_rules=(ExactDims(2),),
                ),
                "s_channel": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                    shape_rules=(ExactDims(1),),
                ),
                "codebook": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                    shape_rules=(ExactDims(1),),
                ),
                "correction": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "bias": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "out_dtype": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(8, 0),
        ),
        "dequantize_int8_convrot_weight": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2),),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "dequantize_int8_convrot_weight_dtype": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2),),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "group_size": ParamConstraint(dtypes=frozenset({int})),
                "output_dtype_code": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "dequantize_int8_simple": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
        ),
        "dequantize_int8_simple_dtype": FunctionConstraints(
            params={
                "q": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                ),
                "scale": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "output_dtype_code": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
        ),
        "apply_rope_split_half1": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
            },
            default_devices=cuda_devices,
        ),
        "apply_rope_split_half": FunctionConstraints(
            params={
                "xq": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "xk": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(4),),
                ),
                "freqs_cis": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(6),),
                ),
            },
            default_devices=cuda_devices,
        ),
        "quantize_svdquant_w4a4": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=64)),
                ),
                "smooth": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                ),
                "lora_down": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=_SVDQUANT_MIN_SM,
        ),
        "scaled_mm_svdquant_w4a4": FunctionConstraints(
            params={
                "act": ParamConstraint(dtypes=frozenset({torch.int8}), shape_rules=(ExactDims(2),)),
                "wgt": ParamConstraint(dtypes=frozenset({torch.int8})),
                "ascales": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16})),
                "wscales": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16})),
                "lora_act_in": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16})
                ),
                "lora_up": ParamConstraint(dtypes=frozenset({torch.float16, torch.bfloat16})),
            },
            default_devices=cuda_devices,
            min_compute_capability=_SVDQUANT_MIN_SM,
        ),
        "quantize_convrot_w4a4_weight": FunctionConstraints(
            params={
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=64)),
                ),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "quant_group_size": ParamConstraint(dtypes=frozenset({int})),
                "stochastic_rounding": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "dequantize_convrot_w4a4_weight": FunctionConstraints(
            params={
                "qdata": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=32)),
                ),
                "scales": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "quant_group_size": ParamConstraint(dtypes=frozenset({int})),
                "output_dtype": ParamConstraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16})),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "convrot_w4a4_linear": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(MinDims(2),),
                ),
                "qweight": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=32)),
                ),
                "wscales": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(1),),
                ),
                "bias": ParamConstraint(dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
                "quant_group_size": ParamConstraint(dtypes=frozenset({int})),
                "linear_dtype": ParamConstraint(dtypes=frozenset({str})),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
        "prepare_int4_weight_for_int8_linear": FunctionConstraints(
            params={
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=32)),
                ),
            },
            default_devices=cuda_devices,
        ),
        "gemv_awq_w4a16": FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                ),
                "qweight": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2),),
                ),
                "wscales": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
                "wzeros": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                    shape_rules=(ExactDims(2),),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        ),
    }

    constraints["fp16_linear"] = FunctionConstraints(
        params={
            "x": ParamConstraint(
                dtypes=frozenset({torch.float16}),
                shape_rules=(MinDims(2),),
            ),
            "weight": ParamConstraint(
                dtypes=frozenset({torch.float16}),
                shape_rules=(ExactDims(2),),
            ),
            "bias": ParamConstraint(dtypes=frozenset({torch.float16})),
            "residual": ParamConstraint(dtypes=frozenset({torch.float16})),
            "residual_scale": ParamConstraint(dtypes=frozenset({torch.float16})),
        },
        default_devices=cuda_devices,
        min_compute_capability=(7, 5),
    )

    if _CUBLASLT_AVAILABLE:
        constraints["int8_linear"] = FunctionConstraints(
            params={
                "x": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                    shape_rules=(MinDims(2),),
                ),
                "weight": ParamConstraint(
                    dtypes=frozenset({torch.int8}),
                    shape_rules=(ExactDims(2),),
                ),
                "weight_scale": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
                "bias": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "out_dtype": ParamConstraint(
                    dtypes=frozenset({torch.float32, torch.float16, torch.bfloat16}),
                ),
                "convrot": ParamConstraint(dtypes=frozenset({bool})),
                "convrot_groupsize": ParamConstraint(dtypes=frozenset({int})),
            },
            default_devices=cuda_devices,
            min_compute_capability=(7, 5),
        )
        constraints["scaled_mm_nvfp4"] = FunctionConstraints(
            params={
                "a": ParamConstraint(
                    dtypes=frozenset({torch.uint8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=16)),
                ),
                "b": ParamConstraint(
                    dtypes=frozenset({torch.uint8}),
                    shape_rules=(ExactDims(2), DivisibleBy(dim=1, factor=16)),
                ),
                "tensor_scale_a": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
                "tensor_scale_b": ParamConstraint(
                    dtypes=frozenset({torch.float32}),
                ),
                "block_scale_a": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn}),
                ),
                "block_scale_b": ParamConstraint(
                    dtypes=frozenset({torch.float8_e4m3fn}),
                ),
                "out_dtype": ParamConstraint(
                    dtypes=frozenset({torch.float16, torch.bfloat16}),
                ),
            },
            default_devices=cuda_devices,
            min_compute_capability=(10, 0),
        )

    for inplace_name, functional_name in {
        "apply_rope_": "apply_rope",
        "apply_rope1_": "apply_rope1",
        "apply_rope_split_half_": "apply_rope_split_half",
        "apply_rope_split_half1_": "apply_rope_split_half1",
        "rms_rope_": "rms_rope",
        "rms_rope1_": "rms_rope1",
        "rms_rope_split_half_": "rms_rope_split_half",
        "rms_rope_split_half1_": "rms_rope_split_half1",
    }.items():
        constraints[inplace_name] = constraints[functional_name]
    for name in ("fp16_conv3d", "group_norm_silu_pad3d"):
        if name in constraints:
            constraints[name + "_out"] = with_out_param(constraints[name])
    if _CUBLASLT_AVAILABLE:
        constraints["w4a8_int8_linear"] = replace(constraints["w4a8_int8_linear"], min_compute_capability=(7, 5))
    constraints["w4a8_packed_linear"] = with_w4a8_packed_storage(constraints["w4a8_int8_linear"])
    return constraints


def _register():
    """Register CUDA backend with the global registry."""
    if not _EXT_AVAILABLE:
        registry.mark_unavailable("cuda", _EXT_ERROR)
        return

    # A combined wheel also ships this extension; ROCm tensors cannot enter it.
    if getattr(torch.version, "hip", None):
        registry.mark_unavailable("cuda", "PyTorch ROCm/HIP build")
        return

    if not torch.cuda.is_available():
        registry.mark_unavailable("cuda", "CUDA not available on this system")
        return

    registry.register(
        name="cuda",
        module=__import__(__name__, fromlist=__all__),
        capabilities=_build_constraints(),
    )


_register()
