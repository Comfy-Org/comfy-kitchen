"""Weight-only layouts with scales stored alongside the packed tensor."""

from dataclasses import dataclass

from comfy_kitchen.backends.nvrtc import mxfp6_dense_kernels as dense

from .base import BaseLayoutParams, QuantizedLayout


class _PackedLinear(QuantizedLayout):
    @classmethod
    def get_plain_tensors(cls, qtensor):
        return qtensor._qdata, qtensor.params.scale

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        return {"": qdata, "_scale": params.scale}


class MXFP6Linear(_PackedLinear):
    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        mode: str = "e2m3"

    @classmethod
    def quantize(cls, tensor, mode="e2m3", scale_dtype=None, **kwargs):
        options = {} if scale_dtype is None else {"scale_dtype": scale_dtype}
        q, scale = dense.quantize_mxfp6(tensor, mode, **options)
        return q, cls.Params(scale, tensor.dtype, tuple(tensor.shape), mode)

    @classmethod
    def requantize_kwargs(cls, qtensor):
        return {"mode": qtensor.params.mode, "scale_dtype": qtensor.params.scale.dtype}

    @classmethod
    def dequantize(cls, qdata, params):
        return dense.dequantize_mxfp6(qdata, params.scale, params.mode).to(params.orig_dtype)

    @classmethod
    def get_logical_shape_from_storage(cls, shape):
        return shape[0], shape[1] // 3 * 4


class FP8HCLinear(_PackedLinear):
    Params = BaseLayoutParams

    @classmethod
    def quantize(cls, tensor, group_size=32, **kwargs):
        q, scale = dense.quantize_fp8_hc(tensor, group_size=group_size)
        return q, cls.Params(scale, tensor.dtype, tuple(tensor.shape))

    @classmethod
    def requantize_kwargs(cls, qtensor):
        return {"group_size": qtensor.shape[-1] // qtensor.params.scale.shape[-1]}

    @classmethod
    def dequantize(cls, qdata, params):
        return dense.dequantize_fp8_hc(qdata, params.scale).to(params.orig_dtype)
