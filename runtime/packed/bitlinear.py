import ctypes
import os
from pathlib import Path

import torch
from torch import nn

from runtime.trainer.bitlinear import BitLinear

PROJECT = Path(__file__).resolve().parents[2]
KERNEL = Path(os.environ.get('EGGPLANT_KERNEL', PROJECT / 'kernels' / 'ternary_avx2.dll'))
_LIBRARY = ctypes.CDLL(str(KERNEL))
_FLOAT_FUNCTION = _LIBRARY.ternary_gemm_i2_float_avx2
_FLOAT_FUNCTION.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
_FLOAT_FUNCTION.restype = None


def pack_weights(weight):
    n, k = weight.shape
    codes = (weight.to(torch.int16) + 1).reshape(n, k // 128, 4, 32)
    packed = (codes[:, :, 0, :] << 6) | (codes[:, :, 1, :] << 4) | (codes[:, :, 2, :] << 2) | codes[:, :, 3, :]
    return packed.to(torch.uint8).reshape(n, k // 4).contiguous()


class PackedBitLinear(nn.Module):
    def __init__(self, packed_weight, weight_scale, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer('packed_weight', packed_weight.clone())
        self.register_buffer('weight_scale', weight_scale.detach().clone())
        self._scale = float(weight_scale)

    @classmethod
    def from_linear(cls, layer):
        weight = layer.weight.detach()
        scale = weight.abs().mean().clamp_min(1e-8)
        quantized = torch.round(weight / scale).clamp(-1, 1).to(torch.int8)
        return cls(pack_weights(quantized), scale, layer.in_features, layer.out_features)

    def forward(self, value):
        input_shape = value.shape
        flat_value = value.reshape(-1, input_shape[-1]).contiguous()
        output = torch.empty(flat_value.shape[0], self.out_features, dtype=torch.float32)
        _FLOAT_FUNCTION(
            self.packed_weight.data_ptr(), flat_value.data_ptr(), output.data_ptr(),
            flat_value.shape[0], self.out_features, self.in_features, self._scale,
        )
        return output.view(*input_shape[:-1], self.out_features)


def replace_bitlinear(module):
    for name, child in list(module.named_children()):
        if isinstance(child, BitLinear):
            setattr(module, name, PackedBitLinear.from_linear(child))
        else:
            replace_bitlinear(child)
    return module
