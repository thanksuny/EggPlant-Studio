import torch
from torch import nn
from torch.nn import functional as F


def ste(value, quantized):
    return value + (quantized - value).detach()


def quantize_weight(weight):
    scale = weight.abs().mean().clamp_min(1e-8)
    quantized = torch.round(weight / scale).clamp(-1, 1)
    return quantized * scale, scale


def quantize_activation(value):
    scale = (value.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    quantized = torch.round(value / scale).clamp(-128, 127)
    return quantized * scale, scale


class BitLinear(nn.Linear):
    def forward(self, value):
        quantized_weight, _ = quantize_weight(self.weight)
        quantized_value, _ = quantize_activation(value)
        return F.linear(
            ste(value, quantized_value),
            ste(self.weight, quantized_weight),
            self.bias,
        )
