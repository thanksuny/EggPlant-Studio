import torch

from runtime.packed.bitlinear import PackedBitLinear


class PackedShapeBitLinear(PackedBitLinear):
    def __init__(self, in_features, out_features, bias=False):
        packed = torch.empty((out_features, in_features // 4), dtype=torch.uint8)
        super().__init__(packed, torch.ones(()), in_features, out_features)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        self._scale = float(self.weight_scale)
