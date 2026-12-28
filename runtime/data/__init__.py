__all__ = ['BinaryPretrainDataset', 'write_pretrain_dataset', 'BinarySFTDataset', 'write_sft_dataset', 'MixtureDataset']


def __getattr__(name):
    if name == 'MixtureDataset':
        from .mixture import MixtureDataset
        return MixtureDataset
    if name in ('BinaryPretrainDataset', 'write_pretrain_dataset'):
        from .binary_pretrain import BinaryPretrainDataset, write_pretrain_dataset
        return {'BinaryPretrainDataset': BinaryPretrainDataset, 'write_pretrain_dataset': write_pretrain_dataset}[name]
    if name in ('BinarySFTDataset', 'write_sft_dataset'):
        from .binary_sft import BinarySFTDataset, write_sft_dataset
        return {'BinarySFTDataset': BinarySFTDataset, 'write_sft_dataset': write_sft_dataset}[name]
    raise AttributeError(name)
