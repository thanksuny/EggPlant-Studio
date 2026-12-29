from fractions import Fraction

import torch
from torch.utils.data import Dataset

from .binary_pretrain import BinaryPretrainDataset
from .binary_sft import BinarySFTDataset


class MixtureDataset(Dataset):
    default_weights = {
        'general_lm': Fraction(1, 10),
        'general_sft': Fraction(1, 10),
        'user_lm': Fraction(16, 25),
        'user_sft': Fraction(4, 25),
    }

    def __init__(self, sources, samples, seed=42, weights=None):
        if samples < 1:
            raise ValueError('samples must be positive')
        self.sources = {}
        for name, path in sources.items():
            if path is None:
                continue
            if name not in self.default_weights:
                raise ValueError(f'Unknown mixture source: {name}')
            dataset_class = BinarySFTDataset if name.endswith('_sft') else BinaryPretrainDataset
            self.sources[name] = dataset_class(path)
        if not self.sources:
            raise ValueError('At least one dataset is required')
        for group in ('general', 'user'):
            if not any(name.startswith(group + '_') for name in self.sources):
                raise ValueError(f'Missing {group} data')
        if not any(name.endswith('_sft') for name in self.sources):
            raise ValueError('Mixture requires SFT data for alignment')
        self.max_length = next(iter(self.sources.values())).max_length
        tokenizer_hash = next(iter(self.sources.values())).manifest.get('tokenizer_sha256')
        for name, dataset in self.sources.items():
            if len(dataset) == 0:
                raise ValueError(f'Dataset is empty: {name}')
            if dataset.max_length != self.max_length:
                raise ValueError('All mixture sources must use the same sequence length')
            if dataset.manifest.get('tokenizer_sha256') != tokenizer_hash:
                raise ValueError('All mixture sources must use the same tokenizer')
        self.size = samples
        self.seed = seed
        self.names = [name for name in self.default_weights if name in self.sources]
        if weights is None:
            resolved = {name: self.default_weights[name] for name in self.names}
            for group in ('general', 'user'):
                lm_name, sft_name = group + '_lm', group + '_sft'
                if lm_name not in resolved and sft_name in resolved:
                    resolved[sft_name] += self.default_weights[lm_name]
                if sft_name not in resolved and lm_name in resolved:
                    resolved[lm_name] += self.default_weights[sft_name]
        else:
            if set(weights) != set(self.names):
                raise ValueError('Weights must specify every available source exactly once')
            resolved = {name: Fraction(str(weights[name])) for name in self.names}
        if any(weight <= 0 for weight in resolved.values()) or sum(resolved.values()) <= 0:
            raise ValueError('Mixture weights must be positive')
        total = sum(resolved.values())
        self.weights = {name: weight / total for name, weight in resolved.items()}
        self._permutations = {}
        self._position = 0
        self._counts = {name: 0 for name in self.names}
        self.manifest = {
            'format': 'eggplant-mixture',
            'version': 1,
            'max_length': self.max_length,
            'tokenizer_sha256': tokenizer_hash,
            'seed': seed,
            'weights': {name: str(weight) for name, weight in self.weights.items()},
            'source_specs': [
                {
                    'name': name,
                    'role': 'sft' if name.endswith('_sft') else 'lm',
                    'directory': str(self.sources[name].directory.resolve()),
                    'sources': self.sources[name].manifest['sources'],
                }
                for name in self.names
            ],
            'sources': [source for name in self.names for source in self.sources[name].manifest['sources']],
        }

    def __len__(self):
        return self.size

    def _seek(self, position):
        if position < 0 or position > self.size:
            raise IndexError(position)
        if position < self._position:
            self._position = 0
            self._counts = {name: 0 for name in self.names}
        while self._position < position:
            self._step()
        return self._counts

    def _step(self):
        name = max(self.names, key=lambda item: (
            (self._position + 1) * self.weights[item] - self._counts[item],
            -self.names.index(item),
        ))
        occurrence = self._counts[name]
        self._counts[name] += 1
        self._position += 1
        return name, occurrence

    def counts(self, position):
        return self._seek(position).copy()

    def source_at(self, position):
        if position < 0 or position >= self.size:
            raise IndexError(position)
        self._seek(position)
        return self._step()

    def _index(self, name, occurrence):
        dataset = self.sources[name]
        cycle, index = divmod(occurrence, len(dataset))
        cached = self._permutations.get(name)
        if cached is None or cached[0] != cycle:
            generator = torch.Generator().manual_seed(self.seed + self.names.index(name) * 1000003 + cycle)
            cached = (cycle, torch.randperm(len(dataset), generator=generator).tolist())
            self._permutations[name] = cached
        return cached[1][index]

    def __getitem__(self, position):
        name, occurrence = self.source_at(position)
        return self.sources[name][self._index(name, occurrence)]

    def close(self):
        for dataset in self.sources.values():
            dataset.close()
