import math
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Sampler

from runtime.tokenizer import MiniMindTokenizer
from .model import MiniMindForCausalLM


def get_lr(current_step, total_steps, learning_rate, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return learning_rate * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return learning_rate * (0.1 + 0.45 * (1 + math.cos(angle)))


def setup_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def log(message):
    print(message, flush=True)


class SkipBatchSampler(Sampler):
    def __init__(self, indices, batch_size, skip_batches=0):
        self.indices = indices
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for index in self.indices:
            batch.append(index)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if batch and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total = (len(self.indices) + self.batch_size - 1) // self.batch_size
        return max(0, total - self.skip_batches)


def init_model(config, tokenizer_path, weight_path=None):
    tokenizer = MiniMindTokenizer(tokenizer_path)
    config.vocab_size = tokenizer.vocab_size
    model = MiniMindForCausalLM(config)
    if weight_path:
        weights = torch.load(weight_path, map_location='cpu')
        embedding = weights.get('model.embed_tokens.weight')
        if embedding is not None and embedding.shape[0] != tokenizer.vocab_size:
            raise ValueError(f'Tokenizer vocabulary {tokenizer.vocab_size} does not match checkpoint vocabulary {embedding.shape[0]}')
        model.load_state_dict(weights, strict=True)
        del weights
    total = sum(parameter.numel() for parameter in model.parameters()) / 1e6
    log(f'Model Params: {total:.3f}M')
    return model, tokenizer


def build_checkpoint_state(config, model, optimizer, epoch, step, batch_size, dataset_manifest):
    return {
        'format': 'eggplant-checkpoint',
        'version': 1,
        'model': {key: value.cpu() for key, value in model.state_dict().items()},
        'optimizer': optimizer.state_dict(),
        'config': config.to_dict(),
        'epoch': epoch,
        'step': step,
        'batch_size': batch_size,
        'samples_seen': step * batch_size,
        'tokenizer_hash': dataset_manifest.get('tokenizer_sha256'),
        'vocab_size': config.vocab_size,
        'max_seq_len': dataset_manifest.get('max_length'),
        'dataset_manifest': dataset_manifest,
        'python_rng': random.getstate(),
        'torch_rng': torch.get_rng_state(),
    }


def save_checkpoint(path, config, model, optimizer, epoch, step, batch_size, dataset_manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = build_checkpoint_state(config, model, optimizer, epoch, step, batch_size, dataset_manifest)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    return torch.load(path, map_location='cpu')
