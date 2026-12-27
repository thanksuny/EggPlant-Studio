import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import Dataset

FORMAT_NAME = 'eggplant-pretrain'
FORMAT_VERSION = 1


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_pretrain_dataset(inputs, tokenizer, output, max_length=128, validation_every=0, batch_size=256, tokenizer_hash=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / 'train.bin'
    validation_path = output / 'validation.bin'
    counts = {'train': 0, 'validation': 0}
    sources = []
    with open(train_path.with_suffix('.tmp'), 'wb') as train_file, open(validation_path.with_suffix('.tmp'), 'wb') as validation_file:
        for input_path in inputs:
            input_path = Path(input_path)
            digest = hashlib.sha256()
            texts = []
            with open(input_path, 'rb') as source:
                for line_number, raw in enumerate(source, 1):
                    digest.update(raw)
                    try:
                        row = json.loads(raw.decode('utf-8-sig'))
                        text = row['text']
                        if not isinstance(text, str):
                            raise TypeError('text must be a string')
                    except Exception as error:
                        raise ValueError(f'{input_path}:{line_number}: {error}') from error
                    texts.append(text)
                    if len(texts) == batch_size:
                        _write_batch(texts, tokenizer, max_length, validation_every, counts, train_file, validation_file)
                        texts.clear()
                if texts:
                    _write_batch(texts, tokenizer, max_length, validation_every, counts, train_file, validation_file)
            sources.append({'path': str(input_path.resolve()), 'bytes': input_path.stat().st_size, 'sha256': digest.hexdigest()})
        train_file.flush()
        validation_file.flush()
        os.fsync(train_file.fileno())
        os.fsync(validation_file.fileno())
    os.replace(train_path.with_suffix('.tmp'), train_path)
    os.replace(validation_path.with_suffix('.tmp'), validation_path)
    manifest = {
        'format': FORMAT_NAME,
        'version': FORMAT_VERSION,
        'max_length': max_length,
        'record_bytes': max_length * 2,
        'pad_token_id': tokenizer.pad_token_id,
        'bos_token_id': tokenizer.bos_token_id,
        'eos_token_id': tokenizer.eos_token_id,
        'records': counts,
        'sources': sources,
        'tokenizer_sha256': tokenizer_hash,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    temporary = output / 'manifest.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, indent=2))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output / 'manifest.json')
    return manifest


def _write_batch(texts, tokenizer, max_length, validation_every, counts, train_file, validation_file):
    rows = tokenizer.encode_batch(texts, max_length=max_length - 2, truncation=True)
    index = counts['train'] + counts['validation']
    for offset, ids in enumerate(rows):
        ids = [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id]
        ids += [tokenizer.pad_token_id] * (max_length - len(ids))
        target = validation_file if validation_every and (index + offset) % validation_every == 0 else train_file
        target.write(struct.pack(f'<{max_length}h', *ids))
        counts['validation' if target is validation_file else 'train'] += 1
    return None


class BinaryPretrainDataset(Dataset):
    def __init__(self, directory, split='train'):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['format'] != FORMAT_NAME or self.manifest['version'] != FORMAT_VERSION:
            raise ValueError('Unsupported binary dataset format')
        self.max_length = self.manifest['max_length']
        self.record_bytes = self.manifest['record_bytes']
        self.pad_token_id = self.manifest['pad_token_id']
        self.split = split
        self.path = self.directory / f'{split}.bin'
        self.size = self.manifest['records'][split]
        if self.path.stat().st_size != self.size * self.record_bytes:
            raise ValueError('Binary dataset size does not match manifest')
        self.handle = open(self.path, 'rb')
        self.buffer = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ) if self.size else None

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index < 0:
            index += self.size
        if index < 0 or index >= self.size:
            raise IndexError(index)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            values = torch.frombuffer(self.buffer, dtype=torch.int16, count=self.max_length, offset=index * self.record_bytes).to(torch.long)
        labels = values.clone()
        labels[values == self.pad_token_id] = -100
        return values, labels

    def close(self):
        if getattr(self, 'buffer', None) is not None:
            self.buffer.close()
            self.buffer = None
        if getattr(self, 'handle', None) is not None:
            self.handle.close()
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', nargs='+')
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--validation-every', type=int, default=0)
    args = parser.parse_args()
    sys_path = str(Path(__file__).resolve().parents[1])
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from tokenizer import MiniMindTokenizer
    tokenizer = MiniMindTokenizer(args.tokenizer)
    tokenizer_hash = file_hash(Path(args.tokenizer) / 'tokenizer.json')
    manifest = write_pretrain_dataset(args.inputs, tokenizer, args.output, args.max_length, args.validation_every, tokenizer_hash=tokenizer_hash)
    print(json.dumps(manifest['records'], ensure_ascii=False))


if __name__ == '__main__':
    main()
