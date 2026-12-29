import hashlib
import json
import mmap
import os
import re
import struct
import warnings
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import Dataset

FORMAT_NAME = 'eggplant-sft'
FORMAT_VERSION = 1


def create_prompt(tokenizer, conversations):
    messages = []
    tools = None
    for item in conversations:
        message = dict(item)
        if message.get('role') == 'system' and message.get('tools'):
            tools = json.loads(message['tools']) if isinstance(message['tools'], str) else message['tools']
        if isinstance(message.get('tool_calls'), str):
            message['tool_calls'] = json.loads(message['tool_calls'])
        messages.append(message)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, tools=tools)


def single_turn_samples(tokenizer, conversations, max_length):
    system = conversations[0] if conversations and conversations[0].get('role') == 'system' else None
    samples = []
    for index, message in enumerate(conversations):
        if message.get('role') != 'assistant' or index == 0 or conversations[index - 1].get('role') != 'user':
            continue
        assistant = dict(message)
        content = assistant.get('content') or ''
        if assistant.get('reasoning_content') is None and '</think>' in content:
            assistant['reasoning_content'] = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
            assistant['content'] = content.split('</think>')[-1].lstrip('\n')
        reasoning = (assistant.get('reasoning_content') or '').strip()
        parts = re.split(r'(?<=[。！？!?；;\n])', reasoning) if reasoning else []
        def build_sample(count):
            candidate = dict(assistant)
            candidate['reasoning_content'] = ''.join(parts[:count]).strip()
            return ([dict(system)] if system else []) + [dict(conversations[index - 1]), candidate]

        if len(tokenizer.encode(create_prompt(tokenizer, build_sample(0)))) > max_length:
            continue
        low, high = 0, len(parts)
        while low < high:
            middle = (low + high + 1) // 2
            if len(tokenizer.encode(create_prompt(tokenizer, build_sample(middle)))) <= max_length:
                low = middle
            else:
                high = middle - 1
        samples.append(build_sample(low))
    return samples


def encode_sample(tokenizer, conversations, max_length, mask_incomplete=False):
    prompt = create_prompt(tokenizer, conversations)
    input_ids = tokenizer.encode(prompt)[:max_length]
    input_ids += [tokenizer.pad_token_id] * (max_length - len(input_ids))
    labels = [-100] * max_length
    bos_id = tokenizer.encode(f'{tokenizer.bos_token}assistant\n')
    eos_id = tokenizer.encode(f'{tokenizer.eos_token}\n')
    index = 0
    while index < max_length:
        if input_ids[index:index + len(bos_id)] == bos_id:
            start = index + len(bos_id)
            end = start
            while end < max_length and input_ids[end:end + len(eos_id)] != eos_id:
                end += 1
            if mask_incomplete and end >= max_length:
                break
            for position in range(start, min(end + len(eos_id), max_length)):
                labels[position] = input_ids[position]
            index = end + len(eos_id) if end < max_length else max_length
        else:
            index += 1
    mask = bytearray(max_length // 8)
    for position, label in enumerate(labels):
        if label != -100:
            mask[position // 8] |= 1 << (position % 8)
    return input_ids, bytes(mask)


def write_sft_dataset(inputs, tokenizer, output, max_length=128, validation_every=0, tokenizer_hash=None,
                      single_turn=False, mask_incomplete=False):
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
            with open(input_path, 'rb') as source:
                for line_number, raw in enumerate(source, 1):
                    digest.update(raw)
                    try:
                        row = json.loads(raw.decode('utf-8-sig'))
                        conversations = row['conversations']
                        if not isinstance(conversations, list):
                            raise TypeError('conversations must be a list')
                        samples = single_turn_samples(tokenizer, conversations, max_length) if single_turn else [conversations]
                        for sample in samples:
                            ids, mask = encode_sample(tokenizer, sample, max_length, mask_incomplete)
                            index = counts['train'] + counts['validation']
                            target = validation_file if validation_every and index % validation_every == 0 else train_file
                            target.write(struct.pack(f'<{max_length}h', *ids))
                            target.write(mask)
                            counts['validation' if target is validation_file else 'train'] += 1
                    except Exception as error:
                        raise ValueError(f'{input_path}:{line_number}: {error}') from error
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
        'record_bytes': max_length * 2 + max_length // 8,
        'mask_bytes': max_length // 8,
        'pad_token_id': tokenizer.pad_token_id,
        'records': counts,
        'sources': sources,
        'tokenizer_sha256': tokenizer_hash,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    if single_turn:
        manifest['conversation_mode'] = 'single-turn-compact-v1'
    if mask_incomplete:
        manifest['mask_incomplete'] = True
    temporary = output / 'manifest.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output / 'manifest.json')
    return manifest


class BinarySFTDataset(Dataset):
    def __init__(self, directory, split='train'):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['format'] != FORMAT_NAME or self.manifest['version'] != FORMAT_VERSION:
            raise ValueError('Unsupported SFT dataset format')
        self.max_length = self.manifest['max_length']
        self.record_bytes = self.manifest['record_bytes']
        self.mask_bytes = self.manifest['mask_bytes']
        self.pad_token_id = self.manifest['pad_token_id']
        self.size = self.manifest['records'][split]
        self.path = self.directory / f'{split}.bin'
        if self.path.stat().st_size != self.size * self.record_bytes:
            raise ValueError('Binary SFT dataset size does not match manifest')
        self.handle = open(self.path, 'rb')
        self.buffer = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ) if self.size else None

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index < 0:
            index += self.size
        if index < 0 or index >= self.size:
            raise IndexError(index)
        offset = index * self.record_bytes
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            values = torch.frombuffer(self.buffer, dtype=torch.int16, count=self.max_length, offset=offset).to(torch.long)
            packed_mask = torch.frombuffer(self.buffer, dtype=torch.uint8, count=self.mask_bytes, offset=offset + self.max_length * 2).clone()
        bits = torch.arange(8, dtype=torch.uint8)
        mask = ((packed_mask.unsqueeze(1) >> bits) & 1).to(torch.bool).reshape(-1)
        labels = torch.full((self.max_length,), -100, dtype=torch.long)
        labels[mask] = values[mask]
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
