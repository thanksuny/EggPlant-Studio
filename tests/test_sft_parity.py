import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('EGGPLANT_WORKSPACE', str(ROOT.parent)))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WORKSPACE / 'minimind'))
from runtime.data import BinarySFTDataset, write_sft_dataset
from runtime.tokenizer import MiniMindTokenizer
import dataset.lm_dataset as reference_module


def main():
    reference_module.pre_processing_chat = lambda conversations, add_system_ratio=0.2: conversations
    reference_module.post_processing_chat = lambda prompt, empty_think_ratio=0.2, remove_empty_think=None: prompt
    reference_tokenizer = AutoTokenizer.from_pretrained(ROOT / 'runtime' / 'tokenizer')
    lite_tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    source = WORKSPACE / '.smoke' / 'sft.jsonl'
    reference = reference_module.SFTDataset(str(source), reference_tokenizer, max_length=128)
    manifest = write_sft_dataset([source], lite_tokenizer, ROOT / '.work' / 'sft-parity', tokenizer_hash='test')
    assert manifest['records']['train'] == len(reference)
    lite = BinarySFTDataset(ROOT / '.work' / 'sft-parity')
    for index in range(len(reference)):
        expected = reference[index]
        actual = lite[index]
        assert torch.equal(expected[0], actual[0]), index
        assert torch.equal(expected[1], actual[1]), index
    assert (ROOT / '.work' / 'sft-parity' / 'train.bin').stat().st_size == len(reference) * 272
    lite.close()
    print(f'SFT binary parity: OK, records={len(reference)}, bytes_per_record=272')


if __name__ == '__main__':
    main()
