import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.data import BinarySFTDataset, write_sft_dataset
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    work = ROOT / '.work' / 'sft-self-test'
    work.mkdir(parents=True, exist_ok=True)
    rows = [
        [{'role': 'user', 'content': '你好'}, {'role': 'assistant', 'content': '你好！'}],
        [{'role': 'user', 'content': '什么是机器学习？'}, {'role': 'assistant', 'content': '机器学习是从数据中学习规律的方法。'}],
        [{'role': 'user', 'content': '如何蒸茄子？'}, {'role': 'assistant', 'content': '洗净切段后蒸熟，再按口味调味。'}],
        [{'role': 'user', 'content': '给一句学习建议。'}, {'role': 'assistant', 'content': '每天完成一个小任务，并定期复习。'}],
    ]
    source = work / 'samples.jsonl'
    source.write_text(''.join(json.dumps({'conversations': row}, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    manifest = write_sft_dataset([source], tokenizer, work / 'dataset', tokenizer_hash='self-test')
    assert manifest['records']['train'] == 4
    dataset = BinarySFTDataset(work / 'dataset')
    samples = [dataset[index] for index in range(4)]
    assert all(labels.ne(-100).any() for _, labels in samples)
    input_ids = torch.stack([sample[0] for sample in samples])
    labels = torch.stack([sample[1] for sample in samples])
    config = MiniMindConfig(hidden_size=128, num_hidden_layers=4, num_loops=2, use_moe=False)
    model = MiniMindForCausalLM(config)
    result = model(input_ids, labels=labels)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    dataset.close()
    print(json.dumps({'status': 'ok', 'loss': result.loss.item(), 'records': len(dataset), 'record_bytes': manifest['record_bytes']}))


if __name__ == '__main__':
    main()
