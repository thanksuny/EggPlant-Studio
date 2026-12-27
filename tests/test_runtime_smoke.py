import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data import BinaryPretrainDataset, write_pretrain_dataset
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM
from runtime.trainer.utils import load_checkpoint, save_checkpoint


def main():
    assert 'transformers' not in sys.modules
    assert 'datasets' not in sys.modules
    assert 'pyarrow' not in sys.modules
    work = ROOT / '.work' / 'self-test'
    work.mkdir(parents=True, exist_ok=True)
    source = work / 'samples.jsonl'
    rows = ['茄子是一种蔬菜。', '机器学习从数据中学习规律。', '清晨的阳光照进窗户。', '坚持学习需要合理计划。']
    source.write_text(''.join(json.dumps({'text': row}, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    manifest = write_pretrain_dataset([source], tokenizer, work / 'dataset', tokenizer_hash='self-test')
    assert manifest['records']['train'] == 4
    dataset = BinaryPretrainDataset(work / 'dataset')
    assert len(dataset) == 4
    input_ids = torch.stack([dataset[index][0] for index in range(4)])
    labels = torch.stack([dataset[index][1] for index in range(4)])
    config = MiniMindConfig(hidden_size=128, num_hidden_layers=4, num_loops=2, use_moe=False)
    model = MiniMindForCausalLM(config)
    result = model(input_ids, labels=labels)
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint = work / 'checkpoint.pth'
    save_checkpoint(checkpoint, config, model, optimizer, 0, 1, 4, manifest)
    restored = load_checkpoint(checkpoint)
    model.load_state_dict(restored['model'], strict=True)
    optimizer.load_state_dict(restored['optimizer'])
    assert restored['samples_seen'] == 4
    assert restored['dataset_manifest']['records']['train'] == 4
    dataset.close()
    print(json.dumps({'status': 'ok', 'loss': result.loss.item(), 'records': len(dataset), 'parameters': sum(p.numel() for p in model.parameters())}))


if __name__ == '__main__':
    main()
