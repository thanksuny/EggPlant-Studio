import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data import write_pretrain_dataset, write_sft_dataset
from runtime.data.mixture import MixtureDataset
from runtime.tokenizer import MiniMindTokenizer


def write_sources(tokenizer, work):
    paths = {}
    for name in MixtureDataset.default_weights:
        path = work / (name + '.jsonl')
        rows = []
        for index in range(16):
            if name.endswith('_lm'):
                row = {'text': f'{name} 中文段落 {index}：机器学习从数据中学习规律。'}
            else:
                row = {'conversations': [
                    {'role': 'user', 'content': f'{name} 问题 {index}'},
                    {'role': 'assistant', 'content': f'{name} 回答 {index}'},
                ]}
            rows.append(json.dumps(row, ensure_ascii=False) + '\n')
        path.write_text(''.join(rows), encoding='utf-8')
        output = work / name
        writer = write_sft_dataset if name.endswith('_sft') else write_pretrain_dataset
        writer([path], tokenizer, output, tokenizer_hash='mixture-test')
        paths[name] = output
    return paths


def main():
    work = ROOT / '.work'
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        paths = write_sources(MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer'), Path(directory))
        mixture = MixtureDataset(paths, samples=1000)
        no_user_sft = None
        try:
            observed = {name: 0 for name in paths}
            for position in range(1000):
                name, _ = mixture.source_at(position)
                observed[name] += 1
                assert observed == mixture.counts(position + 1), (position, observed, mixture.counts(position + 1))
                values, labels = mixture[position]
                assert values.shape == labels.shape == (128,)
                assert values.dtype == labels.dtype == torch.long
                if name.endswith('_sft'):
                    assert labels.ne(-100).any()
                    assert labels[0].item() == -100
                else:
                    assert labels[0].ne(-100)
            expected = {'general_lm': 100, 'general_sft': 100, 'user_lm': 640, 'user_sft': 160}
            assert observed == expected, observed
            for position in (999, 0, 537, 1, 998):
                name, occurrence = mixture.source_at(position)
                assert mixture._index(name, occurrence) in range(16)
            assert mixture[999][0].equal(mixture[999][0])
            no_user_sft = MixtureDataset({name: path for name, path in paths.items() if name != 'user_sft'}, 1000)
            assert no_user_sft.counts(1000) == {'general_lm': 100, 'general_sft': 100, 'user_lm': 800}
        finally:
            if no_user_sft is not None:
                no_user_sft.close()
            mixture.close()
    print({'status': 'ok', 'mixture_counts': observed, 'general_ratio': 0.2, 'user_ratio': 0.8})


if __name__ == '__main__':
    main()
