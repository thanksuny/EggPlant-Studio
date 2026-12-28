import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data import BinaryPretrainDataset, BinarySFTDataset, write_pretrain_dataset, write_sft_dataset
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM
from training_path_benchmark import copy_rows


def prepare_validation(work, samples):
    data = ROOT.parents[1] / 'data'
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    for name in ('general_lm', 'general_sft', 'user_lm', 'user_sft'):
        output = work / 'validation' / name
        if (output / 'manifest.json').exists():
            continue
        domain_offset = 0 if name.startswith('general') else samples
        start = 512 + domain_offset
        filename = ('sft_t2t_mini.jsonl' if name.endswith('_sft') else 'pretrain_t2t_mini.jsonl')
        source = output.parent / (name + '.jsonl')
        source.parent.mkdir(parents=True, exist_ok=True)
        copy_rows(data / filename, source, start, samples)
        writer = write_sft_dataset if name.endswith('_sft') else write_pretrain_dataset
        writer([source], tokenizer, output, tokenizer_hash='official-6400')


def evaluate(model, dataset, loop_count, threads):
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for input_ids, labels in loader:
            result = model(input_ids, labels=labels, loop_count=loop_count)
            tokens = labels[..., 1:].ne(-100).sum().item()
            total_loss += result.loss.item() * tokens
            total_tokens += tokens
    mean = total_loss / total_tokens
    return {'loss': round(mean, 6), 'ppl': round(math.exp(mean), 4), 'supervised_tokens': total_tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work_dir', type=Path, default=ROOT / '.work' / 'training-path')
    parser.add_argument('--runs', nargs='+', default=['00-full', '01-random', '02-fast'])
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    prepare_validation(args.work_dir, args.samples)
    results = {}
    for run in args.runs:
        weight = args.work_dir / 'runs' / run / 'output' / 'unified_512.pth'
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False))
        model.load_state_dict(torch.load(weight, map_location='cpu'), strict=True)
        model.eval()
        run_results = {}
        for loop_count in (1, 2):
            for name in ('general_lm', 'general_sft', 'user_lm', 'user_sft'):
                directory = args.work_dir / 'validation' / name
                dataset_class = BinarySFTDataset if name.endswith('_sft') else BinaryPretrainDataset
                dataset = dataset_class(directory)
                run_results[f'loop{loop_count}_{name}'] = evaluate(model, dataset, loop_count, args.threads)
                dataset.close()
        results[run] = run_results
        print(json.dumps({run: run_results}, ensure_ascii=False), flush=True)
        del model
    output = args.work_dir / 'validation.json'
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'ok', 'results': str(output), 'heldout_samples_per_source': args.samples}), flush=True)


if __name__ == '__main__':
    main()
