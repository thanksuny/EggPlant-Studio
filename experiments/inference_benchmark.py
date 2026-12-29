import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))

from evaluate_training_path import evaluate
from runtime.data import BinaryPretrainDataset, BinarySFTDataset
from runtime.inference import InferenceEngine


def pack_model(source, output, threads):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUTF8='1')
    subprocess.run([
        sys.executable, '-m', 'runtime.packed.export', '--model', str(source), '--output', str(output),
    ], cwd=ROOT, env=environment, check=True)


def evaluate_losses(engine, work, samples, threads):
    results = {}
    for loop_count in (1, 2):
        for name in ('general_lm', 'general_sft', 'user_lm', 'user_sft'):
            directory = work / 'validation' / name
            dataset_class = BinarySFTDataset if name.endswith('_sft') else BinaryPretrainDataset
            dataset = dataset_class(directory)
            subset = Subset(dataset, range(min(samples, len(dataset))))
            results[f'loop{loop_count}_{name}'] = evaluate(engine.model, subset, loop_count, threads)
            dataset.close()
    return results


def benchmark_generation(engine, new_tokens, repeats):
    results = {}
    prompt = '请用一句话介绍机器学习。'
    for mode in ('fast', 'balanced'):
        engine.generate(prompt, mode=mode, thinking='off', max_new_tokens=4, stop_at_eos=False)
        runs = [engine.generate(prompt, mode=mode, thinking='off', max_new_tokens=new_tokens,
                                stop_at_eos=False) for _ in range(repeats)]
        assert all(result['new_tokens'] == new_tokens for result in runs)
        results[mode] = {
            'effective_layers': runs[0]['effective_layers'],
            'end_to_end_tokens_per_second': round(statistics.median(
                result['end_to_end_tokens_per_second'] for result in runs), 4),
            'elapsed_seconds': [result['elapsed_seconds'] for result in runs],
            'new_tokens': new_tokens,
            'text': runs[-1]['text'],
        }
    thinking = engine.generate('请逐步分析为什么规律作息有助于学习。', mode='quality',
                               max_new_tokens=48, stop_at_eos=False)
    results['quality'] = {
        'effective_layers': thinking['effective_layers'], 'thinking_complete': thinking['thinking_complete'],
        'thinking_closed_by_budget': thinking['thinking_closed_by_budget'],
        'structured_thinking': thinking['structured_thinking'],
        'answer_tokens': thinking.get('answer_tokens', thinking['new_tokens']),
        'reasoning': thinking['reasoning'], 'text': thinking['text'],
        'end_to_end_tokens_per_second': thinking['end_to_end_tokens_per_second'],
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work_dir', type=Path, default=ROOT / '.work' / 'training-path-128')
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--new_tokens', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--generation_only', action='store_true')
    args = parser.parse_args()
    source = args.work_dir / 'runs' / '01-progressive' / 'output' / 'unified_512.pth'
    packed = args.work_dir / 'inference' / 'progressive-2bit.epack'
    pack_model(source, packed, args.threads)
    results = {}
    for label, path in (('fp32', source), ('2bit', packed)):
        engine = InferenceEngine(path, num_threads=args.threads)
        results[label] = {
            'loss': {} if args.generation_only else evaluate_losses(engine, args.work_dir, args.samples, args.threads),
            'generation': benchmark_generation(engine, args.new_tokens, args.repeats),
            'artifact_bytes': path.stat().st_size,
        }
        print(json.dumps({label: results[label]}, ensure_ascii=False), flush=True)
        del engine
    loss_comparison = []
    for key, fp32 in results['fp32']['loss'].items():
        quantized = results['2bit']['loss'][key]
        loss_comparison.append({
            'metric': key, 'fp32_loss': fp32['loss'], '2bit_loss': quantized['loss'],
            'relative_change_percent': round((quantized['loss'] - fp32['loss']) / fp32['loss'] * 100, 3),
        })
    speed_comparison = []
    for mode in ('fast', 'balanced'):
        fp32 = results['fp32']['generation'][mode]['end_to_end_tokens_per_second']
        quantized = results['2bit']['generation'][mode]['end_to_end_tokens_per_second']
        speed_comparison.append({'mode': mode, 'fp32_tokens_per_second': fp32,
                                 '2bit_tokens_per_second': quantized, '2bit_speedup': round(quantized / fp32, 4)})
    summary = {
        'status': 'ok', 'quantization': 'post-training-direct-2bit',
        'heldout_samples_per_source': args.samples, 'loss_comparison': loss_comparison,
        'speed_comparison': speed_comparison,
        'weight_compression': round(results['fp32']['artifact_bytes'] / results['2bit']['artifact_bytes'], 4),
        'thinking_complete': {label: result['generation']['quality']['thinking_complete'] for label, result in results.items()},
        'thinking_closed_by_budget': {label: result['generation']['quality']['thinking_closed_by_budget'] for label, result in results.items()},
    }
    output = args.work_dir / 'inference' / ('generation.json' if args.generation_only else 'benchmark.json')
    output.write_text(json.dumps({'runs': results, 'summary': summary}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
