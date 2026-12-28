import argparse
from types import SimpleNamespace
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))

from inference_benchmark import benchmark_generation, evaluate_losses, pack_model
from runtime.inference import InferenceEngine
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline_work', type=Path, default=ROOT / '.work' / 'training-path-64')
    parser.add_argument('--qat_work', type=Path, default=ROOT / '.work' / 'qat-progressive-64')
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    baseline_source = args.baseline_work / 'runs' / '03-progressive' / 'output' / 'unified_512.pth'
    qat_source = args.qat_work / 'runs' / '00-progressive' / 'output' / 'unified_512.pth'
    baseline_packed = args.baseline_work / 'inference' / 'progressive64-ptq.epack'
    qat_packed = args.qat_work / 'inference' / 'qat64.epack'
    pack_model(baseline_source, baseline_packed, args.threads)
    pack_model(qat_source, qat_packed, args.threads)
    results = {}
    for label, path in (('fp32', baseline_source), ('ptq2bit', baseline_packed), ('qat2bit', qat_packed)):
        engine = InferenceEngine(path, num_threads=args.threads)
        results[label] = {'loss': evaluate_losses(engine, args.baseline_work, args.samples, args.threads)}
        if label == 'qat2bit':
            results[label]['generation'] = benchmark_generation(engine, 32, 2)
        del engine
    fake_model = MiniMindForCausalLM(MiniMindConfig(
        hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False, use_bitlinear=True,
    ))
    fake_model.load_state_dict(torch.load(qat_source, map_location='cpu'), strict=True)
    fake_model.eval()
    results['qat_fake'] = {'loss': evaluate_losses(
        SimpleNamespace(model=fake_model), args.baseline_work, args.samples, args.threads,
    )}
    del fake_model
    comparison = []
    for key, fp32 in results['fp32']['loss'].items():
        ptq = results['ptq2bit']['loss'][key]['loss']
        qat = results['qat2bit']['loss'][key]['loss']
        fake = results['qat_fake']['loss'][key]['loss']
        comparison.append({
            'metric': key, 'fp32': fp32['loss'], 'ptq2bit': ptq, 'qat2bit': qat, 'qat_fake': fake,
            'ptq_change_percent': round((ptq - fp32['loss']) / fp32['loss'] * 100, 3),
            'qat_change_percent': round((qat - fp32['loss']) / fp32['loss'] * 100, 3),
            'qat_vs_fake_percent': round((qat - fake) / fake * 100, 3),
        })
    baseline_metrics = json.loads((args.baseline_work / 'runs' / '03-progressive' / 'metrics.json').read_text(encoding='utf-8'))
    qat_metrics = json.loads((args.qat_work / 'runs' / '00-progressive' / 'metrics.json').read_text(encoding='utf-8'))
    summary = {
        'status': 'ok', 'heldout_samples_per_source': args.samples, 'comparison': comparison,
        'training': {
            'fp32_samples_per_second': baseline_metrics['samples_per_second'],
            'qat_samples_per_second': qat_metrics['samples_per_second'],
            'qat_relative_throughput': round(qat_metrics['samples_per_second'] / baseline_metrics['samples_per_second'], 4),
            'fp32_peak_mib': baseline_metrics['peak_mib'], 'qat_peak_mib': qat_metrics['peak_mib'],
        },
        'qat_thinking_complete': results['qat2bit']['generation']['quality']['thinking_complete'],
    }
    output = args.qat_work / 'inference' / 'qat-evaluation.json'
    output.write_text(json.dumps({'runs': results, 'summary': summary}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
