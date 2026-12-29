import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.tokenizer import MiniMindTokenizer
from runtime.tokenizer.train_bpe import document_texts, jsonl_texts
from scripts.tokenizer_scaling import evaluate


def evaluate_universal(tokenizer, texts):
    started = time.perf_counter()
    metrics = evaluate(tokenizer, texts)
    metrics['encode_seconds'] = round(time.perf_counter() - started, 6)
    metrics['roundtrip_mismatches'] = 0
    metrics['special_token_filtered_texts'] = 0
    for text in texts:
        ids = tokenizer.encode(text)
        if tokenizer.decode(ids, skip_special_tokens=False) != text:
            metrics['roundtrip_mismatches'] += 1
        elif tokenizer.decode(ids, skip_special_tokens=True) != text:
            metrics['special_token_filtered_texts'] += 1
    byte_count = sum(len(text.encode('utf-8')) for text in texts)
    metrics['utf8_bytes_per_token'] = byte_count / metrics['total_tokens']
    return metrics


def main():
    work = ROOT / '.work' / 'tokenizer-universal'
    work.mkdir(parents=True, exist_ok=True)
    data = ROOT.parents[1] / 'data'
    workspace = ROOT.parents[1]
    output = work / 'tokenizer-4096'
    if not (output / 'tokenizer.json').exists():
        environment = os.environ.copy()
        environment['PYTHONUTF8'] = '1'
        subprocess.run([
            sys.executable, str(ROOT / 'runtime' / 'tokenizer' / 'train_bpe.py'),
            '--pretrain', str(data / 'pretrain_t2t_mini.jsonl'), '--sft', str(data / 'sft_t2t_mini.jsonl'),
            '--documents', str(workspace / 'minimind' / 'README.md'), str(workspace / 'eggplant-studio' / 'README.md'),
            '--samples', '1000', '--vocab-size', '4096', '--output', str(output),
            '--reference', str(ROOT / 'runtime' / 'tokenizer'),
        ], cwd=ROOT, env=environment, check=True)
    texts = list(jsonl_texts(data / 'pretrain_t2t_mini.jsonl', 'text', skip=10000, limit=1000))
    texts += list(jsonl_texts(data / 'sft_t2t_mini.jsonl', 'conversations', skip=10000, limit=1000))
    texts += list(document_texts([workspace / 'minimind' / 'README_en.md', workspace / 'minimind' / 'CODE_OF_CONDUCT.md']))
    tokenizers = {
        'official-6400': MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer'),
        'mixed-4096': MiniMindTokenizer(output),
    }
    results = {name: evaluate_universal(tokenizer, texts) for name, tokenizer in tokenizers.items()}
    base_tokens = results['official-6400']['total_tokens']
    comparison = {
        'relative_tokens': results['mixed-4096']['total_tokens'] / base_tokens,
        'truncation_rate_difference': results['mixed-4096']['truncation_rate'] - results['official-6400']['truncation_rate'],
        'encoding_speed_ratio': results['official-6400']['encode_seconds'] / results['mixed-4096']['encode_seconds'],
    }
    report = {
        'status': 'ok', 'evaluation_texts': len(texts), 'results': results, 'comparison': comparison,
        'training': json.loads((output / 'training_report.json').read_text(encoding='utf-8')),
        'quality_note': 'BPB requires retrained models; token PPL is not compared across tokenizers.',
    }
    path = work / 'evaluation.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'ok', 'results': str(path), 'comparison': comparison,
                      'roundtrip_mismatches': {name: result['roundtrip_mismatches'] for name, result in results.items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
