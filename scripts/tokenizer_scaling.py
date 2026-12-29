import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.tokenizer.minimind_tokenizer import MiniMindTokenizer
from runtime.tokenizer.train_bpe import jsonl_texts, train_bpe


def evaluate(tokenizer, texts):
    total_tokens = 0
    total_valid = 0
    truncated = 0
    under_64 = 0
    for start in range(0, len(texts), 256):
        rows = tokenizer.encode_batch(texts[start:start + 256])
        for ids in rows:
            count = len(ids)
            valid = min(count + 2, 128)
            total_tokens += count
            total_valid += valid
            truncated += count > 126
            under_64 += valid < 64
    samples = len(texts)
    return {
        'samples': samples,
        'total_tokens': total_tokens,
        'mean_tokens_per_sample': total_tokens / samples,
        'mean_valid_tokens_at_128': total_valid / samples,
        'padding_fraction': 1 - total_valid / (samples * 128),
        'truncation_rate': truncated / samples,
        'under_64_fraction': under_64 / samples,
    }


def main():
    pretrain = ROOT.parent / 'data' / 'pretrain_t2t_mini.jsonl'
    sft = ROOT.parent / 'data' / 'sft_t2t_mini.jsonl'
    work = ROOT / '.work' / 'tokenizer-scaling'
    work.mkdir(parents=True, exist_ok=True)
    def training_texts():
        yield from jsonl_texts(pretrain, 'text', limit=10000)
        yield from jsonl_texts(sft, 'conversations', limit=10000)
    for size in (6400, 4096, 3200):
        output = work / f'tokenizer-{size}'
        if not (output / 'tokenizer.json').exists():
            train_bpe(training_texts(), size, output, ROOT / 'runtime' / 'tokenizer')
    texts = list(jsonl_texts(pretrain, 'text', skip=10000, limit=1000))
    texts += list(jsonl_texts(sft, 'conversations', skip=10000, limit=1000))
    tokenizers = {
        '6400-official': MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer'),
        '6400-retrained': MiniMindTokenizer(work / 'tokenizer-6400'),
    }
    tokenizers.update({str(size): MiniMindTokenizer(work / f'tokenizer-{size}') for size in (4096, 3200)})
    report = {'evaluation_characters': sum(len(text) for text in texts), 'results': {}}
    non_embedding = 16651264 - 6400 * 512
    for name, tokenizer in tokenizers.items():
        metrics = evaluate(tokenizer, texts)
        vocab_size = tokenizer.vocab_size
        total_params = non_embedding + vocab_size * 512
        metrics.update({
            'vocab_size': vocab_size,
            'total_params': total_params,
            'embedding_params': vocab_size * 512,
            'embedding_fraction': vocab_size * 512 / total_params,
            'saved_params_vs_6400': 16651264 - total_params,
        })
        report['results'][name] = metrics
    base_tokens = report['results']['6400-retrained']['total_tokens']
    for name, metrics in report['results'].items():
        metrics['relative_tokens_vs_retrained_6400'] = metrics['total_tokens'] / base_tokens
        print(name, json.dumps(metrics, ensure_ascii=False), flush=True)
    output = work / 'report.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Report: {output}')


if __name__ == '__main__':
    main()
