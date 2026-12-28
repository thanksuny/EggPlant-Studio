import argparse
import json
import shutil
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def special_tokens(reference):
    data = json.loads((Path(reference) / 'tokenizer.json').read_text(encoding='utf-8'))
    return [token['content'] for token in sorted(data['added_tokens'], key=lambda item: item['id'])]


def train_bpe(texts, vocab_size, output, reference, min_frequency=2):
    tokenizer = Tokenizer(models.BPE(unk_token=None, byte_fallback=False, fuse_unk=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens(reference),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output / 'tokenizer.json'))
    shutil.copyfile(Path(reference) / 'tokenizer_config.json', output / 'tokenizer_config.json')
    return output


def jsonl_texts(path, field, skip=0, limit=None):
    count = 0
    emitted = 0
    with open(path, 'rb') as handle:
        for raw in handle:
            if count < skip:
                count += 1
                continue
            if limit is not None and emitted >= limit:
                break
            row = json.loads(raw.decode('utf-8-sig'))
            if field == 'text':
                yield row['text']
            else:
                for message in row['conversations']:
                    for key in ('content', 'reasoning_content'):
                        value = message.get(key)
                        if isinstance(value, str) and value:
                            yield value
            count += 1
            emitted += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrain', required=True)
    parser.add_argument('--sft', required=True)
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--vocab-size', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference', default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    def texts():
        yield from jsonl_texts(args.pretrain, 'text', args.skip, args.samples)
        yield from jsonl_texts(args.sft, 'conversations', args.skip, args.samples)
    train_bpe(texts(), args.vocab_size, args.output, args.reference)


if __name__ == '__main__':
    main()
