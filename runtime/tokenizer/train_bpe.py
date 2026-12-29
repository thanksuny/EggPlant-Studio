import argparse
from itertools import chain
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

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
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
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


def document_texts(paths, limit=None):
    from runtime.ingest.extractors import iter_blocks

    emitted = 0
    supported = {'.txt', '.md', '.csv', '.docx', '.pdf'}
    for value in paths:
        path = Path(value)
        files = [path] if path.is_file() else sorted(
            candidate for candidate in path.rglob('*') if candidate.is_file() and candidate.suffix.lower() in supported
        )
        for file in files:
            for block in iter_blocks(file):
                yield block
                emitted += 1
                if limit is not None and emitted >= limit:
                    return


def text_shards(texts, max_chars=4096):
    if max_chars < 1:
        raise ValueError('max_chars must be positive')
    buffer = ''
    for text in texts:
        if not text:
            continue
        buffer += ('\n\n' if buffer else '') + text
        while len(buffer) >= max_chars:
            yield buffer[:max_chars]
            buffer = buffer[max_chars:]
    if buffer:
        yield buffer


def weighted_texts(general, user, user_ratio=0.8, shard_chars=4096, stats=None, max_shards=None, cycle=False):
    if not 0 < user_ratio < 1:
        raise ValueError('user_ratio must be between zero and one')
    if cycle and max_shards is None:
        raise ValueError('Cyclic mixtures require a finite max_shards')
    factories = [source if callable(source) else (lambda source=source: iter(source)) for source in (general, user)]
    sources = [iter(text_shards(factory(), shard_chars)) for factory in factories]
    weights = [1 - user_ratio, user_ratio]
    upcoming = [next(source, None) for source in sources]
    if any(value is None for value in upcoming):
        raise ValueError('Both general and user sources must provide text')
    counts = [0, 0]
    characters = [0, 0]
    step = 0
    limit = max_shards if max_shards is not None else float('inf')
    pending_cycles = [False, False]

    def produce(index):
        nonlocal step
        value = upcoming[index]
        if pending_cycles[index]:
            if stats is not None:
                key = 'general_cycles' if index == 0 else 'user_cycles'
                stats[key] = stats.get(key, 0) + 1
            pending_cycles[index] = False
        counts[index] += 1
        characters[index] += len(value)
        if stats is not None:
            stats['general_shards'], stats['user_shards'] = counts[0], counts[1]
            stats['general_characters'], stats['user_characters'] = characters[0], characters[1]
        step += 1
        upcoming[index] = next(sources[index], None)
        if upcoming[index] is None and cycle and step < limit:
            sources[index] = iter(text_shards(factories[index](), shard_chars))
            upcoming[index] = next(sources[index], None)
            pending_cycles[index] = True
        return value

    while all(value is not None for value in upcoming) and step < limit:
        index = max(range(2), key=lambda item: ((step + 1) * weights[item] - counts[item], -item))
        yield produce(index)
    remaining = 0 if upcoming[0] is not None else 1
    while upcoming[remaining] is not None and step < limit:
        yield produce(remaining)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrain', required=True)
    parser.add_argument('--sft', required=True)
    parser.add_argument('--user-pretrain')
    parser.add_argument('--user-sft')
    parser.add_argument('--documents', nargs='+')
    parser.add_argument('--user-ratio', type=float, default=0.8)
    parser.add_argument('--shard-chars', type=int, default=4096)
    parser.add_argument('--report', default='')
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--vocab-size', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference', default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    general_factory = lambda: chain(
        jsonl_texts(args.pretrain, 'text', args.skip, args.samples),
        jsonl_texts(args.sft, 'conversations', args.skip, args.samples),
    )
    user_mode = bool(args.user_pretrain or args.user_sft or args.documents)
    if user_mode and args.samples < 1:
        parser.error('samples must be positive in mixed mode')
    stats = {}
    if user_mode:
        user_parts = []
        if args.user_pretrain:
            user_parts.append(lambda: jsonl_texts(args.user_pretrain, 'text', args.skip, args.samples))
        if args.user_sft:
            user_parts.append(lambda: jsonl_texts(args.user_sft, 'conversations', args.skip, args.samples))
        if args.documents:
            user_parts.append(lambda: document_texts(args.documents, args.samples))
        texts = weighted_texts(general_factory, lambda: chain(*(part() for part in user_parts)),
                               args.user_ratio, args.shard_chars, stats, max_shards=args.samples, cycle=True)
    else:
        texts = general_factory()
    started = time.perf_counter()
    train_bpe(texts, args.vocab_size, args.output, args.reference)
    elapsed = time.perf_counter() - started
    if user_mode or args.report:
        output = Path(args.output)
        report = {
            'vocab_size': Tokenizer.from_file(str(output / 'tokenizer.json')).get_vocab_size(),
            'elapsed_seconds': round(elapsed, 6),
        }
        if user_mode:
            total_shards = sum(stats[key] for key in ('general_shards', 'user_shards'))
            total_characters = sum(stats[key] for key in ('general_characters', 'user_characters'))
            report.update({
                **stats, 'requested_user_ratio': args.user_ratio,
                'actual_user_shard_ratio': stats['user_shards'] / total_shards,
                'actual_user_character_ratio': stats['user_characters'] / total_characters,
                'shard_chars': args.shard_chars, 'max_shards': args.samples, 'cyclic': True,
            })
        report_path = Path(args.report) if args.report else output / 'training_report.json'
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
