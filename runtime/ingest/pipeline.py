import argparse
import hashlib
import json
import os
import shutil
import struct
from datetime import datetime, timezone
from pathlib import Path

from runtime.data.binary_pretrain import file_hash
from runtime.ingest.chunker import DocumentChunker
from runtime.ingest.extractors import iter_blocks
from runtime.ingest.pdf import ScannedPdfError

SUPPORTED = {'.txt', '.md', '.csv', '.docx', '.pdf'}


def atomic_manifest(path, manifest):
    temporary = path.with_suffix('.tmp')
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def new_manifest(tokenizer, max_length, tokenizer_hash):
    return {
        'format': 'eggplant-pretrain', 'version': 1,
        'max_length': max_length, 'record_bytes': max_length * 2,
        'pad_token_id': tokenizer.pad_token_id,
        'bos_token_id': tokenizer.bos_token_id,
        'eos_token_id': tokenizer.eos_token_id,
        'records': {'train': 0, 'validation': 0},
        'sources': [], 'errors': [],
        'tokenizer_sha256': tokenizer_hash,
        'ingestion_version': 1,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }


def ingest(input_path, tokenizer, output, max_length=128, validation_every=0, csv_columns=None, fresh=False):
    input_path = Path(input_path)
    output = Path(output)
    if fresh and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    tokenizer_hash = file_hash(Path(tokenizer.directory) / 'tokenizer.json') if hasattr(tokenizer, 'directory') else None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['max_length'] != max_length:
            raise ValueError('Existing shard uses a different max_length')
        if tokenizer_hash and manifest.get('tokenizer_sha256') not in (None, tokenizer_hash):
            raise ValueError('Existing shard uses a different tokenizer')
    else:
        manifest = new_manifest(tokenizer, max_length, tokenizer_hash)
        atomic_manifest(manifest_path, manifest)
    chunker = DocumentChunker(tokenizer, max_length)
    handles = {}
    for split in ('train', 'validation'):
        path = output / f'{split}.bin'
        handle = open(path, 'r+b' if path.exists() else 'w+b')
        committed = manifest['records'][split] * manifest['record_bytes']
        handle.truncate(committed)
        handle.seek(committed)
        handles[split] = handle
    processed = {source['sha256'] for source in manifest['sources']}
    paths = [input_path] if input_path.is_file() else sorted(path for path in input_path.rglob('*') if path.is_file() and path.suffix.lower() in SUPPORTED)
    summary = {'processed': 0, 'skipped': 0, 'errors': []}
    try:
        for path in paths:
            if path.suffix.lower() not in SUPPORTED:
                continue
            digest = file_hash(path)
            if digest in processed:
                summary['skipped'] += 1
                continue
            starting = dict(manifest['records'])
            document_records = 0
            try:
                blocks = iter_blocks(path, csv_columns=csv_columns)
                for ids in chunker.chunk_document(blocks):
                    ids = [tokenizer.bos_token_id, *ids, tokenizer.eos_token_id]
                    ids += [tokenizer.pad_token_id] * (max_length - len(ids))
                    index = manifest['records']['train'] + manifest['records']['validation']
                    split = 'validation' if validation_every and index % validation_every == 0 else 'train'
                    handles[split].write(struct.pack(f'<{max_length}h', *ids))
                    manifest['records'][split] += 1
                    document_records += 1
                for handle in handles.values():
                    handle.flush()
                    os.fsync(handle.fileno())
                manifest['sources'].append({
                    'path': str(path.resolve()), 'bytes': path.stat().st_size,
                    'sha256': digest, 'records': document_records,
                    'extractor': path.suffix.lower(), 'status': 'complete',
                })
                processed.add(digest)
                summary['processed'] += 1
            except (ScannedPdfError, ValueError, OSError) as error:
                for split, handle in handles.items():
                    committed = starting[split] * manifest['record_bytes']
                    handle.truncate(committed)
                    handle.seek(committed)
                    handle.flush()
                    os.fsync(handle.fileno())
                manifest['records'] = starting
                message = {'path': str(path.resolve()), 'error': str(error)}
                manifest['errors'].append(message)
                summary['errors'].append(message)
            manifest['updated_at'] = datetime.now(timezone.utc).isoformat()
            atomic_manifest(manifest_path, manifest)
    finally:
        for handle in handles.values():
            handle.close()
    summary['records'] = manifest['records']
    summary['manifest'] = str(manifest_path)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--validation-every', type=int, default=0)
    parser.add_argument('--csv-columns', default='')
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    import sys
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from runtime.tokenizer import MiniMindTokenizer
    tokenizer = MiniMindTokenizer(args.tokenizer)
    columns = [column.strip() for column in args.csv_columns.split(',') if column.strip()] or None
    summary = ingest(args.input, tokenizer, args.output, args.max_length, args.validation_every, columns, args.fresh)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
