import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from runtime.data import write_pretrain_dataset, write_sft_dataset
from runtime.data.binary_pretrain import file_hash
from runtime.tokenizer import MiniMindTokenizer


def atomic_state(path, state):
    temporary = path.with_suffix('.tmp')
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrain_jsonl')
    parser.add_argument('--sft_jsonl')
    parser.add_argument('--documents')
    parser.add_argument('--work_dir', required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_threads', type=int, default=2)
    parser.add_argument('--validation_every', type=int, default=0)
    parser.add_argument('--stop_file', default='')
    parser.add_argument('--qat', action='store_true')
    args = parser.parse_args()
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / 'pipeline.json'
    if not args.pretrain_jsonl and not args.documents:
        parser.error('Provide documents or pretrain JSONL')
    inputs = {
        'pretrain': str(Path(args.pretrain_jsonl).resolve()) if args.pretrain_jsonl else None,
        'sft': str(Path(args.sft_jsonl).resolve()) if args.sft_jsonl else None,
        'documents': str(Path(args.documents).resolve()) if args.documents else None,
    }
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['inputs'] != inputs:
            raise ValueError('Input data changed; choose a new work directory for a new training branch')
    else:
        stage_names = ['pretrain-data', 'pretrain']
        if inputs['sft']:
            stage_names += ['sft-data', 'sft']
            if args.qat and inputs['sft']:
                stage_names += ['qat', 'pack']
        state = {
            'format': 'eggplant-pipeline', 'version': 1, 'inputs': inputs,
            'stages': {name: 'pending' for name in stage_names},
        }
        atomic_state(state_path, state)
    if args.qat and inputs['sft']:
        for name in ('qat', 'pack'):
            state['stages'].setdefault(name, 'pending')
        state['status'] = 'running'
    tokenizer = MiniMindTokenizer(PROJECT / 'runtime' / 'tokenizer')
    tokenizer_hash = file_hash(PROJECT / 'runtime' / 'tokenizer' / 'tokenizer.json')
    environment = os.environ.copy()
    environment.update({'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': str(args.num_threads), 'MKL_NUM_THREADS': str(args.num_threads)})

    def prepare(stage, source, destination, writer):
        if state['stages'][stage] == 'complete':
            return
        expected_hash = file_hash(source)
        manifest_path = destination / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest['sources'][0]['sha256'] != expected_hash:
                raise ValueError('Dataset source changed; choose a new work directory')
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            writer([source], tokenizer, destination, max_length=128, validation_every=args.validation_every, tokenizer_hash=tokenizer_hash)
        state['stages'][stage] = 'complete'
        atomic_state(state_path, state)

    if inputs['documents']:
        if state['stages']['pretrain-data'] != 'complete':
            from runtime.ingest import ingest
            summary = ingest(inputs['documents'], tokenizer, work / 'datasets' / 'pretrain', max_length=128, validation_every=args.validation_every)
            if summary['errors']:
                raise ValueError(f'Document ingestion failed: {summary["errors"]}')
            state['stages']['pretrain-data'] = 'complete'
            atomic_state(state_path, state)
    else:
        prepare('pretrain-data', inputs['pretrain'], work / 'datasets' / 'pretrain', write_pretrain_dataset)
    if inputs['sft']:
        prepare('sft-data', inputs['sft'], work / 'datasets' / 'sft', write_sft_dataset)

    training_stages = ['pretrain']
    if inputs['sft']:
        training_stages.append('sft')
        if args.qat:
            training_stages.append('qat')

    def run_stage(stage, module, data, output, checkpoints, extra):
        if state['stages'][stage] == 'complete':
            return True
        output.mkdir(parents=True, exist_ok=True)
        checkpoints.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, '-m', module,
            '--data_path', str(data), '--output_dir', str(output), '--checkpoint_dir', str(checkpoints),
            '--epochs', str(args.epochs), '--batch_size', str(args.batch_size),
            '--num_threads', str(args.num_threads), '--log_interval', '100',
        ] + extra
        command += [
            '--progress_file', str(work / 'progress.json'), '--stage_name', stage,
            '--stage_index', str(training_stages.index(stage)), '--stage_count', str(len(training_stages)),
        ]
        if (checkpoints / 'latest.json').exists() or list(checkpoints.glob('*_resume.pth')):
            command.append('--resume')
        if args.stop_file:
            command += ['--stop_file', args.stop_file]
        state['stages'][stage] = 'running'
        atomic_state(state_path, state)
        subprocess.run(command, cwd=PROJECT, env=environment, check=True)
        if args.stop_file and Path(args.stop_file).exists():
            print(f'{stage} paused with a committed checkpoint', flush=True)
            return False
        state['stages'][stage] = 'complete'
        atomic_state(state_path, state)
        return True

    pretrain_output = work / 'artifacts' / 'pretrain_512.pth'
    if not run_stage('pretrain', 'runtime.trainer.train_pretrain', work / 'datasets' / 'pretrain', pretrain_output.parent, work / 'checkpoints' / 'pretrain', []):
        return
    if not inputs['sft']:
        atomic_state(work / 'progress.json', {'stage': 'pretrain', 'overall_percent': 100.0, 'updated_at': time.time()})
        state['status'] = 'complete'
        state['artifact'] = str(pretrain_output)
        atomic_state(state_path, state)
        print(json.dumps({'status': 'complete', 'artifact': state['artifact']}, ensure_ascii=False), flush=True)
        return
    completed = run_stage(
        'sft', 'runtime.trainer.train_sft', work / 'datasets' / 'sft', work / 'artifacts',
        work / 'checkpoints' / 'sft', ['--from_weight', str(pretrain_output)],
    )
    if completed and args.qat:
        qat_artifact = work / 'qat_artifacts' / 'full_sft_512.pth'
        completed = run_stage(
            'qat', 'runtime.trainer.train_sft', work / 'datasets' / 'sft', work / 'qat_artifacts',
            work / 'checkpoints' / 'qat', ['--from_weight', str(work / 'artifacts' / 'full_sft_512.pth'), '--use_bitlinear'],
        )
        if completed and state['stages']['pack'] != 'complete':
            packed = work / 'artifacts' / 'model-2bit.epack'
            state['stages']['pack'] = 'running'
            atomic_state(state_path, state)
            atomic_state(work / 'progress.json', {'stage': 'pack', 'overall_percent': 99.0, 'updated_at': time.time()})
            subprocess.run([
                sys.executable, '-m', 'runtime.packed.export', '--model', str(qat_artifact),
                '--output', str(packed),
            ], cwd=PROJECT, env=environment, check=True)
            state['stages']['pack'] = 'complete'
            state['packed_artifact'] = str(packed)
            atomic_state(state_path, state)
    if completed:
        atomic_state(work / 'progress.json', {'stage': 'complete', 'overall_percent': 100.0, 'updated_at': time.time()})
        state['status'] = 'complete'
        state['artifact'] = str(work / 'artifacts' / 'full_sft_512.pth')
        atomic_state(state_path, state)
        print(json.dumps({'status': 'complete', 'artifact': state['artifact']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
