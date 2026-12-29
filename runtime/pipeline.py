import argparse
import json
import math
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from runtime.data import write_pretrain_dataset, write_sft_dataset
from runtime.data.binary_pretrain import file_hash
from runtime.hardware import training_report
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
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--accumulation_steps', type=int)
    parser.add_argument('--num_threads', type=int)
    parser.add_argument('--resource_level', type=int, default=50)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--validation_every', type=int, default=0)
    parser.add_argument('--stop_file', default='')
    parser.add_argument('--qat', action='store_true')
    parser.add_argument('--unified', action='store_true')
    parser.add_argument('--general_pretrain_jsonl')
    parser.add_argument('--general_sft_jsonl')
    parser.add_argument('--single_turn', action='store_true')
    parser.add_argument('--mask_incomplete', action='store_true')
    args = parser.parse_args()
    report = training_report(
        resource_level=args.resource_level,
        pipeline='unified' if args.unified else 'standard',
        qat=args.qat,
        device=args.device,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        num_threads=args.num_threads,
    )
    plan = report['plan']
    args.device = plan['device']
    args.batch_size = plan['batch_size']
    args.accumulation_steps = plan['accumulation_steps']
    args.num_threads = plan['num_threads']
    learning_rate_scale = plan['learning_rate_scale']
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / 'pipeline.json'
    if not args.pretrain_jsonl and not args.documents:
        parser.error('Provide documents or pretrain JSONL')
    if args.unified and (not args.general_pretrain_jsonl or not args.general_sft_jsonl):
        parser.error('Unified training requires general pretrain and SFT JSONL')
    if args.unified and args.epochs < 1:
        parser.error('epochs must be positive')
    inputs = {
        'pretrain': str(Path(args.pretrain_jsonl).resolve()) if args.pretrain_jsonl else None,
        'sft': str(Path(args.sft_jsonl).resolve()) if args.sft_jsonl else None,
        'documents': str(Path(args.documents).resolve()) if args.documents else None,
    }
    if args.single_turn:
        inputs['single_turn'] = True
    if args.mask_incomplete:
        inputs['mask_incomplete'] = True
    if args.unified:
        inputs.update({
            'mode': 'unified',
            'general_pretrain': str(Path(args.general_pretrain_jsonl).resolve()),
            'general_sft': str(Path(args.general_sft_jsonl).resolve()),
        })
        if args.qat:
            inputs['qat'] = True
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['inputs'] != inputs:
            raise ValueError('Input data changed; choose a new work directory for a new training branch')
    else:
        if args.unified:
            stage_names = ['general-pretrain-data', 'general-sft-data', 'pretrain-data']
            if inputs['sft']:
                stage_names.append('sft-data')
            stage_names.append('unified')
            if args.qat:
                stage_names.append('pack')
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
    state['resource_plan'] = report
    atomic_state(state_path, state)
    atomic_state(work / 'resource_plan.json', report)
    print(json.dumps({'resource_plan': plan}, ensure_ascii=False), flush=True)
    if args.qat and inputs['sft'] and not args.unified:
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
            compact = bool(getattr(writer, 'keywords', {}).get('single_turn', False))
            expected_mode = 'single-turn-compact-v1' if compact else None
            if manifest.get('conversation_mode') != expected_mode:
                raise ValueError('Dataset conversation mode changed; choose a new work directory')
            mask_incomplete = bool(getattr(writer, 'keywords', {}).get('mask_incomplete', False))
            if manifest.get('mask_incomplete', False) != mask_incomplete:
                raise ValueError('Dataset truncation policy changed; choose a new work directory')
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            writer([source], tokenizer, destination, max_length=128, validation_every=args.validation_every, tokenizer_hash=tokenizer_hash)
        state['stages'][stage] = 'complete'
        atomic_state(state_path, state)

    sft_writer = partial(write_sft_dataset, single_turn=args.single_turn, mask_incomplete=args.mask_incomplete)
    if args.unified:
        prepare('general-pretrain-data', inputs['general_pretrain'], work / 'datasets' / 'general-pretrain', write_pretrain_dataset)
        prepare('general-sft-data', inputs['general_sft'], work / 'datasets' / 'general-sft', sft_writer)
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
        prepare('sft-data', inputs['sft'], work / 'datasets' / 'sft', sft_writer)

    if args.unified:
        training_stages = ['unified']
    else:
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
        learning_rate = (5e-4 if stage == 'pretrain' else 1e-5) * learning_rate_scale
        command = [
            sys.executable, '-m', module,
            '--data_path', str(data), '--output_dir', str(output), '--checkpoint_dir', str(checkpoints),
            '--epochs', str(args.epochs), '--batch_size', str(args.batch_size),
            '--num_threads', str(args.num_threads), '--accumulation_steps', str(args.accumulation_steps),
            '--device', args.device, '--learning_rate', str(learning_rate), '--log_interval', '100',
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

    def finish_unified(artifact):
        if args.qat and state['stages']['pack'] != 'complete':
            packed = work / 'artifacts' / 'model-2bit.epack'
            state['stages']['pack'] = 'running'
            atomic_state(state_path, state)
            atomic_state(work / 'progress.json', {'stage': 'pack', 'overall_percent': 99.0, 'updated_at': time.time()})
            subprocess.run([
                sys.executable, '-m', 'runtime.packed.export', '--model', str(artifact),
                '--output', str(packed),
            ], cwd=PROJECT, env=environment, check=True)
            state['stages']['pack'] = 'complete'
            state['packed_artifact'] = str(packed)
        state['status'] = 'complete'
        state['artifact'] = str(artifact)
        atomic_state(state_path, state)
        atomic_state(work / 'progress.json', {'stage': 'complete', 'overall_percent': 100.0, 'updated_at': time.time()})
        result = {'status': 'complete', 'artifact': str(artifact)}
        if args.qat:
            result['packed_artifact'] = state['packed_artifact']
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return True

    def run_unified():
        artifact = work / 'artifacts' / 'unified_512.pth'
        if state['stages']['unified'] == 'complete':
            return finish_unified(artifact)
        user_pretrain = work / 'datasets' / 'pretrain'
        user_sft = work / 'datasets' / 'sft'
        manifest = json.loads((user_pretrain / 'manifest.json').read_text(encoding='utf-8'))
        user_records = manifest['records']['train']
        if inputs['sft']:
            sft_manifest = json.loads((user_sft / 'manifest.json').read_text(encoding='utf-8'))
            user_records += sft_manifest['records']['train']
        steps = max(1, math.ceil(user_records * args.epochs / (0.8 * args.batch_size)))
        checkpoints = work / 'checkpoints' / 'unified'
        artifact.parent.mkdir(parents=True, exist_ok=True)
        checkpoints.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, '-m', 'runtime.trainer.train_unified',
            '--general_lm', str(work / 'datasets' / 'general-pretrain'),
            '--general_sft', str(work / 'datasets' / 'general-sft'),
            '--user_lm', str(user_pretrain),
            '--output_dir', str(artifact.parent), '--checkpoint_dir', str(checkpoints),
            '--steps', str(steps), '--batch_size', str(args.batch_size),
            '--num_threads', str(args.num_threads), '--accumulation_steps', str(args.accumulation_steps),
            '--device', args.device, '--learning_rate', str(5e-4 * learning_rate_scale),
            '--loop_schedule', 'progressive', '--progress_file', str(work / 'progress.json'), '--log_interval', '100',
        ]
        if inputs['sft']:
            command += ['--user_sft', str(user_sft)]
        if args.qat:
            command.append('--use_bitlinear')
        if (checkpoints / 'latest.json').exists():
            command.append('--resume')
        if args.stop_file:
            command += ['--stop_file', args.stop_file]
        state['status'] = 'running'
        state['stages']['unified'] = 'running'
        state['training_plan'] = {
            'steps': steps, 'batch_size': args.batch_size, 'samples': steps * args.batch_size,
            'accumulation_steps': args.accumulation_steps, 'effective_batch_size': plan['effective_batch_size'],
            'device': args.device, 'resource_level': args.resource_level,
            'estimated_peak_mib': plan['estimated_peak_mib'], 'budget_mib': plan['budget_mib'],
            'user_records_per_epoch': user_records, 'epochs': args.epochs,
            'user_sample_ratio': 0.8, 'general_sample_ratio': 0.2,
            'loop_schedule': 'progressive', 'qat': args.qat,
        }
        atomic_state(state_path, state)
        subprocess.run(command, cwd=PROJECT, env=environment, check=True)
        if args.stop_file and Path(args.stop_file).exists():
            print(f'unified paused with a committed checkpoint', flush=True)
            return False
        state['stages']['unified'] = 'complete'
        atomic_state(state_path, state)
        return finish_unified(artifact)

    if args.unified:
        run_unified()
        return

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
