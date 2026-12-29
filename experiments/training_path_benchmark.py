import argparse
import ctypes
from ctypes import wintypes
from functools import partial
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data import write_pretrain_dataset, write_sft_dataset
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
    ]


def peak_memory(handle):
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    function = ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    function.restype = wintypes.BOOL
    if not function(handle, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize


def peak_memory_tree(process):
    handles = {process.pid: process._handle}
    owned = []
    parent = psutil.Process(process.pid)
    open_process = ctypes.windll.kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = ctypes.windll.kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    while process.poll() is None:
        try:
            children = parent.children(recursive=True)
        except psutil.Error:
            children = []
        for child in children:
            if child.pid not in handles:
                handle = open_process(0x1000, False, child.pid)
                if handle:
                    handles[child.pid] = handle
                    owned.append(handle)
        time.sleep(0.5)
    process.wait()
    try:
        return sum(peak_memory(handle) for handle in handles.values()), sorted(handles)
    finally:
        for handle in owned:
            close_handle(handle)


def copy_rows(source, destination, start, count):
    with open(source, 'rb') as handle, open(destination, 'wb') as output:
        for line in itertools.islice(handle, start, start + count):
            output.write(line)


def prepare(work, initial_seed, single_turn=False, mask_incomplete=False):
    data = Path(os.environ.get('EGGPLANT_DATA', str(ROOT.parents[1] / 'data')))
    selections = {
        'general_lm': ('pretrain_t2t_mini.jsonl', 0),
        'general_sft': ('sft_t2t_mini.jsonl', 0),
        'user_lm': ('pretrain_t2t_mini.jsonl', 256),
        'user_sft': ('sft_t2t_mini.jsonl', 256),
    }
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    for name, (filename, start) in selections.items():
        manifest_path = work / name / 'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            compact = manifest.get('conversation_mode') == 'single-turn-compact-v1'
            if name.endswith('_sft') and compact != single_turn:
                raise ValueError('Dataset conversation mode changed; choose a new work directory')
            if name.endswith('_sft') and manifest.get('mask_incomplete', False) != mask_incomplete:
                raise ValueError('Dataset truncation policy changed; choose a new work directory')
        else:
            source = work / (name + '.jsonl')
            copy_rows(data / filename, source, start, 256)
            writer = partial(write_sft_dataset, single_turn=single_turn,
                             mask_incomplete=mask_incomplete) if name.endswith('_sft') else write_pretrain_dataset
            writer([source], tokenizer, work / name, tokenizer_hash='official-6400')
    initial = work / 'initial.pth'
    metadata = work / 'initial.json'
    if initial.exists():
        if metadata.exists() and json.loads(metadata.read_text(encoding='utf-8'))['seed'] != initial_seed:
            raise ValueError('Initial weights use a different seed; choose a new work directory')
        if not metadata.exists() and initial_seed != 2026:
            raise ValueError('Existing initial weights have no seed metadata; choose a new work directory')
    else:
        torch.manual_seed(initial_seed)
        model = MiniMindForCausalLM(MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False))
        torch.save(model.state_dict(), initial)
        del model
    metadata.write_text(json.dumps({'seed': initial_seed}), encoding='utf-8')
    return {name: work / name for name in selections}


def run_variant(work, sources, initial, name, schedule, sparse, steps, threads, index, seed, initial_seed, qat=False,
                single_turn=False, mask_incomplete=False):
    run = work / 'runs' / f'{index:02d}-{name}'
    run.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / 'runtime' / 'trainer' / 'train_unified.py'),
        '--general_lm', str(sources['general_lm']), '--general_sft', str(sources['general_sft']),
        '--user_lm', str(sources['user_lm']), '--user_sft', str(sources['user_sft']),
        '--tokenizer_path', str(ROOT / 'runtime' / 'tokenizer'),
        '--output_dir', str(run / 'output'), '--checkpoint_dir', str(run / 'checkpoint'),
        '--steps', str(steps), '--batch_size', '8', '--num_threads', str(threads),
        '--hidden_size', '512', '--num_hidden_layers', '8', '--num_loops', '2',
        '--from_weight', str(initial), '--loop_schedule', schedule,
        '--save_interval', str(min(40, steps)), '--log_interval', str(steps), '--seed', str(seed),
    ]
    if (run / 'checkpoint' / 'latest.json').exists():
        command.append('--resume')
    if sparse:
        command.append('--sparse_loss')
    if qat:
        command.append('--use_bitlinear')
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUTF8='1')
    started = time.perf_counter()
    with open(run / 'trainer.log', 'w', encoding='utf-8') as output:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT)
        peak_bytes, memory_pids = peak_memory_tree(process)
        returncode = process.returncode
        peak_mib = peak_bytes / 2**20
    elapsed = time.perf_counter() - started
    text = (run / 'trainer.log').read_text(encoding='utf-8')
    if returncode:
        raise RuntimeError(text)
    metrics = next(json.loads(line) for line in reversed(text.splitlines()) if line.startswith('{'))
    result = {
        'name': name, 'schedule': schedule, 'sparse_loss': sparse, 'steps': steps,
        'threads': threads, 'batch_size': 8, 'sequence_length': 128,
        'seed': seed, 'initial_seed': initial_seed, 'qat': qat, 'single_turn': single_turn,
        'mask_incomplete': mask_incomplete,
        'wall_seconds': round(elapsed, 3), 'training_seconds': metrics['elapsed_seconds'],
        'samples_per_second': metrics['samples_per_second'], 'loss': metrics['loss'],
        'peak_mib': round(peak_mib, 3), 'memory_pids': memory_pids, 'fast_batch_ratio': metrics['fast_batch_ratio'],
        'supervised_token_ratio': metrics['supervised_token_ratio'],
        'source_counts': metrics['source_counts'],
        'artifact': str(run / 'output' / 'unified_512.pth'),
    }
    temporary = run / 'metrics.tmp'
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, run / 'metrics.json')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work_dir', type=Path, default=ROOT / '.work' / 'training-path')
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--initial_seed', type=int, default=2026)
    parser.add_argument('--qat', action='store_true')
    parser.add_argument('--single_turn', action='store_true')
    parser.add_argument('--mask_incomplete', action='store_true')
    parser.add_argument('--variants', nargs='+', default=['full', 'random', 'fast', 'full_sparse', 'random_sparse', 'fast_sparse', 'progressive'])
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    sources = prepare(args.work_dir, args.initial_seed, args.single_turn, args.mask_incomplete)
    variants = {
        'full': ('full', False), 'random': ('random', False), 'fast': ('fast', False),
        'full_sparse': ('full', True), 'random_sparse': ('random', True), 'fast_sparse': ('fast', True),
        'progressive': ('progressive', False),
    }
    unknown = set(args.variants) - variants.keys()
    if unknown:
        raise ValueError(f'Unknown variants: {sorted(unknown)}')
    results = []
    for index, name in enumerate(args.variants):
        schedule, sparse = variants[name]
        metrics_path = args.work_dir / 'runs' / f'{index:02d}-{name}' / 'metrics.json'
        if metrics_path.exists():
            result = json.loads(metrics_path.read_text(encoding='utf-8'))
            expected = (name, schedule, sparse, args.steps, args.threads, args.seed, args.initial_seed,
                        args.qat, args.single_turn, args.mask_incomplete)
            actual = (result['name'], result['schedule'], result['sparse_loss'], result['steps'], result['threads'],
                      result.get('seed', 42), result.get('initial_seed', 2026), result.get('qat', False),
                      result.get('single_turn', False), result.get('mask_incomplete', False))
            if actual != expected:
                raise ValueError(f'Cached experiment does not match requested settings: {metrics_path}')
            print(json.dumps({'status': 'cached', **result}, ensure_ascii=False), flush=True)
            results.append(result)
            continue
        results.append(run_variant(args.work_dir, sources, args.work_dir / 'initial.pth', name,
                                   schedule, sparse, args.steps, args.threads, index, args.seed, args.initial_seed,
                                   args.qat, args.single_turn, args.mask_incomplete))
    output = args.work_dir / 'results.json'
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    baseline = next((result for result in results if result['name'] == 'full'), None)
    summary = [{'name': result['name'],
                'speedup_vs_full': round(result['samples_per_second'] / baseline['samples_per_second'], 4) if baseline else None,
                'samples_per_second': result['samples_per_second'], 'peak_mib': result['peak_mib']} for result in results]
    print(json.dumps({'status': 'ok', 'results': str(output), 'comparison': summary}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
