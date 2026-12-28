import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from runtime.trainer.checkpoint import CheckpointStore
from runtime.tokenizer import MiniMindTokenizer
from test_mixture import write_sources


def run(work, checkpoint, output, steps, stop=None, resume=False, schedule='random'):
    command = [
        sys.executable, str(ROOT / 'runtime' / 'trainer' / 'train_unified.py'),
        '--general_lm', str(work / 'general_lm'), '--general_sft', str(work / 'general_sft'),
        '--user_lm', str(work / 'user_lm'), '--user_sft', str(work / 'user_sft'),
        '--tokenizer_path', str(ROOT / 'runtime' / 'tokenizer'),
        '--checkpoint_dir', str(checkpoint), '--output_dir', str(output),
        '--steps', str(steps), '--batch_size', '2', '--hidden_size', '64',
        '--num_hidden_layers', '8', '--num_loops', '2', '--num_threads', '2',
        '--loop_schedule', schedule, '--log_interval', '2', '--save_interval', '2',
    ]
    if stop is not None:
        command += ['--stop_file', str(stop)]
    if resume:
        command.append('--resume')
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    return result.stdout


def main():
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        write_sources(MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer'), work)
        for schedule in ('random', 'progressive'):
            stop = work / f'{schedule}-stop'
            stop.touch()
            checkpoint_dir = work / f'{schedule}-resume-checkpoint'
            output_dir = work / f'{schedule}-resume-output'
            run(work, checkpoint_dir, output_dir, 8, stop, schedule=schedule)
            checkpoint, _ = CheckpointStore(checkpoint_dir).load()
            assert checkpoint['step'] == 1
            stop.unlink()
            run(work, checkpoint_dir, output_dir, 8, stop, resume=True, schedule=schedule)
            resumed, _ = CheckpointStore(checkpoint_dir).load()
            run(work, work / f'{schedule}-full-checkpoint', work / f'{schedule}-full-output', 8, schedule=schedule)
            full, _ = CheckpointStore(work / f'{schedule}-full-checkpoint').load()
            assert resumed['step'] == full['step'] == 8
            assert resumed['samples_seen'] == full['samples_seen'] == 16
            assert all(torch.equal(resumed['model'][key], full['model'][key]) for key in full['model'])
            assert resumed['training']['method'] == 'unified-mixture-v1'
            assert resumed['training']['loop_schedule'] == schedule
    print({'status': 'ok', 'schedules': ['random', 'progressive'], 'steps': 8, 'samples': 16,
           'stop_resume_matches_uninterrupted': True})


if __name__ == '__main__':
    main()
