import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data.mixture import MixtureDataset
from runtime.inference import InferenceEngine
from runtime.trainer.checkpoint import CheckpointStore


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def run(command):
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    return result.stdout


def main():
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        sources = {}
        for name in ('general-pretrain', 'general-sft', 'user-pretrain', 'user-sft'):
            path = work / f'{name}.jsonl'
            if name.endswith('pretrain'):
                rows = [{'text': f'{name} 中文段落 {index}，包含需要学习的领域知识。'} for index in range(4)]
            else:
                rows = [{'conversations': [
                    {'role': 'user', 'content': f'{name} 问题 {index}'},
                    {'role': 'assistant', 'reasoning_content': '先理解问题，再组织回答。',
                     'content': f'{name} 回答 {index}'},
                ]} for index in range(4)]
            write_jsonl(path, rows)
            sources[name] = path
        run_dir = work / 'run'
        stop = work / 'stop'
        stop.touch()
        command = [
            sys.executable, '-m', 'runtime.pipeline', '--unified',
            '--general_pretrain_jsonl', str(sources['general-pretrain']),
            '--general_sft_jsonl', str(sources['general-sft']),
            '--pretrain_jsonl', str(sources['user-pretrain']), '--sft_jsonl', str(sources['user-sft']),
            '--work_dir', str(run_dir), '--batch_size', '2', '--num_threads', '2',
            '--stop_file', str(stop),
        ]
        assert 'paused with a committed checkpoint' in run(command)
        state = json.loads((run_dir / 'pipeline.json').read_text(encoding='utf-8'))
        assert state['status'] == 'running' and state['training_plan']['steps'] == 5
        assert state['training_plan']['device'] == 'cpu'
        assert state['training_plan']['batch_size'] == 2 and state['training_plan']['accumulation_steps'] == 1
        checkpoint, _ = CheckpointStore(run_dir / 'checkpoints' / 'unified').load()
        assert checkpoint['step'] == 1
        stop.unlink()
        run(command)
        state = json.loads((run_dir / 'pipeline.json').read_text(encoding='utf-8'))
        assert state['status'] == state['stages']['unified'] == 'complete'
        assert 'pretrain' not in state['stages'] and 'sft' not in state['stages']
        checkpoint, _ = CheckpointStore(run_dir / 'checkpoints' / 'unified').load()
        assert checkpoint['step'] == 5 and checkpoint['samples_seen'] == 10
        assert checkpoint['training']['loop_schedule'] == 'progressive'
        mixture = MixtureDataset({
            'general_lm': run_dir / 'datasets' / 'general-pretrain',
            'general_sft': run_dir / 'datasets' / 'general-sft',
            'user_lm': run_dir / 'datasets' / 'pretrain',
            'user_sft': run_dir / 'datasets' / 'sft',
        }, 10)
        counts = mixture.counts(10)
        assert sum(count for name, count in counts.items() if name.startswith('general')) == 2
        assert sum(count for name, count in counts.items() if name.startswith('user')) == 8
        mixture.close()
        artifact = Path(state['artifact'])
        engine = InferenceEngine(artifact)
        assert engine.generate('你好', mode='fast', max_new_tokens=2)['effective_layers'] == 4
        assert engine.generate('请逐步推导。', mode='quality', max_new_tokens=2)['effective_layers'] == 8
        modified = artifact.stat().st_mtime_ns
        run(command)
        assert artifact.stat().st_mtime_ns == modified
        progress = json.loads((run_dir / 'progress.json').read_text(encoding='utf-8'))
        assert progress['overall_percent'] == 100.0
    print({'status': 'ok', 'steps': 5, 'general_samples': 2, 'user_samples': 8,
           'single_training_stage': True, 'stop_resume': True, 'inference_depths': [4, 8]})


if __name__ == '__main__':
    main()
