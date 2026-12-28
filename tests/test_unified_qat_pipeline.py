import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from runtime.inference import InferenceEngine
from runtime.trainer.checkpoint import CheckpointStore
from test_unified_pipeline import run, write_jsonl


def main():
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        sources = {}
        for name in ('general-pretrain', 'general-sft', 'user-pretrain', 'user-sft'):
            path = work / f'{name}.jsonl'
            if name.endswith('pretrain'):
                rows = [{'text': f'{name} 中文段落 {index}，包含需要学习的领域知识。'} for index in range(2)]
            else:
                rows = [{'conversations': [
                    {'role': 'user', 'content': f'{name} 问题 {index}'},
                    {'role': 'assistant', 'reasoning_content': '先理解问题，再组织回答。',
                     'content': f'{name} 回答 {index}'},
                ]} for index in range(2)]
            write_jsonl(path, rows)
            sources[name] = path
        run_dir = work / 'run'
        command = [
            sys.executable, '-m', 'runtime.pipeline', '--unified', '--qat',
            '--general_pretrain_jsonl', str(sources['general-pretrain']),
            '--general_sft_jsonl', str(sources['general-sft']),
            '--pretrain_jsonl', str(sources['user-pretrain']), '--sft_jsonl', str(sources['user-sft']),
            '--work_dir', str(run_dir), '--batch_size', '2', '--num_threads', '2',
        ]
        run(command)
        state = json.loads((run_dir / 'pipeline.json').read_text(encoding='utf-8'))
        assert state['status'] == 'complete'
        assert state['stages']['unified'] == state['stages']['pack'] == 'complete'
        assert 'qat' not in state['stages'] and state['training_plan']['qat']
        checkpoint, _ = CheckpointStore(run_dir / 'checkpoints' / 'unified').load()
        assert checkpoint['config']['use_bitlinear']
        artifact = Path(state['artifact'])
        packed = Path(state['packed_artifact'])
        assert artifact.exists() and packed.exists() and packed.stat().st_size < 20_000_000
        engine = InferenceEngine(packed)
        fast = engine.generate('你好', mode='fast', max_new_tokens=2)
        quality = engine.generate('请逐步推导。', mode='quality', max_new_tokens=2)
        assert fast['precision'] == '2bit' and fast['effective_layers'] == 4
        assert quality['effective_layers'] == 8
        modified = (artifact.stat().st_mtime_ns, packed.stat().st_mtime_ns)
        run(command)
        assert modified == (artifact.stat().st_mtime_ns, packed.stat().st_mtime_ns)
        progress = json.loads((run_dir / 'progress.json').read_text(encoding='utf-8'))
        assert progress['overall_percent'] == 100.0
    print({'status': 'ok', 'joint_qat': True, 'single_training_stage': True,
           'packed_bytes_less_than': 20_000_000, 'inference_depths': [4, 8], 'idempotent': True})


if __name__ == '__main__':
    main()
