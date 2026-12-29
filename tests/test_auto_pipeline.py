import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    work = ROOT / '.work' / 'auto-pipeline-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    source = work / 'pretrain.jsonl'
    rows = ['茄子是一种蔬菜。', '机器学习从数据中学习规律。', '清晨的阳光照进窗户。', '坚持学习需要合理计划。']
    source.write_text(''.join(json.dumps({'text': text}, ensure_ascii=False) + '\n' for text in rows), encoding='utf-8')
    stop = work / 'stop'
    stop.touch()
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')
    result = subprocess.run([
        sys.executable, '-m', 'runtime.pipeline', '--pretrain_jsonl', str(source),
        '--work_dir', str(work / 'run'), '--resource_level', '50', '--stop_file', str(stop),
    ], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    report = json.loads((work / 'run' / 'resource_plan.json').read_text(encoding='utf-8'))
    plan = report['plan']
    assert plan['device'] == 'cpu'
    assert plan['batch_size'] == 8 and plan['accumulation_steps'] == 1
    assert plan['effective_batch_size'] == 8 and plan['learning_rate_scale'] == 1.0
    assert plan['num_threads'] == min(8, report['hardware']['logical_threads'],
                                      max(1, (report['hardware']['logical_threads'] + 2) // 3))
    checkpoint = json.loads((work / 'run' / 'checkpoints' / 'pretrain' / 'latest.json').read_text(encoding='utf-8'))
    assert checkpoint['step'] == 1
    print({'status': 'ok', 'automatic_device': plan['device'], 'automatic_batch': plan['batch_size'],
           'automatic_threads': plan['num_threads'], 'checkpoint_step': checkpoint['step']})


if __name__ == '__main__':
    main()
