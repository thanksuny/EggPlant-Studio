import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    work = ROOT / '.work' / 'document-pipeline-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    docs = work / 'docs'
    docs.mkdir(parents=True)
    (docs / 'story.txt').write_text('第一章。\n\n主角走进城堡，发现隐藏的门。' * 20, encoding='utf-8')
    (docs / 'design.md').write_text('# 游戏机制\n\n玩家可以组合技能并完成任务。' * 20, encoding='gb18030')
    command = [
        sys.executable, '-m', 'runtime.pipeline', '--documents', str(docs),
        '--work_dir', str(work / 'run'), '--epochs', '1', '--batch_size', '8', '--num_threads', '2',
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    state = json.loads((work / 'run' / 'pipeline.json').read_text(encoding='utf-8'))
    artifact = Path(state['artifact'])
    assert state['status'] == 'complete' and artifact.name == 'pretrain_512.pth' and artifact.exists()
    mtime = artifact.stat().st_mtime_ns
    subprocess.run(command, cwd=ROOT, check=True)
    assert artifact.stat().st_mtime_ns == mtime
    print({'status': 'ok', 'artifact': artifact.name, 'records': (work / 'run' / 'datasets' / 'pretrain' / 'train.bin').stat().st_size // 256})


if __name__ == '__main__':
    main()
