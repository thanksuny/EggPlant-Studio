import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.trainer.progress import ProgressReporter


def main():
    path = ROOT / '.work' / 'progress-test' / 'progress.json'
    reporter = ProgressReporter(path, 'pretrain', 0, 2, 1, 8)
    reporter.update(0, 25, 100, 4.0, 1e-4, force=True)
    value = json.loads(path.read_text(encoding='utf-8'))
    assert value['stage_percent'] == 25 and value['overall_percent'] == 12.5
    assert value['samples_seen'] == 200
    reporter.update(0, 50, 100, 3.0, 1e-4, force=True)
    value = json.loads(path.read_text(encoding='utf-8'))
    assert value['overall_percent'] == 25
    reporter = ProgressReporter(path, 'sft', 1, 2, 1, 8)
    reporter.update(0, 50, 100, 2.0, 1e-5, force=True)
    value = json.loads(path.read_text(encoding='utf-8'))
    assert value['stage_percent'] == 50 and value['overall_percent'] == 75
    reporter.update(0, 100, 100, 1.0, 1e-5, force=True)
    value = json.loads(path.read_text(encoding='utf-8'))
    assert value['overall_percent'] == 100 and value['loss'] == 1.0
    print({'status': 'ok', 'overall_percent': value['overall_percent'], 'samples_seen': value['samples_seen']})


if __name__ == '__main__':
    main()
