import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.trainer.checkpoint import CheckpointStore


def state(step):
    return {
        'format': 'eggplant-checkpoint',
        'version': 1,
        'model': {'weight': torch.tensor([float(step)])},
        'optimizer': {},
        'config': {},
        'epoch': 0,
        'step': step,
        'batch_size': 1,
        'samples_seen': step,
        'dataset_manifest': {},
    }


def main():
    work = ROOT / '.work' / 'recovery-test'
    if work.exists():
        import shutil
        shutil.rmtree(work)
    store = CheckpointStore(work)
    first = store.save(state(1))
    second = store.save(state(2))
    assert first['generation'] == 1 and second['generation'] == 2
    restored, manifest = store.load()
    assert restored['step'] == 2 and manifest['generation'] == 2
    (work / second['file']).write_bytes(b'corrupted')
    restored, manifest = store.load()
    assert restored['step'] == 1 and manifest['generation'] == 1
    third = store.save(state(3))
    assert third['generation'] == 3
    (work / 'latest.json').write_text('{broken', encoding='utf-8')
    (work / 'slot-B.pth.tmp').write_bytes(b'orphan')
    restored, manifest = store.load()
    assert restored['step'] == 3 and manifest['generation'] == 3
    original_save = torch.save

    def interrupted_save(value, handle):
        handle.write(b'partial-write')
        handle.flush()
        raise RuntimeError('simulated interruption')

    torch.save = interrupted_save
    try:
        store.save(state(4))
        raise AssertionError('Expected simulated interruption')
    except RuntimeError as error:
        assert str(error) == 'simulated interruption'
    finally:
        torch.save = original_save
    restored, manifest = store.load()
    assert restored['step'] == 3 and manifest['generation'] == 3
    journal = [json.loads(line) for line in (work / 'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(journal) == 3
    print(json.dumps({'status': 'ok', 'committed_generations': [item['generation'] for item in journal], 'recovered_step': restored['step']}))


if __name__ == '__main__':
    main()
