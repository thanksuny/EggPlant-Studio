import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch


class CheckpointStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _slot_manifest(self, slot):
        path = self.directory / f'{slot}.json'
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None

    def _newest_manifest(self):
        candidates = [self._slot_manifest(slot) for slot in ('slot-A', 'slot-B')]
        latest = self.directory / 'latest.json'
        if latest.exists():
            try:
                candidates.append(json.loads(latest.read_text(encoding='utf-8')))
            except (OSError, ValueError):
                pass
        candidates = [item for item in candidates if item]
        return max(candidates, key=lambda item: item['generation']) if candidates else None

    @staticmethod
    def _hash(path):
        result = hashlib.sha256()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                result.update(block)
        return result.hexdigest()

    @staticmethod
    def _atomic_json(path, value):
        temporary = path.with_suffix('.tmp')
        with open(temporary, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    def save(self, state):
        newest = self._newest_manifest()
        generation = newest['generation'] + 1 if newest else 1
        slot = 'slot-B' if newest and newest['slot'] == 'slot-A' else 'slot-A'
        path = self.directory / f'{slot}.pth'
        temporary = path.with_suffix('.tmp')
        with open(temporary, 'wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        manifest = {
            'format': 'eggplant-checkpoint-manifest',
            'version': 1,
            'generation': generation,
            'slot': slot,
            'file': path.name,
            'bytes': temporary.stat().st_size,
            'sha256': self._hash(temporary),
            'epoch': state.get('epoch'),
            'step': state.get('step'),
            'samples_seen': state.get('samples_seen'),
            'committed_at': datetime.now(timezone.utc).isoformat(),
        }
        os.replace(temporary, path)
        self._atomic_json(self.directory / f'{slot}.json', manifest)
        self._atomic_json(self.directory / 'latest.json', manifest)
        with open(self.directory / 'journal.jsonl', 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(manifest, ensure_ascii=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        return manifest

    def load(self):
        candidates = []
        for slot in ('slot-A', 'slot-B'):
            manifest = self._slot_manifest(slot)
            if not manifest:
                continue
            path = self.directory / manifest['file']
            try:
                if path.stat().st_size != manifest['bytes'] or self._hash(path) != manifest['sha256']:
                    continue
                state = torch.load(path, map_location='cpu')
                if state.get('format') != 'eggplant-checkpoint' or state.get('step') != manifest['step']:
                    continue
                candidates.append((manifest['generation'], state, manifest))
            except (OSError, ValueError, RuntimeError, EOFError):
                continue
        if not candidates:
            raise FileNotFoundError(f'No valid checkpoint in {self.directory}')
        _, state, manifest = max(candidates, key=lambda item: item[0])
        return state, manifest
