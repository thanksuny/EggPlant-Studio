import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'runtime'
OUTPUT = ROOT / 'manifests' / 'runtime-v1.lock.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    components = {}
    for path in sorted(RUNTIME.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        relative = path.relative_to(ROOT).as_posix()
        name = relative.split('/')[1]
        components.setdefault(name, []).append({'path': relative, 'bytes': path.stat().st_size, 'sha256': digest(path)})
    requirements = [
        line.strip() for line in (RUNTIME / 'requirements-lock.txt').read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.startswith('--')
    ]
    manifest = {
        'schema_version': 1,
        'runtime_version': '0.1.0' if '--release' in sys.argv else '0.1.0-dev',
        'release_ready': '--release' in sys.argv,
        'python': '3.11',
        'platform': 'windows-x86_64',
        'requirements': requirements,
        'components': components,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Wrote {OUTPUT}')


if __name__ == '__main__':
    main()
