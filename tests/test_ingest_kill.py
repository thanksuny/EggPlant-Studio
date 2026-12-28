import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    work = ROOT / '.work' / 'ingest-kill-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    docs = work / 'docs'
    docs.mkdir(parents=True)
    for index in range(50):
        text = '\n\n'.join(f'第{index}份剧情文档，段落{line}。' + '角色继续探索地图。' * 20 for line in range(20))
        (docs / f'doc-{index}.txt').write_text(text, encoding='utf-8')
    output = work / 'shard'
    command = [sys.executable, '-m', 'runtime.ingest.pipeline', str(docs), '--tokenizer', str(ROOT / 'runtime' / 'tokenizer'), '--output', str(output)]
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    killed = False
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            try:
                sources = json.loads(manifest_path.read_text(encoding='utf-8')).get('sources', [])
                if 0 < len(sources) < 50:
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], check=True, capture_output=True)
                    killed = True
                    break
            except (ValueError, OSError):
                pass
        if process.poll() is not None:
            break
        time.sleep(0.05)
    process.wait(timeout=30)
    assert killed, 'Process completed before interruption could be triggered'
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    assert len(manifest['sources']) == 50
    assert len({source['sha256'] for source in manifest['sources']}) == 50
    assert (output / 'train.bin').stat().st_size == manifest['records']['train'] * 256
    print({'status': 'ok', 'killed': True, 'documents_after_resume': len(manifest['sources']), 'records': manifest['records']['train']})


if __name__ == '__main__':
    main()
