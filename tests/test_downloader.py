import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.downloader import download_file, install_manifest, load_signed_manifest, sha256_file


def main():
    work = ROOT / '.work' / 'downloader-test'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    private_key = work / 'test-key'
    subprocess.run(['ssh-keygen', '-t', 'ed25519', '-f', str(private_key), '-N', '', '-q'], check=True)
    public_key = private_key.with_suffix('.pub').read_text(encoding='utf-8').split()[1]
    payload = work / 'payload.bin'
    payload.write_bytes(b'eggplant-runtime' * 65536)
    partial_target = work / 'partial-download.zip'
    partial_target.with_suffix('.zip.part').write_bytes(payload.read_bytes()[:100])
    download_file(str(payload), partial_target, payload.stat().st_size, sha256_file(payload))
    assert partial_target.read_bytes() == payload.read_bytes()

    archive = work / 'trainer-core.zip'
    with zipfile.ZipFile(archive, 'w') as package:
        package.writestr('trainer/hello.txt', 'lightweight runtime')
    manifest = {
        'schema_version': 1,
        'components': [{
            'name': 'trainer-core', 'url': str(archive), 'size': archive.stat().st_size,
            'sha256': sha256_file(archive), 'install': 'unpack',
        }],
    }
    manifest_path = work / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    subprocess.run(['ssh-keygen', '-Y', 'sign', '-f', str(private_key), '-n', 'eggplant-runtime', str(manifest_path)], check=True)
    loaded = load_signed_manifest(str(manifest_path), public_key)
    installed = install_manifest(loaded, work / 'installed', work / 'downloads')
    assert (installed[0] / 'trainer' / 'hello.txt').read_text(encoding='utf-8') == 'lightweight runtime'
    install_manifest(loaded, work / 'installed', work / 'downloads')
    original = manifest_path.read_bytes()
    manifest_path.write_bytes(original + b'\n')
    try:
        load_signed_manifest(str(manifest_path), public_key)
        raise AssertionError('Tampered manifest was accepted')
    except ValueError:
        pass
    manifest_path.write_bytes(original)
    print(json.dumps({'status': 'ok', 'resume_bytes': partial_target.stat().st_size, 'signature': 'ed25519', 'installed': installed[0].name}))


if __name__ == '__main__':
    main()
