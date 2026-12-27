import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_bytes(url):
    if '://' not in url:
        return Path(url).read_bytes()
    if url.startswith('file://'):
        return Path(urllib.request.url2pathname(url[7:])).read_bytes()
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def verify_manifest_bytes(manifest, signature, public_key, identity='eggplant-runtime', namespace='eggplant-runtime'):
    with tempfile.TemporaryDirectory(prefix='eggplant-signature-') as directory:
        directory = Path(directory)
        allowed = directory / 'allowed_signers'
        signature_path = directory / 'manifest.sig'
        allowed.write_text(f'{identity} ssh-ed25519 {public_key}\n', encoding='utf-8')
        signature_path.write_bytes(signature)
        result = subprocess.run(
            [
                'ssh-keygen', '-Y', 'verify', '-f', str(allowed), '-I', identity,
                '-n', namespace, '-s', str(signature_path),
            ],
            input=manifest,
            capture_output=True,
            timeout=30,
        )
        if result.returncode != 0:
            output = (result.stdout + result.stderr).decode(errors='replace')
            raise ValueError(f'Manifest signature verification failed: {output}')


def load_signed_manifest(url, public_key):
    manifest = fetch_bytes(url)
    signature = fetch_bytes(url + '.sig')
    verify_manifest_bytes(manifest, signature, public_key)
    return json.loads(manifest)


def download_file(url, destination, expected_size=None, expected_sha256=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_sha256 and sha256_file(destination) == expected_sha256:
            return destination
        destination.unlink()
    partial = destination.with_suffix(destination.suffix + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if '://' not in url or url.startswith('file://'):
        source_path = Path(url) if '://' not in url else Path(urllib.request.url2pathname(url[7:]))
        with open(source_path, 'rb') as source, open(partial, 'ab' if offset else 'wb') as target:
            source.seek(offset)
            shutil.copyfileobj(source, target, 1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
    else:
        request = urllib.request.Request(url)
        if offset:
            request.add_header('Range', f'bytes={offset}-')
        with urllib.request.urlopen(request, timeout=60) as response:
            append = offset and response.status == 206
            with open(partial, 'ab' if append else 'wb') as target:
                shutil.copyfileobj(response, target, 1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise ValueError(f'Component size mismatch: {partial.stat().st_size} != {expected_size}')
    if expected_sha256 and sha256_file(partial) != expected_sha256:
        raise ValueError('Component SHA256 mismatch')
    os.replace(partial, destination)
    return destination


def safe_unpack(archive, destination):
    archive = Path(archive)
    destination = Path(destination)
    temporary = destination.with_name(destination.name + '.tmp')
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    root = temporary.resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            target = (temporary / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f'Unsafe archive member: {member.filename}')
        package.extractall(temporary)
    if destination.exists():
        raise FileExistsError(f'Component destination already exists: {destination}')
    os.replace(temporary, destination)
    return destination


def install_manifest(manifest, install_root, download_root):
    install_root = Path(install_root)
    download_root = Path(download_root)
    installed = []
    for component in manifest['components']:
        name = component['name']
        archive = download_file(
            component['url'], download_root / f'{name}.zip',
            component.get('size'), component['sha256'],
        )
        if component.get('install', 'unpack') == 'unpack':
            destination = install_root / name
            marker = destination / '.component.json'
            if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['sha256'] == component['sha256']:
                installed.append(destination)
                continue
            safe_unpack(archive, destination)
            marker.write_text(json.dumps(component, ensure_ascii=False, indent=2), encoding='utf-8')
            installed.append(destination)
        else:
            installed.append(archive)
    return installed
