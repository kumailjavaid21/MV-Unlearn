"""Fetch only the four pinned dataset blobs, verify before copying; never delete."""
from pathlib import Path
import hashlib
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '03ead31e6538322e4e0701c3c28a01595c1a015d'
URL = 'https://github.com/ChuanbinZhang/Multi-view-datasets.git'
CHECKSUMS = {
    'Handwritten.mat': '6092a69891afa22785bffd5a4348f52d49a764aa5d40751ec2c4dc0f6ed48a44',
    'BBCSport.mat': '98dbf2c405c132cc7e6558fd5da904626e7069915c510392e71baeaf4925d708',
    'Caltech101-7.mat': '47ad154415474857dcc9ab9a03b507705cd96f821c5c889e7fa576e505cea78e',
    'OutdoorScene.mat': 'dbe0406747008da96b88e9c3bfda166369acd883c92d93704ac1c458ab3b0498',
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f'SHA-256 mismatch for {path}: expected {expected}, got {actual}; aborting without replacing files.')
    return actual

def fetch(root=ROOT):
    root = Path(root)
    raw, repo = root / 'data/raw', root / 'third_party/mvdatasets'
    raw.mkdir(parents=True, exist_ok=True)
    needed = []
    for name, checksum in CHECKSUMS.items():
        if (raw / name).exists():
            verify(raw / name, checksum)
        else:
            needed.append(name)
    if needed:
        repo.parent.mkdir(parents=True, exist_ok=True)
        if not repo.exists():
            subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', URL, str(repo)], check=True)
        if subprocess.check_output(['git', '-C', str(repo), 'remote', 'get-url', 'origin'], text=True).strip() != URL:
            raise RuntimeError('Existing dataset clone has an unexpected origin; refusing to use it.')
        checkout = ['git', '-C', str(repo), 'checkout', COMMIT, '--', *needed]
        if subprocess.run(checkout).returncode:
            # Some Windows Git installations fail to lazily fetch promised blobs.
            # Request only the same four pinned objects explicitly, never the full repo.
            objects = [subprocess.check_output(
                ['git', '-C', str(repo), 'rev-parse', f'{COMMIT}:{name}'], text=True).strip()
                for name in needed]
            subprocess.run(['git', '-C', str(repo), 'fetch', '--no-tags', 'origin', *objects], check=True)
            subprocess.run(checkout, check=True)
        for name in needed:
            verify(repo / name, CHECKSUMS[name])
            shutil.copyfile(repo / name, raw / name)
    for name, checksum in CHECKSUMS.items():
        print(f'{name}: {verify(raw / name, checksum)}', flush=True)
    return {name: sha256(raw / name) for name in CHECKSUMS}

if __name__ == '__main__':
    fetch()
