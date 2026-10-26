"""Download one fixed public asset scope into a new directory and verify hashes."""
import argparse
import hashlib
import json
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent


def main(a):
    from huggingface_hub import snapshot_download
    if a.kind in ('qwen', 'moge'):
        m = json.loads((CODE / 'assets/auxiliary.manifest.json').read_text())[a.kind]
    else:
        filename = {'base': 'base_model', 'clean': 'clean_archives', 'sim': 'simulation_assets'}[a.kind]
        m = json.loads((CODE / 'assets' / (filename + '.manifest.json')).read_text())
    files = m.get('files', m.get('archives'))
    names = [r.get('rfilename', r.get('path')) for r in files]
    root = Path(a.output).resolve()
    if root.exists():
        raise FileExistsError('Use a new download directory; existing assets are never replaced')
    snapshot_download(repo_id=m.get('repo', m.get('repository')), revision=m['revision'],
        repo_type='dataset' if a.kind in ('clean', 'sim') else 'model',
        allow_patterns=names, local_dir=str(root))
    for entry, name in zip(files, names):
        p = root / name
        if p.stat().st_size != entry['size']:
            raise ValueError(f'Size mismatch: {name}')
        expected = entry.get('sha256', entry.get('lfs', {}).get('sha256'))
        digest = hashlib.sha256() if expected else hashlib.sha1()
        if not expected:
            expected = entry['blobId']
            digest.update(f'blob {p.stat().st_size}\0'.encode())
        with p.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024**2), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Hash mismatch: {name}')
    print('ASSETS_VERIFIED', a.kind, len(files), m['revision'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', required=True, choices=('base', 'qwen', 'moge', 'clean', 'sim'))
    p.add_argument('--output', required=True)
    main(p.parse_args())
