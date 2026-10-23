#!/usr/bin/env python3
"""Verify and stream-extract the complete archive without another tar copy."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

MANIFEST = Path(__file__).with_name('archive_manifest.json')


def verify(chunks_root):
    meta = json.loads(MANIFEST.read_text())
    sha, md5 = hashlib.sha256(), hashlib.md5()
    paths = []
    for i in range(meta['chunk_count']):
        path = Path(chunks_root) / f'chunk_{i:04d}.bin'
        expected = min(meta['chunk_bytes'], meta['size'] - i * meta['chunk_bytes'])
        if path.is_symlink() or path.stat().st_size != expected:
            raise ValueError(f'Invalid archive chunk: {path}')
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                sha.update(block)
                md5.update(block)
        paths.append(path)
    if sha.hexdigest() != meta['sha256'] or md5.hexdigest() != meta['md5']:
        raise ValueError('Full archive digest differs from the source manifest')
    print(json.dumps(dict(status='verified', bytes=meta['size'], sha256=sha.hexdigest())), flush=True)
    return paths


def extract(chunks_root, output_root):
    out = Path(output_root).resolve()
    if out.exists():
        raise FileExistsError(f'Use a new extraction directory: {out}')
    paths = verify(chunks_root)
    out.mkdir(parents=True, exist_ok=False)
    proc = subprocess.Popen(['cat', *map(str, paths)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode='r|') as archive:
            archive.extractall(out, filter='data')
        # tar may stop at its end marker before cat has written trailing padding.
        for _ in iter(lambda: proc.stdout.read(1024 * 1024), b''):
            pass
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        raise
    finally:
        proc.stdout.close()
    rc = proc.wait()
    if rc:
        raise RuntimeError(f'Archive reader exited {rc}; partial output retained at {out}')
    print(f'Extracted {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'extract'])
    p.add_argument('--chunks-root', required=True)
    p.add_argument('--output-root')
    a = p.parse_args()
    if a.command == 'extract':
        if not a.output_root:
            p.error('extract requires --output-root')
        extract(a.chunks_root, a.output_root)
    else:
        verify(a.chunks_root)
