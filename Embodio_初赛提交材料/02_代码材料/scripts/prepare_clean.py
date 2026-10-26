"""Verify official clean ZIPs and extract HDF5/seen instructions into a new root."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

CODE = Path(__file__).resolve().parent.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main(a):
    archives = json.loads((CODE / 'assets/clean_archives.manifest.json').read_text())
    episodes = json.loads((CODE / 'src/Training/data/clean_episodes.manifest.json').read_text())
    expected = {(e['task'], e['episode']): e for e in episodes['episodes']}
    root = Path(a.raw).resolve()
    if root.exists():
        raise FileExistsError(f'Use a new raw data root: {root}')
    # Check all archive bytes before writing any extracted data.
    for entry in archives['archives']:
        p = Path(a.archives) / entry['path']
        if p.stat().st_size != entry['size'] or sha(p) != entry['sha256']:
            raise ValueError(f'Archive mismatch: {entry["task"]}')
    root.mkdir(parents=True)
    for entry in archives['archives']:
        task = entry['task']
        with zipfile.ZipFile(Path(a.archives) / entry['path']) as z:
            names = z.namelist()
            required = {f'aloha-agilex_clean_50/data/episode{i}.hdf5' for i in range(50)}
            if len(names) != len(set(names)) or {n for n in names if n.endswith('.hdf5')} != required:
                raise ValueError(f'Unexpected episode roster: {task}')
            for i in range(50):
                e = expected[(task, i)]
                prefix = root / task / 'aloha-agilex_clean_50'
                hdf5 = prefix / 'data' / f'episode{i}.hdf5'
                hdf5.parent.mkdir(parents=True, exist_ok=True)
                with z.open(f'aloha-agilex_clean_50/data/episode{i}.hdf5') as inp, hdf5.open('xb') as out:
                    shutil.copyfileobj(inp, out, 4 * 1024**2)
                instructions = z.read(f'aloha-agilex_clean_50/instructions/episode{i}.json')
                if sha(hdf5) != e['sha256'] or hashlib.sha256(instructions).hexdigest() != e['release_instructions_sha256']:
                    raise ValueError(f'Release episode mismatch: {task}/{i}')
                seen = json.loads(instructions)['seen']
                if not seen or not all(isinstance(s, str) and s.strip() for s in seen):
                    raise ValueError('Missing seen instructions')
                target = prefix / 'instructions' / f'episode{i}.json'
                target.parent.mkdir(exist_ok=True)
                with target.open('x', encoding='utf-8') as out:
                    out.write(json.dumps({'seen': seen}, ensure_ascii=False) + '\n')
                if sha(target) != e['instructions_sha256']:
                    raise ValueError(f'Seen instruction mismatch: {task}/{i}')
        print('CLEAN_VERIFIED', task, 50, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', required=True, help='Root containing dataset/<task>/*.zip')
    p.add_argument('--raw', required=True, help='New output root')
    main(p.parse_args())
