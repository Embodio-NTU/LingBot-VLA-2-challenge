"""Run the historical offline RoboTwin converter with its LeRobot 0.4.2 adapter."""
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent.parent
REVISION = '13c3c47ff4312dd62484bcd51be034af55c062d1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(a):
    import numpy as np
    manifest_path = CODE / 'src/Training/data/clean_episodes.manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if a.task not in manifest['tasks']:
        raise ValueError('Task must be in the official clean list')
    source = Path(a.robotwin_conversion).resolve()
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError('Wrong offline conversion revision')
    converter_paths = ['policy/pi0/scripts/process_data.py',
                       'policy/pi0/examples/aloha_real/convert_aloha_data_to_lerobot_robotwin.py']
    for rel in converter_paths:
        if (source / rel).read_bytes() != subprocess.check_output(['git', '-C', str(source), 'show', f'{REVISION}:{rel}']):
            raise ValueError(f'Converter source modified: {rel}')
    raw = Path(a.raw).resolve() / a.task / 'aloha-agilex_clean_50'
    for e in (e for e in manifest['episodes'] if e['task'] == a.task):
        i = e['episode']
        ip = raw / 'instructions' / f'episode{i}.json'
        if (sha(raw / 'data' / f'episode{i}.hdf5') != e['sha256']
                or sha(ip) != e['instructions_sha256'] or set(json.loads(ip.read_text())) != {'seen'}):
            raise ValueError(f'Clean episode verification failed: {a.task}/{i}')
    processed = Path(a.processed).resolve()
    out, work = processed / a.task, Path(a.work).resolve() / a.task
    if out.exists() or work.exists():
        raise FileExistsError('Use new per-task output/work directories; partial results are retained')
    processed.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True)
    first = load('official_clean_hdf5', source / converter_paths[0])
    mid = work / 'hdf5'
    first.data_transform(str(raw), 50, str(mid))
    old = (source / converter_paths[1]).read_text()
    replacements = [
        ('from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME', 'from lerobot.utils.constants import HF_LEROBOT_HOME'),
        ('from lerobot.common.datasets.lerobot_dataset import LeRobotDataset', 'from lerobot.datasets.lerobot_dataset import LeRobotDataset'),
        ('shutil.rmtree(HF_LEROBOT_HOME / repo_id)', "raise RuntimeError('Existing output must never be deleted')"),
        ('repo_id=repo_id,\n        fps=50,', 'repo_id=repo_id,\n        root=Path(os.environ["LINGBOT_CONVERT_ROOT"]) / repo_id,\n        fps=50,'),
        ('    dataset = create_empty_dataset(', '    hdf5_files.sort(key=lambda p: int(Path(p).parent.name.split("_")[-1]))\n    dataset = create_empty_dataset('),
        ('    # dataset.consolidate()', '    dataset.finalize()'),
    ]
    new = old
    for before, after in replacements:
        if before not in new:
            raise ValueError(f'Converter API adapter anchor missing: {before}')
        new = new.replace(before, after)
    adapter = work / 'converter_v042.py'
    adapter.write_text(new)
    (work / 'adapter.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
        fromfile='official_converter.py', tofile='converter_v042.py')))
    os.environ.update(LINGBOT_CONVERT_ROOT=str(processed), HF_HUB_OFFLINE='1', HF_LEROBOT_HOME=str(processed))
    second = load('official_clean_lerobot', adapter)
    second.HF_LEROBOT_HOME = processed
    np.random.seed(0)
    second.port_aloha(raw_dir=mid, repo_id=a.task, mode='video',
        dataset_config=second.DatasetConfig(image_writer_processes=0, image_writer_threads=2), push_to_hub=False)
    (out / 'conversion_provenance.json').write_text(json.dumps(dict(source_revision=REVISION,
        lerobot='v0.4.2', input_manifest_sha256=sha(manifest_path), episodes=50,
        sample_only=False, instruction_field='seen', seed=0,
        adapter_sha256=hashlib.sha256(new.encode()).hexdigest()), indent=2) + '\n')
    print('CONVERTED', a.task, 50)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('task', 'raw', 'processed', 'work', 'robotwin-conversion'):
        p.add_argument('--' + key, required=True)
    main(p.parse_args())
