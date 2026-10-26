#!/usr/bin/env python3
"""Verify raw clean depth, calibrate scales and build the training manifest."""
import argparse
import collections
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PORT = HERE/'PrismWAMPort'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'depth-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    out = a.output.expanduser().resolve()
    if out.is_relative_to(HERE.parents[2]):
        p.error('Generated data must be outside the submission')
    out.mkdir(parents=True, exist_ok=False)
    release = HERE.parents[1]/'assets/prism_fusion/clean_episodes.manifest.json'
    def run(name, *args):
        subprocess.run([sys.executable, '-B', str(PORT/name), *map(str, args)], check=True)
    run('verify_depth_cache.py', '--corpus', a.corpus, '--depth-root', a.depth_root,
        '--release-manifest', release, '--out', out/'raw_verified.json')
    run('calibrate_depth_sidecars.py', '--corpus', a.corpus, '--depth-root', a.depth_root,
        '--out-root', out/'scale', '--summary', out/'scale_summary.json')
    calibration = json.loads((out/'scale_summary.json').read_text())
    if calibration['errors'] or calibration['episodes'] != 2500:
        raise ValueError('Calibration is incomplete; outputs preserved')
    run('build_s1_manifest.py', '--corpus', a.corpus, '--depth-root', a.depth_root,
        '--release-manifest', release, '--approved-raw-recipe', a.depth_root/'recipe.json',
        '--depth-scale-root', out/'scale', '--out', out/'s1_manifest.json')
    sys.path.insert(0, str(PORT))
    from s1_logic import sha256
    from s1_data import CleanWindows
    counts = {}
    # Verify both splits, all raw/scale metadata, finite scales and source hashes.
    for split, expected in [('train', 2250), ('val', 250)]:
        data = CleanWindows(out/'s1_manifest.json', split, None,
                            decode=lambda *args: None, verify_hashes=True)
        counts[split] = len(data.records)
        if counts[split] != expected or len(data.scale) != expected:
            raise ValueError('Missing calibrated episodes or incorrect split')
        by_task = collections.Counter(r['task'] for r in data.records)
        if len(by_task) != 50 or set(by_task.values()) != {45 if split=='train' else 5}:
            raise ValueError('Each task must use disjoint 45/5 clean episodes')
        del data
    receipt = dict(status='PASS_FULL_CALIBRATED_CACHE', ground_truth_used=False,
                   calibration_method=calibration['method'], episodes=2500,
                   train_episodes=counts['train'], val_episodes=counts['val'],
                   manifest_sha256=sha256(out/'s1_manifest.json'),
                   recipe_sha256=sha256(a.depth_root/'recipe.json'),
                   scale_summary_sha256=sha256(out/'scale_summary.json'),
                   calibration_source_sha256=sha256(PORT/'s1_calibration.py'))
    with (out/'completion.json').open('x') as f:
        json.dump(receipt, f, indent=2)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
