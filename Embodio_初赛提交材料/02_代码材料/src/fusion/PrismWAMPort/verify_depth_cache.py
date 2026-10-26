"""Verify full raw-depth coverage, provenance, exact output hashes and values."""
import argparse
import json
import time
from pathlib import Path
import h5py
import torch
from s1_data import RELEASE, CAMERAS
from s1_logic import sha256


def verify(corpus, depth_root, release_manifest):
    root, depth = Path(corpus), Path(depth_root)
    release = json.loads(Path(release_manifest).read_text())
    assert release['revision'] == RELEASE and len(release['episodes']) == 2500
    expected = {(r['task'], r['episode']): r for r in release['episodes']}
    assert len(expected) == 2500 and len({k[0] for k in expected}) == 50
    actual = {}
    for receipt in depth.glob('*/episode*.json'):
        row = json.loads(receipt.read_text())
        key = row['task'], row['episode']
        assert key not in actual and key == (receipt.parent.name, int(receipt.stem.removeprefix('episode')))
        actual[key] = (receipt, row)
    assert actual.keys() == expected.keys(), 'Missing or extra episode receipts'
    assert {p.with_suffix('.json') for p in depth.glob('*/episode*.pt')} == {x[0] for x in actual.values()}
    recipe_hash = sha256(depth/'recipe.json')
    totals = dict(episodes=0, frames=0, views=0, bytes=0, tasks=50)
    start = time.monotonic()
    minimum, maximum = float('inf'), 0.
    clipping = {}
    for key, source_row in sorted(expected.items()):
        receipt, row = actual[key]
        source = root/'extracted'/key[0]/'aloha-agilex_clean_50/data'/f'episode{key[1]}.hdf5'
        output = receipt.with_suffix('.pt')
        assert row['source_sha256'] == source_row['sha256'] == sha256(source)
        assert row['recipe_sha256'] == recipe_hash and row['output_sha256'] == sha256(output)
        with h5py.File(source, 'r') as h:
            length = len(h['joint_action/vector'])
        data = torch.load(output, weights_only=True, map_location='cpu', mmap=True)
        assert data['source_sha256'] == row['source_sha256'] and data['recipe_sha256'] == recipe_hash
        assert data['units'] == 'meters' and data['target_kind'] == 'raw_rgb_teacher_metric_depth'
        assert data['calibration_accepted'] is False
        tensor = data['depth_m']
        assert data['frames'] == list(range(length))
        assert tensor.shape == (3, length, 240, 320) and tensor.dtype == torch.float16
        assert torch.isfinite(tensor).all() and (tensor > 0).all()
        assert row['frames'] == length and row['views'] == 3*length
        assert row['output_bytes'] == output.stat().st_size
        minimum = min(minimum, float(tensor.min())); maximum = max(maximum, float(tensor.max()))
        for ci, camera in enumerate(CAMERAS):
            counts = clipping.setdefault(key[0], {}).setdefault(camera, dict(pixels=0, above_1_5m=0))
            counts['pixels'] += tensor[ci].numel()
            counts['above_1_5m'] += int((tensor[ci] > 1.5).sum())
        totals['episodes'] += 1; totals['frames'] += length; totals['views'] += 3*length
        totals['bytes'] += row['output_bytes']
        if totals['episodes'] % 100 == 0:
            print(json.dumps(dict(verified=totals['episodes'], elapsed_s=time.monotonic()-start)), flush=True)
    assert totals['frames'] == 552287 and totals['views'] == 1656861
    by_camera = {}
    for camera in CAMERAS:
        counts = {k:sum(v[camera][k] for v in clipping.values()) for k in ('pixels','above_1_5m')}
        counts['fraction_above_1_5m'] = counts['above_1_5m']/counts['pixels']
        by_camera[camera] = counts
    for cameras in clipping.values():
        for counts in cameras.values(): counts['fraction_above_1_5m'] = counts['above_1_5m']/counts['pixels']
    return dict(status='PASS_FULL_RAW_DEPTH_CACHE', **totals, recipe_sha256=recipe_hash,
        release_manifest_sha256=sha256(release_manifest), elapsed_s=time.monotonic()-start,
        depth_min_max_m=[minimum, maximum], calibration_accepted=False,
        all_source_and_output_hashes_verified=True, all_depth_values_finite_positive=True,
        clipping_by_task_camera=clipping, clipping_by_camera=by_camera,
        clipping_note='Raw values are preserved; counts quantify saturation only if Star normalization clips at1.5m')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', required=True); p.add_argument('--depth-root', required=True)
    p.add_argument('--release-manifest', required=True); p.add_argument('--out', required=True)
    a = p.parse_args(); torch.set_num_threads(2)
    if Path(a.out).exists(): raise FileExistsError(a.out)
    result = verify(a.corpus, a.depth_root, a.release_manifest)
    with open(a.out, 'x') as f: json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)
