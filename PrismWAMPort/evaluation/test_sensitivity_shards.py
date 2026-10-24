"""CPU rejection tests for disjoint raw-fixture merge and global seam barrier."""
import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest

import test_action_sensitivity as examples
from run_action_sensitivity import BASE, RUN, WEIGHTS, digest, identity_barrier
from run_sensitivity_shards import merge


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.example = examples.SensitivityTests()
        self.example.setUp()
        self.addCleanup(self.example.doCleanups)
        self.root = self.example.root
        self.measurements = self.example.manifest()
        self.fixture_path = self.root / 'fixtures.json'
        self.fixture_path.write_text(json.dumps(dict(fixtures=[dict(id=f['id'], sha256=f['input_sha256']) for f in self.measurements['fixtures']])))
        self.measurements['identity'].update(run_id=RUN, step=600, checkpoint_weights_sha256=WEIGHTS,
                                            frozen_base_manifest_sha256=BASE)
        self.measurements.update(layout={'patch': [0, 198]}, code_sha256={},
            fixture_manifest_sha256=digest(self.fixture_path), depth_mode='cached_calibrated_fixture',
            effective_gates={'max_abs': .001}, global_identity_cases_passed=40,
            load_seconds=1, total_seconds=2)
        for i in range(8):
            folder = self.root / f'shard_{i:02d}'
            folder.mkdir()
            for name in ('base.npy', 'repeat.npy', 'probe.npy', 'probe2.npy'):
                shutil.copyfile(self.root / name, folder / name)
            report = copy.deepcopy(self.measurements)
            report.update(shard_index=i, shard_count=8, fixture_indices=list(range(20))[i::8],
                          fixtures=report['fixtures'][i::8], status='SHARD_COMPLETE',
                          completed_forwards=24 * len(list(range(20))[i::8]), hardware={'gpu_uuid': f'GPU-{i}'})
            (folder / 'measurements.json').write_text(json.dumps(report))

    def test_merge_all_raw_fixtures(self):
        result = merge(self.root, self.fixture_path)
        self.assertEqual(len(result['per_fixture']), 220)
        self.assertAlmostEqual(result['summary'][1]['xjitter_ratio_of_aggregates'], 2)
        self.assertEqual(json.loads((self.root / 'COMPLETE.json').read_text())['forwards'], 480)

    def test_reject_wrong_run_layout_coverage_and_failed_shard(self):
        path = self.root / 'shard_01/measurements.json'
        original = json.loads(path.read_text())
        for mutate in (
            lambda r: r['identity'].update(step=100),
            lambda r: r.update(layout={'patch': [0, 192]}),
            lambda r: r['fixtures'][0].update(id='0'),
            lambda r: r.update(status='FAILED_NO_RETRY'),
            lambda r: r.update(global_identity_cases_passed=39),
        ):
            report = copy.deepcopy(original)
            mutate(report)
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                merge(self.root, self.fixture_path)

    def test_global_barrier_requires_all_forty_matched_cases(self):
        fixture_ids = [str(i) for i in range(20)]
        for i in range(8):
            folder = self.root / f'shard_{i:02d}'
            report = json.loads((folder / 'measurements.json').read_text())
            ready = {k: report[k] for k in ('identity', 'layout', 'code_sha256', 'fixture_manifest_sha256')}
            ready.update(shard_index=i, shard_count=8, fixture_ids=fixture_ids[i::8], identity_cases=2 * len(fixture_ids[i::8]))
            (folder / 'identity_ready.json').write_text(json.dumps(ready))
        report = json.loads((self.root / 'shard_00/measurements.json').read_text())
        args = SimpleNamespace(shard_index=0, shard_count=8, out=self.root / 'shard_00', barrier_root=self.root)
        identity_barrier(args, report, fixture_ids)
        self.assertEqual(report['global_identity_cases_passed'], 40)
        path = self.root / 'shard_07/identity_ready.json'
        bad = json.loads(path.read_text())
        bad['identity_cases'] -= 1
        path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            identity_barrier(args, report, fixture_ids)


if __name__ == '__main__':
    unittest.main()
