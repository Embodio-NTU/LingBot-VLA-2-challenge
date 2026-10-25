import json
from pathlib import Path
import tempfile
import unittest

from segment_eval_kit import FORMAT, command, digest


class EvalKitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.kit = self.root / 'kit'; self.kit.mkdir()
        self.compact = self.root / 'compact'; self.compact.mkdir()
        self.base = self.root / 'base'; self.base.mkdir()
        for p in (self.compact, self.base): (p / 'manifest.json').write_text('{}')
        (self.kit / 'full_policy.py').write_text('# local code\n')
        self.m = dict(format=FORMAT, run_id='run', step=30,
            checkpoint_manifest_sha256=digest(self.compact / 'manifest.json'),
            frozen_base_manifest_sha256=digest(self.base / 'manifest.json'),
            files={'full_policy.py': dict(bytes=(self.kit / 'full_policy.py').stat().st_size,
                                         sha256=digest(self.kit / 'full_policy.py'))})
        (self.kit / 'kit.json').write_text(json.dumps(self.m))
        (self.kit / 'COMPLETE.json').write_text(json.dumps(dict(manifest_sha256=digest(self.kit / 'kit.json'))))

    def test_cpu_command_reuses_loader(self):
        cmd = command(self.kit, 'cpu-load', self.compact, self.base, ['--report', 'elsewhere.json'])
        self.assertIn(str(self.kit / 'full_policy.py'), cmd)
        self.assertEqual(cmd[-2:], ['--report', 'elsewhere.json'])
        self.assertIn('--expected-run-id', cmd)
        self.assertNotIn('--depth-mode', cmd)

    def test_service_pins_gt_and_identity(self):
        cmd = command(self.kit, 'serve', self.compact, self.base, ['--max-chunks', '1'])
        self.assertIn(str(self.kit / 'serve_full_policy.py'), cmd)
        self.assertEqual(cmd[cmd.index('--depth-mode') + 1], 'gt')
        for extra in (['--expected-step=500'], ['--frozen-base', 'other'], ['--depth-mode', 'predicted-calibrated']):
            with self.assertRaisesRegex(ValueError, 'override'): command(self.kit, 'serve', self.compact, self.base, extra)

    def test_wrong_cached_base_or_compact_rejected(self):
        for root in (self.base, self.compact):
            p = root / 'manifest.json'; p.write_text('{"wrong":true}')
            with self.assertRaisesRegex(ValueError, 'checkpoint/cache'): command(self.kit, 'cpu-load', self.compact, self.base, [])
            p.write_text('{}')

    def test_modified_code_or_extra_file_rejected(self):
        (self.kit / 'extra.py').write_text('')
        with self.assertRaisesRegex(ValueError, 'inventory'): command(self.kit, 'cpu-load', self.compact, self.base, [])
        (self.kit / 'extra.py').unlink()
        (self.kit / 'full_policy.py').write_text('# changed code')
        with self.assertRaisesRegex(ValueError, 'Changed kit'): command(self.kit, 'cpu-load', self.compact, self.base, [])

    def test_incomplete_marker_rejected(self):
        (self.kit / 'COMPLETE.json').write_text('{"manifest_sha256":"wrong"}')
        with self.assertRaisesRegex(ValueError, 'Incomplete'): command(self.kit, 'cpu-load', self.compact, self.base, [])


if __name__ == '__main__': unittest.main()
