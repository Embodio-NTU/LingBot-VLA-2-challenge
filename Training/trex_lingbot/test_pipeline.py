import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import shutil
import subprocess
import unittest
from unittest import mock
import numpy as np
from . import archive, convert_trex_json_to_lerobot as converter, prepare


class SourceSplitTests(unittest.TestCase):
    def row(self, source, episode, action=1., pad=False):
        return dict(source_episode_id=source, episode_id=episode, state=[0.] * 31,
                    action=np.full((16, 31), action).tolist(), action_is_pad=[pad] * 16)

    def test_source_fragments_never_cross_split(self):
        rows = [self.row(1, 0), self.row(2, 1), self.row(1, 2)]
        train, val = converter._split_rows(rows, [2])
        self.assertEqual([r['episode_id'] for r in train], [0, 2])
        self.assertEqual([r['episode_id'] for r in val], [1])
        with self.assertRaises(ValueError):
            converter._split_rows(rows, [99])

    def test_padding_and_validation_do_not_change_training_statistics(self):
        train = [self.row(1, 0, 2.), self.row(1, 0, 999., pad=True)]
        stats = converter._stats(train)
        self.assertEqual(stats['valid_action_count'], 16)
        self.assertEqual(stats['norm_stats']['action.arm.position']['mean'], [2.] * 9)
        bad = self.row(1, 0, float('nan'))
        with self.assertRaises(ValueError):
            converter._stats([bad])

    def test_no_zero_valid_actions(self):
        with self.assertRaises(ValueError):
            converter._stats([self.row(1, 0, pad=True)])


class ArchiveTests(unittest.TestCase):
    def fixture(self, root, unsafe=False):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode='w') as tar:
            info = tarfile.TarInfo('../outside' if unsafe else 'trainer/test.txt')
            info.size = 5
            tar.addfile(info, io.BytesIO(b'hello'))
        payload = data.getvalue()
        chunk_size = 1024
        chunks = root / 'chunks'
        chunks.mkdir()
        for i, offset in enumerate(range(0, len(payload), chunk_size)):
            (chunks / f'chunk_{i:04d}.bin').write_bytes(payload[offset:offset + chunk_size])
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps(dict(chunk_count=(len(payload) + chunk_size - 1) // chunk_size,
            chunk_bytes=chunk_size, size=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
            md5=hashlib.md5(payload).hexdigest())))
        return chunks, manifest

    def test_verify_stream_extract_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks, manifest = self.fixture(root)
            with mock.patch.object(archive, 'MANIFEST', manifest):
                archive.extract(chunks, root / 'output')
                self.assertEqual((root / 'output/trainer/test.txt').read_text(), 'hello')
                with self.assertRaises(FileExistsError):
                    archive.extract(chunks, root / 'output')
                (chunks / 'chunk_0000.bin').write_bytes(b'x' * 1024)
                with self.assertRaises(ValueError):
                    archive.extract(chunks, root / 'corrupt')
                self.assertFalse((root / 'corrupt').exists())

    def test_tar_cannot_escape_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks, manifest = self.fixture(root, unsafe=True)
            with mock.patch.object(archive, 'MANIFEST', manifest), self.assertRaises(tarfile.TarError):
                archive.extract(chunks, root / 'output')
            self.assertFalse((root / 'outside').exists())


class PrepareGuards(unittest.TestCase):
    def test_source_and_checkpoint_patches_apply_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            for rel in ['lingbotvla/data/vla_data/base_dataset.py', 'lingbotvla/checkpoint/checkpointer.py']:
                target = source / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(prepare.REPO / 'Competition/Code/lingbot-vla-v2' / rel, target)
            for patch in [prepare.HERE / 'loader.patch', prepare.REPO / 'Training/checkpoint.patch']:
                subprocess.run(['patch', '--batch', '-p1', '-i', str(patch)], cwd=source, check=True, capture_output=True)
            for path in source.rglob('*.py'):
                compile(path.read_text(), str(path), 'exec')

    def test_existing_run_refused_before_loading_assets(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                prepare.prepare(Namespace(run_dir=tmp))


if __name__ == '__main__':
    unittest.main()
