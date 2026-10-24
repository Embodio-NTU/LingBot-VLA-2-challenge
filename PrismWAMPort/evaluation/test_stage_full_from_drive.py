import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from stage_full_from_drive import digest, stage


class StageTests(unittest.TestCase):
    def fixture(self, root, unsafe=False):
        source = root / 'drive'
        source.mkdir()
        weights = source / 'model.safetensors'
        weights.write_bytes(b'tiny transport fixture, not a model')
        wr = digest(weights)
        asset = b'{}'
        import hashlib
        manifest = json.dumps({'files': {'model.safetensors': wr, 'assets/config.json':
            {'bytes': len(asset), 'sha256': hashlib.sha256(asset).hexdigest()}}}).encode()
        mh = hashlib.sha256(manifest).hexdigest()
        members = {'manifest.json': manifest, 'COMPLETE.json': json.dumps({'manifest_sha256': mh}).encode(),
                   'assets/config.json': asset}
        if unsafe:
            members['../escape'] = b'forbidden'
        archive = source / 'companion_assets.tar.gz'
        with tarfile.open(archive, 'w:gz') as tf:
            for name, content in members.items():
                item = tarfile.TarInfo(name)
                item.size = len(content)
                tf.addfile(item, io.BytesIO(content))
        records = {'model.safetensors': wr, archive.name: digest(archive)}
        transfer = source / 'TRANSFER_MANIFEST.json'
        transfer.write_text(json.dumps({'format': 'lingbot_full_transport_v1',
            'package_manifest_sha256': mh, 'files': records}))
        records[transfer.name] = digest(transfer)
        (source / 'UPLOAD_COMPLETE.json').write_text(json.dumps({
            'status': 'PASS_REMOTE_SIZE_MD5_LOCAL_SHA256', 'package_manifest_sha256': mh, 'files': records}))
        return source, wr['sha256'], mh

    def test_complete_copy_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, wh, mh = self.fixture(root)
            out = root / 'local'
            result = stage(source, out, wh, mh)
            self.assertEqual(result['status'], 'PASS_CPU_STAGED_HASHES_NOT_MODEL_RELOAD')
            self.assertEqual((out / 'model.safetensors').read_bytes(), (source / 'model.safetensors').read_bytes())
            self.assertEqual({p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()},
                             {'model.safetensors', 'manifest.json', 'COMPLETE.json', 'assets/config.json'})
            with self.assertRaisesRegex(ValueError, 'Output already exists'):
                stage(source, out, wh, mh)

    def test_partial_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, wh, mh = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'Wrong weights identity'):
                stage(source, root / 'local', 'bad', mh)
            (source / 'UPLOAD_COMPLETE.json').unlink()
            with self.assertRaises(FileNotFoundError):
                stage(source, root / 'local', wh, mh)
            self.assertFalse((root / 'local').exists())

    def test_traversal_and_disk_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, wh, mh = self.fixture(root, unsafe=True)
            with self.assertRaisesRegex(ValueError, 'Unsafe package path'):
                stage(source, root / 'local', wh, mh)
            self.assertFalse((root / 'escape').exists())
            self.assertFalse((root / 'local').exists())
            with patch('stage_full_from_drive.shutil.disk_usage') as usage:
                usage.return_value.free = 0
                with self.assertRaisesRegex(ValueError, 'Insufficient local disk'):
                    stage(source, root / 'local2', wh, mh)

    def test_corrupt_payload_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, wh, mh = self.fixture(root)
            (source / 'model.safetensors').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'Weights copy mismatch'):
                stage(source, root / 'local', wh, mh)
            self.assertFalse((root / 'local').exists())


if __name__ == '__main__':
    unittest.main()
