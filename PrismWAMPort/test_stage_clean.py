import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from stage_clean import stage


class ArchiveTests(unittest.TestCase):
    def fixture(self,root,name,content,symlink=False):
        path=root/'dataset/task/aloha-agilex_clean_50.zip';path.parent.mkdir(parents=True)
        with zipfile.ZipFile(path,'w') as z:
            entry=zipfile.ZipInfo(name)
            if symlink:entry.create_system=3;entry.external_attr=(0o120777<<16)
            z.writestr(entry,content)
        item={'task':'task','path':str(path.relative_to(root)),'size':path.stat().st_size,
              'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        return item

    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);item=self.fixture(root,'../escape','unsafe')
            with self.assertRaises(ValueError):stage(item,{},root)
            self.assertFalse((root/'extracted/escape').exists())

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);item=self.fixture(root,'data/link','/outside',True)
            with self.assertRaises(ValueError):stage(item,{},root)

    def test_reuse_and_conflict_preserve(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);item=self.fixture(root,'data/episode0.hdf5','original')
            first=stage(item,{},root);second=stage(item,{},root)
            self.assertEqual(first['members'],second['members']);self.assertEqual(second['downloaded_bytes_this_run'],0)
            file=root/'extracted/task/data/episode0.hdf5';file.write_text('user changed')
            with self.assertRaises(ValueError):stage(item,{},root)
            self.assertEqual(file.read_text(),'user changed')


if __name__=='__main__':unittest.main()
