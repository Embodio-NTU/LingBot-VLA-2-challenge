import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from s1_split_upload import upload_directory


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.source=Path(self.temp.name)
        (self.source/'adapter.pt').write_bytes(b'test adapter')
        (self.source/'COMPLETE.json').write_bytes(b'completion')
        self.remote={};self.events=[];self.corrupt=False
    def tearDown(self):self.temp.cleanup()
    def call(self,*args):
        self.events.append(args[0])
        if args[0]=='mkdir':return ''
        if args[0]=='lsjson':return json.dumps([{'Name':n,'Size':len(v),'Hashes':{'md5':hashlib.md5(v).hexdigest()}} for n,v in self.remote.items()])
        if args[0]=='copy':
            self.remote['adapter.pt']=b'wrong' if self.corrupt else (self.source/'adapter.pt').read_bytes()
            self.assertNotIn('COMPLETE.json',self.remote)
        elif args[0]=='copyto':
            self.assertEqual(self.remote,{'adapter.pt':b'test adapter'})
            self.remote['COMPLETE.json']=Path(args[1]).read_bytes()
        else:raise AssertionError(args)
        return ''
    def test_marker_last_and_idempotent(self):
        first=upload_directory(self.source,'drive:test','COMPLETE.json',self.call)
        self.assertFalse(first['already_complete_verified']);self.events=[]
        second=upload_directory(self.source,'drive:test','COMPLETE.json',self.call)
        self.assertTrue(second['already_complete_verified'])
        self.assertNotIn('copy',self.events);self.assertNotIn('copyto',self.events)
    def test_bad_payload_never_publishes_marker(self):
        self.corrupt=True
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            upload_directory(self.source,'drive:test','COMPLETE.json',self.call)
        self.assertNotIn('COMPLETE.json',self.remote)
    def test_existing_mismatch_is_preserved(self):
        self.remote={'adapter.pt':b'foreign'}
        with self.assertRaisesRegex(ValueError,'differs'):
            upload_directory(self.source,'drive:test','COMPLETE.json',self.call)
        self.assertEqual(self.remote,{'adapter.pt':b'foreign'})
        self.assertNotIn('copy',self.events)


if __name__=='__main__':unittest.main()
