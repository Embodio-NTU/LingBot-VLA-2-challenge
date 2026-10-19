import json
from pathlib import Path
import tempfile
import unittest

from RTC.stages import cells, jobs, sha


class StageTests(unittest.TestCase):
    def test_registered_group_counts_and_short_k(self):
        a=cells('A')
        self.assertEqual(len(a)*6*2*20,2160)
        self.assertEqual([x['condition'] for x in a if x['k']==10],['rtc'])
        self.assertEqual(len(cells('B',selected=a[-1])),6)
        self.assertLessEqual(max(x['beta'] for x in cells('B',beta=10,selected=a[-1])),10)
        self.assertEqual({x['condition'] for x in cells('A',rtc=False)},{'original','combined'})

    def test_seed_hash_prefix_and_duplicate_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=root/'valid_seeds.json'
            manifest.write_text(json.dumps(dict(seeds={s:{'task':[3,7,11]} for s in ('clean','randomized')})))
            for s in ('clean','randomized'):
                p=root/'cases'/s/'task';p.mkdir(parents=True)
                for i in (3,7,11):(p/f'{i:03d}.json').write_text('{"status":"valid"}')
            group=cells('A',rtc=False)[:1]
            result=jobs(root,sha(manifest),group,stage='A',tasks=['task'],count=2)
            self.assertEqual({r['seed'] for r in result},{3,7})
            self.assertTrue(all(r['episode_index']==(0 if r['seed']==3 else 1) for r in result))
            self.assertEqual(result,jobs(root,sha(manifest),group,stage='A',tasks=['task'],count=2))
            with self.assertRaises(ValueError):jobs(root,'bad',group,stage='A',tasks=['task'],count=2)
            with self.assertRaises(ValueError):jobs(root,sha(manifest),group*2,stage='A',tasks=['task'],count=2)
            with self.assertRaises(ValueError):jobs(root,sha(manifest),group,stage='A',tasks=['task'],count=4)


if __name__=='__main__':unittest.main()
