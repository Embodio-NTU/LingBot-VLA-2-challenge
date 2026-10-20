import json
from pathlib import Path
import tempfile
import unittest
from History.evaluation.reuse import select_sources


class FixedSourceSelection(unittest.TestCase):
    def test_reuse_successes_and_failures_but_fill_timeouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full={};prior={};fill={}
            for i,(status,success) in enumerate([('valid',1),('valid',0),('runtime_error',0)]):
                key=str(i);p=root/key;p.mkdir();(p/'result.json').write_text(json.dumps(dict(status=status,success=success)))
                job=dict(id=key,seed=i);full[key]=dict(job=job,episode='/full/'+key)
                prior[key]=dict(job=job,episode=str(p))
            fill['2']=dict(job=full['2']['job'],episode=str(root/'future'))
            selected=select_sources(full,prior,fill)
            self.assertEqual([selected[str(i)]['source'] for i in range(3)],['prior_valid','prior_valid','fixed_fill'])
            with self.assertRaisesRegex(ValueError,'every and only'):select_sources(full,prior,{})
            (root/'future').mkdir();(root/'future/result.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'before any fill'):select_sources(full,prior,fill)


if __name__=='__main__':unittest.main()
