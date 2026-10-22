import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from RTC.gate_report import summarize


class GateReportTests(unittest.TestCase):
    def fixture(self, root):
        pair = dict(episode_id='e', task='task', setting='clean', seed=0, executed=35)
        f=root/'fixtures.json'; f.write_text(json.dumps(dict(pairs=[pair])))
        shard=root/'shard';shard.mkdir()
        complete=dict(fixture_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                      shard=0,shards=1,pairs=1,beta=5)
        (shard/'complete.json').write_text(json.dumps(complete))
        metrics=('weighted_mse','unweighted_mse','boundary_rmse','arm_mse','gripper_mse',
                 'physical_arm_boundary_rmse','physical_gripper_boundary_rmse')
        row=dict(pair,pair_index=0,beta=5,metrics={
            k:{m:v for m in metrics} for k,v in [('original',1),('grad_zero',1),('rtc',.1)]})
        (shard/'pairs.jsonl').write_text(json.dumps(row)+'\n')
        steps=[dict(pair_index=0,kind=k,steps=[dict(step=i,ratio=.2,finite={
               'v':dict(nan=0,posinf=0,neginf=0)}) for i in range(10)])
               for k in ('original','grad_zero','rtc')]
        (shard/'steps.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in steps))
        return f,shard,row,steps

    def test_gate_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); f,s,row,steps=self.fixture(root)
            summarize(f,[s],root/'report')
            report=json.loads((root/'report/report.json').read_text())
            self.assertEqual(report['decision'],'PASS_DIRECT')
            self.assertAlmostEqual(report['comparisons']['grad_zero']['weighted_mse']['reduction'],.9)
            for changed in (steps[:-1],steps+steps[:1],
                            [dict(steps[0],steps=steps[0]['steps'][:-1])]+steps[1:]):
                (s/'steps.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in changed))
                with self.assertRaises(ValueError):summarize(f,[s],root/'rejected')

    def test_mixed_beta_and_shards_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); f,s,row,steps=self.fixture(root)
            row['beta']=10;(s/'pairs.jsonl').write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):summarize(f,[s],root/'rejected')
            row['beta']=5;(s/'pairs.jsonl').write_text(json.dumps(row)+'\n')
            complete=json.loads((s/'complete.json').read_text());complete['shards']=2
            (s/'complete.json').write_text(json.dumps(complete))
            with self.assertRaises(ValueError):summarize(f,[s],root/'rejected')


if __name__=='__main__':unittest.main()
