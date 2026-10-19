import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from History.pipeline import Pipeline


class PipelineSafety(unittest.TestCase):
    def pipeline(self,root):
        config=dict(root='/newrun',repo='/immutable',source='/source',model_env='/env',
                    nodes=dict(history=dict(alias='history-node'),control=dict(alias='control-node')))
        return Pipeline(config,Path(root)/'status.json')

    def test_no_export_until_both_arms_finish(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root)
            with patch('History.pipeline.read',side_effect=[dict(status='complete'),dict(status='training')]):
                p.watch()
            self.assertEqual(p.s['stage'],'waiting_B')
            with patch('History.pipeline.read',side_effect=[dict(status='complete'),dict(status='complete')]):
                p.watch()
            self.assertEqual(p.s['stage'],'export')
            self.assertFalse(p.s['history_abandoned'])

    def test_recorded_failure_cannot_silently_resume(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.s['needs_diagnosis']='worker port failure';p.save()
            with self.assertRaisesRegex(RuntimeError,'module-specific repair'):self.pipeline(root)

    def test_drained_or_runtime_alarm_cohort_is_not_complete(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.s['jobs']['C']=dict(health='/health')
            health=dict(all_attempted=True,all_workers_terminal=True,
                        groups=dict(h=dict(runtime_alarm=True,worker_errors=[],drain_requested=True)))
            with patch('History.pipeline.read',return_value=health):
                with self.assertRaisesRegex(RuntimeError,'fresh group rerun'):p.finished('C')


if __name__=='__main__':unittest.main()
