from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from History.quick_pipeline import QuickPipeline


class QuickPipelineTests(unittest.TestCase):
    def pipeline(self,directory):
        config=dict(root='/new',repo='/repo',source='/source',model_env='/env',stage_a_gate='/gate',
            original_weights='/original8k',nodes=dict(history=dict(alias='B6'),control=dict(alias='B7')))
        return QuickPipeline(config,Path(directory)/'state.json')

    def test_missing_a_gate_never_starts_training(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline=self.pipeline(directory)
            with patch('History.quick_pipeline.read',return_value=None),patch.object(pipeline,'start_training') as training:
                pipeline.advance();training.assert_not_called()
            self.assertEqual(pipeline.s['stage'],'waiting_A')

    def test_missing_c_seed_cannot_skip_to_d(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline=self.pipeline(directory);pipeline.s['stage']='C9'
            with patch.object(pipeline,'shared',return_value=None),patch.object(pipeline,'cohort') as cohort:
                pipeline.advance();cohort.assert_not_called()
            self.assertEqual(pipeline.s['stage'],'C9')

    def test_no_signal_finishes_at9k(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline=self.pipeline(directory);pipeline.s['stage']='quick_decision';pipeline.c['sidecars']='/sidecars'
            pipeline.s['jobs']={name:dict(root='/'+name) for name in ('C9','dependency9','baseline9')}
            pipeline.s['jobs']['train9000_history']=dict(status_file='/history_status')
            report=dict(decision=dict(extend_to_12000=False),k_selection=dict(k=35),dependency=dict(warning=True))
            with patch.object(pipeline,'result_job',return_value=report),patch.object(pipeline,'reserve_extension') as reserve:
                pipeline.advance();reserve.assert_not_called()
            self.assertEqual(pipeline.s['stage'],'quick_complete')

    def test_extension_requires_actual_positive_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline=self.pipeline(directory)
            with self.assertRaisesRegex(RuntimeError,'positive signal'):pipeline.reserve_extension()
            self.assertEqual(pipeline.model('baseline')['label'],'baseline8k')


if __name__=='__main__':unittest.main()
