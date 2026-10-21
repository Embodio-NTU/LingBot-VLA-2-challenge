from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from History.probe_watchdog import effective_checkpoints
from History.quick_pipeline import QuickPipeline
from History.quick_report import attach_offline_probes, available_probe_analysis, continuation_decision


class OfflineProbeSchedulingTests(unittest.TestCase):
    def test_checkpoint_requires_post_barrier_saved_log_and_all_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'run/output/checkpoints/global_step_8500'
            for part in ('model', 'optimizer', 'extra_state'):
                (checkpoint / part).mkdir(parents=True)
            for part in ('model', 'optimizer'):
                (checkpoint / part / '.metadata').touch()
            for rank in range(7):
                (checkpoint / 'extra_state' / f'rank{rank}.pt').touch()
            log = root / 'train.log'
            log.write_text(f'Distributed checkpoint saved at {checkpoint} successfully!')
            status = dict(attempts=[dict(run=str(root / 'run'), log=str(log), resume_step=8050)])
            self.assertEqual(effective_checkpoints(status), {})
            (checkpoint / 'extra_state/rank7.pt').touch()
            self.assertEqual(effective_checkpoints(status), {8500: str(checkpoint)})
            log.write_text('Checkpoint is still being written')
            self.assertEqual(effective_checkpoints(status), {})

    def test_probe_service_failure_does_not_prevent_training_start(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(root='/new', repo='/repo', source='/source', model_env='/env', stage_a_gate='/gate',
                          not_before='2000-01-01T00:00:00+00:00',
                          nodes=dict(history=dict(alias='B6'), control=dict(alias='B7')),
                          probe_service=dict(node='B8', config='/probe.json', output='/probe_output'))
            pipeline = QuickPipeline(config, Path(directory) / 'state.json')
            pipeline.s['stage'] = 'start_B9'
            with (patch('History.quick_pipeline.launch', side_effect=RuntimeError('Probe worker unavailable')),
                  patch.object(pipeline, 'start_training', return_value=True) as training):
                pipeline.advance()
            training.assert_called_once()
            self.assertEqual(pipeline.s['stage'], 'B9')
            self.assertIn('Probe worker unavailable', pipeline.s['probe_service_failed'])

    def test_missing_or_failed_probe_is_unavailable_not_a_positive_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            status = attach_offline_probes(dict(attempts=[]), Path(directory) / 'missing.json', 'history')
            result = available_probe_analysis(status)
            self.assertFalse(result['available'])
            self.assertFalse(result['signal'])
            self.assertTrue(result['offline_errors'])
            selection = dict(k=35, results={35: dict(clean_gate=True, clean=dict(n=120, delta=0),
                                                    randomized=dict(n=120, delta=.04))})
            self.assertTrue(continuation_decision(selection, result, {})['extend_to_12000'])
            selection['results'][35]['randomized']['delta'] = 0
            self.assertFalse(continuation_decision(selection, result, {})['extend_to_12000'])


if __name__ == '__main__':
    unittest.main()
