import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import continue_ungated as continuation


class ContinueUngatedTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.control = self.root / 'control'
        self.control.mkdir()
        self.plan = dict(root=str(self.root), evaluation_policy='asynchronous_no_gate', arms={
            'history': dict(resume_step=11500, checkpoint=str(self.root / 'global_step_11500'), scale=1.,
                            stages=[dict(stop_step=step, attempt=f'step{step}-retry0') for step in (12500, 13500)])})
        (self.control / 'plan.json').write_text(json.dumps(self.plan))

    def test_continues_without_reading_any_evaluation_gate(self):
        launched = []

        def train(args):
            launched.append(args)
            run = self.root / args.attempt / args.arm
            run.parent.mkdir()
            record = dict(arm=args.arm, run=str(run), resume_step=args.resume_step,
                          stop_step=args.stop_step, checkpoint=args.checkpoint, scale=args.scale,
                          unit='test-unit', log=str(run.with_suffix('.log')))
            run.with_suffix('.launch.json').write_text(json.dumps(record))

        def saved(record):
            return str(Path(record['run']) / 'output/checkpoints' / f"global_step_{record['stop_step']}")

        with patch.object(continuation, 'train', side_effect=train), \
                patch.object(continuation, 'validate_checkpoint'), \
                patch.object(continuation, 'wait_training', side_effect=saved), \
                patch('History.paired10500.runner.wait_json', side_effect=AssertionError('evaluation must not block')):
            continuation.run_worker(self.control, 'history')
            continuation.run_worker(self.control, 'history')
        self.assertEqual([args.resume_step for args in launched], [11500, 12500])
        self.assertEqual([args.stop_step for args in launched], [12500, 13500])
        self.assertEqual(launched[1].checkpoint,
                         str(self.root / 'step12500-retry0/history/output/checkpoints/global_step_12500'))
        self.assertTrue((self.control / 'milestones/13500/history.json').is_file())

    def test_rejects_unapproved_policy_and_skipped_milestone(self):
        for change in ('policy', 'step'):
            with self.subTest(change=change):
                plan = json.loads(json.dumps(self.plan))
                if change == 'policy':
                    plan['evaluation_policy'] = 'wait_for_gate'
                else:
                    plan['arms']['history']['stages'][0]['stop_step'] = 13500
                (self.control / 'plan.json').write_text(json.dumps(plan))
                with self.assertRaises(ValueError):
                    continuation.read_plan(self.control, 'history')

    def test_failed_training_cannot_release_a_checkpoint(self):
        record = dict(run=str(self.root / 'run'), unit='failed', stop_step=12500)
        with patch.object(continuation, 'service_state', return_value=dict(
                ActiveState='failed', ExecMainStatus='1', Result='exit-code')), \
                patch.object(continuation, 'validate_checkpoint') as validate:
            with self.assertRaises(RuntimeError):
                continuation.wait_training(record)
            validate.assert_not_called()

    def test_missing_save_evidence_cannot_release_a_checkpoint(self):
        log = self.root / 'train.log'
        log.write_text('training stopped')
        record = dict(run=str(self.root / 'run'), unit='done', stop_step=12500, log=str(log))
        with patch.object(continuation, 'service_state', return_value=dict(
                ActiveState='inactive', ExecMainStatus='0', Result='success')), \
                patch.object(continuation, 'validate_checkpoint'):
            with self.assertRaisesRegex(ValueError, 'successful-save evidence'):
                continuation.wait_training(record)


if __name__ == '__main__':
    unittest.main()
