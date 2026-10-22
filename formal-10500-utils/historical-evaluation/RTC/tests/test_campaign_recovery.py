import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from RTC.fallback_campaign import run, stage, stopped


class RecoveryTests(unittest.TestCase):
    def test_closed_campaign_cannot_dispatch_even_without_other_inputs(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = root/'CAMPAIGN_CLOSED.json'
            record.write_text('{"reason":"user ended experiments"}')
            with patch('RTC.fallback_campaign.launch') as launch, patch('RTC.fallback_campaign.watch') as watch:
                run(SimpleNamespace(campaign=str(root)))
            launch.assert_not_called()
            watch.assert_not_called()
            self.assertEqual(record.read_text(), '{"reason":"user ended experiments"}')

    def test_retry_keeps_old_dispatch_and_original_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            old=root/'review'
            old.mkdir()
            marker=old/'dispatch.json'
            marker.write_text('{"original":true}')
            plan=root/'review-jobs.json'
            plan.write_text('[{"seed":42}]')
            with patch('RTC.fallback_campaign.launch') as launch, patch('RTC.fallback_campaign.watch',return_value={'action':'COMPLETE'}) as watch:
                stage(root,'review',plan,'nodes','code',attempt='fontfix1')
            launch.assert_called_once_with(plan,'nodes',root/'review-fontfix1','code')
            self.assertEqual(watch.call_args.args[:2],(plan,[root/'review-fontfix1']))
            self.assertEqual(marker.read_text(),'{"original":true}')
            self.assertEqual(plan.read_text(),'[{"seed":42}]')

    def test_existing_retry_is_not_dispatched_again(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            retry=root/'review-fontfix1'
            retry.mkdir()
            (retry/'dispatch.json').write_text('{}')
            with patch('RTC.fallback_campaign.launch') as launch, patch('RTC.fallback_campaign.watch'):
                stage(root,'review','plan','nodes','code',attempt='fontfix1')
            launch.assert_not_called()
            with self.assertRaises(ValueError):
                stage(root,'review','plan','nodes','code',attempt='../old')

    def test_repeat_stop_preserves_original_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            stopped(root,{'reason':'first'})
            original=(root/'campaign_stopped.json').read_bytes()
            stopped(root,{'reason':'second'})
            self.assertEqual((root/'campaign_stopped.json').read_bytes(),original)
            records=[json.loads(path.read_text()) for path in root.glob('campaign_stopped*.json')]
            self.assertEqual({row['reason'] for row in records},{'first','second'})


if __name__=='__main__':
    unittest.main()
