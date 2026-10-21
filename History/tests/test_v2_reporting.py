import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from History.report_v2_training import aggregate,low_residuals,write


class V2ReportingTests(unittest.TestCase):
    def test_missing_final_probe_is_reported_without_losing_earlier_result(self):
        import matplotlib
        matplotlib.use('Agg')
        rows=[dict(step=8500,cohort='uniform',rank=rank,action_losses=[.02]*16) for rank in range(8)]
        state=dict(attempts=[],offline_probe_index=dict(runs=[dict(status='failed',step=9000)]))
        with tempfile.TemporaryDirectory() as directory,patch('History.report_v2_training.probe_rows',return_value=rows):
            report=write(Path(directory),dict(history=state),dict(history={8500:{},9000:{}}))
        self.assertEqual(report['uniform_probes']['history'][0]['step'],8500)
        self.assertIn('9000',report['probe_errors']['history']['error'])
        self.assertEqual(report['offline_probe_runs']['history'][0]['status'],'failed')

    def test_active_metrics_weight_samples_and_exclude_empty_microbatches(self):
        micro=[]
        for active_fraction,ratio in ((.25,1.),(.75,3.),(0.,0.)):
            values={'history/active_fraction':active_fraction,'history/residual_ratio_active_mean':ratio,
                'history/bf16_unchanged_active_fraction':ratio/4}
            for injection in ('state','action'):
                values.update({f'history/{injection}_active_fraction':active_fraction,
                    f'history/{injection}_residual_ratio_active_mean':ratio,
                    f'history/{injection}_bf16_unchanged_active_fraction':ratio/4})
            micro.append(dict(augmentation={},**values))
        row=dict(step=8300,updates=300,gates=dict(state=.05,action=.05),micro_batches=micro)
        result=aggregate([row])
        for prefix in ('history/','history/state_','history/action_'):
            self.assertAlmostEqual(result[prefix+'residual_ratio_active_mean'],2.5)
            self.assertAlmostEqual(result[prefix+'bf16_unchanged_active_fraction'],.625)
            self.assertAlmostEqual(result[prefix+'active_fraction'],1/3)

    def test_low_action_ratio_is_flagged_even_when_state_is_large(self):
        row=dict(step=8300,updates=300,**{'history/state_residual_ratio_mean':.07,'history/action_residual_ratio_mean':.001})
        self.assertEqual(low_residuals([row],'history'),[dict(arm='history',step=8300,injection='action',ratio=.001)])
        row['updates']=299
        self.assertEqual(low_residuals([row],'history'),[])

    def test_trigger_rates_use_actual_candidates_and_slots(self):
        rows=[]
        for rank in range(8):
            augmentation=dict(eligible_samples=10,whole_dropout_samples=2,batch_samples=16,candidates=8,
                scale_triggered=4,valid_slots_before_drop=40,dropped_slots=6,oscillation_requested=3,
                oscillation_applied=2,pause_requested=2,pause_applied=1,valid_frame_histogram=[0,0,2,3,3,0,0,0,0,0,0])
            rows.append(dict(step=8300,updates=300,gates=dict(state=.06,action=.08),
                micro_batches=[dict(augmentation=augmentation,**{'history/state_residual_ratio_mean':.01})]))
        result=aggregate(rows)
        self.assertEqual(result['augmentation_totals']['candidates'],64)
        self.assertAlmostEqual(result['augmentation_rates']['whole_dropout'],.2)
        self.assertAlmostEqual(result['augmentation_rates']['frame_drop'],.15)
        self.assertAlmostEqual(result['augmentation_rates']['pause_applied'],.125)
        self.assertEqual(sum(result['valid_frame_histogram']),64)
        self.assertAlmostEqual(result['history/state_residual_ratio_mean'],.01)


if __name__=='__main__':unittest.main()
