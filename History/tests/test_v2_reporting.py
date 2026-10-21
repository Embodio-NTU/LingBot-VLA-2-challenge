import unittest

from History.report_v2_training import aggregate,low_residuals


class V2ReportingTests(unittest.TestCase):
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
