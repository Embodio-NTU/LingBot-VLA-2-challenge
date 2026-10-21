import unittest

from History.quick_report import clustered_mean,continuation_decision,probe_analysis


class QuickReportTests(unittest.TestCase):
    def selection(self,clean=True,gain=0):
        return dict(k=35,results={candidate:dict(clean_gate=clean,clean=dict(n=120,delta=0),
            randomized=dict(n=120,delta=gain)) for candidate in (20,35)})

    def test_clean_failure_blocks_every_continuation_signal(self):
        result=continuation_decision(self.selection(False,.1),dict(signal=True),dict(randomized=dict(signal=True)))
        self.assertFalse(result['extend_to_12000'])

    def test_exact_threshold_and_no_signal_stop(self):
        self.assertFalse(continuation_decision(self.selection(),dict(signal=False),{})['extend_to_12000'])
        self.assertTrue(continuation_decision(self.selection(gain=.03),dict(signal=False),{})['extend_to_12000'])
        self.assertTrue(continuation_decision(self.selection(),dict(signal=True),{})['extend_to_12000'])
        self.assertTrue(continuation_decision(self.selection(),dict(signal=False),dict(clean=dict(signal=True)))['extend_to_12000'])

    def test_probe_requires_both_conditions_growth_and_unchanged_noise(self):
        rows=[]
        for step in (8500,9000):
            for rank in range(8):
                for condition in ('normal','off','other_episode','oscillation'):
                    rows.append(dict(step=step,cohort='ambiguous',condition=condition,rank=rank,
                        manifest_sha256='manifest',noise_sha256=f'noise{rank}',time_sha256=f'time{rank}',
                        samples=[dict(task='lift_pot',episode=rank,step=index) for index in range(12)],
                        action_losses=[1+(0 if condition=='normal' else (step-8000)/1000)]*12))
        self.assertTrue(probe_analysis(rows)['signal'])
        rows[-1]['noise_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'noise/time'):probe_analysis(rows)

    def test_cluster_bootstrap_retains_multiple_frames_per_episode(self):
        result=clustered_mean([1,1,3],[('a',0),('a',0),('a',1)])
        self.assertEqual(result['clusters'],2)
        self.assertAlmostEqual(result['mean'],5/3)
        self.assertEqual(result['ci'],[1.,3.])


if __name__=='__main__':unittest.main()
