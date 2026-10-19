import unittest

from RTC.statistics import balanced_ci, clean_gate, exact_mcnemar, paired_summary, success_summary


def row(seed, success, task='one', ckpt='8k', status='valid'):
    return dict(checkpoint=ckpt, task=task, setting='clean', seed=seed,
                success=success, status=status, case_sha256=f'{task}-{seed}')


class StatisticsTests(unittest.TestCase):
    def test_known_discordance_and_no_discordance(self):
        self.assertEqual(exact_mcnemar(0,0),1)
        self.assertEqual(exact_mcnemar(6,0),.03125)
        a=[row(i,1) for i in range(6)];b=[row(i,0) for i in range(6)]
        r=paired_summary(a,b)
        self.assertEqual(r['ci95'],[1.,1.])
        self.assertEqual(r['mcnemar_p'],.03125)

    def test_task_equal_weight_and_cross_checkpoint_clusters(self):
        r=balanced_ci({'one':{i:[1.,1.] for i in range(3)},'two':{0:[0.,0.]}})
        self.assertEqual(r['estimate'],.5)
        self.assertEqual(r['scene_clusters'],4)
        self.assertEqual(r['ci95'],[.5,.5])

    def test_missing_runtime_and_duplicate_never_substituted(self):
        a=[row(0,1),row(1,0,status='runtime_error'),row(2,1)]
        b=[row(0,0),row(1,1)]
        r=paired_summary(a,b)
        self.assertEqual(r['pairs'],1)
        self.assertEqual(r['excluded_pairs'],2)
        self.assertEqual(success_summary(a)['counts']['runtime_error'],1)
        with self.assertRaises(ValueError): paired_summary([a[0],a[0]],b)
        other=dict(b[0],case_sha256='changed')
        with self.assertRaises(ValueError): paired_summary(a,[other])

    def test_clean_gate_and_null_not_noninferiority(self):
        self.assertTrue(clean_gate(dict(estimate=-.05,ci95=[-.2,0.])))
        self.assertFalse(clean_gate(dict(estimate=-.051,ci95=[-.2,.1])))
        self.assertFalse(clean_gate(dict(estimate=-.01,ci95=[-.02,-.001])))
        self.assertFalse(clean_gate(dict(estimate=None,ci95=None)))


if __name__ == '__main__': unittest.main()
