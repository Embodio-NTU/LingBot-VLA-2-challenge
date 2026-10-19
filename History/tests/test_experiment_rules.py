import unittest
from History.evaluation.statistics import paired,clean_gate,dependency_warning
from History.train_watchdog import divergent


def rows(values):
    return [dict(task='click_bell',seed=i,status='valid',success=v,case_sha256=str(i),
                 seed_manifest_sha256='fixed',precision='bf16',moe_backend='same',H=50,flow_steps=10,policy_seed=0)
            for i,v in enumerate(values)]


class ExperimentRules(unittest.TestCase):
    def test_paired_not_independent_and_separate_clean_gate(self):
        a=rows([1]*15+[0]*5);b=rows([1]*10+[0]*10)
        d=paired(a,b)
        self.assertAlmostEqual(d['delta'],.25);self.assertEqual(d['wins'],5);self.assertEqual(d['losses'],0)
        self.assertAlmostEqual(d['mcnemar_exact_p'],.0625)
        self.assertTrue(clean_gate(dict(n=120,delta=-.05,delta_ci=[-.11,.01])))
        self.assertFalse(clean_gate(dict(n=120,delta=-.06,delta_ci=[-.12,.01])))
        self.assertFalse(clean_gate(dict(n=120,delta=-.02,delta_ci=[-.04,-.001])))
        b[0]['case_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'Unpaired'):paired(a,b)

    def test_dependency_uses_control_and_preregistered_boundary(self):
        self.assertTrue(dependency_warning(dict(n=120,delta=-.10,delta_ci=[-.16,-.04])))
        self.assertFalse(dependency_warning(dict(n=120,delta=-.09,delta_ci=[-.16,-.01])))
        self.assertFalse(dependency_warning(dict(n=120,delta=-.11,delta_ci=[-.25,0])))

    def test_loss_requires_three_complete_post_resume_windows(self):
        h={s:dict(loss=1.6) for s in range(8001,8401)};c={s:dict(loss=1.) for s in h}
        self.assertIsNone(divergent({k:v for k,v in h.items() if k<8300},c))
        self.assertEqual(divergent(h,c)[-1]['stop'],8300)
        self.assertIsNone(divergent(h,c,after_step=8200))


if __name__=='__main__':unittest.main()
