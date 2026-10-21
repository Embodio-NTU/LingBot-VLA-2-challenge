import unittest
import numpy as np
from History.evaluation.statistics import paired,clean_gate,dependency_warning,select_k,select_k10_extension,C_TASKS
from History.train_watchdog import divergent
from History.evaluation.health import group_health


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
        diff=np.array([x['success']-y['success'] for x,y in zip(a,b)])
        rng=np.random.default_rng(20261017)
        legacy=[diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(1000)]
        np.testing.assert_array_equal(d['delta_ci'],np.quantile(legacy,[.025,.975]))
        self.assertTrue(clean_gate(dict(n=120,delta=-.05,delta_ci=[-.11,.01])))
        self.assertFalse(clean_gate(dict(n=120,delta=-.06,delta_ci=[-.12,.01])))
        self.assertFalse(clean_gate(dict(n=120,delta=-.02,delta_ci=[-.04,-.001])))
        b[0]['case_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'Unpaired'):paired(a,b)

    def test_dependency_uses_control_and_preregistered_boundary(self):
        self.assertTrue(dependency_warning(dict(n=120,delta=-.10,delta_ci=[-.16,-.04])))
        self.assertFalse(dependency_warning(dict(n=120,delta=-.09,delta_ci=[-.16,-.01])))
        self.assertFalse(dependency_warning(dict(n=120,delta=-.11,delta_ci=[-.25,0])))

    def test_supplemental_kernel_comparison_stays_explicit_and_scene_paired(self):
        a=rows([1,0]);b=rows([0,0])
        for row in b:row['moe_backend']='legacy_atomic'
        with self.assertRaisesRegex(ValueError,'moe_backend'):paired(a,b)
        r=paired(a,b,supplemental_kernel_comparison=True)
        self.assertEqual(r['supplemental_kernel_comparison']['b_kernels'],['legacy_atomic'])
        self.assertEqual(r['delta'],.5)
        b[0]['case_sha256']='different_scene'
        with self.assertRaisesRegex(ValueError,'case_sha256'):paired(a,b,supplemental_kernel_comparison=True)

    def test_loss_requires_three_complete_post_resume_windows(self):
        h={s:dict(loss=1.6) for s in range(8001,8401)};c={s:dict(loss=1.) for s in h}
        self.assertIsNone(divergent({k:v for k,v in h.items() if k<8300},c))
        self.assertEqual(divergent(h,c)[-1]['stop'],8300)
        self.assertIsNone(divergent(h,c,after_step=8200))

    def test_selection_attempted_denominator_and_k10_extension(self):
        rr=[]
        for model in ['history','control']:
            for k in [10,20,35]:
                for setting in ['clean','randomized']:
                    for task in C_TASKS:
                        for i in range(10,30):
                            r=rows([1])[0]
                            r.update(task=task,seed=i,episode_index=i,model=model,k=k,setting=setting,history_mode='normal',case_sha256=str((task,i)))
                            r['success']=int(setting=='clean' or (model=='history' and k==20))
                            if task==C_TASKS[0] and i==10:r['status']='invalid_env'
                            rr.append(r)
        selection=select_k(rr,'history','control')
        self.assertEqual(selection['k'],20)
        self.assertEqual(selection['results'][20]['clean']['n'],119)
        self.assertEqual(select_k10_extension(rr,'history','control',selection)['k'],20)
        for r in rr:
            if r['setting']=='randomized' and r['model']=='history':r['success']=int(r['k']==10)
        self.assertEqual(select_k10_extension(rr,'history','control',selection)['k'],10)
        with self.assertRaisesRegex(ValueError,'120 frozen'):select_k(rr[:-1],'history','control')

    def test_duplicate_and_mixed_setting_rejected(self):
        a=rows([1,0]);a[1]['seed']=0
        with self.assertRaisesRegex(ValueError,'Duplicate'):paired(a,a)
        a=rows([1,0]);a[0]['setting']='clean';a[1]['setting']='randomized'
        with self.assertRaisesRegex(ValueError,'not be pooled'):paired(a,a)

    def test_runtime_alarm_denominator_and_strict_threshold(self):
        rr=[dict(status='runtime_error')]*5+[dict(status='valid')]*194
        self.assertFalse(group_health(rr,1000)['runtime_alarm'])
        self.assertTrue(group_health(rr+[dict(status='valid')],1000)['runtime_alarm'])
        rr=[dict(status='runtime_error')]*4+[dict(status='valid')]*196
        self.assertFalse(group_health(rr,1000)['runtime_alarm'])
        result=group_health(rr+[dict(status='invalid_env')]*100,1000)
        self.assertEqual(result['runtime_denominator'],200)
        self.assertEqual(result['runtime_error_rate'],.02)


if __name__=='__main__':unittest.main()
