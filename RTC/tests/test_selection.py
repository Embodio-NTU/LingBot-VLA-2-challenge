import unittest
from RTC.report import label
from RTC.select import choose


def group(c,k=35,beta=5,alpha=1):return dict(condition=c,k=k,beta=beta,alpha=alpha,d=0)

def rows(cfg,clean,randomized):
    return [dict(cfg,checkpoint='8k',group=label(cfg),task='t',setting=s,seed=i,
                 status='valid',success=v,case_sha256=f'{s}-{i}',
                 boundary_mean=.1,inference_mean_s=1.)
            for s,v in [('clean',clean),('randomized',randomized)] for i in range(20)]


class SelectionTests(unittest.TestCase):
    def test_clean_gate_excludes_randomized_winner(self):
        original=group('original',37);bad=group('rtc');good=group('combined')
        data=rows(original,1,0)+rows(bad,0,1)+rows(good,1,0)
        chosen=choose(data,[bad,good])
        self.assertEqual(chosen['selected'],good)
        self.assertFalse(chosen['risk'])
        no=choose(rows(original,1,0)+rows(bad,0,1),[bad])
        self.assertIsNone(no['selected'])
        risk=choose(rows(original,1,0)+rows(bad,0,1),[bad],allow_risk=True)
        self.assertTrue(risk['risk'])

    def test_a_short_k_uses_registered_reference(self):
        short=group('rtc',10);reference=group('original',35)
        chosen=choose(rows(short,1,1)+rows(reference,1,0),[short],reference_k=None)
        self.assertEqual(chosen['references'],['original_k35'])
        self.assertEqual(chosen['selected'],short)


if __name__=='__main__':unittest.main()
