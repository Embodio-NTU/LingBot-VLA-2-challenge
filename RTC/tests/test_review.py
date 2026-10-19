import unittest

from RTC.fallback_campaign import registered_review
from RTC.report import label


def cfg(condition,k):
    return dict(condition=condition,k=k,beta=5,alpha=1,d=0)


def rows(config, clean, randomized):
    return [dict(config,group=label(config),checkpoint='8k',task='bell',setting=s,
                 seed=i,status='valid',success=v,case_sha256=str(i),
                 boundary_mean=.1,inference_mean_s=1.)
            for s,v in (('clean',clean),('randomized',randomized)) for i in range(20)]


class ReviewTests(unittest.TestCase):
    def test_no_k35_advantage_converges_to37(self):
        selected=cfg('combined',35)
        data=rows(cfg('original',37),1,0)+rows(selected,1,1)+rows(cfg('combined',37),1,1)
        self.assertEqual(registered_review(data,selected)['selected']['k'],37)

    def test_review_stops_if_both_clean_candidates_fail(self):
        selected=cfg('combined',20)
        data=rows(cfg('original',37),1,0)+rows(selected,0,1)+rows(cfg('combined',37),0,1)
        self.assertIsNone(registered_review(data,selected)['selected'])


if __name__=='__main__':
    unittest.main()
