import unittest
import numpy as np
from History.evaluation.motion import motion_metrics,paired_prefix


class MotionTests(unittest.TestCase):
    def series(self):
        positions=np.zeros((60,2,3))
        positions[:,0,2]=np.r_[np.arange(20)*.002,.04-np.arange(20)*.002,np.zeros(20)]
        commands=np.ones((60,14));commands[17:,6]=0
        return dict(positions=positions,commands=commands)

    def test_reversal_hover_and_exact_gripper_closure(self):
        result=motion_metrics(**self.series())
        self.assertEqual(result['active_arms'],[True,False])
        self.assertEqual(result['reversal_count'],1)
        self.assertEqual(result['hover_steps'],19)
        self.assertEqual(result['arms'][0]['first_closure_step'],17)
        self.assertIsNone(result['arms'][1]['first_closure_step'])

    def test_common_prefix_removes_early_success_duration_artifact(self):
        full=self.series();short={key:value[:40] for key,value in full.items()}
        left,right=paired_prefix(full,short)
        self.assertEqual(left,right)
        self.assertEqual(left['steps'],39)


if __name__=='__main__':unittest.main()
