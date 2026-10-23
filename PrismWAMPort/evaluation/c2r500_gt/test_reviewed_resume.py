import unittest,json
from pathlib import Path
from reviewed_resume import reviewed,attempt_sha256
class ReviewTest(unittest.TestCase):
 def test_explicit_hash_bound_same_seed(self):
  row={'classification':'runtime_error','task':'open_laptop','actions_executed':0,'original_failure_stage':'simulator_action','error':"AttributeError(\"'open_laptop' object has no attribute 'arm_tag'\")",'seed':2600000,'task_episode':1}
  record={'decision':'confirmed_wrapper_initialization_error_retry_same_seed','seed':2600000,'task_episode':1,'evidence_sha256':'proof','fixed_runner_sha256':'code'}
  reviews={attempt_sha256(row):record};self.assertTrue(reviewed(row,reviews));self.assertFalse(reviewed(row,{}))
  changed=dict(row,seed=2600001);self.assertFalse(reviewed(changed,reviews));self.assertFalse(reviewed(dict(row,actions_executed=1),reviews))
if __name__=='__main__':unittest.main()
