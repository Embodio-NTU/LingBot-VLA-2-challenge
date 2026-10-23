import copy,unittest
from supervisor_recovery import window,eligible_error,resumed,decision,fingerprint

class RecoveryTests(unittest.TestCase):
 def setUp(self):
  self.row={'classification':'runtime_error','causal_review_required':True,'original_failure_stage':'simulator_action','actions_executed':0,'task':'open_laptop','seed':2600000,'task_episode':1,'error':"AttributeError(\"'open_laptop' object has no attribute 'arm_tag'\")"}
  self.original={'status':'BLOCKED','checkpoint_step':500,'adapter_sha256':'adapter','selection_sha256':'plan','shard_id':1,'attempts':[{'classification':'valid','success':False},self.row]};self.pipe={'status':'BLOCKED'}
 def test_known_failure_retained_only_five_minutes(self):
  h=window(None,self.original,self.pipe,'endpoint',100)
  self.assertEqual(decision(h,399,False,True),'BOUNDED_DIAGNOSIS')
  self.assertEqual(decision(h,400,False,True),'RELEASE_PRESERVED_BLOCKED_RUNTIME')
 def test_restart_does_not_extend_deadline(self):
  h=window(None,self.original,self.pipe,'endpoint',100)
  self.assertEqual(window(h,self.original,self.pipe,'endpoint',10000)['deadline_unix'],400)
  with self.assertRaises(ValueError):window(h,self.original,self.pipe,'other',101)
 def test_unrelated_policy_error_not_eligible(self):
  self.row['error']='ValueError("bad action")';self.assertIsNone(eligible_error(self.original,self.pipe))
 def test_action_count_alone_does_not_prove_wrapper_error(self):
  self.row['original_failure_stage']='simulator_observation';self.assertIsNone(eligible_error(self.original,self.pipe))
 def test_only_verified_same_identity_resume(self):
  current=copy.deepcopy(self.original);current['status']='RUNNING';current['runtime_error_reviews']={fingerprint(self.row):{'decision':'confirmed_wrapper_initialization_error_retry_same_seed','seed':2600000,'task_episode':1,'evidence_sha256':'evidence','fixed_runner_sha256':'fixed'}}
  self.assertTrue(resumed(self.original,current,{'status':'EVALUATING_C2R500'},1,'fixed'))
  self.assertFalse(resumed(self.original,current,{'status':'EVALUATING_C2R500'},2,'fixed'))
  current['attempts'][0]['success']=True
  self.assertFalse(resumed(self.original,current,{'status':'EVALUATING_C2R500'},1,'fixed'))
 def test_unknown_state_never_authorizes_release(self):
  h=window(None,self.original,self.pipe,'endpoint',100)
  self.assertEqual(decision(h,1000,False,False),'STATE_UNCERTAIN_DO_NOT_RELEASE')
  self.assertEqual(decision(h,1000,True,False),'RESUME_MONITORING')
if __name__=='__main__':unittest.main()
