import json, tempfile, unittest
from pathlib import Path
from rollout_review_guard import finalize, guarded_main
from retry_evidence import retry_category, needs_causal_review

class ReviewGuardTest(unittest.TestCase):
 def scenario(self, report, stage, code):
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(tmp.name)
  (p/'rollout.json').write_text(json.dumps(report));(p/'stage.json').write_text(json.dumps(stage))
  result=finalize(p,code);return result,json.loads((p/'rollout.json').read_text()),p
 def test_first_action_exception_blocks(self):
  code,report,p=self.scenario({'status':'FAILED','failure_stage':'simulator_action','actions_executed':0,'error':'physics or policy?'},{'stage':'simulator_action','actions_executed':0},1)
  self.assertEqual(code,1);self.assertEqual(report['failure_stage'],'causal_review');self.assertTrue((p/'rollout.before_causal_review.json').exists())
 def test_native_crash_stale_receipt_blocks(self):
  code,report,p=self.scenario({'status':'RUNNING','actions_executed':24},{'stage':'simulator_observation','actions_executed':36},-11)
  self.assertEqual(code,1);self.assertEqual(report['actions_executed'],36);self.assertTrue(report['causal_review_required'])
 def test_expert_rejection_unchanged(self):
  original={'status':'FAILED','failure_stage':'expert_precheck','error':'Bounded expert precheck found no feasible episode','actions_executed':0}
  code,report,p=self.scenario(original,{'stage':'expert_precheck'},1);self.assertEqual(report,original);self.assertFalse((p/'causal_review.json').exists())
 def test_normal_policy_failure_unchanged(self):
  original={'status':'EPISODE_COMPLETE','success':False,'actions_executed':1200}
  code,report,p=self.scenario(original,{'stage':'simulator_action'},0);self.assertEqual(code,0);self.assertEqual(report,original)
 def test_child_signal_is_captured(self):
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(tmp.name);out=p/'out';out.mkdir();script=p/'fake_rollout.py'
  script.write_text("import json,os,signal,sys\nfrom pathlib import Path\np=Path(sys.argv[sys.argv.index('--out')+1])\n(p/'stage.json').write_text(json.dumps({'stage':'simulator_action','actions_executed':0}))\nos.kill(os.getpid(), signal.SIGTERM)\n")
  self.assertEqual(guarded_main(script,['--out',str(out)]),1)
  self.assertEqual(json.loads((out/'rollout.json').read_text())['failure_stage'],'causal_review')
 def test_categories(self):
  self.assertEqual(retry_category({'classification':'simulator_rejection','actions_executed':0,'failure_stage':'simulator_setup','error':'UnStableError','expert_attempts':[{'success':True}]}),'second_reset')
  self.assertTrue(needs_causal_review({'classification':'simulator_rejection','failure_stage':'simulator_action','actions_executed':0}))
  self.assertFalse(needs_causal_review({'classification':'valid','actions_executed':100}))
if __name__=='__main__':unittest.main()
