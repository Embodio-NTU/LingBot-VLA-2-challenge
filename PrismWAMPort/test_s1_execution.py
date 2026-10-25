import copy,json,tempfile,unittest
from pathlib import Path
from s1_execution import load_plan,digest,check_resume_execution,original_provenance

class ExecutionTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.run=self.root/'branch';self.run.mkdir()
  self.src=self.root/'original';self.src.mkdir();(self.src/'s1_batched.py').write_text('old')
  self.policy={'source_sha256':{'s1_batched.py':digest(self.src/'s1_batched.py')},'config_sha256':'unchanged','purpose':'formal'}
  self.current=dict(self.policy,source_sha256={'s1_batched.py':'candidate'})
  self.base={'run_id':'r','provenance':{'source':self.policy['source_sha256'],'config':{'microbatch':1}}}
  self.write(self.run/'base.json',self.base);self.write(self.run/'run_policy.json',self.policy);self.write(self.run/'owner.json',{'run_id':'r'})
  self.parent=self.root/'parent_manifest.json';self.write(self.parent,dict(run_id='r',step=25,base_sha256=digest(self.run/'base.json')))
  self.plan=dict(format='s1_execution_transition_v1',microbatch=2,purpose='validation',base_sha256=digest(self.run/'base.json'),
   policy_sha256=digest(self.run/'run_policy.json'),run_id='r',candidate_source_sha256=self.current['source_sha256'],
   original_source=str(self.src),changed_files=['s1_batched.py'],parent_manifest_receipt=str(self.parent),
   parent_manifest_sha256=digest(self.parent),start_step=25,stop_step=30,original_run=str(self.root/'formal'))
  self.path=self.root/'execution.json';self.write(self.path,self.plan)
 def tearDown(self):self.temp.cleanup()
 def write(self,p,v):p.write_text(json.dumps(v))
 def test_exact_execution_transition_and_provenance(self):
  plan=load_plan(self.path,self.run,self.current,world=4)
  new=copy.deepcopy(self.base['provenance']);new['source']=self.current['source_sha256']
  self.assertEqual(original_provenance(self.run,new,plan),self.base['provenance'])
  check_resume_execution(None,plan,25);check_resume_execution(plan,plan,30)
  with self.assertRaises(ValueError):check_resume_execution(None,plan,30)
 def test_config_or_source_change_refused(self):
  for key,value in [('config_sha256','changed'),('source_sha256',{'s1_batched.py':'wrong'})]:
   altered=copy.deepcopy(self.current);altered[key]=value
   with self.assertRaises(ValueError):load_plan(self.path,self.run,altered,world=4)
 def test_production_root_and_gpu_budget_fail_closed(self):
  with self.assertRaises(ValueError):load_plan(self.path,self.run,self.current,world=8)
  self.plan['original_run']=str(self.run);self.write(self.path,self.plan)
  with self.assertRaises(ValueError):load_plan(self.path,self.run,self.current,world=4)
 def test_original_source_tamper_rejected(self):
  (self.src/'s1_batched.py').write_text('changed')
  with self.assertRaises(ValueError):load_plan(self.path,self.run,self.current,world=1)
 def test_runtime_model_change_refused(self):
  plan=load_plan(self.path,self.run,self.current,world=4)
  new=copy.deepcopy(self.base['provenance']);new['source']=self.current['source_sha256'];new['config']['microbatch']=2
  with self.assertRaises(ValueError):original_provenance(self.run,new,plan)

if __name__=='__main__':unittest.main()
