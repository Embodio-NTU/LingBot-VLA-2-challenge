"""CPU execution of the actual runner's expert/reset statements with a fake task."""
import ast,types,unittest
from pathlib import Path

class LifecycleTest(unittest.TestCase):
 def test_native_reuse_retains_expert_metadata_without_replaying_expert(self):
  tree=ast.parse(Path(__file__).with_name('run_robotwin_c2r.py').read_text())
  outer=next(n for n in tree.body if isinstance(n,ast.Try));body=[]
  for n in outer.body:
   if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and n.value.args and isinstance(n.value.args[0],ast.Constant) and n.value.args[0].value=='instruction_generation':break
   body.append(n)
  class Task:
   created=[]
   def __init__(self):self.calls=[];self.created.append(self)
   def setup_demo(self,**kwargs):self.calls.append(('setup',kwargs['seed']));self.plan_success=True
   def play_once(self):self.calls.append(('expert',));self.arm_tag='right';self.origin_z=.7;return {'info':{}}
   def check_success(self):return True
   def close_env(self):self.calls.append(('close',))
  ns={'Task':Task,'a':types.SimpleNamespace(max_expert_attempts=1,seed=2600000),'args':{},'random':types.SimpleNamespace(seed=lambda x:None),'report':{'expert_attempts':[]},'save':lambda:None,'set_stage':lambda x:None,'UnStableError':type('UnStableError',(Exception,),{})}
  exec(compile(ast.Module(body=body,type_ignores=[]),'actual_runner_precheck','exec'),ns)
  self.assertEqual(len(Task.created),1);env=ns['env'];self.assertEqual(env.arm_tag,'right');self.assertEqual(env.origin_z,.7)
  self.assertEqual(env.calls,[('setup',2600000),('expert',),('close',),('setup',2600000)])
  self.assertEqual(ns['report']['task_object_lifecycle'],'reuse_expert_instance_v2')
if __name__=='__main__':unittest.main()
