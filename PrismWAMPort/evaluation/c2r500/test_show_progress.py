"""Scoreboard tests: denominator integrity, missing evidence, and stale receipts."""
import json,tempfile,time,unittest
from pathlib import Path
from show_progress import scoreboard,render

class ScoreboardTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.tasks=[f'task_{i:02}' for i in range(50)]
  groups=[self.tasks[:17],self.tasks[17:34],self.tasks[34:42],self.tasks[42:]]
  self.manifest={'adapter_sha256':'adapter','global_selection_sha256':'plan','worker_batches':{'0':[0,2],'1':[1,3]},'shards':[{'shard_id':i,'tasks':g,'status':'PLANNED' if i<2 else 'PENDING_ON_EXISTING_WORKER'} for i,g in enumerate(groups)]}
  self.write('shard_manifest.json',self.manifest);self.write('selection.json',{'tasks':self.tasks})
  self.summary={'checkpoint_step':500,'shard_id':0,'adapter_sha256':'adapter','global_selection_sha256':'plan','status':'RUNNING','updated_utc':'2026-10-23T00:00:00Z','attempts':[{'task':self.tasks[0],'task_episode':i+1,'classification':'valid','success':success} for i,success in enumerate([True,False,True])]+[{'task':self.tasks[0],'task_episode':4,'classification':'simulator_rejection'},{'task':self.tasks[0],'task_episode':4,'classification':'runtime_error'}],'completed_valid':3,'successes':2,'per_task':{t:{'completed_valid':3 if i==0 else 0,'successes':2 if i==0 else 0} for i,t in enumerate(groups[0])},'active':{'task':self.tasks[0]}}
  self.live={'summary':self.summary,'observed_unix':1000,'latest_archives_committed':True};self.write('results_backups/shard0/live_status.json',self.live)
 def write(self,name,value):
  p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))
 def test_denominator_and_unknown(self):
  r=scoreboard(self.root,now=1020);self.assertEqual((r['successes'],r['completed'],r['simulator_replacements'],r['runtime_errors']),(2,3,1,1));self.assertEqual(len(r['tasks']),50);self.assertEqual(r['unknown_tasks'],17)
  self.assertEqual(r['tasks'][34]['completed'],0);self.assertIsNone(r['tasks'][17]['completed']);self.assertIn('KNOWN SUBTOTAL',render(r));self.assertIn('?/?',render(r))
 def test_stale_is_last_known_not_zero(self):
  r=scoreboard(self.root,now=2000);self.assertTrue(r['sources'][0]['stale']);self.assertEqual(r['tasks'][0]['successes'],2);self.assertTrue(r['warnings'])
 def test_zero_of_ten_is_complete(self):
  self.summary['attempts']=[{'task':self.tasks[0],'task_episode':i+1,'classification':'valid','success':False} for i in range(10)];self.summary.update(completed_valid=10,successes=0);self.summary['per_task'][self.tasks[0]]={'completed_valid':10,'successes':0};self.write('results_backups/shard0/live_status.json',self.live)
  r=scoreboard(self.root,now=1020);self.assertEqual((r['tasks'][0]['successes'],r['tasks'][0]['completed'],r['tasks'][0]['status']),(0,10,'COMPLETE'));self.assertIn('0/10',render(r))
 def test_mismatched_identity_refused(self):
  self.summary['adapter_sha256']='wrong';self.write('results_backups/shard0/live_status.json',self.live)
  with self.assertRaises(ValueError):scoreboard(self.root,now=1020)
 def test_corrupt_source_does_not_become_zero(self):
  (self.root/'results_backups/shard0/live_status.json').write_text('{incomplete');r=scoreboard(self.root,now=1020);self.assertIsNone(r['tasks'][0]['completed']);self.assertEqual(r['unknown_tasks'],34)
if __name__=='__main__':unittest.main()
