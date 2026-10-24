import json,tempfile,unittest
from pathlib import Path
from s1_logic import sha256
from s1_run_policy import validate_policy,OBJECTIVE,HARD_MAX_GPUS

class PolicyTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
  self.config=Path(__file__).with_name('s1_config_fix_b8.json')
  self.manifest=self.root/'manifest.json';self.prefix=self.root/'prefix';self.prefix.mkdir()
  (self.prefix/'manifest.json').write_text('{}')
  self.receipt=self.root/'receipt.json';self.path=self.root/'policy.json'
  self.rows=[dict(depth_scale_path='scale.pt',depth_scale_path_sha256='hash',depth_scale_method='plane_mode_smallest_v1') for _ in range(2500)]
  self.metadata=dict(episodes=self.rows,approved_raw_recipe_sha256='raw')
  self.policy=dict(format='s1_calibrated_fresh_v1',purpose='validation',max_gpus=4,global_batch=1024,
   initialization='fresh_adapters_optimizer_sampler',objective=OBJECTIVE,stop_update=3000,
   config_sha256=sha256(self.config),prefix_manifest_sha256=sha256(self.prefix/'manifest.json'),
   calibration_receipt=str(self.receipt),source_sha256={'s1_run_policy.py':sha256(Path(__file__).with_name('s1_run_policy.py'))})
  self.write()
 def tearDown(self):self.temp.cleanup()
 def write(self):
  self.manifest.write_text(json.dumps(self.metadata));self.policy['manifest_sha256']=sha256(self.manifest)
  self.receipt.write_text(json.dumps(dict(status='PASS_FULL_CALIBRATED_CACHE',ground_truth_used=False,
   manifest_sha256=sha256(self.manifest),episodes=2500,calibration_method='plane_mode_smallest_v1',recipe_sha256='raw')))
  self.policy['calibration_receipt_sha256']=sha256(self.receipt);self.path.write_text(json.dumps(self.policy))
 def check(self,world=4,updates=10):return validate_policy(self.path,self.manifest,self.config,self.prefix,updates=updates,world=world)
 def test_four_gpu_fresh_fixed_budget(self):
  self.assertEqual(HARD_MAX_GPUS,8);self.assertEqual(self.check(),self.policy)
  for world in (0,5,8):
   with self.assertRaises(ValueError):self.check(world=world)
  with self.assertRaises(ValueError):self.check(updates=3005)
 def test_formal_eight_requires_explicit_policy(self):
  self.policy['max_gpus']=8;self.write()
  with self.assertRaises(ValueError):self.check(world=8)
  self.policy['purpose']='formal';self.write()
  self.assertEqual(self.check(world=8)['max_gpus'],8)
  with self.assertRaises(ValueError):self.check(world=9)
 def test_missing_scales_and_changed_receipt_rejected(self):
  self.rows[4].pop('depth_scale_path');self.write()
  with self.assertRaises(ValueError):self.check()
  self.receipt.write_text('{}')
  with self.assertRaises(ValueError):self.check()
 def test_changed_source_and_old_initialization_rejected(self):
  self.policy['source_sha256']['s1_run_policy.py']='bad';self.write()
  with self.assertRaises(ValueError):self.check()
  self.policy['initialization']='resume920';self.write()
  with self.assertRaises(ValueError):self.check()
if __name__=='__main__':unittest.main()
