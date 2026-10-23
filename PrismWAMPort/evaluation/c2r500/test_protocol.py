"""CPU protocol checks: policy failures cannot become replacement seeds."""
import importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('run_c2r50.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.classify({'status':'EPISODE_COMPLETE','success':False},0,'simulator_action')=='valid'
assert m.classify({'status':'EPISODE_COMPLETE','success':True},0,'simulator_action')=='valid'
for stage in ('policy_rpc','action_validation','observation_processing','video_write','instruction_generation','simulator_observation','simulator_action','causal_review'):
 assert m.classify({'status':'FAILED','failure_stage':stage},1,stage)=='runtime_error'
for stage in ('simulator_setup','expert_precheck'):
 assert m.classify({'status':'FAILED','failure_stage':stage},1,stage)=='simulator_rejection'
 assert m.classify({},-11,stage)=='simulator_rejection'
assert m.classify({},-11,'policy_rpc')=='runtime_error'
assert m.classify({},-9,'simulator_action')=='runtime_error'
assert m.classify({},-15,'expert_precheck',True)=='runtime_error'
p=json.loads(Path(__file__).with_name('selection.json').read_text());assert len(p['tasks'])==50 and len(p['episodes'])==500
seeds=[e['seed_base']+i for e in p['episodes'] for i in range(p['max_seeds_per_slot'])];assert len(seeds)==len(set(seeds))
assert all(sum(e['task']==t for e in p['episodes'])==10 for t in p['tasks'])
print('PASS: valid policy failures counted; simulator exceptions separated; ambiguous failures halt; 500 slots with disjoint replacement seeds')
