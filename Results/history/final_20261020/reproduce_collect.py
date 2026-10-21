import argparse
import json
from pathlib import Path
import subprocess


parser=argparse.ArgumentParser()
parser.add_argument('--output',required=True)
parser.add_argument('--host',default='B6')
parser.add_argument('--python',default='/media/home/chenyuhong/lingbot/envs/lingbotvla/bin/python')
parser.add_argument('--repo',default='/mnt/cyh/lingbot-history-resume-20261019_192900/deploy/repo22_52d5201_20261020T071900Z')
args=parser.parse_args()
archive=Path(__file__).resolve().parent
directory=Path(args.output)
directory.mkdir(parents=True,exist_ok=False)
integrity=json.loads((archive/'collection_integrity.json').read_text())
roots=[source['root'] for source in integrity['sources']]
script='roots='+repr(roots)+'\nrepo='+repr(args.repo)+'\n'+r'''
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
sys.path.insert(0,repo)
from History.evaluation.report import collect
rows,sources,health=collect(roots)
assert len(rows)==4440
assert all(row['status']=='valid' for row in rows)
audits=[]
for root in map(Path,roots):
 plan=json.loads((root/'plan.json').read_text())
 expected={job['id']:job for worker in plan['workers'].values() for job in worker['jobs']}
 group_names={job['group'] for job in expected.values()}
 selected=[row for row in rows if row['group'] in group_names]
 assert len(selected)==len(expected)
 assert len({row['job_dir'] for row in selected})==len(selected)
 for row in selected:
  identifier=Path(row['job_dir']).name
  assert identifier in expected
  frozen=expected[identifier]
  for key in ['group','setting','task','seed','episode_index','seed_manifest_sha256','case_sha256','k','model','history_mode']:
   assert row[key]==frozen[key],(identifier,key)
  assert row['H']==50 and row['flow_steps']==10 and row['policy_seed']==0
  assert row['precision']=='bf16' and row['moe_backend']=='robby_fixed_order_v1'
  assert row['vision_attention']=='flash_attention_2'
  if root.name.startswith('D35_') or root.name.startswith('dependency_'):
   traces=[json.loads(line) for line in (Path(row['job_dir'])/'inference.jsonl').read_text().splitlines()]
   assert len(traces)==row['total_inferences']==row['num_inference_calls']
   assert sum(entry['history_used'] for entry in traces)==row['history_inferences']
   for entry in traces:
    wanted=row['model']=='history10k' and row['history_mode']!='off' and entry['step_before']>=30
    assert bool(entry['history_used'])==wanted
 audits.append(dict(root=str(root),rows=len(selected),frozen_jobs_exact=True,
  trace_history_usage_verified=root.name.startswith(('D35_','dependency_'))))
print(json.dumps(dict(collected_utc=datetime.now(timezone.utc).isoformat(),rows=rows,sources=sources,health=health,audits=audits)))
'''
command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',args.host,args.python,'-']
with (directory/'evidence.json').open('x') as stream:
 result=subprocess.run(command,input=script,text=True,stdout=stream,stderr=subprocess.PIPE,timeout=240)
if result.returncode:raise RuntimeError(result.stderr)
evidence=json.loads((directory/'evidence.json').read_text())
print(json.dumps(dict(rows=len(evidence['rows']),groups=list(evidence['health']),collected_utc=evidence['collected_utc'])))
