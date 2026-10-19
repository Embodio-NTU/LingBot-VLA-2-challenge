import json,subprocess,csv,math
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
D=Path(__file__).resolve().parent
remote=r'''
import json,sqlite3,datetime
c=sqlite3.connect('file:/var/tmp/chenyuhong/lingbot-ablation-20261017/k-valid-v2.sqlite?mode=ro',uri=True)
c.execute('BEGIN')
fields=['ckpt','k','setting','task','seed','scene_seed','policy_seed','success','status','episode_index','case_sha256','seed_manifest_revision','precision','vision_attention','H','flow_steps','group','job_dir']
rows=[]
for raw,phase in c.execute("SELECT j.result,g.phase FROM jobs j JOIN groups g ON g.id=j.gid WHERE j.ckpt='8k' AND j.k IN (10,35,50) AND j.state='done'"):
 r=json.loads(raw)
 if phase=='fine' and r['episode_index']>=10:continue
 rows.append(dict(phase=phase,**{k:r.get(k) for k in fields}))
print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),source='/var/tmp/chenyuhong/lingbot-ablation-20261017/k-valid-v2.sqlite',rows=rows)))
'''
r=subprocess.run(['ssh','a3','python3','-'],input=remote,text=True,capture_output=True,timeout=60,check=True)
data=json.loads(r.stdout)
(D/'source.json').write_text(json.dumps(data,indent=2))
rows=data['rows']; print('FETCH',data['time'],Counter((x['phase'],x['k'],x['setting']) for x in rows))
fine=[r for r in rows if r['phase']=='fine'];stats=[];details=[]
for setting in ['clean','randomized']:
 a={ (r['task'],r['episode_index']):r for r in fine if r['setting']==setting and r['k']==35}
 b={ (r['task'],r['episode_index']):r for r in fine if r['setting']==setting and r['k']==50}
 assert a.keys()==b.keys() and len(a)==500
 for key in a:
  aa,bb=a[key],b[key]
  assert aa['status']==bb['status']=='valid'
  assert all(aa[k]==bb[k] for k in ['seed','scene_seed','policy_seed','case_sha256','precision','vision_attention','H','flow_steps']), (key,aa,bb)
 for task in sorted({key[0] for key in a}):
  pairs=[(a[key],b[key]) for key in a if key[0]==task]
  flips_up=[aa['seed'] for aa,bb in pairs if aa['success']==1 and bb['success']==0]
  flips_down=[aa['seed'] for aa,bb in pairs if aa['success']==0 and bb['success']==1]
  s=dict(setting=setting,task=task,n=len(pairs),k50_success=sum(bb['success'] for aa,bb in pairs),k35_success=sum(aa['success'] for aa,bb in pairs),gain=len(flips_up),loss=len(flips_down),net=len(flips_up)-len(flips_down),gain_seeds=sorted(flips_up),loss_seeds=sorted(flips_down))
  stats.append(s)
  for aa,bb in pairs:details.append(dict(setting=setting,task=task,episode_index=aa['episode_index'],seed=aa['seed'],case_sha256=aa['case_sha256'],k50_success=bb['success'],k35_success=aa['success'],change=aa['success']-bb['success']))
 def choose(pred):return [s for s in stats if s['setting']==setting and pred(s)]
 ss=choose(lambda s:True)
 print('\nFINE',setting,'totals', {k:sum(s[k] for s in ss) for k in ['n','k50_success','k35_success','gain','loss','net']},'tasks',dict(up=len(choose(lambda s:s['net']>0)),down=len(choose(lambda s:s['net']<0)),same=len(choose(lambda s:s['net']==0))))
 print('CHANGED_TASKS',json.dumps(sorted(choose(lambda s:s['gain'] or s['loss']),key=lambda s:(-s['net'],s['task']))))
 print('ZERO_TO_NONZERO',json.dumps(choose(lambda s:s['k50_success']==0 and s['k35_success']>0)))
 print('UNCHANGED_WITH_FLIPS',json.dumps(choose(lambda s:s['net']==0 and s['gain'])))
# Coarse comparisons use exact same task and scene seed, verified case hashes.
coarse=[r for r in rows if r['phase']=='coarse' and r['status']=='valid']
coarse_maps={k:{(r['task'],r['seed']):r for r in coarse if r['k']==k} for k in [10,35,50]}
keys=set.intersection(*(set(m) for m in coarse_maps.values()))
matched=[key for key in sorted(keys) if len({coarse_maps[k][key]['case_sha256'] for k in [10,35,50]})==1 and len({(coarse_maps[k][key]['precision'],coarse_maps[k][key]['vision_attention'],coarse_maps[k][key]['policy_seed']) for k in [10,35,50]})==1]
print('\nCOARSE common seeds',len(keys),'exact scene matched',len(matched),'mismatched',len(keys)-len(matched))
print('COARSE raw totals',{k:[sum(r['success'] for r in m.values()),len(m)] for k,m in coarse_maps.items()})
cs=[]
for task in sorted({key[0] for key in matched}):
 kk=[key for key in matched if key[0]==task]
 s=dict(task=task,n=len(kk),**{f'k{k}_success':sum(coarse_maps[k][key]['success'] for key in kk) for k in [10,35,50]})
 for k in [35,50]:
  s[f'k{k}_vs10_gain']=sum(coarse_maps[k][key]['success']==1 and coarse_maps[10][key]['success']==0 for key in kk)
  s[f'k{k}_vs10_loss']=sum(coarse_maps[k][key]['success']==0 and coarse_maps[10][key]['success']==1 for key in kk)
  s[f'k{k}_vs10_net']=s[f'k{k}_success']-s['k10_success']
 cs.append(s)
print('COARSE paired totals',{k:sum(s[f'k{k}_success'] for s in cs) for k in [10,35,50]},'n',len(matched),'tasks',len(cs))
print('COARSE tasks',json.dumps(sorted(cs,key=lambda s:(-s['k35_vs10_net'],s['task']))))
# Common fine/coarse scenes, if any, to avoid comparing unmatched sample populations.
fm={k:{(r['task'],r['seed']):r for r in fine if r['k']==k and r['setting']=='clean'} for k in [35,50]}
common=set(coarse_maps[10])&set(fm[35])&set(fm[50])
exact=[key for key in common if coarse_maps[10][key]['case_sha256']==fm[35][key]['case_sha256']==fm[50][key]['case_sha256']]
print('COARSE10_FINE35_50 common seeds',len(common),'exact scene matched',len(exact))
for name,rr in [('task-comparison.csv',stats),('paired-episodes.csv',details),('coarse-k10-matched-tasks.csv',cs)]:
 with (D/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
(D/'analysis.json').write_text(json.dumps(dict(time=data['time'],fine_tasks=stats,coarse_matched_tasks=cs,coarse_matched_n=len(matched),fine_coarse_exact_scene_matches=len(exact)),indent=2))
