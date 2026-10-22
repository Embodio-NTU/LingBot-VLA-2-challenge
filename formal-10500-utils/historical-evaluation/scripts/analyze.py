import os,json,time,csv,io,math,sqlite3
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
P=Path(os.environ['ABLATION_ROOT']);M=json.loads((P/'manifest.json').read_text());DB=Path(os.environ['QUEUE_DB'])
def atomic_text(p,s):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(s);tmp.replace(p)
def write_csv(name,rows,fields):
 buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows);atomic_text(P/'reports'/name,buf.getvalue())
def mean_ci(a):
 a=np.asarray(a,float);a=a[np.isfinite(a)] if a.ndim==1 else a
 if not len(a):return dict(mean=None,low=None,high=None)
 def estimate(x):return float(np.nanmean(x)) if x.ndim==1 else float(np.nanmean(np.nanmean(x,axis=0)))
 rng=np.random.default_rng(M['bootstrap_seed']);dist=[]
 for _ in range(1000):dist.append(estimate(a[rng.integers(0,len(a),len(a))]))
 return dict(mean=estimate(a),low=float(np.quantile(dist,.025)),high=float(np.quantile(dist,.975)))
def paired(a,b):
 a=np.asarray(a,float);b=np.asarray(b,float);mask=np.isfinite(a)&np.isfinite(b);a=a[mask];b=b[mask];ab=int(((a==1)&(b==0)).sum());ba=int(((a==0)&(b==1)).sum());ci=mean_ci(a-b)
 return dict(n=len(a),a_only=ab,b_only=ba,p_value=float(binomtest(ab,ab+ba,.5).pvalue) if ab+ba else 1.0,delta=ci,method='exact two-sided McNemar; paired task-episode bootstrap 1000 replicates')
def summarize(rows,phase,setting):
 rr=[r for r in rows if r['phase'] in (['coarse','boundary'] if phase=='coarse' else [phase]) and r['setting']==setting];ks=sorted(set(r['k'] for r in rr));groups={}
 for r in rr:groups.setdefault((r['ckpt'],r['k']),{})[(r['task'],r['episode_index'])]=r
 n=50 if phase=='coarse' else 100;pairs=[(t,i) for t in M['tasks'] for i in range(n)];stats=[];arrays={}
 for ck,k in sorted(groups):
  g=groups[(ck,k)]
  if len(g)!=len(M['tasks'])*n:continue
  a=np.array([g[p]['success'] if g[p]['status']=='valid' else np.nan for p in pairs]);arrays[(ck,k)]=a
  stats.append(dict(ckpt=ck,k=k,**mean_ci(a),inference_calls=float(np.mean([x['num_inference_calls'] for x in g.values()])),wall_time_s=float(np.mean([x['wall_time_s'] for x in g.values()])),runtime_error=sum(x['status']=='runtime_error' for x in g.values()),valid=sum(x['status']=='valid' for x in g.values())))
 av={};table=[]
 for k in ks:
  cell=dict(k=k)
  for ck in ['7k','8k','9k']:
   s=next((s for s in stats if s['ckpt']==ck and s['k']==k),None);cell[ck]=s
  if all((ck,k) in arrays for ck in ['7k','8k','9k']):
   # Average checkpoint scores within each paired task-episode before bootstrapping.
   a=np.stack([arrays[(ck,k)] for ck in ['7k','8k','9k']],axis=1);cell['mean']=mean_ci(a);av[k]=float(np.nanmean(np.nanmean(a,axis=0)))
  table.append(cell)
 tests=[];exceptions=[];recommendation=None;best_by_ck={}
 if av:
  order=sorted(av,key=lambda k:(-av[k],-k));best=order[0];second=order[1] if len(order)>1 else None
  for ck in ['7k','8k','9k']:
   available=[k for c,k in arrays if c==ck];best_by_ck[ck]=sorted(available,key=lambda k:(-np.nanmean(arrays[(ck,k)]),-k))[0]
   for other in [50,second]:
    if other is not None and other!=best and (ck,other) in arrays and (ck,best) in arrays:tests.append(dict(ckpt=ck,best_k=best,other_k=other,**paired(arrays[(ck,best)],arrays[(ck,other)])))
  # Pooled paired bootstrap retains correlation across three checkpoints for same scene.
  for other in [50,second]:
   if other is not None and other!=best and other in av:
    aa=np.stack([arrays[(ck,best)] for ck in ['7k','8k','9k']],axis=1);bb=np.stack([arrays[(ck,other)] for ck in ['7k','8k','9k']],axis=1);mask=np.isfinite(aa).all(axis=1)&np.isfinite(bb).all(axis=1);a=aa[mask].mean(axis=1);b=bb[mask].mean(axis=1);delta=a-b;centered=delta-delta.mean();rng=np.random.default_rng(M['bootstrap_seed']);null=np.array([centered[rng.integers(0,len(delta),len(delta))].mean() for _ in range(1000)]);p=(1+np.sum(np.abs(null)>=abs(delta.mean())))/1001
    tests.append(dict(ckpt='three_checkpoint_mean',best_k=best,other_k=other,p_value=float(p),delta=mean_ci(delta),method='paired task-episode centered bootstrap,1000 replicates,+1 correction'))
  for ti,t in enumerate(M['tasks']):
   rates={k:float(np.nanmean([np.nanmean(arrays[(ck,k)][ti*n:(ti+1)*n]) for ck in ['7k','8k','9k']])) for k in av};local=sorted(rates,key=lambda k:(-rates[k],-k))[0]
   if local!=best and rates[local]-rates[best]>.10:exceptions.append(dict(task=t,best_k=local,task_best_success=rates[local],global_k=best,global_k_task_success=rates[best],gap=rates[local]-rates[best]))
  top=sorted(arrays,key=lambda x:(-np.nanmean(arrays[x]),-x[1],x[0]))[0];recommendation=dict(ckpt=top[0],k=top[1],success=float(np.nanmean(arrays[top])),global_best_k=best,second_k=second,best_by_checkpoint=best_by_ck,consistent_across_checkpoints=len(set(best_by_ck.values()))==1,selection_bias_note='Valid-only success rates; paired tests use pairwise complete valid cases. Stage-two clean reuses the first50 screened seeds and adds50; randomized is independently screened.')
 data=dict(phase=phase,setting=setting,bootstrap=dict(unit='paired task-episode',replicates=1000,seed=M['bootstrap_seed'],ci='percentile95%'),table=table,group_metrics=stats,paired_tests=tests,task_exceptions=exceptions,recommendation=recommendation)
 atomic_text(P/'reports'/f'{phase}-{setting}-analysis.json',json.dumps(data,indent=2))
 lines=[f'# {phase} / {setting}','', 'Success denominator: status=valid only. Runtime errors excluded and reported separately. 95% percentile CI, 1000 paired task-episode bootstrap replicates; paired tests use complete valid pairs.','','| k | 7k | 8k | 9k | Three checkpoint mean |','|---|---|---|---|---|']
 for r in table:
  cells=[]
  for label in ['7k','8k','9k','mean']:
   s=r.get(label);cells.append(f"{s['mean']*100:.2f}% [{s['low']*100:.2f}, {s['high']*100:.2f}]" if s else 'Pending / not selected')
  lines.append('| '+str(r['k'])+' | '+' | '.join(cells)+' |')
 lines+=['','Per-k compute and timing:','', '| k | Mean inference calls | Mean episode seconds |','|---|---|---|']
 for k in ks:
  ss=[s for s in stats if s['k']==k]
  if ss:lines.append(f"| {k} | {np.mean([s['inference_calls'] for s in ss]):.2f} | {np.mean([s['wall_time_s'] for s in ss]):.2f} |")
 lines+=['','Recommendation: '+json.dumps(recommendation,ensure_ascii=False),'','Paired tests:','',*['- '+json.dumps(t) for t in tests],'','Task exceptions (>10 percentage points):','',*['- '+json.dumps(t) for t in exceptions]]
 atomic_text(P/'reports'/f'{phase}-{setting}-analysis.md','\n'.join(lines)+'\n')
 return data

def build():
 con=sqlite3.connect('file:'+str(DB)+'?mode=ro',uri=True);con.row_factory=sqlite3.Row
 rows=[]
 for q in con.execute("SELECT j.result,g.phase FROM jobs j JOIN groups g ON g.id=j.gid WHERE j.state='done'"):
  r=json.loads(q['result']);r.update(phase=q['phase'],excluded=False);rows.append(r)
 history=[json.loads(q[0]) for q in con.execute('SELECT result FROM history')]
 groups=[dict(g) for g in con.execute('SELECT * FROM groups')];con.close()
 fields=['ckpt','k','setting','task','seed','success','episode_steps','num_inference_calls','wall_time_s','status','episode_index','phase','error','excluded','exclusion_reason','scene_seed','policy_seed','precision','gpu','vision_attention','seed_manifest_sha256','job_dir']
 write_csv('episodes.csv',rows+history,fields)
 progress=[]
 for g in groups:
  rs=[r for r in rows if r['group']==g['id']];valid=[r for r in rs if r['status']=='valid'];err=sum(r['status']=='runtime_error' for r in rs);invalid=sum(r['status']=='invalid_env' for r in rs+[h for h in history if h['group']==g['id']]);n=len(valid)+err
  progress.append(dict(**g,planned=g['n']*len(M['tasks']),completed=n,valid=len(valid),invalid_env=invalid,runtime_error=err,runtime_error_rate=err/n if n else None,pause_rate_eligible=n>=200,successes=sum(r['success'] for r in valid),success_rate=sum(r['success'] for r in valid)/len(valid) if valid else None))
 status=json.loads((P/'reports/status.json').read_text());summary=dict(updated=time.strftime('%F %T %z'),completed=sum(g['completed'] for g in progress),planned=sum(g['planned'] for g in progress),groups=progress,screening=status['screening'],screening_tasks=status['screening_tasks'],attention=status['attention'],paused=status['paused'],seed_manifest_sha256=status['seed_manifest_sha256'],denominator='valid only; runtime_error and invalid_env excluded; runtime error rate uses valid+runtime_error after200 per group')
 atomic_text(P/'reports/summary.json',json.dumps(summary,indent=2))
 write_csv('seed-screening.csv',status['screening_tasks'],['setting','task','target','valid','invalid_env','checked','invalid_rate','flag_over_10pct'])
 lines=['# k ablation status','','All21groups: BF16, vision FlashAttention2, original custom eager text/action attention. FP32 comparison uses FP32 + vision eager. No policy ensemble/RTC/async/interpolation; official low-level executor retained.','','Success rates use valid rows only; runtime_error and invalid_env separately counted. Runtime pause after at least200 evaluated episodes per group and runtime errors>2%. Environment invalidity never triggers that pause.','','| checkpoint | k | valid | invalid_env | runtime_error | success rate |','|---|---|---|---|---|---|']
 for g in progress:lines.append(f"| {g['ckpt']} | {g['k']} | {g['valid']} | {g['invalid_env']} | {g['runtime_error']} | {g['success_rate'] if g['success_rate'] is not None else 'pending'} |")
 lines+=['','Tasks with invalid seeds >10% (flag only):']+[f"- {x['setting']}/{x['task']}: {x['invalid_env']}/{x['checked']} ({x['invalid_rate']:.1%})" for x in status['screening_tasks'] if x['flag_over_10pct']]
 atomic_text(P/'reports/summary.md','\n'.join(lines)+'\n')
 for phase,settings in [('coarse',['clean']),('fine',['clean','randomized'])]:
  for setting in settings:
   gs=[g for g in progress if g['phase'] in (['coarse','boundary'] if phase=='coarse' else [phase]) and g['setting']==setting];signature=str([(g['id'],g['completed'],g['runtime_error']) for g in gs]);marker=P/'reports'/f'{phase}-{setting}-analysis.signature'
   if gs and all(g['completed']==g['planned'] for g in gs) and (not marker.exists() or marker.read_text()!=signature):summarize(rows,phase,setting);atomic_text(marker,signature)
 fine=[g for g in progress if g['phase']=='fine']
 if fine and all(g['completed']==g['planned'] for g in fine):
  scores={}
  for g in fine:scores.setdefault((g['ckpt'],g['k']),[]).append(g['success_rate'])
  scores={key:float(np.mean(v)) for key,v in scores.items()};best=sorted(scores,key=lambda x:(-scores[x],-x[1],x[0]))[0];per={ck:sorted([key for key in scores if key[0]==ck],key=lambda x:(-scores[x],-x[1]))[0][1] for ck in ['7k','8k','9k']}
  atomic_text(P/'reports/final-recommendation.json',json.dumps(dict(recommended_ckpt=best[0],recommended_k=best[1],success=scores[best],best_k_by_checkpoint=per,k_consistent=len(set(per.values()))==1,denominator='valid only'),indent=2))
 # Combined CSV at original report location; original FP32 queue and its own report stay independent.
 old=sqlite3.connect('file:'+os.environ['ORIGINAL_DB']+'?mode=ro',uri=True);fp=[]
 for (raw,) in old.execute("SELECT result FROM jobs WHERE kind='fp32' AND state='done'"):
  r=json.loads(raw);r.update(status='runtime_error' if r.get('error') else 'valid',episode_index=r['seed'],phase='fp32',excluded=False);fp.append(r)
 old.close();buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(fp+rows+history);atomic_text(P.parent/'reports/episodes-v2.csv',buf.getvalue());atomic_text(P.parent/'reports/k-summary-v2.json',json.dumps(summary,indent=2))
 print('REPORT',sum(g['completed'] for g in progress),'k,',len(history),'history,',len(fp),'fp32; screening',status['screening'],flush=True)
while True:
 try:build()
 except Exception:
  import traceback;traceback.print_exc()
 time.sleep(60)
