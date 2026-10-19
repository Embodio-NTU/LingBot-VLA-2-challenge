import json,csv,math
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
data=json.loads((D/'source.json').read_text());analysis=json.loads((D/'analysis.json').read_text());rows=data['rows'];fine=analysis['fine_tasks']
m10={(r['task'],r['seed']):r for r in rows if r['phase']=='coarse' and r['k']==10 and r['status']=='valid'}
fm={k:{(r['task'],r['seed']):r for r in rows if r['phase']=='fine' and r['k']==k and r['setting']=='clean' and r['status']=='valid'} for k in [35,50]}
keys=sorted(set(m10)&set(fm[35])&set(fm[50]));matched=[];excluded=[]
fields=['case_sha256','scene_seed','policy_seed','precision','vision_attention','H','flow_steps']
for key in keys:
 rr=[m10[key],fm[35][key],fm[50][key]]
 if any(len({r[f] for r in rr})!=1 for f in fields):excluded.append(dict(task=key[0],seed=key[1],mismatched_fields=[f for f in fields if len({r[f] for r in rr})!=1]));continue
 matched.append(dict(task=key[0],seed=key[1],k10_success=rr[0]['success'],k35_success=rr[1]['success'],k50_success=rr[2]['success']))
assert len(matched)==238
stats=[]
for task in sorted({r['task'] for r in matched}):
 rr=[r for r in matched if r['task']==task];s=dict(task=task,n=len(rr))
 for k in [10,35,50]:s[f'k{k}_success']=sum(r[f'k{k}_success'] for r in rr)
 for k in [35,50]:
  s[f'k{k}_vs10_gain']=sum(r[f'k{k}_success']==1 and r['k10_success']==0 for r in rr)
  s[f'k{k}_vs10_loss']=sum(r[f'k{k}_success']==0 and r['k10_success']==1 for r in rr)
  s[f'k{k}_vs10_net']=s[f'k{k}_success']-s['k10_success']
 stats.append(s)
summary=dict(n=len(matched),tasks=len(stats),excluded=excluded,successes={str(k):sum(r[f'k{k}_success'] for r in matched) for k in [10,35,50]})
for k in [35,50]:
 ss=[r[f'k{k}_vs10_net'] for r in stats]
 summary[f'k{k}_vs10']=dict(gain=sum(r[f'k{k}_vs10_gain'] for r in stats),loss=sum(r[f'k{k}_vs10_loss'] for r in stats),up_tasks=sum(x>0 for x in ss),down_tasks=sum(x<0 for x in ss),same_tasks=sum(x==0 for x in ss))
print('MATCHED_FINE',json.dumps(summary))
print('MATCHED_TOP',json.dumps(sorted(stats,key=lambda r:(-r['k35_vs10_net'],r['task']))[:15]))
print('MATCHED10_ZERO_TO35',json.dumps([s for s in stats if s['k10_success']==0 and s['k35_success']>0]))
for setting in ['clean','randomized']:
 ss=[s for s in fine if s['setting']==setting];total=sum(s['net'] for s in ss);positive=sum(s['net'] for s in ss if s['net']>0);negative=sum(s['net'] for s in ss if s['net']<0)
 gain=sum(s['gain'] for s in ss);loss=sum(s['loss'] for s in ss)
 p=min(1,2*sum(math.comb(gain+loss,i) for i in range(min(gain,loss)+1))/2**(gain+loss))
 print('FINE_SUMMARY',setting,'positive_net',positive,'negative_net',negative,'McNemar_p',p)
for name,rr in [('k10-fine-common-episodes.csv',matched),('k10-fine-common-tasks.csv',stats)]:
 with (D/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
(D/'matched-k10-summary.json').write_text(json.dumps(summary,indent=2))
lines=['# 8k checkpoint：k=35 / 50 细粒度对比及 k=10 配对子集','',f"数据快照：{data['time']}。只读取当前完成记录；历史 invalid_env 不计入成功率。",'', '## 二阶段 k=35 与 k=50','', '每任务每设置10回合，共1000对。每对的实际 seed、场景 SHA256、policy seed、精度、attention、H、flow steps 一致。全部 valid。', '', '| setting | task | k=50 成功/10 | k=35 成功/10 | 净增回合 | 失败→成功 seed | 成功→失败 seed |','|---|---|---:|---:|---:|---|---|']
for s in sorted(fine,key=lambda s:(s['setting'],-s['net'],s['task'])):
 lines.append(f"| {s['setting']} | {s['task']} | {s['k50_success']}/10 | {s['k35_success']}/10 | {s['net']:+d} | {', '.join(map(str,s['gain_seeds'])) or '—'} | {', '.join(map(str,s['loss_seeds'])) or '—'} |")
lines+=['','## k=10 与二阶段 k=35/50 的共同场景子集','', 'k=10 仅有中途停止的 clean 粗扫结果，无 randomized。239个共同任务/seed 中，1个场景 SHA256 不同已排除；以下238个回合跨50任务，全部使用相同实际 seed/场景 SHA256 和推理配置。各任务4–5回合，不能与上方500回合总体率直接混用。','','| task | 配对回合数 | k=10 成功 | k=35 成功 | k=50 成功 | k=35 相对10净增 |','|---|---:|---:|---:|---:|---:|']
for s in sorted(stats,key=lambda s:(-s['k35_vs10_net'],s['task'])):
 lines.append(f"| {s['task']} | {s['n']} | {s['k10_success']} | {s['k35_success']} | {s['k50_success']} | {s['k35_vs10_net']:+d} |")
lines+=['','配对汇总：'+json.dumps(summary,ensure_ascii=False),'','每任务二阶段只有10回合，10个百分点对应1回合；这些是已观察到的配对变化，不据此推断每个任务的稳定增益或失败机制。']
(D/'report.md').write_text('\n'.join(lines)+'\n')
